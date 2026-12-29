"""SpyreMHATokenToKVPool — KV cache pool for Spyre.

Reuse strategy: SGLang's base ``MHATokenToKVPool`` is already device-agnostic
— ``_create_buffers`` allocates ``k_buffer``/``v_buffer`` on ``self.device``
with no hard-coded ``cuda`` (sglang/srt/mem_cache/memory_pool.py). So the
Spyre pool is a *real subclass* of the base rather than the identity
re-export it used to be.

The spyre_paged attention backend keeps every layer's KV in its own head-major
pages on the card (``attention.SpyreAttentionBackend``), so a KV move between
token slots (a tree verify's accepted-path compaction, ``move_kv_cache``) must
move those pages: the backend registers itself as the pool's
``spyre_attention_backend`` and the move is forwarded to its ``move_kv``, at a
static width (:data:`MOVE_WIDTH`, padded with no-op ``0 -> 0`` entries) so the
device gather/store compiles once.

**Card pages** (:mod:`~sglang_spyre_backend.kv_on_card`): when the runner building the pool is covered, the pool
owns the KV cache. ``_create_buffers`` allocates every layer's K and V as ``[num_pages, kv_heads, page_size,
head_dim]`` head-major card pages (the layer's own geometry, so Gemma-4's two layer shapes are kept), where
``num_pages = (size + page_size) / page_size`` (page 0 is the padding page), and nothing on the host: no K/V rows,
no uint64 pointer tables. The spyre_paged backend reads and writes these pages; SGLang's own token-row KV access
(``set_kv_buffer``, CPU offload, PD transfer) raises instead of touching them, and so do its KV buffer descriptors
(HiCache and host KV pools). A request retracted under memory pressure frees its pages and is prefilled again
(SGLang's retraction outside PD decode); only PD decode backs KV up to the host, and it is refused. Otherwise the
pool keeps the base class's buffers and the backend allocates its own pages, as before.
"""

import logging
import time

import torch
from sglang.srt.mem_cache.memory_pool import MHATokenToKVPool

from sglang_spyre_backend import card_kv, kv_on_card

logger = logging.getLogger(__name__)

_DESCRIPTORS = "SGLang's KV buffer descriptors (HiCache, host KV pool, PD transfer)"

# Slots per KV move (a multiple of it): the widest tree accept at batch size 1 moves depth + 1 <= 16 tokens.
MOVE_WIDTH = 16


def pad_move(tgt_loc: torch.Tensor, src_loc: torch.Tensor, width: int = MOVE_WIDTH):
    """``(src, dst)`` int64 host tables padded to a multiple of ``width`` with no-op entries (slot 0, the
    pool's padding slot, onto itself)."""
    dst = tgt_loc.reshape(-1).to("cpu", torch.int64)
    src = src_loc.reshape(-1).to("cpu", torch.int64)
    if dst.shape != src.shape:
        raise ValueError(f"move_kv_cache: {dst.shape[0]} targets for {src.shape[0]} sources")
    pad = -dst.shape[0] % width
    if pad or dst.shape[0] == 0:
        pad = pad or width
        dst = torch.nn.functional.pad(dst, (0, pad))
        src = torch.nn.functional.pad(src, (0, pad))
    return src, dst


class CardPagesBufferInfo:
    """What the card pages can say of SGLang's ``MHABufferInfo``: no KV scales (``scales is None``). Any other
    field raises ``error``: card pages have no NHD/HND layout or pointer tables for SGLang's copy kernels."""

    scales = None

    def __init__(self, error: Exception):
        self._error = error

    def __getattr__(self, name):
        raise self._error


class SpyreMHATokenToKVPool(MHATokenToKVPool):
    """KV pool for Spyre AIU.

    Owns the spyre_paged backend's card pages when its runner is covered (module doc); otherwise inherits the
    device-agnostic buffers. ``move_kv_cache`` moves the backend's pages when one is registered.
    """

    spyre_attention_backend = None  # set by attention.SpyreAttentionBackend
    owns_card_pages = False
    _card_layers = None  # layer_id -> card_kv.LayerKV, set before the base __init__ builds the buffers

    def __init__(self, size, page_size, dtype, head_num, head_dim, layer_num, device, *args, **kwargs):
        current = kv_on_card.building()
        start = kwargs.get("start_layer") or 0
        if current is not None:
            layers = current[1]
            wanted = list(range(start, start + int(layer_num)))
            if sorted(layers) == wanted and kwargs.get("quant_method") is None:
                self._card_layers = layers
            else:
                logger.warning(
                    "Spyre KV cache: pool layers %s..%s do not match the model's attention layers %s; keeping "
                    "SGLang's buffers",
                    wanted[:1],
                    wanted[-1:],
                    sorted(layers)[:1] + sorted(layers)[-1:],
                )
        super().__init__(size, page_size, dtype, head_num, head_dim, layer_num, device, *args, **kwargs)

    # -- buffers -------------------------------------------------------------------------------------------------

    def _create_buffers(self):
        if self._card_layers is None or self.is_quantized_kv_cache or self.post_capture_active:
            return super()._create_buffers()
        from sglang_spyre_backend import attention

        if (self.size + self.page_size) % self.page_size:
            raise ValueError(f"Spyre KV pages: size {self.size} is not a multiple of page_size {self.page_size}")
        self.num_pages = (self.size + self.page_size) // self.page_size
        self.kv_cache_layout = "spyre_head_major"
        self.use_hnd = False
        self.dtype = self.store_dtype = attention.PAGE_DTYPE
        for name in ("k_scale_buffer", "v_scale_buffer", "native_k_scale_buffer", "native_v_scale_buffer",
                     "dq_k_buffer", "dq_v_buffer"):
            setattr(self, name, None)
        self._check_fits()
        t0 = time.perf_counter()
        device = kv_on_card.page_device()
        self.k_buffer, self.v_buffer = [], []
        for layer_id in range(self.start_layer, self.start_layer + self.layer_num):
            g = self._card_layers[layer_id]
            cache = attention.allocate_layer_pages(self.num_pages, g.kv_heads, self.page_size, g.head_dim, device)
            self.k_buffer.append(cache.k_pages)
            self.v_buffer.append(cache.v_pages)
        self.owns_card_pages = True
        # SGLang's pointer tables and buffer descriptors serve its CUDA copy / transfer kernels, none of which run
        # on these pages.
        self.k_data_ptrs = self.v_data_ptrs = self.data_ptrs = self.data_strides = None
        self._kv_buffer_descs = []
        logger.info(
            "Spyre KV cache: %d pages x %d layers (%d tokens) allocated on the card in %.1f s, no host copy",
            self.num_pages,
            self.layer_num,
            self.size,
            time.perf_counter() - t0,
        )

    def _check_fits(self) -> None:
        """The pages must still fit the card: the plan may be stale if memory was taken since."""
        info = kv_on_card.card_memory()
        if info is None:
            return
        free, total = info
        tensor_bytes = []
        for layer_id in range(self.start_layer, self.start_layer + self.layer_num):
            b = self._card_layers[layer_id].page_tensor_bytes(self.page_size, kv_on_card.PAGE_ITEMSIZE)
            tensor_bytes += [b, b]
        fit = card_kv.region_safe_pages(free, total, tensor_bytes)
        if self.num_pages > fit:
            raise card_kv.CardKVError(
                f"Spyre KV cache: {self.num_pages:,} pages ({self.size:,} tokens) no longer fit the card: "
                f"{free / card_kv.GiB:.2f} of {total / card_kv.GiB:.2f} GiB free hold {max(fit, 0):,} pages. "
                f"Lower --max-total-tokens or --mem-fraction-static, or free the card."
            )

    def layer_pages(self, layer_id: int):
        """``(k_pages, v_pages)`` of ``layer_id``: the tensors the spyre_paged backend reads and writes."""
        i = layer_id - self.start_layer
        return self.k_buffer[i], self.v_buffer[i]

    # -- SGLang's token-row KV access: not on head-major pages -----------------------------------------------------

    def _refuse(self, what: str):
        return NotImplementedError(
            f"{what}: the Spyre KV pool holds head-major card pages that only the spyre_paged backend reads and writes"
        )

    def set_kv_buffer(self, *args, **kwargs):
        if self.owns_card_pages:
            raise self._refuse("set_kv_buffer")
        return super().set_kv_buffer(*args, **kwargs)

    def get_cpu_copy(self, *args, **kwargs):
        if self.owns_card_pages:
            raise self._refuse("CPU KV offload")
        return super().get_cpu_copy(*args, **kwargs)

    def load_cpu_copy(self, *args, **kwargs):
        if self.owns_card_pages:
            raise self._refuse("CPU KV offload")
        return super().load_cpu_copy(*args, **kwargs)

    def get_contiguous_buf_infos(self):
        if self.owns_card_pages:
            raise self._refuse("PD KV transfer")
        return super().get_contiguous_buf_infos()

    # SGLang's KV buffer descriptors (HiCache / host pools, hisparse, PD staging, 1.0's decode-retraction backup
    # resolution) describe K/V as NHD/HND token rows for its CUDA copy kernels. Card pages have no such layout,
    # and no descriptor is given out: a reader that needs one fails here rather than copying card memory.

    def get_device_pool_infos(self):
        if self.owns_card_pages:
            raise self._refuse(_DESCRIPTORS)
        return super().get_device_pool_infos()

    def _mha_buffers(self):
        if self.owns_card_pages:
            raise self._refuse(_DESCRIPTORS)
        return super()._mha_buffers()

    def _mha_buffer_info(self):
        # SGLang 1.0 resolves the decode-retraction backup at scheduler start from ``.scales`` alone
        # (kv_cache_builder.resolve_decode_retraction_backup -> static_kv_storage.has_per_token_kv_scales).
        # Card pages hold no KV scales, so that answer is exact; every other field refuses.
        if self.owns_card_pages:
            return CardPagesBufferInfo(self._refuse(_DESCRIPTORS))
        return super()._mha_buffer_info()

    def _init_kv_copy_and_warmup(self):
        # sglang's tiled KV copy (and its warmup launch at construction) is a Triton kernel; a Spyre move goes
        # through move_kv_cache below, or torch indexing without a backend.
        self._kv_copy_config = None
        self.use_native_move_kv_cache = True

    def move_kv_cache(self, tgt_loc: torch.Tensor, src_loc: torch.Tensor):
        backend = self.spyre_attention_backend
        if backend is None:
            if self.owns_card_pages:
                raise self._refuse("move_kv_cache before the attention backend is built")
            return super().move_kv_cache(tgt_loc, src_loc)
        if tgt_loc.numel() == 0:
            return
        src, dst = pad_move(tgt_loc, src_loc)
        backend.move_kv(src, dst)


__all__ = ["MOVE_WIDTH", "CardPagesBufferInfo", "SpyreMHATokenToKVPool", "pad_move"]
