"""SpyreMHATokenToKVPool — the KV cache pool for Spyre: one KV cache, sized from the card.

Two modes, chosen at construction:

- **Spyre pages** (the spyre_paged attention backend on a card, :mod:`~sglang_spyre_backend.kv_plan`): the pool
  owns the cache. ``_create_buffers`` allocates, per layer, one K and one V tensor of
  ``[num_pages, kv_heads, page_size, head_dim]`` in the head-major device layout, zeroed, with
  ``num_pages = (size + page_size) / page_size`` (page 0 is the null page padded tokens write). These are the
  pages the attention backend reads and writes; there are no host K/V buffers. Before allocating, the pool checks
  the pages still fit the card's free memory under its 16 GiB regions and raises
  :class:`~sglang_spyre_backend.kv_budget.KVBudgetError` otherwise, before the server reports ready.
  Only the backend's kernels write the pages, so SGLang's own writers (``set_kv_buffer``), CPU offload and PD
  transfer raise here instead of writing token rows into head-major pages. SGLang 0.5.23 documents this seam
  for platform pools: override ``_create_buffers`` to change how the backing storage is carved.
- **SGLang buffers** (every other case: another attention backend, card-free tests, hybrid models): the base
  class's device-agnostic buffers, unchanged; a spyre_paged backend then allocates its own pages.

A KV move between token slots (a tree verify's accepted-path compaction, ``move_kv_cache``) must move the pages the
backend reads: the backend registers itself as ``spyre_attention_backend`` and the move is forwarded to its
``move_kv``, at a static width (:data:`MOVE_WIDTH`, padded with no-op ``0 -> 0`` entries) so the device
gather/store compiles once.
"""

from __future__ import annotations

import inspect
import logging
import math
import time

import torch
from sglang.srt.mem_cache.memory_pool import KvBufferDesc, MHATokenToKVPool

from sglang_spyre_backend import card_memory, kv_budget, kv_plan

logger = logging.getLogger(__name__)

# Slots per KV move (a multiple of it): the widest tree accept at batch size 1 moves depth + 1 <= 16 tokens.
MOVE_WIDTH = 16
# The pool's kv_cache_layout label in Spyre-pages mode (SGLang treats a label as opaque).
SPYRE_KV_LAYOUT = "spyre_head_major"

_POOL_INIT = inspect.signature(MHATokenToKVPool.__init__)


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


def allocate_layer_pages(num_pages: int, num_kv_heads: int, page_size: int, head_dim: int, dtype, device):
    """One layer's ``(k_pages, v_pages)``, allocated by the active attention path's ``allocate_pages`` (the
    head-major device layout its kernels read; looked up at call time, so tests can replace it)."""
    from sglang_spyre_backend import attn_select
    from sglang_spyre_backend import spyre_attention as sa

    impl = sa.SpyreHeadMajorAttention if attn_select.legacy() else sa.SpyreAttentionImpl
    return impl.allocate_pages(num_pages, num_kv_heads, page_size, head_dim, dtype, device)


class SpyreMHATokenToKVPool(MHATokenToKVPool):
    """KV pool for Spyre AIU: owns the attention backend's head-major pages when it can (see the module doc)."""

    spyre_attention_backend = None  # set by attention.SpyreAttentionBackend
    owns_pages = False  # True once the pool allocated the Spyre pages
    _spyre_kv = None  # the kv_plan.RunnerKV this pool claimed

    def __init__(self, *args, **kwargs):
        named = _POOL_INIT.bind(self, *args, **kwargs).arguments
        start = named.get("start_layer") or 0
        self._spyre_kv = kv_plan.claim(range(start, start + int(named["layer_num"])), int(named["page_size"]))
        super().__init__(*args, **kwargs)

    # ------------------------------------------------------------------
    # Buffers
    # ------------------------------------------------------------------

    def _create_buffers(self):
        if self._spyre_kv is None:
            return super()._create_buffers()
        self._create_spyre_pages(self._spyre_kv)

    def _create_spyre_pages(self, entry) -> None:
        if self.is_quantized_kv_cache:
            raise NotImplementedError(
                "Spyre KV pages: a quantized KV cache is not supported (--kv-cache-dtype)"
            )
        if self.post_capture_active:
            raise NotImplementedError("Spyre KV pages: post-capture KV backing is not supported")
        total_slots = self.size + self.page_size
        if total_slots % self.page_size:
            raise ValueError(
                f"Spyre KV pages need (size + page_size) divisible by page_size, got size={self.size}, "
                f"page_size={self.page_size}"
            )
        self.num_pages = total_slots // self.page_size
        self.use_hnd = False
        self.kv_cache_layout = SPYRE_KV_LAYOUT
        for name in ("k_scale_buffer", "v_scale_buffer", "native_k_scale_buffer", "native_v_scale_buffer",
                     "dq_k_buffer", "dq_v_buffer"):
            setattr(self, name, None)
        if self.dtype != entry.dtype:
            logger.warning(
                "Spyre KV pages are %s (the attention backend's cache dtype); KV cache dtype %s is not used",
                entry.dtype,
                self.dtype,
            )
            self.dtype = self.store_dtype = entry.dtype
        self._check_card(entry)

        t0 = time.perf_counter()
        k_buffer, v_buffer = [], []
        for layer_id in entry.layer_ids():
            geometry = entry.layers[layer_id]
            k, v = allocate_layer_pages(
                self.num_pages, geometry.num_kv_heads, self.page_size, geometry.head_dim, entry.dtype, entry.device
            )
            k_buffer.append(k)
            v_buffer.append(v)
        self.k_buffer, self.v_buffer = k_buffer, v_buffer
        self.owns_pages = True
        self._kv_buffer_descs = self._build_kv_buffer_descs()
        # SGLang's data-pointer tables feed its CUDA/Triton copy kernels (KV copy, HiCache, PD), none of which run
        # on these pages; Spyre has no uint64 either.
        self.k_data_ptrs = self.v_data_ptrs = self.data_ptrs = self.data_strides = None
        nbytes = sum(t.numel() * t.element_size() for t in k_buffer + v_buffer)
        logger.info(
            "Spyre KV pool: %d pages x %d layers (%d tokens) on %s, %.2f GiB, allocated and zeroed in %.1f s",
            self.num_pages,
            len(k_buffer),
            self.size,
            entry.device,
            nbytes / kv_budget.GiB,
            time.perf_counter() - t0,
        )

    def _check_card(self, entry) -> None:
        """The pages of this pool and of the runners whose pools come next (a speculative draft) must still
        fit the card's free memory; the plan may be stale if a later load or another process took memory."""
        info = card_memory.card_memory_info()
        if info is None:
            return
        free, total = info
        entries = [entry] + [e for e in kv_plan.pending() if e is not entry]
        layout = kv_plan.combined_layout(entries)
        staging = sum(e.staging_bytes() for e in entries)
        fraction = kv_plan.mem_fraction_static()
        kv_budget.check_pages_fit(
            pages=self.num_pages, free=free - staging, total=total, layout=layout, fraction=fraction
        )
        budget = kv_budget.budget_bytes(free=free, total=total, fraction=fraction)
        need = self.num_pages * layout.bytes_per_page() + staging
        if need > budget:
            logger.warning(
                "Spyre KV pool: %.2f GiB of pages and staging leave %.2f GiB of the card free, less than the "
                "%.2f GiB headroom mem_fraction_static=%g asks for",
                need / kv_budget.GiB,
                (free - need) / kv_budget.GiB,
                total * (1 - fraction) / kv_budget.GiB,
                fraction,
            )

    def _build_kv_buffer_descs(self):
        if not self.owns_pages:
            return super()._build_kv_buffer_descs()
        descs = []
        for prefix, buffers in (("k", self.k_buffer), ("v", self.v_buffer)):
            for i, t in enumerate(buffers):
                descs.append(
                    KvBufferDesc(
                        f"{prefix}{i}",
                        tuple(t.shape),
                        row_bytes=math.prod(t.shape[1:]) * t.element_size(),
                        tokens_per_row=self.page_size,
                    )
                )
        return descs

    def spyre_layer_pages(self, layer_id: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Layer ``layer_id``'s ``(k_pages, v_pages)``: the tensors the spyre_paged backend reads and writes."""
        if not self.owns_pages:
            raise RuntimeError("this Spyre KV pool keeps SGLang's buffers and owns no Spyre pages")
        i = layer_id - self.start_layer
        return self.k_buffer[i], self.v_buffer[i]

    # ------------------------------------------------------------------
    # SGLang's own KV access: only the spyre_paged backend's kernels touch Spyre pages
    # ------------------------------------------------------------------

    def _not_on_pages(self, what: str):
        return NotImplementedError(
            f"{what}: the Spyre KV pool holds head-major pages that only the spyre_paged attention backend reads and "
            "writes"
        )

    def set_kv_buffer(self, *args, **kwargs):
        if self.owns_pages:
            raise self._not_on_pages("set_kv_buffer (another attention backend?)")
        return super().set_kv_buffer(*args, **kwargs)

    def get_cpu_copy(self, *args, **kwargs):
        if self.owns_pages:
            raise self._not_on_pages("CPU KV offload")
        return super().get_cpu_copy(*args, **kwargs)

    def load_cpu_copy(self, *args, **kwargs):
        if self.owns_pages:
            raise self._not_on_pages("CPU KV offload")
        return super().load_cpu_copy(*args, **kwargs)

    def get_contiguous_buf_infos(self):
        if self.owns_pages:
            raise self._not_on_pages("PD KV transfer")
        return super().get_contiguous_buf_infos()

    def _init_kv_copy_and_warmup(self):
        # sglang's tiled KV copy (and its warmup launch at construction) is a Triton kernel; a Spyre move goes
        # through move_kv_cache below, or torch indexing without a backend.
        self._kv_copy_config = None
        self.use_native_move_kv_cache = True

    def move_kv_cache(self, tgt_loc: torch.Tensor, src_loc: torch.Tensor):
        backend = self.spyre_attention_backend
        if backend is None:
            if self.owns_pages:
                raise self._not_on_pages("move_kv_cache before the attention backend registered")
            return super().move_kv_cache(tgt_loc, src_loc)
        if tgt_loc.numel() == 0:
            return
        src, dst = pad_move(tgt_loc, src_loc)
        backend.move_kv(src, dst)


__all__ = ["MOVE_WIDTH", "SPYRE_KV_LAYOUT", "SpyreMHATokenToKVPool", "allocate_layer_pages", "pad_move"]
