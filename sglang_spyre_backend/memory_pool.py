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
"""

import torch
from sglang.srt.mem_cache.memory_pool import MHATokenToKVPool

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


class SpyreMHATokenToKVPool(MHATokenToKVPool):
    """KV pool for Spyre AIU.

    Inherits the device-agnostic buffer allocation, scatter (``set_kv_buffer``)
    and gather (``get_key_buffer``/``get_value_buffer``) from the base;
    ``move_kv_cache`` moves the spyre_paged backend's pages when one owns them.
    """

    spyre_attention_backend = None  # set by attention.SpyreAttentionBackend

    def _init_kv_copy_and_warmup(self):
        # sglang's tiled KV copy (and its warmup launch at construction) is a Triton kernel; a Spyre move goes
        # through move_kv_cache below, or torch indexing without a backend.
        self._kv_copy_config = None
        self.use_native_move_kv_cache = True

    def move_kv_cache(self, tgt_loc: torch.Tensor, src_loc: torch.Tensor):
        backend = self.spyre_attention_backend
        if backend is None:
            return super().move_kv_cache(tgt_loc, src_loc)
        if tgt_loc.numel() == 0:
            return
        src, dst = pad_move(tgt_loc, src_loc)
        backend.move_kv(src, dst)


__all__ = ["MOVE_WIDTH", "SpyreMHATokenToKVPool", "pad_move"]
