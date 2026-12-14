"""STF-R E3 target hooks: the per-round device tensors the resident round hands the target forward, and the
builders that make them (``SPYRE_STF_RESIDENT=1``; nothing changes when the flag is off or no round is set).

Three consumers read :func:`current` (each a few flag-gated lines in its owner's file):

* ``qwen3_5.spyre_self_attention``: ``rot [T, 2, 2, hd/2]`` replaces ``cache.index_select(0, positions)`` (T = the
  forward's token rows). Built by :func:`target_rot_rows`: exact one-hot picks of the rows of a per-segment host
  table of ``build_rotation_cache`` rows at positions ``P0 - margin + j`` (only within-segment offsets live on the
  card: absolute positions are not exact in DL16 past 1024).
* ``attention.SpyreAttentionBackend._metadata_for``: ``mask_stacks`` (per sequence ``[num_blocks, aligned_q, bs]``
  additive, model dtype) replace the host-built stacks' device mirror; the host stacks still give the shapes.
  Built by :func:`target_mask_stacks` from the round's validity + tree block (``stf_resident``).
* ``gdn_tree_delta.DeltaTreeRunner``: ``gdn_plan`` (:class:`gdn_tree_delta.DevicePlan`) replaces the host
  ``make_delta_plan`` / ``make_commit_plan`` tensors (``stf_resident.adaptive_topology`` /
  ``delta_commit_selectors`` / ``fold_lagsel`` outputs).
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import List, Optional

import torch


_ENABLED = os.environ.get("SPYRE_STF_RESIDENT", "0") == "1"  # read once: the hooks also run inside traced layers


def enabled() -> bool:
    return _ENABLED


@dataclass
class RoundTensors:
    active: bool = False
    rot: Optional[torch.Tensor] = None
    mask_stacks: Optional[object] = None  # list of per-sequence stacks, or callable(host_stacks) -> list
    gdn_plan: Optional[object] = None
    embeds: Optional[torch.Tensor] = None  # [T, H] the verify rows' input embeddings (one-hot picks on the card)


# ONE stable object, mutated per round: a traced layer (dynamo) then guards on its fields (``active``, the tensor
# shapes / layouts) and lifts the tensors as graph inputs, instead of re-tracing for a new object every round.
_ROUND = RoundTensors()


def set_round(rot=None, mask_stacks=None, gdn_plan=None, embeds=None, active: bool = True) -> RoundTensors:
    _ROUND.rot, _ROUND.mask_stacks, _ROUND.gdn_plan, _ROUND.embeds = rot, mask_stacks, gdn_plan, embeds
    _ROUND.active = active
    return _ROUND


def clear_round() -> None:
    set_round(active=False)


def current() -> Optional[RoundTensors]:
    return _ROUND if (_ENABLED and _ROUND.active) else None


# ---------------------------------------------------------------------------
# builders (host tables once per segment; the per-round parts are device graphs)
# ---------------------------------------------------------------------------


def target_rot_table(cos_sin_cache: torch.Tensor, head_dim: int, p0, rows: int, margin: int = 8,
                     dtype=torch.float16, cache: Optional[torch.Tensor] = None) -> torch.Tensor:
    """Per-segment host table ``[W, J, 4 * hd/2]``: rotation rows of positions ``P0[w] - margin + j``.
    ``cache``: the ``qwen3_5.build_rotation_cache`` rows if already built (the host copy of the module's cache)."""
    if cache is None:
        from sglang_spyre_backend.qwen3_5 import build_rotation_cache

        cache = build_rotation_cache(cos_sin_cache, head_dim)
    out = []
    for p in p0:
        pos = (torch.arange(rows) + int(p) - margin).clamp(0, cache.shape[0] - 1)
        out.append(cache[pos])
    return torch.stack(out).to(dtype)


def target_rot_rows(delta, dep, eye_p, iota_j, table, n: int, margin: float = 8.0):
    """Device graph: verify rows' rotations ``[W*n, 2, 2, hd/2]`` at offsets ``delta + depth`` (exact picks)."""
    w = delta.shape[0]
    dcol = (eye_p * dep.unsqueeze(1)).sum(-1, keepdim=True)[:, :n]
    oh = ((delta.unsqueeze(-1) + dcol + margin) == iota_j).to(table.dtype)
    rows = torch.matmul(oh, table)  # [W, n, 4 * hd/2]
    return rows.reshape(w * n, 2, 2, rows.shape[-1] // 4)


@dataclass
class MaskLayout:
    """Per-segment host constants of :func:`target_mask_stacks` for one request layout."""

    prefix: torch.Tensor  # [W, 1, KVp] 1 on the committed prefix keys
    place: torch.Tensor  # [S, KVp] segment slot s -> key index prefix_len + s (shared prefix_len per bucket)
    rowmap: torch.Tensor  # [aligned_q, n] query row r <- verify row min(r, n - 1)
    neg: float
    num_blocks: int
    block_size: int


def mask_layout(prefix_lens, slots: int, n: int, aligned_q: int, num_blocks: int, block_size: int,
                dtype=torch.float16) -> MaskLayout:
    kvp = num_blocks * block_size
    pl = int(prefix_lens[0])
    if any(int(p) != pl for p in prefix_lens):
        raise ValueError("one prefix length per layout (bucket requests by prefix, or one layout per request)")
    if pl > kvp:
        raise ValueError(f"prefix {pl} > {kvp} keys")
    prefix = torch.zeros(len(prefix_lens), 1, kvp, dtype=dtype)
    prefix[:, :, :pl] = 1
    # segment slots past this verify's key extent (later rounds' slots) are not keys yet: no column
    place = torch.zeros(slots, kvp, dtype=dtype)
    live = torch.arange(slots)[pl + torch.arange(slots) < kvp]
    place[live, pl + live] = 1
    rowmap = torch.zeros(aligned_q, n, dtype=dtype)
    rowmap[torch.arange(aligned_q), torch.arange(aligned_q).clamp_max(n - 1)] = 1
    return MaskLayout(prefix, place, rowmap, float(torch.finfo(dtype).min), num_blocks, block_size)


def target_mask_stacks(seg_mask, prefix, place, rowmap, neg: float, num_blocks: int, block_size: int):
    """Device graph: ``seg_mask [W, n, S]`` (0/1: valid slots + this round's tree block) -> additive
    ``[W, num_blocks, aligned_q, bs]`` (the attention kernel's per-sequence mask stack layout)."""
    full = prefix + torch.matmul(seg_mask, place)  # [W, n, KVp]
    full = torch.matmul(rowmap, full)  # [W, aligned_q, KVp]: padding query rows repeat the last real row
    add = (1 - full) * neg
    w, q, _ = add.shape
    return add.reshape(w, q, num_blocks, block_size).permute(0, 2, 1, 3).contiguous()


__all__ = ["MaskLayout", "RoundTensors", "clear_round", "current", "enabled", "mask_layout", "set_round", "target_mask_stacks",
           "target_rot_rows", "target_rot_table"]
