"""The real EAGLE-4 harness (``eagle-harness``, ``--speculative-algorithm EAGLE_HARNESS``) on Spyre.

The harness's worker, ``DynamicDrafter``, cost model, dynamic tree, draft steps and draft extend run
unchanged; this module only supplies Spyre forms of the pieces the harness writes for CUDA, by rebinding
module globals of the harness and sglang modules that name them (no harness file is edited):

========================================================  ==============================================
harness / sglang site                                     replacement here
========================================================  ==============================================
``algorithm.DRAFT_ATTENTION_BACKENDS`` (algorithm.py:60)  + ``spyre_paged``
``worker.DraftBackendFactory`` (worker.py:52, :172)       :class:`SpyreDraftBackendFactory` (spyre_paged
                                                          draft-extend backend, draft_utils.py:126-146)
``torch`` of drafter, worker, draft_steps, draft_extend,  :data:`TORCH`, a proxy whose ``torch.cuda`` is
graph_pool, l2_warm, verify_step, verify_tail,            :class:`SpyreCuda` (timing events after a Spyre
models.llama_eagle4                                       synchronize, no-op streams, ``pin_memory`` off)
``verify_tail.CAPTURE_AFTER`` (verify_tail.py:50)         ``sys.maxsize``: never capture a CUDA graph
``graph_pool.capture`` / ``verify_step.capture`` /        :func:`_no_graph_capture` (raises: Spyre runs
``verify_tail.capture``                                   eager, nothing may capture)
``worker.MlpL2WarmAhead`` (l2_warm.py:120)                :class:`NoL2WarmAhead` (``install`` -> None)
``worker.DraftRowAttention`` (row_attention.py:103)       :class:`SpyreDraftRowAttention`: the Triton row
                                                          tables in host torch, the rows' attention on
                                                          the draft's Spyre KV pages (spyre_paged kernels)
``drafter.build_attn_args`` (verify_input.py:39)          :func:`build_attn_args_torch` (CSR in torch)
``verify_step.accept_tail`` / ``compact_rows``            :func:`accept_tail_torch` /
(kernels/accept_tail.py:135, :209)                        :func:`compact_rows_torch` (same ``Accepted``)
``worker.default_tree_mask_mode``                         QLEN_ONLY (the Spyre verify reads ``[N, N]``)
``llama_eagle4.shard_candidates`` (candidate_logits:38)   :func:`spyre_shard_candidates`: low-rank scores
                                                          and the exact rescore on the card when the
                                                          head's weights are there
sglang ``eagle_worker_common.build_tree_kernel_efficient``  :func:`build_tree_kernel_efficient_torch`
(sgl_kernel / Triton on every non-CUDA device)            (port of sglang's Triton build kernel)
sglang ``allocation.get_last_loc`` /                      torch forms (:func:`install_host_spec_ops`)
``assign_req_to_token_pool_func``
========================================================  ==============================================

:func:`install` runs when the harness plugin registers (``eagle_harness.sglang.plugin.register``), in every
process that loads sglang plugins (the Engine process and each scheduler).
"""

from __future__ import annotations

import contextlib
import logging
import math
import os
import sys
import time
import types
from typing import NamedTuple, Optional, Tuple

import torch

logger = logging.getLogger(__name__)

i64 = torch.int64
SPYRE_DRAFT_BACKEND = "spyre_paged"
DEVICE_NAME = "IBM Spyre AIU"
# Smallest static width of a tree accept's KV move (memory_pool.MOVE_WIDTH): a round moves the accept path's
# ``min(depth, width - 1) + 1`` committed slots (zero-padded, verify_step.py:120), at most
# ``min(--speculative-num-steps + 1, --speculative-num-draft-tokens)``; :func:`kv_move_width` sizes the pad to that.
KV_MOVE_WIDTH = 16
KV_MOVE_WIDTH_ENV = "SPYRE_KV_MOVE_WIDTH"
# Draft-row attention uploads (iters/01, static profile: 13 latency-bound H2D uploads per draft step).
ROW_CACHE_ENV = "SPYRE_EAGLE_ROW_CACHE"  # page table once per round, query rows once: 2 uploads fewer per step
ROW_WIDX_ENV = "SPYRE_EAGLE_ROW_WIDX"  # KV write index: 1 upload + on-card adds instead of one upload per head
# iter 02 (draft_attn_porter). R2: the draft layer's KV write, query staging and output read traced into the
# compiled draft-layer graph, only the attention core opaque (the target's SPYRE_TRACED_KV, for the draft).
TRACED_DRAFT_KV_ENV = "SPYRE_EAGLE_TRACED_DRAFT_KV"
# Its write index: "graph" (default) one int32 head-0 row index per forward, heads 1.. derived in the graph;
# "upload" the target's proven form, one uploaded index per KV head (impl.kv_write_index).
TRACED_DRAFT_WIDX_ENV = "SPYRE_EAGLE_TRACED_DRAFT_WIDX"
# R9: the draft rows walk the bucketed visible page span, not the static window + tree span.
DRAFT_SPAN_TRIM_ENV = "SPYRE_EAGLE_DRAFT_SPAN_TRIM"
# R11: draft-step host bookkeeping cuts (round-cached committed mask, leaner tree/steps host code; byte-equal).
DRAFT_HOST_FAST_ENV = "SPYRE_EAGLE_DRAFT_HOST_FAST"
# Candidate head (llama_eagle4 ``shard_candidates`` / ``merge_candidates``).
FUSED_HEAD_ENV = "SPYRE_EAGLE4_FUSED_HEAD"  # scores graph, host top-C, gather+rescore graph (per row count)
COMPILE_NORM_ENV = "SPYRE_EAGLE4_COMPILE_NORM"  # the draft body's final norm as its own graph
PACKED_MERGE_ENV = "SPYRE_EAGLE4_PACKED_MERGE"  # default on: one all-gather of [logits | ids] per draft step


def kv_move_width(num_draft_tokens: int, num_steps: int) -> int:
    """The one static KV-move width of a server (``$SPYRE_KV_MOVE_WIDTH`` overrides): the smallest of
    16, 32, 64, ... that holds a round's accept path, ``min(num_steps + 1, num_draft_tokens)`` slots, so every
    round's move is one compiled shape (N 16 or 32 with steps <= 15: 16; N 32 with steps 16..31: 32)."""
    env = os.environ.get(KV_MOVE_WIDTH_ENV)
    if env:
        return int(env)
    slots = max(1, min(int(num_steps) + 1, int(num_draft_tokens)))
    width = KV_MOVE_WIDTH
    while width < slots:
        width *= 2
    return width


def install_kv_move_width(pool, width: int) -> list:
    """Pad every KV move of the Spyre pool(s) under ``pool`` (itself and a hybrid pool's ``full_kv_pool``) to
    ``width`` slots: an instance ``move_kv_cache`` (``SpyreMHATokenToKVPool.move_kv_cache`` with the width), so no
    other server in the process changes. ``memory_pool.MOVE_WIDTH`` restores the class method. Returns the pools."""
    from sglang_spyre_backend import memory_pool as mp

    found = {}
    for p in (pool, getattr(pool, "full_kv_pool", None)):
        if isinstance(p, mp.SpyreMHATokenToKVPool):
            found[id(p)] = p
    for p in found.values():
        if width == mp.MOVE_WIDTH:
            vars(p).pop("move_kv_cache", None)
            p.spyre_move_width = width
            continue

        def move_kv_cache(tgt_loc, src_loc, _pool=p, _width=width):
            backend = _pool.spyre_attention_backend
            if backend is None:
                return mp.SpyreMHATokenToKVPool.move_kv_cache(_pool, tgt_loc, src_loc)
            if tgt_loc.numel() == 0:
                return None
            src, dst = mp.pad_move(tgt_loc, src_loc, _width)
            backend.move_kv(src, dst)
            return None

        p.move_kv_cache = move_kv_cache
        p.spyre_move_width = width
    return list(found.values())


# --------------------------------------------------------------------------- torch.cuda on Spyre


def spyre_synchronize() -> None:
    """``torch.spyre.synchronize()`` when torch_spyre provides one; never opens a card by itself (module dicts
    only: torch_spyre's module ``__getattr__`` opens the device)."""
    spyre = vars(torch).get("spyre")
    if spyre is None:
        return
    sync = vars(spyre).get("synchronize")
    if sync is not None:
        sync()


class SpyreEvent:
    """``torch.cuda.Event`` on Spyre: ``record`` synchronizes the card and takes ``perf_counter_ns``; Spyre steps
    synchronously, so an event is complete once recorded (``query`` is True)."""

    def __init__(self, enable_timing: bool = False, blocking: bool = False, interprocess: bool = False):
        self.enable_timing = enable_timing
        self.ns: Optional[int] = None

    def record(self, stream=None) -> None:
        spyre_synchronize()
        self.ns = time.perf_counter_ns()

    def query(self) -> bool:
        return True

    def synchronize(self) -> None:
        return None

    def wait(self, stream=None) -> None:
        return None

    def elapsed_time(self, end: "SpyreEvent") -> float:
        """Milliseconds from this event to ``end`` (both recorded)."""
        if self.ns is None or end.ns is None:
            raise RuntimeError("elapsed_time needs both events recorded")
        return (end.ns - self.ns) / 1e6


class SpyreStream:
    """``torch.cuda.Stream`` on Spyre: one in-order queue, so every stream op is a no-op."""

    def __init__(self, *args, **kwargs):
        pass

    def wait_stream(self, other) -> None:
        return None

    def wait_event(self, event) -> None:
        return None

    def record_event(self, event: Optional[SpyreEvent] = None) -> SpyreEvent:
        event = event or SpyreEvent()
        event.record()
        return event

    def synchronize(self) -> None:
        spyre_synchronize()

    def query(self) -> bool:
        return True

    @property
    def cuda_stream(self) -> int:
        return 0

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


_CURRENT_STREAM = SpyreStream()


class SpyreCuda(types.SimpleNamespace):
    """The ``torch.cuda`` the harness modules see on Spyre (every other attribute: the real ``torch.cuda``)."""

    Event = SpyreEvent
    Stream = SpyreStream

    @staticmethod
    def stream(stream=None):
        return contextlib.nullcontext(stream)

    @staticmethod
    def current_stream(device=None) -> SpyreStream:
        return _CURRENT_STREAM

    @staticmethod
    def synchronize(device=None) -> None:
        spyre_synchronize()

    @staticmethod
    def get_device_name(device=None) -> str:
        return DEVICE_NAME

    @staticmethod
    def is_available() -> bool:
        return False

    @staticmethod
    def is_current_stream_capturing() -> bool:
        return False

    def __getattr__(self, name):
        return getattr(torch.cuda, name)


def _host_alloc(fn):
    def alloc(*args, pin_memory: bool = False, **kwargs):
        # Page-locked memory is a CUDA allocation; on Spyre the host copies are plain host tensors.
        return fn(*args, **kwargs)

    alloc.__name__ = fn.__name__
    return alloc


class SpyreTorch(types.ModuleType):
    """``torch`` for the harness modules: ``torch.cuda`` is :class:`SpyreCuda`, host allocations are not pinned;
    every other name is the real torch's."""

    def __init__(self):
        super().__init__("torch")
        self.cuda = SpyreCuda()
        for name in ("zeros", "empty", "ones", "full", "tensor", "arange", "zeros_like", "empty_like"):
            setattr(self, name, _host_alloc(getattr(torch, name)))

    def __getattr__(self, name):
        return getattr(torch, name)


TORCH = SpyreTorch()

# Harness modules whose ``torch`` global becomes TORCH (the porting map's CUDA sites).
TORCH_MODULES = (
    "eagle_harness.sglang.drafter",
    "eagle_harness.sglang.worker",
    "eagle_harness.sglang.draft_steps",
    "eagle_harness.sglang.draft_extend",
    "eagle_harness.sglang.graph_pool",
    "eagle_harness.sglang.l2_warm",
    "eagle_harness.sglang.verify_step",
    "eagle_harness.sglang.verify_tail",
    "eagle_harness.sglang.models.llama_eagle4",
)


def _no_graph_capture(body):
    raise RuntimeError("eagle-harness on Spyre: CUDA graph capture is not available (Spyre runs eager)")


# --------------------------------------------------------------------------- Triton kernels in torch


class Accepted(NamedTuple):
    """``eagle_harness.kernels.accept_tail.Accepted`` (field for field; re-checked at install)."""

    predict: torch.Tensor
    accept_index: torch.Tensor
    accept_lens: torch.Tensor
    new_seq_lens: torch.Tensor
    bonus_tokens: torch.Tensor
    committed_slots: torch.Tensor
    accepted_slots: torch.Tensor


def accept_tail_torch(
    target_predict: torch.Tensor,
    candidates: torch.Tensor,
    retrieve_index: torch.Tensor,
    retrieve_next_token: torch.Tensor,
    retrieve_next_sibling: torch.Tensor,
    seq_lens: torch.Tensor,
    out_cache_loc: torch.Tensor,
    req_to_token: torch.Tensor,
    req_pool_indices: torch.Tensor,
    depth: int,
):
    """``accept_tail`` (kernels/accept_tail.py:135) of one request, in host torch: the greedy tree walk and its
    bookkeeping, every output exactly as ``_accept_tail_kernel`` writes it."""
    from eagle_harness.kernels.accept_tail import Accepted as HarnessAccepted

    device = target_predict.device
    width = target_predict.numel()
    target = target_predict.reshape(-1).to("cpu", i64).tolist()
    cand = candidates.reshape(-1).to("cpu", i64).tolist()
    rindex = retrieve_index.reshape(-1).to("cpu", i64).tolist()
    nxt = retrieve_next_token.reshape(-1).to("cpu", i64).tolist()
    sib = retrieve_next_sibling.reshape(-1).to("cpu", i64).tolist()
    path = [-1] * depth
    last = rindex[0]
    path[0] = last
    cur, num, active = 0, 0, True
    for _level in range(1, depth):
        if not active:
            break
        cur = nxt[cur]
        want = target[last]
        found = 0
        for _ in range(width):
            if cur == -1:
                found = -1
                break
            node = rindex[cur]
            if cand[cur] == want:
                num += 1
                path[num] = node
                last = node
                found = 1
                break
            cur = sib[cur]
        active = found == 1
    seq_len = int(seq_lens.reshape(-1)[0])
    accepted_nodes = set(path[: num + 1])
    predict = [0] * width
    for node in range(width):
        if node < depth:
            predict[node] = target[max(path[node], 0)]
        elif node in accepted_nodes:
            predict[node] = target[node]
    row = int(req_pool_indices.reshape(-1)[0])
    commit = req_to_token[row, seq_len : seq_len + depth].to("cpu", i64)
    loc = out_cache_loc.reshape(-1).to("cpu", i64)
    committed = [int(commit[d]) if d <= num else 0 for d in range(depth)]
    accepted = [int(loc[max(path[d], 0)]) if d <= num else 0 for d in range(depth)]
    return HarnessAccepted(
        torch.tensor(predict, dtype=torch.int32, device=device),
        torch.tensor([path], dtype=torch.int32, device=device),
        torch.tensor([num + 1], dtype=torch.int32, device=device),
        torch.tensor([seq_len + num + 1], dtype=seq_lens.dtype, device=device),
        torch.tensor([target[last]], dtype=torch.int32, device=device),
        torch.tensor(committed, dtype=i64, device=device),
        torch.tensor(accepted, dtype=i64, device=device),
    )


def compact_rows_torch(
    rows: torch.Tensor, accept_index: torch.Tensor, block: int = 2048, out: Optional[torch.Tensor] = None
) -> torch.Tensor:
    """``compact_rows`` (kernels/accept_tail.py:209): rows ``[0, depth)`` are the accepted path (padding: row 0),
    the other rows unchanged, into ``out`` if given."""
    width, _cols = rows.shape
    if rows.stride(1) != 1:
        raise ValueError("compact_rows needs rows with a unit column stride")
    if out is None:
        out = torch.empty_like(rows, memory_format=torch.contiguous_format)
    elif out.shape != rows.shape or out.stride(1) != 1 or out.data_ptr() == rows.data_ptr():
        raise ValueError("compact_rows needs an out of the rows' shape, unit column stride, not the rows")
    depth = accept_index.shape[1]
    path = accept_index.reshape(-1).to(rows.device, i64)
    source = torch.arange(width, device=rows.device, dtype=i64)
    head = min(depth, width)
    source[:head] = path[torch.arange(head, device=rows.device).clamp(max=depth - 1)].clamp(min=0)
    out.copy_(rows.index_select(0, source))
    return out


def build_attn_args_torch(
    req_to_token: torch.Tensor,
    req_pool_indices: torch.Tensor,
    seq_lens: torch.Tensor,
    width: int,
    kv_indices: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """``verify_input.build_attn_args`` (verify_input.py:39) in torch: one request's CSR verify args."""
    device = kv_indices.device
    kv_len = int(seq_lens.reshape(-1)[0]) + width
    kv_indptr = torch.tensor([0, kv_len], dtype=torch.int32, device=device)
    row = int(req_pool_indices.reshape(-1)[0])
    kv_indices[:kv_len] = req_to_token[row, :kv_len].to(device=device, dtype=kv_indices.dtype)
    qo_indptr = torch.arange(0, 2 * width, width, dtype=torch.int32, device=device)
    return kv_indices, kv_indptr, qo_indptr


def build_tree_kernel_efficient_torch(
    bonus_tokens: torch.Tensor,
    parent_list: torch.Tensor,
    top_scores_index: torch.Tensor,
    draft_tokens: torch.Tensor,
    seq_lens: torch.Tensor,
    seq_lens_sum: int,
    topk: int,
    spec_steps: int,
    num_verify_tokens: int,
    tree_mask_mode=None,
    tree_mask_buf: Optional[torch.Tensor] = None,
    fill_prefix_mask: bool = True,
):
    """sglang's ``build_tree_kernel_efficient`` (eagle_utils.py) for a non-CUDA device: the mask allocation as
    sglang's, the tree build a host port of ``sgl_build_tree_kernel_efficient_triton`` (kernels/ops/speculative/
    spec_tree.py), entry for entry."""
    from sglang.srt.speculative.eagle_utils import TreeMaskMode

    if tree_mask_mode is None:
        tree_mask_mode = TreeMaskMode.FULL_MASK
    n = num_verify_tokens
    draft_tokens = torch.cat((bonus_tokens.unsqueeze(1), draft_tokens), dim=1).flatten()
    bs = seq_lens.numel()
    device = seq_lens.device
    if tree_mask_buf is not None:
        tree_mask = tree_mask_buf
        if tree_mask_mode == TreeMaskMode.QLEN_ONLY or (tree_mask_mode == TreeMaskMode.FULL_MASK and fill_prefix_mask):
            tree_mask.fill_(True)
        elif tree_mask_mode != TreeMaskMode.FULL_MASK:
            raise NotImplementedError(f"tree mask mode {tree_mask_mode} on Spyre")
    elif tree_mask_mode == TreeMaskMode.QLEN_ONLY:
        tree_mask = torch.full((n * bs * n,), True, dtype=torch.bool, device=device)
    elif tree_mask_mode == TreeMaskMode.FULL_MASK:
        shape = (seq_lens_sum * n + n * n * bs,)
        tree_mask = (
            torch.full(shape, True, dtype=torch.bool, device=device)
            if fill_prefix_mask
            else torch.empty(shape, dtype=torch.bool, device=device)
        )
    else:
        raise NotImplementedError(f"tree mask mode {tree_mask_mode} on Spyre")
    retrieve = torch.full((3, bs, n), -1, dtype=i64)
    positions = torch.empty((bs * n,), dtype=i64)
    sel = top_scores_index.to("cpu", i64).reshape(bs, -1).tolist()
    par = parent_list.to("cpu", i64).reshape(bs, -1).tolist() if parent_list.numel() else [[] for _ in range(bs)]
    lens = seq_lens.to("cpu", i64).tolist()
    mask = tree_mask.to("cpu")
    prefix = 0
    for b in range(bs):
        seq_len = lens[b]
        seq_tree_idx = n * n * b + prefix * n
        prefix += seq_len
        positions[b * n] = seq_len
        nxt, sibling = retrieve[1, b], retrieve[2, b]
        for i in range(n - 1, 0, -1):
            retrieve[0, b, i] = b * n + i
            parent_tb = sel[b][i - 1] // topk
            found, parent_pos = parent_tb == 0, 0
            if not found:
                parent_token = par[b][parent_tb]
                for pp in range(n - 1):
                    if sel[b][pp] == parent_token:
                        parent_pos, found = pp + 1, True
                        break
            if found:
                prev = int(nxt[parent_pos])
                nxt[parent_pos] = i
                if prev != -1:
                    sibling[i] = prev
        retrieve[0, b, 0] = b * n
        for t in range(n):
            if tree_mask_mode == TreeMaskMode.FULL_MASK:
                tti = seq_tree_idx + (seq_len + n) * t + seq_len + 1
            else:
                tti = n * n * b + n * t + 1
            mask[tti - 1] = True
            mask[tti : tti + n - 1] = False
            if t == 0:
                continue
            cur, position = t - 1, 0
            for _ in range(spec_steps):
                position += 1
                mask[tti + cur] = True
                parent_tb = sel[b][cur] // topk
                if parent_tb == 0:
                    break
                parent_token = par[b][parent_tb]
                for cp in range(n - 1):
                    if sel[b][cp] == parent_token:
                        cur = cp
                        break
                else:
                    break
            positions[b * n + t] = position + seq_len
    if mask.data_ptr() != tree_mask.data_ptr():
        tree_mask.copy_(mask)
    retrieve = retrieve.to(device)
    return tree_mask, positions.to(device), retrieve[0], retrieve[1], retrieve[2], draft_tokens


def _build_tree_dispatch(original):
    def build_tree_kernel_efficient(*args, **kwargs):
        seq_lens = args[4] if len(args) > 4 else kwargs["seq_lens"]
        if seq_lens.is_cuda:
            return original(*args, **kwargs)
        return build_tree_kernel_efficient_torch(*args, **kwargs)

    build_tree_kernel_efficient._spyre_original = original
    return build_tree_kernel_efficient


def verify_tree_greedy_torch(
    predicts, accept_index, accept_token_num, candidates, retrieve_index, retrieve_next_token, retrieve_next_sibling,
    target_predict, topk: int = -1,
):
    """sglang ``eagle_utils.verify_tree_greedy_func`` for B requests in host torch: a port of sgl-kernel's
    ``VerifyTreeGreedy`` (speculative/eagle_utils.cu; the same walk as ``verify_tree_greedy_kernel_triton``).
    Fills ``predicts`` ``[bs * N]``, ``accept_index`` ``[bs, D]`` and ``accept_token_num`` ``[bs]`` in place and
    returns them. sglang's dispatch covers CUDA / HIP / MUSA / its CPU engine / NPU / XPU only; on Spyre it falls
    through and leaves ``accept_token_num`` as ``torch.empty`` (garbage accept lengths at batch > 1; batch 1
    uses the harness's fused accept, :func:`accept_tail_torch`)."""
    bs, n = candidates.shape
    depth = accept_index.shape[1]
    cand = candidates.to("cpu", i64).tolist()
    rindex = retrieve_index.to("cpu", i64).tolist()
    nxt = retrieve_next_token.to("cpu", i64).tolist()
    sib = retrieve_next_sibling.to("cpu", i64).tolist()
    target = target_predict.reshape(-1).to("cpu", i64).tolist()
    pred = predicts.to("cpu", i64).tolist()
    acc = accept_index.to("cpu", i64).tolist()
    num_out = [0] * bs
    for b in range(bs):
        last = rindex[b][0]
        acc[b][0] = last
        num = 0
        cur = 0
        for _j in range(1, depth):
            cur = nxt[b][cur]
            while cur != -1:
                node = rindex[b][cur]
                want = target[last]
                if cand[b][cur] == want:
                    pred[last] = want
                    num += 1
                    acc[b][num] = node
                    last = node
                    break
                cur = sib[b][cur]
            if cur == -1:
                break
        num_out[b] = num
        pred[last] = target[last]
    predicts.copy_(torch.tensor(pred, dtype=predicts.dtype))
    accept_index.copy_(torch.tensor(acc, dtype=accept_index.dtype))
    accept_token_num.copy_(torch.tensor(num_out, dtype=accept_token_num.dtype))
    return predicts, accept_index, accept_token_num


def _verify_tree_greedy_dispatch(original):
    """sglang's own kernel where its dispatch has one (CUDA/HIP/MUSA/CPU engine/NPU/XPU), else the torch port."""
    from sglang.srt.speculative import eagle_utils as eu

    native = any(getattr(eu, f, False) for f in ("_is_cuda", "_is_hip", "_is_musa", "_is_cpu", "_is_npu", "_is_xpu"))

    def verify_tree_greedy_func(*args, **kwargs):
        if native:
            return original(*args, **kwargs)
        return verify_tree_greedy_torch(*args, **kwargs)

    verify_tree_greedy_func._spyre_original = original
    return verify_tree_greedy_func


# --------------------------------------------------------------------------- sglang allocation helpers


def assign_extend_cache_locs_torch(
    *, req_pool_indices, req_to_token, start_offset, end_offset, batch_size, draft_token_num, device
) -> torch.Tensor:
    """``SRTPlatform.get_speculative_cache_locs_fn``: the slots of ``req_to_token[req, start:end]``, concatenated."""
    req = req_pool_indices.to("cpu", i64).tolist()
    lo = start_offset.to("cpu", i64).tolist()
    hi = end_offset.to("cpu", i64).tolist()
    out = [req_to_token[r, a:b].to(i64) for r, a, b in zip(req[:batch_size], lo, hi)]
    return torch.cat(out).to(device) if out else torch.empty(0, dtype=i64, device=device)


def _assign_req_to_token_pool_torch(req_pool_indices, req_to_token, start_offset, end_offset, out_cache_loc, batch_size):
    req = req_pool_indices.to("cpu", i64).tolist()
    lo = start_offset.to("cpu", i64).tolist()
    hi = end_offset.to("cpu", i64).tolist()
    off = 0
    for r, a, b in zip(req[:batch_size], lo, hi):
        n = b - a
        req_to_token[r, a:b] = out_cache_loc[off : off + n].to(req_to_token.dtype)
        off += n


_HOST_OPS_INSTALLED = False


def install_host_spec_ops() -> None:
    """Torch forms of the Triton helpers sglang's spec-v2 decode prep calls on a non-CUDA device
    (``mem_cache/allocation.py``: ``get_last_loc``, ``assign_req_to_token_pool_func``)."""
    global _HOST_OPS_INSTALLED
    if _HOST_OPS_INSTALLED:
        return
    from sglang.srt.mem_cache import allocation

    orig_last, orig_assign = allocation.get_last_loc, allocation.assign_req_to_token_pool_func

    def get_last_loc(req_to_token, req_pool_indices_tensor, prefix_lens_tensor):
        if req_to_token.is_cuda:
            return orig_last(req_to_token, req_pool_indices_tensor, prefix_lens_tensor)
        return allocation.get_last_loc_torch(req_to_token, req_pool_indices_tensor, prefix_lens_tensor)

    def assign(req_pool_indices, req_to_token, start_offset, end_offset, out_cache_loc, batch_size):
        if req_to_token.is_cuda:
            return orig_assign(req_pool_indices, req_to_token, start_offset, end_offset, out_cache_loc, batch_size)
        return _assign_req_to_token_pool_torch(
            req_pool_indices, req_to_token, start_offset, end_offset, out_cache_loc, batch_size
        )

    allocation.get_last_loc = get_last_loc
    allocation.assign_req_to_token_pool_func = assign
    install_batched_spec_ops()
    _HOST_OPS_INSTALLED = True


# --------------------------------------------------------------------------- batch > 1 verify helpers
# At batch 1 the harness's fused accept (verify_step: accept_tail / compact_rows, ported above) replaces sglang's
# verify tail. At batch > 1 sglang's own run_eagle_verify runs, and its helpers dispatch CUDA / CPU-engine kernels
# or Triton (no driver on Spyre). These are their torch forms, value for value (iter 03, throughput_architect).


def fill_bonus_tokens_torch(accept_tokens, accept_lens, bonus_tokens, accept_stride, batch_size):
    """``kernels/ops/speculative/eagle.py fill_bonus_tokens``: ``bonus[b] = accept_tokens.flat[stride*b + len-1]``."""
    flat = accept_tokens.reshape(-1)
    idx = torch.arange(batch_size, dtype=i64) * int(accept_stride) + accept_lens[:batch_size].to("cpu", i64) - 1
    bonus_tokens[:batch_size].copy_(flat.to("cpu")[idx].to(bonus_tokens.dtype))


def _host_spec_dispatch(original, torch_form, probe):
    """``original`` on CUDA tensors, else ``torch_form`` (``probe(args, kwargs)`` picks the tensor to test)."""

    def run(*args, **kwargs):
        if probe(args, kwargs).is_cuda:
            return original(*args, **kwargs)
        return torch_form(*args, **kwargs)

    run._spyre_original = original
    return run


def fill_accept_out_cache_loc_torch(accept_index, out_cache_loc, accept_out_cache_loc, size):
    """``eagle.py fill_accept_out_cache_loc``: the out_cache_loc of every accepted node (``accept_index != -1``,
    flat order) packed to the front of ``accept_out_cache_loc``; the tail is left as is (zeros)."""
    flat = accept_index.reshape(-1)[:size].to("cpu", i64)
    src = flat[flat != -1]
    vals = out_cache_loc.to("cpu")[src].to(accept_out_cache_loc.dtype)
    accept_out_cache_loc[: vals.numel()].copy_(vals)


def assign_extend_cache_locs_kernel_torch(req_pool_indices, req_to_token, start_offset, end_offset, out_cache_loc,
                                          pool_len, *_constexpr):
    """``cache_locs.py assign_extend_cache_locs`` (Triton, launched ``[(bs,)]``): request ``b``'s
    ``req_to_token[req[b], start[b]:end[b]]`` at the running offset ``sum(end - start)`` of the earlier ones."""
    req = req_pool_indices.to("cpu", i64).tolist()
    lo = start_offset.to("cpu", i64).tolist()
    hi = end_offset.to("cpu", i64).tolist()
    off = 0
    for r, a, b in zip(req, lo, hi):
        n = b - a
        if n > 0:
            out_cache_loc[off : off + n].copy_(req_to_token[r, a:b].to(out_cache_loc.dtype))
        off += n


class _HostGrid:
    """A Triton ``kernel[grid](...)`` site served by a torch form: ``shim[grid](*args)`` calls ``fn(*args)``."""

    def __init__(self, fn, original):
        self.fn, self._spyre_original = fn, original

    def __getitem__(self, grid):
        return self.fn


def install_batched_spec_ops() -> None:
    from sglang.kernels.ops.speculative import eagle as sk_eagle
    from sglang.srt.speculative import eagle_worker_common as ewc, spec_utils

    first = lambda a, k: a[0] if a else next(iter(k.values()))  # noqa: E731
    for mod in (sk_eagle, ewc):
        cur = getattr(mod, "fill_bonus_tokens_func", None)
        if cur is not None and not hasattr(cur, "_spyre_original"):
            mod.fill_bonus_tokens_func = _host_spec_dispatch(cur, fill_bonus_tokens_torch, first)
    for mod in (sk_eagle, spec_utils):
        cur = getattr(mod, "fill_accept_out_cache_loc_func", None)
        if cur is not None and not hasattr(cur, "_spyre_original"):
            mod.fill_accept_out_cache_loc_func = _host_spec_dispatch(cur, fill_accept_out_cache_loc_torch, first)
    # spec_utils.move_accept_tokens_to_target_kvcache launches it as a Triton grid on every non-CPU-engine device;
    # the KV pool is never CUDA on Spyre, so the host form always serves (the CUDA original is kept for reference).
    cur = getattr(spec_utils, "assign_extend_cache_locs", None)
    if cur is not None and not isinstance(cur, _HostGrid) and not getattr(spec_utils, "_is_cpu", False):
        spec_utils.assign_extend_cache_locs = _HostGrid(assign_extend_cache_locs_kernel_torch, cur)


# --------------------------------------------------------------------------- draft rows on Spyre pages


def tree_rows_tables(req_to_token, req_pool_indices, seq_lens, ancestors, slots, positions, *, bs: int, step: int):
    """``_tree_rows_kernel`` (row_attention.py:55) in torch: row ``b * K + lane`` of draft step ``step`` writes
    the KV slot ``req_to_token[req[b], seq_len[b] + (step - 1) * K + lane]``, records it as ancestor
    ``step - 1`` and sits at position ``seq_len[b] + step - 1``."""
    top_k = ancestors.shape[1]
    if bs == 1 and _env_on(DRAFT_HOST_FAST_ENV):  # R11: one request's K consecutive block-table entries
        # No Tensor.to on host tensors: torch_spyre patches it in Python (~5 us a call); assignment casts.
        seq, req = int(seq_lens[0]), int(req_pool_indices[0])
        start = seq + (step - 1) * top_k
        own = req_to_token[req, start : start + top_k]
        ancestors[0, :, step - 1] = own
        slots[:top_k] = own
        positions[:top_k] = seq + step - 1
        return
    rows = torch.arange(bs * top_k, device=seq_lens.device)
    b, lane = rows // top_k, rows % top_k
    seq = seq_lens[:bs].to(i64)[b]
    req = req_pool_indices[:bs].to(i64)[b]
    own = req_to_token[req, seq + (step - 1) * top_k + lane].to(i64)
    ancestors[:bs, :, step - 1] = own.view(bs, top_k).to(ancestors.dtype)
    slots[: bs * top_k] = own.to(slots.dtype)
    positions[: bs * top_k] = (seq + step - 1).to(positions.dtype)


def extend_rows_tables(req_to_token, req_pool_indices, seq_lens, accept_lens, slots, positions, last, *, bs, width):
    """``_extend_rows_kernel`` (row_attention.py:81) in torch: row ``b * width + j`` at ``seq_len[b] + j`` writes
    the slot of that position; ``last[b] = b * width + accept_lens[b] - 1``."""
    rows = torch.arange(bs * width, device=seq_lens.device)
    b, j = rows // width, rows % width
    seq = seq_lens[:bs].to(i64)[b]
    req = req_pool_indices[:bs].to(i64)[b]
    slots[: bs * width] = req_to_token[req, seq + j].to(slots.dtype)
    positions[: bs * width] = (seq + j).to(positions.dtype)
    last[:bs] = (torch.arange(bs, device=seq_lens.device) * width + accept_lens[:bs].to(i64) - 1).to(last.dtype)


def row_visibility(
    req_to_token, req: int, seq_len: int, rows: int, step: int, window: int, ancestors, key_lo: int, key_hi: int
) -> torch.Tensor:
    """``[rows, key_hi - key_lo]`` bool: which key positions ``[key_lo, key_hi)`` of request ``req`` each draft
    row attends (``rows_attention``, kernels/row_attention.py:209):

    - ``step == 0`` (extend): row ``j`` at ``seq_len + j`` sees ``[pos - window + 1, pos]`` (``window <= 0``:
      every position up to its own);
    - draft step ``step``: every row sees the committed window ``[seq_len - window, seq_len - 1]`` and the
      positions whose KV slot is one of its ``step`` ancestors (``ancestors[row, :step]``).
    """
    pos = torch.arange(key_lo, key_hi, dtype=i64)
    if step == 0:
        q = seq_len + torch.arange(rows, dtype=i64)
        see = (pos[None, :] <= q[:, None]) & (pos[None, :] >= 0)
        if window > 0:
            see &= pos[None, :] >= (q[:, None] - window + 1)
        return see
    lo = max(seq_len - window, 0) if window > 0 else 0
    committed = (pos >= lo) & (pos <= seq_len - 1)
    see = committed[None, :].expand(rows, -1).clone()
    tree_lo, tree_hi = max(seq_len, key_lo), min(seq_len + step * ancestors.shape[0], key_hi)
    if tree_hi > tree_lo:
        tree_slots = req_to_token[req, tree_lo:tree_hi].to("cpu", i64)
        anc = ancestors[:, :step].to("cpu", i64)
        hit = (tree_slots[None, :, None] == anc[:, None, :]).any(-1)
        see[:, tree_lo - key_lo : tree_hi - key_lo] |= hit
    return see


def _env_on(name: str) -> bool:
    return os.environ.get(name) == "1"


def _host_i64(t: torch.Tensor) -> torch.Tensor:
    """``t.to("cpu", int64)`` without ``Tensor.to`` for a host tensor (torch_spyre patches ``to`` in Python, ~5 us a
    call on the draft step's host path); same values."""
    return t.long() if t.device.type == "cpu" else t.to("cpu", i64)


def traced_draft_widx_mode() -> str:
    mode = os.environ.get(TRACED_DRAFT_WIDX_ENV, "graph")
    if mode not in ("graph", "upload"):
        raise ValueError(f"{TRACED_DRAFT_WIDX_ENV}={mode!r}: expected 'graph' or 'upload'")
    return mode


class DraftSlots:
    """The draft layer's KV write index for its next forward (one per layer group), published on the host before
    the forward (a prefill's ``init_forward_metadata``, a row forward's ``build_*_rows``) and read by the traced
    write inside the draft-layer graph: ``base`` (``graph`` mode, one ``[rows]`` int32 card tensor, head 0's page
    row of every slot; the graph derives head ``h`` as ``base + h * block_size``) or ``heads`` (``upload`` mode,
    one uploaded index per KV head). Rows past the real ones carry the null slot, padded to the body bucket."""

    def __init__(self) -> None:
        self.base: Optional[torch.Tensor] = None
        self.heads: Optional[list] = None

    def publish(self, slots: torch.Tensor, impl, device, mode: str) -> None:
        """``slots``: host int64 ``[rows]`` token slots (bucket padded)."""
        if mode == "upload":
            self.heads, self.base = impl.kv_write_index(slots, device), None
            return
        from sglang_spyre_backend.custom_ops.utils import convert

        bs = impl.block_size
        base = torch.div(slots, bs, rounding_mode="floor") * (impl.num_kv_heads * bs) + slots % bs
        self.base, self.heads = convert(base.int(), device=device), None


def draft_write_index(base: torch.Tensor, num_kv_heads: int, block_size: int) -> list:
    """Per-KV-head page-row index of the slots whose head-0 row is ``base`` (``kv_write_index``'s
    ``(block * num_kv_heads + h) * block_size + offset``). Inside a graph: one add per head, each result its own
    offset-0 tensor (torch-spyre#3851; never a slice of one stacked index)."""
    return [base] + [base + h * block_size for h in range(1, num_kv_heads)]


def draft_traced_attention(self, q, k, v, forward_batch=None, save_kv_cache: bool = True, key_value_num_tokens=None,
                           **kwargs):
    """``RadixAttention.forward`` of an EAGLE-4 draft layer with ``SPYRE_EAGLE_TRACED_DRAFT_KV=1``: the target's
    traced split (``opaque._traced_kv_attention``, spyre-inference ``attn_layer.py``) with the write index derived
    in the graph. The KV write, the query staging copy and the output read are traced into the draft-layer graph;
    only the attention core is opaque (``unified_attention_with_output``, ordered after the write by its dep). The
    core runs on whichever backend owns the forward (:class:`_DraftCoreRouter`): the draft rows' metadata in a
    draft step / decode extend, the paged backend's in the prompt pass."""
    from sglang_spyre_backend.opaque import layer_name_of
    from sglang_spyre_backend.attn_select import reshape_and_cache_kv_kernel

    reshape_and_cache_kernel = reshape_and_cache_kv_kernel()

    if kwargs:
        raise NotImplementedError(f"Spyre attention does not support {sorted(kwargs)} (sinks, rope fusion, ...)")
    rows = q.shape[0]
    heads, kv_heads, head = self.tp_q_head_num, self.tp_k_head_num, self.qk_head_dim
    dep = None
    slots = self.spyre_draft_slots
    if save_kv_cache and k is not None and v is not None:
        k_rows, v_rows = self.spyre_kv_rows
        index = slots.heads if slots.heads is not None else draft_write_index(slots.base, kv_heads, self.spyre_block)
        reshape_and_cache_kernel(
            k.reshape(rows, kv_heads, head), v.reshape(rows, kv_heads, head), k_rows, v_rows, index
        )
        dep = k_rows
    q_in, out_buf = self.spyre_staging
    q_in[:rows] = q.reshape(rows, heads, head)
    torch.ops.sglang_spyre.unified_attention_with_output(q_in, out_buf, layer_name_of(self), kv_cache_dummy_dep=dep)
    output = torch.empty((rows, heads, head), dtype=q.dtype, device=q.device)
    output.copy_(out_buf[:rows])
    return output.reshape(rows, heads * self.v_head_dim)


class _DraftCoreRouter:
    """A traced draft layer's ``_spyre_kv_backend`` (read by the opaque core op): the draft rows'
    :meth:`SpyreDraftRowAttention._forward_core` while they own the forward (``draft_steps.forward_draft_rows`` sets
    them as the forward context's backend), else the paged backend's (prompt pass). Both read the same pages."""

    def __init__(self, paged) -> None:
        self.paged = paged

    def _forward_core(self, q_staging, out_staging, layer) -> None:
        from sglang_spyre_backend.opaque import attention_backend_for_call

        rows = self.paged._spyre_rows
        if rows is not None and attention_backend_for_call() is rows:
            return rows._forward_core(q_staging, out_staging, layer)
        return self.paged._forward_core(q_staging, out_staging, layer)


_SPYRE_DRAFT_PAGED_BACKEND = None


def spyre_draft_paged_backend_cls():
    """``SpyreAttentionBackend`` of an EAGLE-4 draft runner whose draft layer traces its KV write
    (``SPYRE_EAGLE_TRACED_DRAFT_KV=1``; the base keeps every draft runner eager)."""
    global _SPYRE_DRAFT_PAGED_BACKEND
    if _SPYRE_DRAFT_PAGED_BACKEND is not None:
        return _SPYRE_DRAFT_PAGED_BACKEND
    import types as _types

    from sglang_spyre_backend.attention import _NULL_SLOT, SpyreAttentionBackend

    class SpyreDraftPagedBackend(SpyreAttentionBackend):
        """The draft runner's paged backend (prompt pass) whose draft layer is traced: prepared lazily at the first
        ``init_forward_metadata`` as the target's; :class:`SpyreDraftRowAttention` shares its pages, impls,
        staging buffers and :class:`DraftSlots`."""

        def __init__(self, model_runner):
            super().__init__(model_runner)
            self._traced_kv = True
            self._spyre_rows = None  # the SpyreDraftRowAttention over these pages
            self._draft_slots: dict = {}  # GroupSpec -> DraftSlots
            self._widx_mode = traced_draft_widx_mode()

        def ensure_traced(self) -> bool:
            """Prepare the traced layers now if no forward did yet; whether the draft layer is traced."""
            if not self._traced_prepared:
                self._traced_prepared = True
                self.prepare_traced_layers(self.model_runner.model)
            return bool(self._draft_slots)

        def prepare_traced_layers(self, model) -> int:
            count = super().prepare_traced_layers(model)
            router = _DraftCoreRouter(self)
            for module in model.modules():
                if not getattr(module, "spyre_traced_kv", False) or getattr(module, "_spyre_kv_owner", None) != id(self):
                    continue
                spec = self._layer_groups[module.layer_id]
                module.spyre_draft_slots = self._draft_slots.setdefault(spec, DraftSlots())
                module.spyre_block = int(self.block_size)
                module._spyre_kv_backend = router
                module.forward = _types.MethodType(draft_traced_attention, module)
            if count:
                logger.info("eagle-harness on Spyre: draft KV write traced into the draft-layer graph (%d layers, "
                            "write index %s)", count, self._widx_mode)
            return count

        def _publish_slots(self, forward_batch) -> None:
            assert self._batch is not None
            n = int(forward_batch.input_ids.shape[0]) if forward_batch.input_ids is not None else int(
                self._batch.slot_mapping.shape[0]
            )
            self.publish_draft_slots(self._batch.slot_mapping, self._bucket_of(n))

        def publish_draft_slots(self, slots: torch.Tensor, rows: int) -> None:
            """The next forward's write index from host token ``slots`` padded with the null slot to ``rows``."""
            slots = _host_i64(slots).clamp(min=_NULL_SLOT)
            if slots.shape[0] < rows:
                slots = torch.nn.functional.pad(slots, (0, rows - slots.shape[0]), value=_NULL_SLOT)
            slots = slots[:rows]
            for spec, holder in self._draft_slots.items():
                impl = next(self._impls[lid] for lid, g in self._layer_groups.items() if g == spec)
                holder.publish(slots, impl, self.device, self._widx_mode)

    _SPYRE_DRAFT_PAGED_BACKEND = SpyreDraftPagedBackend
    return SpyreDraftPagedBackend


_SPYRE_DRAFT_ROW_ATTENTION = None


def spyre_draft_row_attention_cls():
    """:class:`SpyreDraftRowAttention`, a subclass of the harness's ``DraftRowAttention`` (built on first use)."""
    global _SPYRE_DRAFT_ROW_ATTENTION
    if _SPYRE_DRAFT_ROW_ATTENTION is not None:
        return _SPYRE_DRAFT_ROW_ATTENTION
    from sglang.srt.layers.attention.base_attn_backend import AttentionBackend

    from eagle_harness.sglang.row_attention import DraftRowAttention as base

    class SpyreDraftRowAttention(base):
        """The harness's draft-row attention backend with Spyre kernels.

        The row tables (``build_tree_rows`` / ``build_extend_rows``) are the Triton kernels' index math in host
        torch. The rows' attention runs on the draft's KV pages, which the draft's spyre_paged backend owns (its
        prefill draft extend wrote them): each request's keys ``[seq_len - window, seq_len + step * K)`` are a
        fixed number of pages, and the rows' visibility (committed window plus tree ancestors, or the causal
        window of an extend row, :func:`row_visibility`) is the additive mask of sglang-spyre's paged attention
        kernels (``SpyreHeadMajorAttention.forward``), which run on the card.
        """

        needs_cpu_seq_lens = False

        def __init__(self, draft_runner, *, max_bs: int, max_rows_per_request: int, window: Optional[int]):
            from sglang.srt.runtime_context import get_parallel

            AttentionBackend.__init__(self)
            self.token_to_kv_pool = draft_runner.token_to_kv_pool
            self.req_to_token = draft_runner.req_to_token_pool.req_to_token
            self.window = int(window or 0)
            config = draft_runner.model_config
            self.num_heads = config.num_attention_heads // get_parallel().attn_tp_size
            self.head_dim = config.head_dim
            self._device = self.req_to_token.device
            self.unread_rows = torch.zeros(max_bs * max_rows_per_request, dtype=i64, device=self._device)
            self._group = None
            self._slots: Optional[torch.Tensor] = None
            self.max_rows_per_request = max_rows_per_request
            self.paged = draft_runner.attn_backend
            if not hasattr(self.paged, "_impl_of"):
                raise NotImplementedError(
                    "SpyreDraftRowAttention needs the draft's spyre_paged backend "
                    f"(--speculative-draft-attention-backend {SPYRE_DRAFT_BACKEND}), got {type(self.paged).__name__}"
                )
            self._tree_span = 0  # (max_depth - 1) * K, learned from the first tree step
            self._md_cache = None
            # Card copies of index tables whose content repeats across draft steps and rounds (ROW_CACHE_ENV):
            # key -> (host table, its own offset-0 card tensor).
            self._uploads: dict = {}
            # R2 (SPYRE_EAGLE_TRACED_DRAFT_KV=1): the paged backend traces the draft layer's KV write; these rows
            # publish their slots into its DraftSlots and run only the attention core (_forward_core).
            self._traced = bool(getattr(self.paged, "_traced_kv", False)) and hasattr(self.paged, "publish_draft_slots")
            if self._traced:
                self.paged._spyre_rows = self
            # R11: the committed-window visibility of a round's tree steps, built once per round.
            self._round_see: dict = {}
            self._rows_recorded = False  # stall_hunter SH-3: the row forwards' fixed attention variants

        # -- row tables (host torch) ---------------------------------------------------------------
        def build_tree_rows(self, ancestors, seq_lens, req_pool_indices, slots, positions, *, bs, step):
            if not ancestors.is_contiguous():
                raise ValueError("ancestors must be contiguous")
            tree_rows_tables(self.req_to_token, req_pool_indices, seq_lens, ancestors, slots, positions, bs=bs, step=step)
            top_k = ancestors.shape[1]
            self._tree_span = max(self._tree_span, (ancestors.shape[2] - 1) * top_k)
            self._group = (top_k, step, seq_lens, req_pool_indices, ancestors)
            self._slots = slots[: bs * top_k]
            self._md_cache = None
            if self._traced:
                self._publish_slots()

        def build_extend_rows(self, seq_lens, req_pool_indices, accept_lens, slots, positions, last, *, bs, width):
            extend_rows_tables(
                self.req_to_token, req_pool_indices, seq_lens, accept_lens, slots, positions, last, bs=bs, width=width
            )
            self._group = (width, 0, seq_lens, req_pool_indices, None)
            self._slots = slots[: bs * width]
            self._md_cache = None
            if self._traced:
                self._publish_slots()

        def _publish_slots(self) -> None:
            """The row forward's KV write index (traced draft write), padded to the body bucket it runs at."""
            paged = self.paged
            if not paged.ensure_traced():
                return
            real = int(self._slots.shape[0])
            paged.publish_draft_slots(self._slots, paged._bucket_of(real))

        # -- attention -------------------------------------------------------------------------
        def forward_decode(self, q, k, v, layer, forward_batch, save_kv_cache=True, **kwargs):
            return self._forward_impl(q, k, v, layer, save_kv_cache)

        forward_extend = forward_decode

        def _record_rows_once(self, layer) -> None:
            """stall_hunter SH-3: at the first row forward, pre-record the page-attention variants every row forward
            takes, ``(pages, rows)`` for the static page span (34 at window 4096, block 128: off the bucketer's
            ladder, so its recorder never covers it) x each row count (the tree's top-K, every decode-extend
            width, the widest row group); with the span trim (R9) also the block buckets below the static span.
            Reads the staged query rows and writes only the output staging, which the row forward then overwrites,
            so it is safe inside the traced core. A no-op without SPYRE_ATTN_RECORD (the backend's own check)."""
            if self._rows_recorded:
                return
            self._rows_recorded = True
            record = getattr(self.paged, "record_fixed_variants", None)
            if record is None or self.window <= 0:
                return
            try:
                record(layer, self._fixed_variant_pairs(layer))
            except Exception:  # a failing record compiles on first use instead
                logger.warning("eagle-harness on Spyre: draft row variants failed to record", exc_info=True)

        def _fixed_variant_pairs(self, layer) -> list:
            paged = self.paged
            block = paged.block_size
            rows = {1, self.max_rows_per_request}
            tree_span = self._tree_span
            args = getattr(getattr(paged, "model_runner", None), "server_args", None)
            if args is not None:
                topk = int(getattr(args, "speculative_eagle_topk", 1) or 1)
                steps = int(getattr(args, "speculative_num_steps", 1) or 1)
                tree_span = max(tree_span, (steps - 1) * topk)
                rows.add(topk)
                rows.update(spec_row_counts(args))
            rows = sorted(r for r in rows if 1 <= r <= self.max_rows_per_request)
            fixed = (self.window + max(tree_span, self.max_rows_per_request) + block - 1) // block + 1
            spans = {fixed}
            if _env_on(DRAFT_SPAN_TRIM_ENV):
                builder = paged._groups[paged._layer_groups[layer.layer_id]]
                spans.update(b for b in builder.attn_bucketer.num_blocks_buckets if b < fixed)
            return [(nb, r) for nb in sorted(spans) for r in rows]

        def _forward_core(self, q_staging, out_staging, layer) -> None:
            """The attention core of a traced draft layer in a row forward: the staged rows over the window and
            their ancestors (the KV write and the staging copies ran in the draft-layer graph)."""
            paged = self.paged
            self._record_rows_once(layer)
            impl = paged._impl_of(layer)
            spec = paged._layer_groups[layer.layer_id]
            md = self._metadata(spec, impl, int(self._slots.shape[0]))
            impl.forward(q_staging, out_staging, paged._kv_caches[layer.layer_id], md)

        def _num_blocks(self, block: int, rows_per_request: int) -> Optional[int]:
            """Pages per request of every row forward (static): the window plus the widest row span, page
            unaligned at both ends; None without a window (the context bounds it, bucketed per forward)."""
            if self.window <= 0:
                return None
            span = self.window + max(self._tree_span, rows_per_request, self.max_rows_per_request)
            return (span + block - 1) // block + 1

        def _metadata(self, spec, impl, rows: int):
            from sglang_spyre_backend.ops.layout import INT32_ELEMS_PER_STICK
            from sglang_spyre_backend.spyre_attention import SpyreAttentionMetadata

            if self._md_cache is not None:
                return self._md_cache
            paged = self.paged
            block = paged.block_size
            rows_per_request, step, seq_lens, req_pool_indices, ancestors = self._group
            bs = rows // rows_per_request
            fast = _env_on(DRAFT_HOST_FAST_ENV)
            lens = (_host_i64 if fast else lambda t: t.to("cpu", i64))(seq_lens[:bs]).tolist()
            reqs = (_host_i64 if fast else lambda t: t.to("cpu", i64))(req_pool_indices[:bs]).tolist()
            fixed = self._num_blocks(block, rows_per_request)
            neg = torch.finfo(impl.model_dtype).min
            # The traced draft write implies the table cache: page and query-row tables once per round / ever.
            cached = self._traced or os.environ.get(ROW_CACHE_ENV) == "1"
            trim = _env_on(DRAFT_SPAN_TRIM_ENV)
            builder = paged._groups[spec]
            # spyre-inference 3e880fc: a builder with a declared page range runs every page count on one dynamic
            # kernel, so a row forward whose page count is not static (no window, or the R9 span trim) walks the
            # rows' own pages, rounded to the range's granularity, instead of a bucket.
            from sglang_spyre_backend import attn_select

            legacy_attn = attn_select.legacy()  # the 0ccdbf6 path has no page ranges (attn_select.py)
            dynamic = (not legacy_attn and builder.attn_bucketer.page_range is not None
                       and (fixed is None or trim))
            stacks, tables = [], []
            for b in range(bs):
                seq_len, req = lens[b], reqs[b]
                if step == 0:
                    lo = max(seq_len - self.window + 1, 0) if self.window > 0 else 0
                    hi = seq_len + rows_per_request
                else:
                    lo = max(seq_len - self.window, 0) if self.window > 0 else 0
                    hi = seq_len + step * rows_per_request
                first = lo - lo % block
                real = (hi - 1) // block - first // block + 1
                if dynamic:
                    nb = builder._pad_num_blocks(real, prefill=rows_per_request > 1)
                elif fixed is None:
                    nb = builder._pad_num_blocks(real)
                elif trim:
                    nb = self._trimmed_blocks(builder, real, fixed)
                else:
                    nb = fixed
                if real > nb:
                    raise ValueError(f"draft rows span {real} pages, the static row forward has {nb}")
                anc = None if ancestors is None else ancestors[b]
                if fast and step > 0:
                    tiles = self._tree_step_tiles(req, seq_len, lo, first, nb, rows_per_request, step, anc,
                                                  impl.model_dtype, neg)
                else:
                    see = row_visibility(
                        self.req_to_token, req, seq_len, rows_per_request, step, self.window, anc, first,
                        first + real * block,
                    )
                    tiles = torch.full((nb, rows_per_request, block), neg, dtype=impl.model_dtype)
                    tiles[:real] = (
                        torch.where(see, 0.0, neg).to(impl.model_dtype).view(rows_per_request, real, block).transpose(0, 1)
                    )
                pages = torch.zeros(nb, INT32_ELEMS_PER_STICK, dtype=torch.int32)
                # With the upload cache and a static page count, the table names every page of the forward's
                # span (the pages past ``real`` are fully masked, so their ids do not change the result): it is
                # then the same for every draft step of a round and is uploaded once per round.
                span = nb if (cached and ((fixed is not None) if legacy_attn else not dynamic)) else real
                block_slots = self.req_to_token[req, first : first + span * block : block]
                if fast:  # the assignment casts to the table's int32
                    pages[: block_slots.shape[0], 0] = torch.div(_host_i64(block_slots), block, rounding_mode="floor")
                else:
                    block_slots = block_slots.to("cpu", i64)
                    pages[: block_slots.shape[0], 0] = (block_slots // block).to(torch.int32)
                stacks.append(tiles)
                tables.append(pages)
            md = SpyreAttentionMetadata(
                num_seqs=bs,
                seq_lens=torch.tensor(lens, dtype=i64),
                query_start_loc=torch.arange(0, (bs + 1) * rows_per_request, rows_per_request, dtype=i64),
                block_size=block,
                apply_causal_mask=False,
                attention_mask_stacks=stacks,
                aligned_query_lens=[rows_per_request] * bs,
                # The walk is the stack's pages, not seq_len's: the per-sequence loop (spyre-inference
                # 3e880fc _online_softmax_attention) counts them off active_block_indices when given.
                active_block_indices=None if legacy_attn else [list(range(s.shape[0])) for s in stacks],
                padded_num_blocks=[s.shape[0] for s in stacks] if legacy_attn else None,
                page_index_tables_cpu=tables,
            )
            if dynamic:
                # The impl uploads the tables with the range's reservation (build_index_tables).
                md.page_range = builder.attn_bucketer.page_range
                md.prefill_page_range = builder.attn_bucketer.prefill_page_range
            if cached:
                device = paged.device
                if not dynamic:
                    md.kernel_index_tables = [self._upload(("pages", b), t, device) for b, t in enumerate(tables)]
                if fast:  # the query-row tables never change: their card copies are reused without a compare
                    md.query_row_tables = [self._query_rows(b, rows_per_request, device) for b in range(bs)]
                else:
                    md.query_row_tables = [
                        self._upload(
                            ("qrows", b, rows_per_request),
                            (b * rows_per_request + torch.arange(rows_per_request)).to(torch.int32),
                            device,
                        )
                        for b in range(bs)
                    ]
            self._md_cache = md
            return md

        @staticmethod
        def _trimmed_blocks(builder, real: int, fixed: int) -> int:
            """R9 (``SPYRE_EAGLE_DRAFT_SPAN_TRIM=1``): the pages a row forward walks, the attention bucketer's
            block bucket of the ``real`` pages its rows can see (the committed window from its first page to the
            rows' last position), never more than the static window + tree span. The pages past ``real`` are fully
            masked, so the rows attend the same keys; the kernel only skips the masked pages' work."""
            try:
                padded = builder._pad_num_blocks(real)
            except AssertionError:
                return fixed
            return min(int(padded), fixed)

        def _tree_step_tiles(self, req, seq_len, lo, first, nb, rows, step, anc, dtype, neg):
            """R11 (``SPYRE_EAGLE_DRAFT_HOST_FAST=1``): a tree step's mask stack ``[nb, rows, block]``, the same
            values as :func:`row_visibility`'s: the committed window ``[lo, seq_len)`` is built once per round
            (keyed by the request's committed length and the page span) and each step adds only its rows' tree
            ancestors."""
            block = self.paged.block_size
            key = (req, seq_len, lo, first, nb, rows)
            base = self._round_see.get(key)
            if base is None:
                if len(self._round_see) > 16:
                    self._round_see.clear()
                pos = torch.arange(first, first + nb * block, dtype=i64)
                committed = (pos >= lo) & (pos <= seq_len - 1)
                base = self._round_see[key] = committed[None, :].expand(rows, -1).contiguous()
            see = base.clone()
            n = step * anc.shape[0]
            tree_slots = _host_i64(self.req_to_token[req, seq_len : seq_len + n])
            hit = (tree_slots[None, :, None] == _host_i64(anc[:, :step])[:, None, :]).any(-1)
            c0 = seq_len - first
            see[:, c0 : c0 + tree_slots.shape[0]] |= hit
            # torch.where of python scalars is float32 (as row_visibility's); the stack is cast by the copy.
            tiles = torch.empty((nb, rows, block), dtype=dtype)
            tiles.copy_(torch.where(see, 0.0, neg).view(rows, nb, block).transpose(0, 1))
            return tiles

        def _query_rows(self, b: int, rows: int, device) -> torch.Tensor:
            key = ("qrows", b, rows)
            hit = self._uploads.get(key)
            if hit is not None:
                return hit[1]
            return self._upload(key, (b * rows + torch.arange(rows)).int(), device)

        def _upload(self, key, host: torch.Tensor, device) -> torch.Tensor:
            """``host`` on ``device`` as its own tensor, reusing the last upload under ``key`` while the content
            is unchanged (torch-spyre#3851: one offset-0 card tensor per table, never a view of a stack)."""
            from sglang_spyre_backend.custom_ops.utils import convert

            hit = self._uploads.get(key)
            if hit is not None and hit[0].shape == host.shape and torch.equal(hit[0], host):
                return hit[1]
            dev = convert(host, device=device)
            self._uploads[key] = (host, dev)
            return dev

        def _write_index(self, impl, slots: torch.Tensor, device) -> list:
            """The KV write index of ``slots``, one tensor per KV head (``kv_write_index``). With
            ``SPYRE_EAGLE_ROW_WIDX=1`` head 0's index is uploaded and heads 1.. are derived from it on the device
            (``+ h * block_size``, each a new offset-0 tensor): 1 upload per step instead of one per head."""
            if os.environ.get(ROW_WIDX_ENV) != "1":
                return impl.kv_write_index(slots, device)
            from sglang_spyre_backend.custom_ops.utils import convert

            bs = impl.block_size
            block = torch.div(slots, bs, rounding_mode="floor")
            base = convert(block * impl.num_kv_heads * bs + slots % bs, device=device)
            return [base] + [base + h * bs for h in range(1, impl.num_kv_heads)]

        def _forward_impl(self, q, k, v, layer, save_kv_cache: bool = True) -> torch.Tensor:
            from sglang_spyre_backend.attention import _NULL_SLOT
            from sglang_spyre_backend.custom_ops.utils import convert

            paged = self.paged
            impl = paged._impl_of(layer)
            self._record_rows_once(layer)
            spec = paged._layer_groups[layer.layer_id]
            kv_cache = paged._kv_caches[layer.layer_id]
            rows = int(q.shape[0])
            real = int(self._slots.shape[0])
            device, dtype = paged.device, paged.model_dtype
            heads, kv_heads, head = spec.num_heads, spec.num_kv_heads, spec.head_size

            def to_dev(t, n):
                return convert(t.reshape(rows, n, head), device=device, dtype=dtype)

            if save_kv_cache and k is not None and v is not None:
                slots = self._slots.to("cpu", i64)
                if rows > real:  # body-bucket padding rows write the null slot
                    slots = torch.nn.functional.pad(slots, (0, rows - real), value=_NULL_SLOT)
                impl.do_kv_cache_update(
                    to_dev(k, kv_heads), to_dev(v, kv_heads), kv_cache, self._write_index(impl, slots[:rows], device)
                )
            md = self._metadata(spec, impl, real)
            q_staging, out_staging = impl.staging_buffers(device)
            q_staging[:rows] = to_dev(q, heads)
            impl.forward(q_staging, out_staging, kv_cache, md)
            out = out_staging[:rows].clone().reshape(rows, heads * head)
            if q.device.type != device.type:
                out = convert(out, device=q.device, dtype=q.dtype)
            return out

    _SPYRE_DRAFT_ROW_ATTENTION = SpyreDraftRowAttention
    return SpyreDraftRowAttention


# --------------------------------------------------------------------------- draft tree host bookkeeping (R11)

_SPYRE_DRAFT_TREE = None


def spyre_draft_tree_cls():
    """The harness's ``DraftTree`` (core/draft_tree.py) whose host step (``step_reference``, the CPU path Spyre runs)
    takes fewer host ops with ``SPYRE_EAGLE_DRAFT_HOST_FAST=1`` (read at construction): the layer / parent offsets
    precomputed, a batch of one picks its rows without the row-offset add, the frontier hidden gathered straight
    into its buffer, the best-set merge in a preallocated buffer. Same ops on the same values, so every tree buffer
    is byte-equal (tests/test_eagle_harness_draft_attn.py); off, it is the harness's class."""
    global _SPYRE_DRAFT_TREE
    if _SPYRE_DRAFT_TREE is not None:
        return _SPYRE_DRAFT_TREE
    from eagle_harness.core.draft_tree import DraftTree

    class SpyreDraftTree(DraftTree):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self._fast = _env_on(DRAFT_HOST_FAST_ENV) and not self.scores.is_cuda
            if self._fast:
                shape = self.shape
                self._starts = [shape.layer_start(d + 1) for d in range(shape.max_depth + 1)]
                self._pstarts = [shape.num_parents(d + 1) for d in range(shape.max_depth + 1)]
                self._row_base = torch.arange(self.max_bs, device=self.scores.device).unsqueeze(-1) * shape.top_k
                self._merged = torch.empty(
                    self.max_bs, shape.work_cap + shape.top_k * shape.top_k, dtype=torch.float32, device=self.scores.device
                )

        def step_reference(self, bs, step, probs, tokens, hidden):
            if not self._fast:
                return super().step_reference(bs, step, probs, tokens, hidden)
            k = self.shape.top_k
            kk, cap = k * k, self.shape.work_cap
            start, pstart = self._starts[step], self._pstarts[step]
            layer = (self.front_scores[:bs].unsqueeze(-1) * probs.float().view(bs, k, k)).view(bs, kk)
            self.scores[:bs, start : start + kk] = layer
            layer_tokens = tokens.long().view(bs, kk)
            self.tokens[:bs, start : start + kk] = layer_tokens
            top, pick = torch.topk(layer, k, dim=-1)
            self.parents[:bs, pstart : pstart + k] = pick + start
            lane = torch.div(pick, k, rounding_mode="floor")
            rows = lane.view(-1) if bs == 1 else (lane + self._row_base[:bs]).view(-1)
            self.front_scores[:bs] = top
            self.front_tokens[: bs * k] = torch.gather(layer_tokens, 1, pick).view(-1)
            src = hidden.view(bs * k, -1)
            if src.dtype == self.front_hidden.dtype and src.device == self.front_hidden.device:
                torch.index_select(src, 0, rows, out=self.front_hidden[: bs * k])
            else:  # the harness's own cast-on-assign
                self.front_hidden[: bs * k] = src.index_select(0, rows)
            self.ancestors[:bs] = self.ancestors[:bs].view(bs * k, -1).index_select(0, rows).view(bs, k, -1)
            self.best_prev[:bs] = self.best[:bs]
            merged = self._merged[:bs]
            merged[:, :cap] = self.best[:bs]
            merged[:, cap:] = layer
            self.best[:bs] = torch.topk(merged, cap, dim=-1).values
            self.layer_top[:bs] = top

    _SPYRE_DRAFT_TREE = SpyreDraftTree
    return SpyreDraftTree


# --------------------------------------------------------------------------- draft extend backend


def spyre_draft_backend_factory_cls():
    """``DraftBackendFactory`` whose draft-extend map also has ``spyre_paged`` (draft_utils.py:126-146 builds
    its map inside the method, so the subclass adds the entry)."""
    from sglang.srt.speculative.draft_utils import DraftBackendFactory, attention_backends

    class SpyreDraftBackendFactory(DraftBackendFactory):
        def create_draft_extend_backend(self):
            from sglang.srt.runtime_context import get_spec

            prefill, decode = attention_backends()
            configured = decode if get_spec().speculative_attention_mode == "decode" else prefill
            if (self.draft_attn_backend or configured) != SPYRE_DRAFT_BACKEND:
                return super().create_draft_extend_backend()
            from sglang_spyre_backend.attention import SpyreAttentionBackend, envs_traced_kv

            # R2: the traced draft write is inductor-only like the target's (the in-place ordering hazard), so
            # it follows SPYRE_TRACED_KV too.
            cls = (
                spyre_draft_paged_backend_cls()
                if _env_on(TRACED_DRAFT_KV_ENV) and envs_traced_kv()
                else SpyreAttentionBackend
            )
            backend = cls(self.draft_model_runner)
            backend.prefill_attention_backend_str = SPYRE_DRAFT_BACKEND
            backend.decode_attention_backend_str = SPYRE_DRAFT_BACKEND
            return backend

    return SpyreDraftBackendFactory


# --------------------------------------------------------------------------- candidate head on Spyre


class _PlacedHead(NamedTuple):
    down_t: torch.Tensor  # [H, r] on the card
    score_t: torch.Tensor  # [r, V] on the card
    lm_head: torch.Tensor  # [V, H] on the card (rows gathered by the exact rescore)


_PLACED_HEADS: dict = {}


def _placed_head(down_proj, score_head, lm_head) -> _PlacedHead:
    key = (id(down_proj), id(score_head), id(lm_head))
    placed = _PLACED_HEADS.get(key)
    if placed is None:
        from sglang_spyre_backend.custom_ops.utils import convert

        dev, f16 = lm_head.device, torch.float16
        placed = _PlacedHead(
            convert(down_proj.detach().to("cpu", f16).t().contiguous(), device=dev),
            convert(score_head.detach().to("cpu", f16).t().contiguous(), device=dev),
            lm_head.detach() if lm_head.dtype == f16 else convert(lm_head.detach().to("cpu", f16), device=dev),
        )
        _PLACED_HEADS[key] = placed
    return placed


def place_eagle4_draft_head(model) -> bool:
    """Before an EAGLE-4 draft's body moves to the card: its LM-head shard ``[V, H]`` goes to Spyre once, rows
    outermost (the layout a device row gather needs, ``custom_ops.utils.row_outermost_layout``), replacing the
    host weight (never a second resident copy). The low-rank factors move with the body; their ``[K, N]``
    transposes are placed on first use (:func:`_placed_head`). Returns whether ``model`` is such a draft."""
    if getattr(model, "efficient_lm_head", None) is None or not hasattr(model, "candidate_topk"):
        return False
    from sglang_spyre_backend.custom_ops.utils import convert, row_outermost_layout

    head = model.lm_head
    host = head.weight.detach().to("cpu", torch.float16).contiguous()
    placed = convert(host, device="spyre", dtype=torch.float16, device_layout=row_outermost_layout(host.shape, torch.float16))
    head.weight = torch.nn.Parameter(placed, requires_grad=False)
    logger.info("eagle-harness on Spyre: draft LM head %s on the card for the candidate rescore", tuple(host.shape))
    return True


def place_eagle4_draft_embed(model) -> bool:
    """After an EAGLE-4 draft's body moved to the card: its token embeddings join the body there. The draft
    embeds through ``Eagle4Model._embed`` (llama_eagle4.py:272), which at TP 1 indexes the shared (host) table
    directly instead of calling the embedding module whose output hook moves rows to the card; the wrapper
    moves the rows (fp16) whichever way they were looked up. Returns whether ``model`` is such a draft."""
    body = getattr(model, "model", None)
    if getattr(model, "efficient_lm_head", None) is None or not hasattr(body, "_embed"):
        return False
    if getattr(body, "_spyre_embed_placed", False):
        return True
    from sglang_spyre_backend.custom_ops.utils import convert

    lookup = body._embed

    def _embed(input_ids):
        rows = lookup(input_ids)
        if rows.device.type != "spyre" or rows.dtype != torch.float16:
            rows = convert(rows, device="spyre", dtype=torch.float16)
        return rows

    body._embed = _embed
    body._spyre_embed_placed = True
    _compile_target_projection(body)
    _compile_final_norm(body)
    return True


def _compile_target_projection(body) -> None:
    """The draft extend's input projection (``Eagle4Model._project_target_features``, llama_eagle4.py: the fc
    norms and the row-parallel ``fc`` over the target's three aux hidden states) as one compiled Spyre graph.

    It runs in the body, outside the compiled decoder layer, so eagerly its ``fc`` all-reduce was an eager
    spyreccl collective: ~190 ms per call on the card, ~390 ms of every round's draft extend (measured, static
    TP4 profile). Compiled, the all-reduce is the in-graph functional collective of every block graph.
    ``SPYRE_EAGLE4_COMPILE_FC=0`` keeps the eager form."""
    if os.environ.get("SPYRE_EAGLE4_COMPILE_FC", "1") == "0" or getattr(body, "_spyre_fc_compiled", False):
        return
    project = body._project_target_features
    body._project_target_features = torch.compile(project, backend="inductor", fullgraph=False, dynamic=False)
    body._spyre_fc_compiled = True
    logger.info("eagle-harness on Spyre: draft target-feature projection compiled (in-graph fc all-reduce)")


def spyre_shard_candidates(hidden, down_proj, score_head, lm_head, *, num_candidates: int, vocab_start: int, vocab_rows: int):
    """``candidate_logits.shard_candidates`` (candidate_logits.py:38), steps 1-3 on one vocab shard.

    With the head on the card: the rank-``r`` scores ``(hidden @ Dᵀ) @ Sᵀ`` and the exact rescore
    ``lm_head[ids] . hidden`` are Spyre matmuls (``[K, N]`` weights, placed once); the top-``C`` selection of the
    scores is read on the host (``SPYRE_EAGLE4_DEVICE_TOPK=1`` keeps it on the card). On the host (CPU runs)
    it is the harness's own torch path.
    """
    from eagle_harness.sglang.candidate_logits import Candidates, shard_candidates
    from sglang_spyre_backend.custom_ops.utils import convert

    if lm_head.device.type != "spyre":
        return shard_candidates(
            hidden, down_proj, score_head, lm_head,
            num_candidates=num_candidates, vocab_start=vocab_start, vocab_rows=vocab_rows,
        )
    head = _placed_head(down_proj, score_head, lm_head)
    dev = lm_head.device
    if os.environ.get(FUSED_HEAD_ENV) == "1":
        whole, rows = whole_rows(convert(hidden, device=dev, dtype=torch.float16))
        scores_graph, rescore_graph = fused_candidate_head()
        scores = scores_graph(whole, head.down_t, head.score_t, rows)
        host = convert(scores, device="cpu")[:, :vocab_rows].float()
        _, ids = torch.topk(host, num_candidates, dim=-1, sorted=False)  # exact int64 ids (see candidate_scores_graph)
        flat = convert(ids.reshape(-1).to(torch.int32), device=dev)  # its own offset-0 int32 index (#3851)
        logits = rescore_graph(whole, head.lm_head, flat, rows, num_candidates)
        logits = convert(logits, device="cpu", dtype=torch.float32)
        return Candidates(logits=logits, token_ids=ids + vocab_start)
    x = convert(hidden, device=dev, dtype=torch.float16)
    scores = (x @ head.down_t) @ head.score_t  # [rows, V] on the card
    if os.environ.get("SPYRE_EAGLE4_DEVICE_TOPK") == "1" and vocab_rows > DEVICE_TOPK_EXACT_ROWS:
        _warn_device_topk(vocab_rows)
    if os.environ.get("SPYRE_EAGLE4_DEVICE_TOPK") == "1" and vocab_rows <= DEVICE_TOPK_EXACT_ROWS:
        _, ids = torch.topk(scores[:, :vocab_rows], num_candidates, dim=-1, sorted=False)
        ids = convert(ids, device="cpu").to(i64)
    else:
        host = convert(scores, device="cpu")[:, :vocab_rows].float()
        _, ids = torch.topk(host, num_candidates, dim=-1, sorted=False)
    rows = x.shape[0]
    flat = convert(ids.reshape(-1).to(torch.int64), device=dev)
    picked = head.lm_head.index_select(0, flat).view(rows, num_candidates, -1)  # [rows, C, H] on the card
    logits = torch.bmm(picked, x.unsqueeze(-1)).squeeze(-1)
    logits = convert(logits, device="cpu").float()
    return Candidates(logits=logits, token_ids=ids + vocab_start)


# torch-spyre's topk (decompositions.spyre_topk) returns its indices in the INPUT dtype: fp16 ids are exact only
# up to 2048, so an on-card top-C over a 62k-row vocab shard returns wrong (rounded) ids, and inside a graph the
# fp16 index cannot feed index_select at all (meta_index_Tensor: "tensors used as indices must be long, int, ...").
DEVICE_TOPK_EXACT_ROWS = 2048
_DEVICE_TOPK_WARNED = [False]


def _warn_device_topk(vocab_rows: int) -> None:
    if not _DEVICE_TOPK_WARNED[0]:
        _DEVICE_TOPK_WARNED[0] = True
        logger.warning(
            "eagle-harness on Spyre: SPYRE_EAGLE4_DEVICE_TOPK=1 ignored: torch-spyre's topk returns fp16 indices, "
            "exact only below %d rows, the vocab shard has %d; the top-C stays on the host",
            DEVICE_TOPK_EXACT_ROWS, vocab_rows,
        )


def candidate_scores_graph(x, down_t, score_t, rows: int):
    """Step 1 of the candidate head as one graph: the rank-``r`` scores ``(x[:rows] @ down_t) @ score_t``.

    ``x`` is a whole tensor (a body-bucket buffer may hold padding rows past ``rows``): the row selection is in the
    graph (an eager view of a padded card buffer passed into a separate graph keeps its tiling). The top-C runs on
    the host between the two graphs (torch-spyre's topk index is fp16, :data:`DEVICE_TOPK_EXACT_ROWS`)."""
    return (x[:rows] @ down_t) @ score_t


def candidate_rescore_graph(x, lm_head, ids, rows: int, num_candidates: int):
    """Step 3 as one graph: the exact rescore ``lm_head[ids] . x[:rows]``; ``ids`` the flat ``[rows * C]`` int32
    shard-local index (its own card tensor, the indirect-access engine's int32 sticks, as kv_row_pool), ``lm_head``
    ``[V, H]`` rows outermost. Returns ``[rows, C]`` logits in the input dtype."""
    x = x[:rows]
    picked = lm_head.index_select(0, ids).view(rows, num_candidates, -1)
    return torch.bmm(picked, x.unsqueeze(-1)).squeeze(-1)


def candidate_head_graph(x, down_t, score_t, lm_head, rows: int, vocab_rows: int, num_candidates: int):
    """The fused head's host reference: both graphs with the host top-C between them (``shard_candidates``'s
    steps 1-3). Returns ``[rows, C]`` logits and int64 shard-local ids."""
    scores = candidate_scores_graph(x, down_t, score_t, rows)
    _, ids = torch.topk(scores[:, :vocab_rows].float(), num_candidates, dim=-1, sorted=False)
    return candidate_rescore_graph(x, lm_head, ids.reshape(-1).to(torch.int32), rows, num_candidates), ids


_FUSED_HEAD = None


def fused_candidate_head():
    """``(scores, rescore)``: :func:`candidate_scores_graph` and :func:`candidate_rescore_graph` compiled
    (inductor, static shapes: one graph each per row count 1 / 4 / 8 / 16 / 32)."""
    global _FUSED_HEAD
    if _FUSED_HEAD is None:
        _FUSED_HEAD = tuple(
            # fullgraph=False: past dynamo's recompile limit (rows x buffer-bucket shapes) a call runs eagerly
            # (the same ops) instead of failing hard.
            torch.compile(fn, backend="inductor", fullgraph=False, dynamic=False)
            for fn in (candidate_scores_graph, candidate_rescore_graph)
        )
    return _FUSED_HEAD


def whole_rows(t: torch.Tensor) -> Tuple[torch.Tensor, int]:
    """``(whole, rows)``: ``t`` is ``whole[:rows]``, ``whole`` a tensor that owns its storage from offset 0 (a
    leading-row slice of a contiguous 2-D buffer is passed whole); anything else is passed as it is."""
    base = t._base
    if (
        base is not None
        and t.dim() == 2
        and base.dim() == 2
        and base.is_contiguous()
        and t.is_contiguous()
        and t.storage_offset() == 0
        and base.shape[1] == t.shape[1]
    ):
        return base, int(t.shape[0])
    return t, int(t.shape[0])


def merge_candidates_packed(shard, num_candidates: int, all_gather):
    """``candidate_logits.merge_candidates`` with ONE all-gather per call instead of two: each rank's ``[rows, C]``
    fp32 logits and its ids (as fp32, exact below 2**24; no data-dependent fallback, so every TP rank makes the
    same collective) are packed ``[rows, 2C]``; the gathered rank-major
    ``[rows, tp * 2C]`` unpacks to exactly the two gathers' tensors, so the top-``C`` pick is the harness's."""
    from eagle_harness.sglang.candidate_logits import Candidates, merge_candidates

    if all_gather is None or os.environ.get(PACKED_MERGE_ENV, "1") != "1":
        return merge_candidates(shard, num_candidates, all_gather)
    logits = shard.logits.float()
    ids = shard.token_ids  # global vocab ids: exact in fp32 for any vocabulary under 2**24 (Qwen3.8: 248k)
    rows, c = logits.shape
    packed = torch.cat([logits, ids.to(torch.float32)], dim=-1)
    gathered = all_gather(packed)
    tp = gathered.shape[-1] // (2 * c)
    gathered = gathered.view(rows, tp, 2, c)
    all_logits = gathered[:, :, 0].reshape(rows, tp * c)
    all_ids = gathered[:, :, 1].reshape(rows, tp * c).to(ids.dtype)
    top, pick = torch.topk(all_logits, num_candidates, dim=-1, sorted=False)
    return Candidates(top.float(), torch.gather(all_ids, -1, pick))


def _compile_final_norm(body) -> None:
    """``SPYRE_EAGLE4_COMPILE_NORM=1``: the draft body's final norm (``Eagle4Model.norm``, eager mean / pow /
    rsqrt on the card) as its own graph. It cannot join the candidate head's graph without a harness change: its
    output is also the step's hidden state (``norm_output``), returned by ``Eagle4Model.forward`` before the head
    runs."""
    norm = getattr(body, "norm", None)
    if os.environ.get(COMPILE_NORM_ENV) != "1" or norm is None or getattr(body, "_spyre_norm_compiled", False):
        return
    norm.forward = torch.compile(norm.forward, backend="inductor", fullgraph=False, dynamic=False)
    body._spyre_norm_compiled = True
    logger.info("eagle-harness on Spyre: draft final norm compiled")


# --------------------------------------------------------------------------- verify tail: greedy ids on the card
# H6 (iter 03, host_trimmer). With SPYRE_DEVICE_LM_HEAD=1 a greedy row (the harness's greedy_tokens_only verify,
# native decode) still copies the gathered logits [world * R, Vs_pad] fp16 to the host (8.1 MB per w16 TP4
# verify) and takes the argmax there. SPYRE_DEVICE_GREEDY_STATS=1 ports Gemma's exact two-stage device argmax
# (hf-adapters perf/gemma4-batched-spec ``_gemma4_tree.chunk_argmax_stats`` / ``host_argmax`` +
# ``_gemma4_tp.shard_argmax``, proven on the card at 16 rows): per rank, each 64-column chunk's max and its first
# offset on the card (no torch.max / argmax: those fall back to the CPU on this torch-spyre), the stats
# all-gathered in the head graph instead of the logits (32x fewer bytes), then the host picks the first maximum.
# Lossless: the same fp16 head logits as the DeviceLMHead graph; the id is torch.max's (first max, lowest rank).
GREEDY_STATS_ENV = "SPYRE_DEVICE_GREEDY_STATS"
GREEDY_CHECK_ENV = "SPYRE_DEVICE_GREEDY_CHECK"  # N: the first N calls also run the logits path and compare
ARGMAX_CHUNK = 64
# Gemma: the chunk-stat reduction over more rows needs an address step dbo-opt cannot encode; and a
# whole-vocabulary stat tensor does not compile, so the columns go in slices.
ARGMAX_ROWS = 16
ARGMAX_SLICE_COLS = 32768


def chunk_argmax_stats(logits: torch.Tensor, valid: int, slice_cols: int = ARGMAX_SLICE_COLS) -> torch.Tensor:
    """``_gemma4_tree.chunk_argmax_stats``: ``[R, Vp]`` -> ``[R, 2 * Vp / 64]`` (each 64-column chunk's max,
    then its first offset 0..63), in the logits dtype (fp16 offsets are exact). Columns ``>= valid`` (the shard's
    row padding, the vocabulary's padding) are masked to -6e4 first, so they never win."""
    rows, cols = logits.shape
    positions = torch.arange(ARGMAX_CHUNK, dtype=logits.dtype, device=logits.device)
    maxima, firsts = [], []
    for s in range(0, cols, slice_cols):
        part = logits[:, s : s + slice_cols]
        if s + part.shape[1] > valid:
            keep = (torch.arange(part.shape[1], device=logits.device) + s) < valid
            part = torch.where(keep, part, torch.full_like(part, -6e4))
        grouped = part.reshape(rows, -1, ARGMAX_CHUNK)
        cmax = grouped.amax(dim=-1, keepdim=True)
        hit = (grouped == cmax).to(logits.dtype)
        first = hit * positions + (1 - hit) * float(ARGMAX_CHUNK)
        maxima.append(cmax[..., 0])
        firsts.append(first.amin(dim=-1))
    return torch.cat([*maxima, *firsts], dim=-1)


def host_chunk_argmax(stats: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """``_gemma4_tree.host_argmax`` plus the value: ``(max value [R] fp32, first column holding it [R])``."""
    stats = stats.float()
    chunks = stats.shape[-1] // 2
    best = stats[:, :chunks].argmax(dim=-1)  # the first chunk holding the max
    value = stats[:, :chunks].gather(1, best[:, None])[:, 0]
    first = stats[:, chunks:].gather(1, best[:, None])[:, 0].round().long()
    return value, best * ARGMAX_CHUNK + first


def head_greedy_stats(x, weight_t, coord, world: int, valid: int, scale=None):
    """The DeviceLMHead graph (``weight_placement._head_logits``: ``x @ Wᵀ`` over the padded shard, fp8 or fp16)
    with the rank's chunk stats in place of its logits, then the stats all-gathered along dim 0:
    ``[world * R, 2 * Vs_pad / 64]``."""
    from sglang_spyre_backend.custom_ops import weight_placement as wp

    # The fp8 head's scale only when there is one: a pre-fp8 weight_placement's _head_logits has no scale argument.
    logits = wp._head_logits(x, weight_t, coord, 1) if scale is None else wp._head_logits(x, weight_t, coord, 1, scale)
    stats = chunk_argmax_stats(logits, valid)
    if world > 1:
        from sglang_spyre_backend.distributed import _group_name

        stats = torch.ops._c10d_functional.all_gather_into_tensor(stats, world, _group_name(coord))
        stats = torch.ops._c10d_functional.wait_tensor(stats)
    return stats


def combine_rank_stats(stats: torch.Tensor, world: int, rows: int, shard: int, valid_of_rank) -> torch.Tensor:
    """Host ``[world * R, 2c]`` stats -> ``[rows]`` global ids: per rank its first max (offset by ``r * shard``),
    then the first (lowest) rank among equal maxima (``_gemma4_tp.shard_argmax``), i.e. ``torch.max``'s first id
    over the gathered, unpadded row."""
    per = stats.reshape(world, -1, stats.shape[-1])[:, :rows]
    values, ids = [], []
    for r in range(world):
        v, i = host_chunk_argmax(per[r])
        if valid_of_rank(r) <= 0:
            v = torch.full_like(v, float("-inf"))
        values.append(v)
        ids.append(i + r * shard)
    values, ids = torch.stack(values), torch.stack(ids)
    best = values.argmax(dim=0)  # first (lowest) rank on ties
    return ids.gather(0, best[None])[0].long()


class DeviceGreedyStats:
    """``SPYRE_DEVICE_GREEDY_STATS=1``: :class:`~sglang_spyre_backend.custom_ops.weight_placement.DeviceLMHead`'s
    ``get_greedy_tokens`` with the argmax's first stage on the card (:func:`head_greedy_stats`). Rows beyond
    :data:`ARGMAX_ROWS` per graph, a logit scale or soft cap, and every non-eligible call take the head's own
    path."""

    def __init__(self, head) -> None:
        self.head = head
        self.greedy = head.get_greedy_tokens  # the DeviceLMHead entry (or the previous wrapper)
        lm = head.lm_head
        self.org = int(getattr(lm, "org_vocab_size", head.vocab))
        self.rank = int(getattr(lm, "tp_rank", 0) or 0)
        on_card = head.device.type == "spyre"
        self._fn = (
            torch.compile(head_greedy_stats, backend="inductor", fullgraph=True, dynamic=False)
            if on_card else head_greedy_stats
        )
        self.check = int(os.environ.get(GREEDY_CHECK_ENV, "0") or 0)
        self.stats = {"device": 0, "fallback": 0, "checked": 0, "mismatch": 0}

    def valid(self, rank: int) -> int:
        """Real columns of rank ``rank``'s padded shard (its shard, cut at the original vocabulary)."""
        return max(0, min(self.head.shard, self.org - rank * self.head.shard))

    def __call__(self, hidden_states, lm_head):
        head, lp = self.head, self.head.lp
        if (
            lm_head is not head.lm_head
            or head.argmax_on_device
            or lp.logit_scale is not None
            or lp.final_logit_softcapping
            or not head._eligible(hidden_states)
        ):
            self.stats["fallback"] += 1
            return self.greedy(hidden_states, lm_head)
        x, rows = head._rows_on_device(hidden_states)
        if int(x.shape[0]) > ARGMAX_ROWS:
            self.stats["fallback"] += 1
            return self.greedy(hidden_states, lm_head)
        from sglang_spyre_backend.custom_ops.utils import convert

        scale = head._fp8_scale() if hasattr(head, "_fp8_scale") else ()
        out = self._fn(x, lm_head.padded_weight_t, head.coord, head.world, self.valid(self.rank), *scale)
        host = convert(out, device="cpu")
        ids = combine_rank_stats(host, head.world, rows, head.shard, self.valid)
        self.stats["device"] += 1
        if self.check > 0:
            self.check -= 1
            ref = self.greedy(hidden_states, lm_head)
            self.stats["checked"] += int(ids.numel())
            self.stats["mismatch"] += int((ref.reshape(-1).to("cpu") != ids).sum())
            if self.stats["mismatch"]:
                logger.warning("Spyre device greedy stats: %d / %d ids differ from the logits path",
                               self.stats["mismatch"], self.stats["checked"])
        return ids


def install_device_greedy_stats(model) -> Optional[DeviceGreedyStats]:
    """Wrap ``model``'s DeviceLMHead greedy entry (``SPYRE_DEVICE_LM_HEAD=1`` installs the head) once."""
    if not _env_on(GREEDY_STATS_ENV):
        return None
    lp = getattr(model, "logits_processor", None)
    head = getattr(lp, "_spyre_device_head", None)
    if head is None:
        return None
    current = getattr(lp, "_spyre_greedy_stats", None)
    if current is not None:
        return current
    stats = DeviceGreedyStats(head)
    head.get_greedy_tokens = stats  # the instance entry read by anyone holding the head
    lp._get_greedy_tokens = stats
    lp._spyre_greedy_stats = stats
    logger.info("Spyre device greedy stats: first argmax stage on the card (TP %d, shard %d, rank valid %d)",
                head.world, head.shard, stats.valid(stats.rank))
    return stats


def _wrap_install_device_lm_head() -> None:
    """``weight_placement.install_device_lm_head`` then :func:`install_device_greedy_stats`: every model whose
    head goes on the card (the target of a speculative run and a spec-free run alike) gets the same greedy form."""
    from sglang_spyre_backend.custom_ops import weight_placement as wp

    original = wp.install_device_lm_head
    if getattr(original, "_spyre_greedy_wrapped", False):
        return

    def install_device_lm_head(model, *args, **kwargs):
        head = original(model, *args, **kwargs)
        if head is not None:
            install_device_greedy_stats(model)
        return head

    install_device_lm_head._spyre_greedy_wrapped = True
    install_device_lm_head._spyre_original = original
    wp.install_device_lm_head = install_device_lm_head


# --------------------------------------------------------------------------- shape buckets


def is_harness(algorithm) -> bool:
    return algorithm is not None and str(algorithm).upper() == "EAGLE_HARNESS"


def spec_row_counts(server_args) -> Tuple[int, ...]:
    """Row counts (per request) of the speculative forwards beside decode and prefill: every verify width the
    harness can choose (``verify_widths`` at each batch size up to ``max_running_requests``) and, for the draft,
    a draft step's top-K rows. Other algorithms: their ``--speculative-num-draft-tokens``."""
    algorithm = getattr(server_args, "speculative_algorithm", None)
    if not algorithm:
        return ()
    n = int(getattr(server_args, "speculative_num_draft_tokens", 0) or 0)
    counts = {n}
    if is_harness(algorithm) and n:
        from eagle_harness.core.config import parse_harness_config
        from eagle_harness.sglang.verify_graphs import verify_widths

        intensity = parse_harness_config(getattr(server_args, "speculative_algorithm_config", None)).intensity
        for bs in range(1, int(getattr(server_args, "max_running_requests", None) or 1) + 1):
            counts.update(verify_widths(bs, intensity, n))
        counts.add(int(getattr(server_args, "speculative_eagle_topk", 1) or 1))
    from sglang_spyre_backend import dflash_adaptive  # SPYRE_DFLASH_ADAPTIVE: every verify shape of its ladder

    counts.update(dflash_adaptive.extra_verify_rows(server_args))
    return tuple(sorted(c for c in counts if c > 1))


def spec_body_rows(server_args) -> Tuple[int, ...]:
    """Body token buckets for batched speculative forwards (iter 03, throughput_architect): at ``B`` running
    requests a verify / draft step / draft extend runs ``B x`` its per-request rows (:func:`spec_row_counts`), which
    at ``max_running_requests > 1`` falls between the decode ladder and the 512-row prefill bucket (a B=4 w16 verify
    padded to 512 rows). The products are rounded up to powers of two (spyre-inference's decode-ladder form), so a
    batch of up to ``max_running_requests`` adds at most log2 buckets. Empty at ``max_running_requests`` 1."""
    max_b = int(getattr(server_args, "max_running_requests", None) or 1)
    rows = spec_row_counts(server_args)
    if max_b <= 1 or not rows:
        return ()
    out = set()
    for b in range(2, max_b + 1):
        for r in rows:
            n = b * r
            p = 1
            while p < n:
                p *= 2
            out.add(p)
    return tuple(sorted(out))


# --------------------------------------------------------------------------- round statistics


ROUND_LOG_ENV = "SPYRE_EAGLE_ROUND_LOG"
# Policy fixes (iters/01/policy.md §4.3), one environment flag each.
TURNOVER_FIX_ENV = "SPYRE_EAGLE_TURNOVER_FIX"  # P1, default on
SPEC_ONLY_ENV = "SPYRE_EAGLE_SPEC_ONLY"  # P2
FOLD_ROUND_ENV = "SPYRE_EAGLE_FOLD_ROUND"  # P3
NO_LAG_ENV = "SPYRE_EAGLE_NO_LAG"  # P4
WARM_NATIVE_ENV = "SPYRE_EAGLE_WARM_NATIVE"  # default on: the process's first native decode at a request's tail
WARM_NATIVE_TAIL_ENV = "SPYRE_EAGLE_WARM_NATIVE_TAIL"  # tokens left that start it (default: num_steps + 1)
# stall_hunter SH-2 (iters/02/stall_fixer.md): the whole round (target forward, draft steps, extend, prefill)
# under the opaque-op dispatch state of canonical_dispatch.py, so eager torch_spyre ops and block graphs take one
# cache entry whether reached eagerly or from inside an opaque op. Default off (off: the round is called as before).
ROUND_DISPATCH_ENV = "SPYRE_ROUND_CANONICAL_DISPATCH"
FOLD_ALPHA = 0.05  # running mean of the folded extend (the live cells' own EMA rate)
# H8 (iter 03, host_trimmer): a diagnostic split of each prefill batch (wall vs host GDN extend), see
# SpyreEagleHarnessWorker._spyre_log_prefill. Default off (off: nothing is wrapped).
PREFILL_SPLIT_ENV = "SPYRE_EAGLE_PREFILL_SPLIT"
_PREFILL_GDN: dict = {}


def _install_prefill_gdn_timer() -> None:
    """Time ``SpyreGDNAttnBackend.run_gdn`` calls in extend mode (the host GDN prefill) into ``_PREFILL_GDN``."""
    from sglang_spyre_backend import gdn_backend

    cls = gdn_backend.SpyreGDNAttnBackend
    run_gdn = cls.run_gdn
    if getattr(run_gdn, "_spyre_prefill_timed", False):
        return

    def timed_run_gdn(self, *args, **kwargs):
        step = self.step
        if step is None or step.mode != "extend":
            return run_gdn(self, *args, **kwargs)
        t = time.perf_counter()
        try:
            return run_gdn(self, *args, **kwargs)
        finally:
            _PREFILL_GDN["ms"] = _PREFILL_GDN.get("ms", 0.0) + 1e3 * (time.perf_counter() - t)
            _PREFILL_GDN["calls"] = _PREFILL_GDN.get("calls", 0) + 1

    timed_run_gdn._spyre_prefill_timed = True
    cls.run_gdn = timed_run_gdn


def _tp_rank() -> int:
    try:
        from sglang.srt.distributed.parallel_state import get_tp_group

        return get_tp_group().rank_in_group
    except Exception:
        return 0


def _set_delta_forest_bucket(args, kwargs) -> None:
    """``SPYRE_GDN_TREE_DELTA=1``: the B > 1 delta forest (:func:`install`) builds its verify / commit graphs for the
    request bucket (pow2 of the live B, capped at max_running_requests), as the DFlash forest worker does."""
    from sglang_spyre_backend import gdn_tree_delta

    if not gdn_tree_delta.delta_enabled():
        return
    from sglang_spyre_backend import dflash_forest

    for a in (*args, *kwargs.values()):
        m = getattr(a, "max_running_requests", None)
        if m:
            dflash_forest._BUCKET[0] = int(m)
            return


def stats_worker_cls():
    """``EagleHarnessWorker`` that appends one JSON line per decode round (verify width, accept lengths, round
    time) to ``$SPYRE_EAGLE_ROUND_LOG`` on TP rank 0; the round itself is the harness's."""
    from eagle_harness.sglang.worker import EagleHarnessWorker

    if getattr(EagleHarnessWorker, "_spyre_round_log", False):
        return EagleHarnessWorker

    class SpyreEagleHarnessWorker(EagleHarnessWorker):
        _spyre_round_log = True
        _spyre_rounds = 0
        _spyre_prof = None
        _spyre_phase: dict = {}

        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            _set_delta_forest_bucket(args, kwargs)

        def _spyre_wrap_phases(self) -> None:
            """Per-round phase times (draft / verify / draft extend / native decode), each fenced by a card
            synchronize, into the round log (``SPYRE_EAGLE_PHASES=1``)."""
            if getattr(self, "_spyre_phases_wrapped", False) or self._drafter is None:
                return
            self._spyre_phases_wrapped = True
            self._spyre_phase = {}

            def timed(name, fn):
                def run(*args, **kwargs):
                    spyre_synchronize()
                    t = time.perf_counter()
                    try:
                        if self._spyre_prof is not None:
                            with torch.profiler.record_function(f"phase_{name}"):
                                return fn(*args, **kwargs)
                        return fn(*args, **kwargs)
                    finally:
                        spyre_synchronize()
                        self._spyre_phase[name] = self._spyre_phase.get(name, 0.0) + 1e3 * (time.perf_counter() - t)

                return run

            self._drafter.draft = timed("draft", self._drafter.draft)
            # The draft extend plus the next round's first queued draft steps (up to its first host decision).
            self._drafter.prelaunch = timed("prelaunch", self._drafter.prelaunch)
            self._draft_worker.extend_after_verify = timed("extend", self._draft_worker.extend_after_verify)
            self._native_decode.run = timed("native", self._native_decode.run)
            self._verify = timed("verify", self._verify)

        def _spyre_profile(self, decode: bool) -> None:
            """``SPYRE_EAGLE_TORCH_PROF=<dir>:<skip>:<count>``: torch profiler (CPU + PrivateUse1) over decode
            rounds ``skip .. skip + count`` on TP rank 0; writes a chrome trace and key-average tables."""
            spec = os.environ.get("SPYRE_EAGLE_TORCH_PROF")
            ranks = os.environ.get("SPYRE_EAGLE_TORCH_PROF_RANKS", "0").split(",")
            if not spec or not decode or str(_tp_rank()) not in ranks:
                return
            out, skip, count = spec.rsplit(":", 2)
            out = out if _tp_rank() == 0 else f"{out}-r{_tp_rank()}"
            skip, count = int(skip), int(count)
            n = self._spyre_rounds
            if n == skip and self._spyre_prof is None:
                from torch.profiler import ProfilerActivity, profile

                try:
                    prof = profile(
                        activities=[ProfilerActivity.CPU, ProfilerActivity.PrivateUse1], record_shapes=True,
                        with_stack=False,
                    )
                    prof.__enter__()
                    self._spyre_prof = prof
                except Exception:
                    logger.exception("eagle-harness on Spyre: torch profiler did not start")
                    os.environ.pop("SPYRE_EAGLE_TORCH_PROF", None)
            elif n == skip + count and self._spyre_prof is not None:
                prof, self._spyre_prof = self._spyre_prof, None
                prof.__exit__(None, None, None)
                os.makedirs(out, exist_ok=True)
                prof.export_chrome_trace(os.path.join(out, "trace.json"))
                ka = prof.key_averages()
                with open(os.path.join(out, "tables.txt"), "w") as f:
                    for key in ("self_cpu_time_total", "self_device_time_total", "cpu_time_total"):
                        try:
                            f.write(f"=== {key}\n" + ka.table(sort_by=key, row_limit=60, max_name_column_width=90) + "\n")
                        except Exception as e:  # pragma: no cover - device columns absent
                            f.write(f"=== {key}: {e}\n")
                logger.warning("eagle-harness on Spyre: torch profile of %d rounds in %s", count, out)

        def init_attention_backends(self) -> None:
            super().init_attention_backends()
            install_device_greedy_stats(self.target_worker.model_runner.model)  # H6, no-op unless the flag is on
            self._spyre_install_kv_move_width()
            self._spyre_install_policy_fixes()
            if os.environ.get(WARM_NATIVE_ENV, "1") == "1":
                self._spyre_install_warm_native()
            if os.environ.get(FOLD_ROUND_ENV) == "1":
                self._spyre_install_fold_round()
            if os.environ.get(NO_LAG_ENV) == "1":
                self._spyre_install_no_lag()

        def _spyre_install_kv_move_width(self) -> None:
            """The target pool's KV moves at :func:`kv_move_width` (``--speculative-num-draft-tokens`` 32 with
            ``--speculative-num-steps`` above 15 moves up to 32 slots: one 32-slot shape, not 16 and 32)."""
            from sglang.srt.runtime_context import get_spec

            spec = get_spec()
            width = kv_move_width(spec.speculative_num_draft_tokens, spec.speculative_num_steps)
            runner = self.target_worker.model_runner
            pools = {}
            for pool in (runner.token_to_kv_pool, runner.token_to_kv_pool_allocator.get_kvcache()):
                for p in install_kv_move_width(pool, width):
                    pools[id(p)] = p
            self._spyre_kv_move_width = width
            if width != KV_MOVE_WIDTH:
                logger.info("eagle-harness on Spyre: KV moves padded to %d slots (%d pools)", width, len(pools))

        def _spyre_install_policy_fixes(self) -> None:
            """Port-side fixes of the served-tree policy on Spyre (iters/01/policy.md), no harness edit.

            ``SPYRE_EAGLE_TURNOVER_FIX`` (P1, default on): the policy's "batch turned over" reset
            (chain_rounds.ServedChainPolicy.round_start) runs after ``NativeDecode.select`` has routed the round, so at
            batch size 1 a native-decode choice made at the end of one request decodes the next request natively for
            life. The reset is applied before routing (deterministic on every TP rank: the request ids are equal).
            ``SPYRE_EAGLE_SPEC_ONLY=1`` (P2): speculate at every batch key (the harness's own ``_start_from``, not
            saved).
            """
            from eagle_harness.sglang.chain_rounds import ServedTreePolicy

            pol = getattr(self._chain_rounds, "_policy", None)
            if not isinstance(pol, ServedTreePolicy):
                return
            if os.environ.get(SPEC_ONLY_ENV) == "1":
                pol._start_from({k: pol.widths[0] for k in pol._grid}, SPEC_ONLY_ENV)
            if os.environ.get(TURNOVER_FIX_ENV, "1") != "1":
                return
            nd = self._native_decode
            select = nd.select

            def select_after_turnover(batch):
                prev = pol._previous
                if (
                    prev is not None
                    and not batch.forward_mode.is_idle()
                    and frozenset(r.rid for r in batch.reqs).isdisjoint(prev[4])
                ):
                    for key, pair in list(pol._pair.items()):
                        if pair[1] == 0:
                            pol._clear(key, pair[0])
                            pol._clear(key, 0)
                return select(batch)

            nd.select = select_after_turnover

        def _spyre_install_warm_native(self) -> None:
            """``SPYRE_EAGLE_WARM_NATIVE`` (default on): compile the native decode forward (q=1 DECODE, the GDN
            1-row decode graph, CaptureHiddenMode.FULL: once per layer with unique block code) in the process's
            first request, not inside a measured one where the served-tree policy first picks native decode.

            A request that decodes natively can never resume drafting (its draft KV and draft input go stale,
            plain_decode.py), so the warm round is not the first decode round: it is the first decode round whose
            requests have at most ``tail`` tokens left (default ``--speculative-num-steps + 1``, the most one
            speculative round commits, so the window is never jumped over). Those requests finish natively
            (exact target tokens, at most ``tail`` rounds). Once any native round has run, the warmup is done.
            The warm rounds are not priced: the native cell of their batch key is cleared after each (the
            policy's speculative cells and the live costs are untouched; native rounds never feed the live
            costs). Only serve-mode trees have native decode; elsewhere this is a no-op."""
            nd = self._native_decode
            if nd is None or getattr(nd, "_requests", None) is None:
                return
            from sglang.srt.runtime_context import get_spec

            env = os.environ.get(WARM_NATIVE_TAIL_ENV)
            tail = int(env) if env else int(get_spec().speculative_num_steps) + 1
            state = self._spyre_warm = {"done": False, "rids": None, "rounds": 0, "tail": tail}
            pol = getattr(self._chain_rounds, "_policy", None)
            select, run = nd.select, nd.run

            def remaining(req) -> int:
                limit = getattr(req.sampling_params, "max_new_tokens", None)
                return 0 if limit is None else int(limit) - len(req.output_ids)

            def select_warm(batch):
                native = select(batch)
                if state["done"] or batch.forward_mode.is_idle():
                    return native
                if native:
                    state["done"] = True  # the policy went native first: the forward is warm
                    return native
                if batch.reqs and all(1 <= remaining(r) <= tail for r in batch.reqs):
                    nd._requests.disable(batch.reqs)  # native for the rest of their life, as plain_decode needs
                    state["done"], state["rids"] = True, frozenset(r.rid for r in batch.reqs)
                    logger.info("eagle-harness on Spyre: warming native decode on the last tokens of %s", sorted(state["rids"]))
                    return True
                return native

            def run_warm(batch, grammar_barrier=None):
                result = run(batch, grammar_barrier)
                if state["rids"] is not None and frozenset(r.rid for r in batch.reqs) == state["rids"]:
                    state["rounds"] += 1
                    if pol is not None:
                        key = pol._key[min(len(batch.reqs), len(pol._key) - 1)]
                        pol._cells[(key, 0)] = [0.0, 0, 0]
                        pol._samples.pop((key, 0), None)
                return result

            nd.select, nd.run = select_warm, run_warm

        def _spyre_install_fold_round(self) -> None:
            """P3 (``SPYRE_EAGLE_FOLD_ROUND=1``): every verify cell also prices the round's draft extend.

            The harness's live verify span (worker.py: ``timer.start`` .. ``timer.stop`` around ``_verify``) leaves
            out the decode draft extend after it, which on GPU is a small captured graph and on Spyre ~40% of a
            round (static Qwen TP4: draft 220 + verify 385 + extend 405 ms). Here a verify span (width >= 1, one
            unit) ends after ``extend_after_verify`` instead, so the cost model's cells, its ``model_cost_ratio``
            and its width/depth bars see the whole per-round price. Draft-step spans (width 0) are unchanged.
            Native decode runs no extend: the served-tree policy's estimate of it (the width-1 cell) drops the
            extend's running mean (``over_us``)."""
            timer = getattr(self._drafter, "timer", None)
            if timer is None:  # no live costs (static mode, offline data_path)
                return
            pend: list = []
            state = self._spyre_fold = {"over_us": None, "folded": 0, "pending": pend}

            def flush(end=None) -> None:
                while pend:
                    start, mid, bucket, width, context = pend.pop(0)
                    if end is None:
                        stop_at = mid  # its extend never ran: the verify span as the harness measures it
                    else:
                        stop_at = end
                        over = 1000.0 * mid.elapsed_time(end)
                        o = state["over_us"]
                        state["over_us"] = over if o is None else o + FOLD_ALPHA * (over - o)
                        state["folded"] += 1
                    timer._pending.append((start, stop_at, bucket, width, context, 1))

            stop = timer.stop

            def stop_after_extend(start, bucket, width, context, count=1):
                if width < 1 or count != 1:  # draft-step spans
                    return stop(start, bucket, width, context, count)
                flush()
                mid = SpyreEvent(enable_timing=True)
                mid.record()
                pend.append((start, mid, bucket, width, context))
                return None

            timer.stop = stop_after_extend
            dw = self._draft_worker
            extend = dw.extend_after_verify

            def extend_after_verify(*args, **kwargs):
                try:
                    return extend(*args, **kwargs)
                finally:
                    if pend:
                        end = SpyreEvent(enable_timing=True)
                        end.record()
                        flush(end)

            dw.extend_after_verify = extend_after_verify
            drafter = self._drafter
            draft = drafter.draft

            def draft_flushed(batch):
                flush()  # before the round's drain reads the timer
                return draft(batch)

            drafter.draft = draft_flushed
            from eagle_harness.sglang.chain_rounds import ServedTreePolicy

            pol = getattr(self._chain_rounds, "_policy", None)
            if isinstance(pol, ServedTreePolicy) and pol._native_us is not None:
                native = pol._native_us

                def native_us(bs):
                    value = native(bs)
                    over = state["over_us"]
                    return value if value is None or over is None else max(value - over, 1.0)

                pol._native_us = native_us
            logger.info("eagle-harness on Spyre: verify cells fold the draft extend (%s=1)", FOLD_ROUND_ENV)

        def _spyre_install_no_lag(self) -> None:
            """P4 (``SPYRE_EAGLE_NO_LAG=1``): the verify width from this round's tree scores, not the previous
            round's (drafter.py: the non-lagged branch, one ``scores.tolist()``). The lag saves a GPU sync; every
            Spyre phase synchronizes anyway, so it only makes the width one round stale."""
            drafter = self._drafter
            if drafter is None or getattr(drafter, "_chain_width", None) is not None:
                return
            draft = drafter.draft

            def draft_same_round(batch):
                drafter._have_lagged = False
                return draft(batch)

            drafter.draft = draft_same_round
            logger.info("eagle-harness on Spyre: same-round verify width (%s=1)", NO_LAG_ENV)

        def _spyre_residency(self) -> None:
            """``SPYRE_RESIDENCY_REPORT=1``: once, after a few decode rounds (every lazy placement done), the
            card-resident tensors of this process grouped by storage, named where a model owns them."""
            if os.environ.get("SPYRE_RESIDENCY_REPORT") != "1" or self._spyre_rounds != 3 or _tp_rank() != 0:
                return
            import collections
            import gc

            names = {}
            for tag, model in (("target", self.target_worker.model_runner.model),
                               ("draft", self._draft_worker.draft_runner.model)):
                for mod_name, mod in model.named_modules():
                    for attr, val in list(vars(mod).items()) + list(mod._parameters.items()) + list(mod._buffers.items()):
                        if isinstance(val, torch.Tensor) and val.device.type == "spyre":
                            names.setdefault(val.untyped_storage().data_ptr(), f"{tag}:{mod_name}.{attr}")
            storages = {}
            for obj in gc.get_objects():
                try:
                    if isinstance(obj, torch.Tensor) and obj.device.type == "spyre":
                        st = obj.untyped_storage()
                        storages.setdefault(st.data_ptr(), (st.nbytes(), tuple(obj.shape), str(obj.dtype)))
                except Exception:
                    continue
            total = sum(v[0] for v in storages.values())
            groups = collections.defaultdict(lambda: [0, 0, None])
            for ptr, (nbytes, shape, dtype) in storages.items():
                name = names.get(ptr, "?")
                key = (name.split(".")[0].split(":")[0] + ":" + ".".join(
                    p for p in name.split(":")[-1].split(".") if not p.isdigit()), shape, dtype)
                g = groups[key]
                g[0] += nbytes
                g[1] += 1
                g[2] = g[2] or name
            lines = [f"spyre residency: {len(storages)} storages, {total / 2**30:.2f} GiB"]
            for (key, shape, dtype), (nbytes, count, example) in sorted(groups.items(), key=lambda kv: -kv[1][0])[:60]:
                lines.append(f"  {nbytes / 2**20:9.1f} MiB  x{count:<4d} {shape} {dtype}  {key}  (e.g. {example})")
            logger.warning("\n".join(lines))

        def _spyre_log_prefill(self, path, batch, t0) -> None:
            """H8 (``SPYRE_EAGLE_PREFILL_SPLIT=1``): one row per prefill batch into ``<round log>.prefill``, rank 0:
            wall ms (card-synchronized), the host GDN extend time inside it (``SpyreGDNAttnBackend.run_gdn`` in
            extend mode, every target and draft GDN layer) and the prompt tokens."""
            spyre_synchronize()
            ms = 1e3 * (time.perf_counter() - t0)
            gdn = _PREFILL_GDN.pop("ms", 0.0)
            calls = _PREFILL_GDN.pop("calls", 0)
            if _tp_rank() != 0:
                return
            import json

            lens = getattr(batch, "extend_lens", None) or []
            with open(f"{path}.prefill", "a") as f:
                f.write(json.dumps({"ms": round(ms, 2), "gdn_host_ms": round(gdn, 2), "gdn_calls": calls,
                                    "tokens": [int(n) for n in lens], "t": time.time()}) + "\n")

        def forward_batch_generation(self, batch, on_publish=None, pp_proxy_tensors=None, **kwargs):
            # SGLang 1.0.1 dropped grammar_barrier; keywords keep any older harness signature working.
            path = os.environ.get(ROUND_LOG_ENV)
            if path and os.environ.get(PREFILL_SPLIT_ENV) == "1":
                _install_prefill_gdn_timer()
            decode = not (batch.forward_mode.is_extend() or batch.is_extend_in_batch or batch.forward_mode.is_idle())
            if decode:
                self._spyre_residency()
            if os.environ.get("SPYRE_EAGLE_PHASES") == "1":
                self._spyre_wrap_phases()
                self._spyre_phase = {}
            self._spyre_profile(decode)
            run_round = super().forward_batch_generation
            if os.environ.get(ROUND_DISPATCH_ENV) == "1":
                from sglang_spyre_backend.canonical_dispatch import canonical_dispatch

                run_round = canonical_dispatch(run_round, on=True)
            t0 = time.perf_counter()
            if self._spyre_prof is not None:
                with torch.profiler.record_function(f"eagle_round_{self._spyre_rounds}"):
                    result = run_round(batch, on_publish=on_publish, pp_proxy_tensors=pp_proxy_tensors, **kwargs)
            else:
                result = run_round(batch, on_publish=on_publish, pp_proxy_tensors=pp_proxy_tensors, **kwargs)
            if decode:
                self._spyre_rounds += 1
            elif path and os.environ.get(PREFILL_SPLIT_ENV) == "1" and not batch.forward_mode.is_idle():
                self._spyre_log_prefill(path, batch, t0)
            if path and decode and _tp_rank() != 0 and os.environ.get("SPYRE_EAGLE_PHASES_ALL") == "1":
                import json

                with open(f"{path}.r{_tp_rank()}", "a") as f:
                    f.write(json.dumps({"ms": 1e3 * (time.perf_counter() - t0), "phases": {
                        k: round(v, 2) for k, v in self._spyre_phase.items()}}) + "\n")
            if path and decode and _tp_rank() == 0:
                import json

                accept = getattr(result, "accept_lens", None)
                # Only a speculative round returns a PrelaunchResult (worker.py:604): native decode does not.
                native = type(result).__name__ != "PrelaunchResult"
                row = {
                    "width": 1 if native else int(getattr(self._drafter, "last_width", 0) or 0),
                    "depth": 0 if native else int(getattr(self._drafter, "last_depth", 0) or 0),
                    "accept": None if accept is None else [int(a) for a in accept.reshape(-1).tolist()],
                    "seq_len": [int(s) for s in batch.seq_lens.reshape(-1).tolist()],
                    "ms": 1e3 * (time.perf_counter() - t0),
                    "cost_model": self.cost_model is not None,
                    "native": native,
                    "t": time.time(),  # stall_hunter SH-4: round end, wall clock (match stall-probe / TORCH_LOGS lines)
                }
                if self._spyre_phase:
                    row["phases"] = {k: round(v, 2) for k, v in self._spyre_phase.items()}
                rids = frozenset(r.rid for r in batch.reqs)
                if rids != getattr(self, "_spyre_logged_rids", None):
                    # P5: the served-tree policy's state once per request set (the first decode round of a request).
                    self._spyre_logged_rids = rids
                    pol = getattr(self._chain_rounds, "_policy", None)
                    if pol is not None:
                        row["policy"] = {
                            "decided": {str(k): int(w) for k, w in pol.decided.items()},
                            "pair": {str(k): [int(w) for w in p] for k, p in pol._pair.items()},
                        }
                    fold = getattr(self, "_spyre_fold", None)
                    if fold is not None and fold["over_us"] is not None:
                        row["fold_over_ms"] = round(fold["over_us"] / 1000.0, 2)
                with open(path, "a") as f:
                    f.write(json.dumps(row) + "\n")
            return result

    return SpyreEagleHarnessWorker


# --------------------------------------------------------------------------- install


class _Rebind(NamedTuple):
    module: str
    name: str
    value: object


def _rebinds():
    from eagle_harness.sglang import worker as hw

    l2_base = hw.MlpL2WarmAhead

    class NoL2WarmAhead(l2_base):
        """No L2 prefetch on Spyre (``l2_warm.py:120`` reads CUDA device properties)."""

        @classmethod
        def install(cls, model, plan, device):
            return None

    from sglang.srt.speculative.eagle_utils import TreeMaskMode

    return [
        _Rebind("eagle_harness.sglang.worker", "DraftRowAttention", spyre_draft_row_attention_cls()),
        _Rebind("eagle_harness.sglang.worker", "DraftBackendFactory", spyre_draft_backend_factory_cls()),
        _Rebind("eagle_harness.sglang.worker", "DraftTree", spyre_draft_tree_cls()),
        _Rebind("eagle_harness.sglang.worker", "MlpL2WarmAhead", NoL2WarmAhead),
        _Rebind("eagle_harness.sglang.worker", "default_tree_mask_mode", lambda: TreeMaskMode.QLEN_ONLY),
        _Rebind("eagle_harness.sglang.drafter", "build_attn_args", build_attn_args_torch),
        _Rebind("eagle_harness.sglang.verify_step", "accept_tail", accept_tail_torch),
        _Rebind("eagle_harness.sglang.verify_step", "compact_rows", compact_rows_torch),
        _Rebind("eagle_harness.sglang.verify_step", "capture", _no_graph_capture),
        _Rebind("eagle_harness.sglang.verify_tail", "capture", _no_graph_capture),
        _Rebind("eagle_harness.sglang.verify_tail", "CAPTURE_AFTER", sys.maxsize),
        _Rebind("eagle_harness.sglang.graph_pool", "capture", _no_graph_capture),
        _Rebind("eagle_harness.sglang.models.llama_eagle4", "shard_candidates", spyre_shard_candidates),
        _Rebind("eagle_harness.sglang.models.llama_eagle4", "merge_candidates", merge_candidates_packed),
        # The prefill row subset (llama_eagle4.py:231 ``x[rows]``, :162 ``out[rows] = values``) is an
        # eager gather/scatter on Spyre tensors, which torch-spyre lacks (aten::_index_put_impl_). None
        # is the harness's own "every row" mode: same values at the rows sglang reads, all on the card.
        _Rebind("eagle_harness.sglang.models.llama_eagle4", "prefill_read_rows", lambda forward_batch: None),
    ]


_ORIGINAL_HEAD_KEYS = ("original_num_attention_heads", "original_total_num_kv_heads")


def _install_draft_config_fix() -> None:
    """sglang's ``device == "cpu"`` load path (model_runner.py:1298, Spyre serves through it) stamps
    ``original_num_attention_heads`` / ``original_total_num_kv_heads`` on every config
    (update_config.adjust_config_with_unaligned_cpu_tp); the EAGLE-4 draft refuses keys it does not implement
    (eagle4_config.validate_eagle4_draft_config). With heads that divide the TP size the two keys only restate
    the head counts, so they are dropped from an EAGLE-4 draft's config again."""
    from sglang.srt.model_executor import model_runner

    original = model_runner.adjust_config_with_unaligned_cpu_tp
    if getattr(original, "_spyre_eagle4", False):
        return

    def adjust_config_with_unaligned_cpu_tp(model_config, load_config, tp_size):
        out = original(model_config, load_config, tp_size)
        hf = out.hf_config
        if "LlamaForCausalLMEagle4" in (getattr(hf, "architectures", None) or []):
            for config in {id(c): c for c in (hf, getattr(out, "hf_text_config", hf))}.values():
                heads = (getattr(config, "num_attention_heads", None), out.get_total_num_kv_heads())
                stamped = tuple(getattr(config, k, None) for k in _ORIGINAL_HEAD_KEYS)
                if stamped == heads:
                    for key in _ORIGINAL_HEAD_KEYS:
                        if key in vars(config):
                            delattr(config, key)
        return out

    adjust_config_with_unaligned_cpu_tp._spyre_eagle4 = True
    model_runner.adjust_config_with_unaligned_cpu_tp = adjust_config_with_unaligned_cpu_tp


_INSTALLED = False


def install() -> None:
    """Install every Spyre form of the harness's CUDA pieces (idempotent). Needs sglang fully imported."""
    global _INSTALLED
    if _INSTALLED:
        return
    import importlib

    from eagle_harness.kernels import accept_tail as harness_accept
    from eagle_harness.sglang import algorithm

    if Accepted._fields != harness_accept.Accepted._fields:
        raise RuntimeError(f"eagle-harness Accepted is {harness_accept.Accepted._fields}, the port {Accepted._fields}")
    if SPYRE_DRAFT_BACKEND not in algorithm.DRAFT_ATTENTION_BACKENDS:
        algorithm.DRAFT_ATTENTION_BACKENDS = (*algorithm.DRAFT_ATTENTION_BACKENDS, SPYRE_DRAFT_BACKEND)
    for name in TORCH_MODULES:
        importlib.import_module(name).torch = TORCH
    for rebind in _rebinds():
        setattr(importlib.import_module(rebind.module), rebind.name, rebind.value)
    # The registry's factory imports the worker class by name at server start (plugin.py:52).
    from eagle_harness.sglang import worker as harness_worker

    harness_worker.EagleHarnessWorker = stats_worker_cls()
    from sglang.srt.speculative import eagle_utils, eagle_worker_common

    for mod in (eagle_utils, eagle_worker_common):
        current = mod.build_tree_kernel_efficient
        if not hasattr(current, "_spyre_original"):
            mod.build_tree_kernel_efficient = _build_tree_dispatch(current)
    # Batch > 1 greedy tree accept (eagle_utils.verify_tree_greedy_func; iter 03 throughput_architect).
    if not hasattr(eagle_utils.verify_tree_greedy_func, "_spyre_original"):
        eagle_utils.verify_tree_greedy_func = _verify_tree_greedy_dispatch(eagle_utils.verify_tree_greedy_func)
    install_host_spec_ops()
    # SPYRE_GDN_TREE_DELTA=1: the EAGLE tree verifies through the same delta verifier as the DFlash forest and STF
    # (batch 1: gdn_backend's delta branch; B > 1: the forest's delta hook, one verify + one commit graph per layer).
    from sglang_spyre_backend import gdn_tree_delta

    if gdn_tree_delta.delta_enabled():
        from sglang_spyre_backend import dflash_forest

        dflash_forest.install_gdn_forest()
    _install_draft_config_fix()
    if _env_on(GREEDY_STATS_ENV):
        _wrap_install_device_lm_head()
    _INSTALLED = True
    logger.info("eagle-harness on Spyre: %d harness modules on SpyreCuda, %d rebinds", len(TORCH_MODULES), len(_rebinds()))


def wrap_plugin_register() -> None:
    """Run :func:`install` right after ``eagle_harness.sglang.plugin.register`` registers the algorithm (called
    by ``sglang_spyre_backend.activate``'s import hook once the plugin module has executed)."""
    plugin = sys.modules["eagle_harness.sglang.plugin"]
    original = plugin.register
    if getattr(original, "_spyre_wrapped", False):
        return

    def register() -> bool:
        ok = original()
        if ok:
            install()
        return ok

    register._spyre_wrapped = True
    register.__doc__ = original.__doc__
    plugin.register = register


__all__ = [
    "Accepted",
    "SpyreCuda",
    "SpyreEvent",
    "SpyreStream",
    "TORCH",
    "accept_tail_torch",
    "spec_body_rows",
    "verify_tree_greedy_torch",
    "assign_extend_cache_locs_torch",
    "build_attn_args_torch",
    "build_tree_kernel_efficient_torch",
    "DeviceGreedyStats",
    "candidate_head_graph",
    "chunk_argmax_stats",
    "combine_rank_stats",
    "head_greedy_stats",
    "install_device_greedy_stats",
    "candidate_rescore_graph",
    "candidate_scores_graph",
    "fused_candidate_head",
    "merge_candidates_packed",
    "whole_rows",
    "compact_rows_torch",
    "extend_rows_tables",
    "install",
    "install_host_spec_ops",
    "install_kv_move_width",
    "kv_move_width",
    "row_visibility",
    "spyre_draft_backend_factory_cls",
    "spyre_draft_row_attention_cls",
    "spyre_shard_candidates",
    "tree_rows_tables",
    "wrap_plugin_register",
]
