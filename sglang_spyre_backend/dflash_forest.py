"""STF bs16 forest (E4): batched DFlash2 speculation, one adaptive 8-node tree per request (``SPYRE_DFLASH_FOREST=1``).

The Spyre DFlash worker (``dflash_worker.SpyreDFlashWorker``, sglang eagle.9's ``DFlashWorkerV2``) handles batch 1
with the block-8 chain verify. :func:`forest_worker_cls` subclasses it for any batch size B. The upstream
``forward_batch_generation`` body runs unchanged, so the scheduler contract, target prefill and tap capture,
TARGET_VERIFY and the GDN commit call are all upstream's. The subclass replaces five things:

1. **Draft, split across the TP ranks** (design §1.6 "split drafting", §3.4). Rank ``r`` keeps the drafter state
   of its share of the batch, ``ceil(B / world)`` requests (4 of 16 at TP4), and runs the 5 layer graphs on
   that share only: linears are ``[1, W_local * 8, K]``, with shared-cursor context writes (the drafter's own
   ``_write``). The final hidden rows are all-gathered (one host gloo gather). The vocabulary-sharded
   candidate head then runs on all ``B * 8`` rows on every rank (its usual top-16 merge). Each rank builds the
   adaptive trees of its own requests (:func:`stf_dflash_tree.build_tree`, best-first over the selector's
   quantized edge scores, K = 4). The trees reach every rank by ONE int64 all-gather of ``[W_local, 3, n]``
   (token, parent, depth), not a pickled ``all_gather_object``.
2. **Verify rows = tree nodes.** Tree node ``i`` of request ``b`` is verify row ``b * 8 + i`` (n = block = 8), at
   KV slot ``prefix + i`` (upstream's contiguous ``verify_out_cache_loc``: uniform per-request writes) and at
   position ``prefix + depth(i)``. The ``[B*8, B*8]`` tree mask goes in as ``custom_mask`` (QLEN_ONLY), and the GDN
   parents as ``spec_info.spyre_tree_parents``. The flat verify is ``[1, B * 8, K]``, i.e. 128 rows at B = 16,
   and never W = 1 per request.
3. **Greedy tree accept** on the host: the deepest node whose path tokens all equal the target argmax at their
   parent, then the bonus. The committed tokens are written in upstream's ``out_tokens`` / ``commit_lens`` format.
4. **KV compaction**: the accepted path's KV rows (slots ``prefix + node``) move to ``prefix + depth``. This is one
   Spyre ``move_kv`` per round for the whole batch, padded to a static width (16 at B = 1, 128 at B = 16), a
   separate graph that never mixes with the verify's writes. The GDN commit takes the accepted node index (EAGLE's
   ``last_correct_step_indices``).
5. **GDN at B > 1**: with ``SPYRE_GDN_DEVICE=1 SPYRE_GDN_TREE_DELTA=1``, the forest runs ONE delta-form graph per
   layer (``DeltaTreeRunner.tree_verify_batch``) and ONE commit graph per layer (``DeltaPending.commit_rows``),
   instead of B·n node graphs (:func:`install_gdn_forest`).

Request lifecycle (:func:`assign_slots`, identical on every rank): a request is pinned to one rank's drafter slot.
A finished request leaves a dead slot (its rows are drafted and dropped), so the drafter shapes do not change while
a wave drains. Only a join re-seats a rank: its live requests are compacted and the joiners added, and the drafter
is rebuilt from each request's host history of committed tap rows (``_hist``): ``reset`` + ``append``, one shared
cursor. Otherwise only the rows committed by the last verify go in, inside the next draft's layer graphs.
"""

from __future__ import annotations

import logging
import math
import os
import time
from types import SimpleNamespace
from typing import List, Optional, Sequence

import torch

logger = logging.getLogger(__name__)

ENV = "SPYRE_DFLASH_FOREST"
NODES_ENV = "SPYRE_DFLASH_FOREST_NODES"
K_USE_ENV = "SPYRE_DFLASH_FOREST_K"
MOVE_WIDTH_ENV = "SPYRE_DFLASH_FOREST_MOVE_WIDTH"
DEVICE_ARGMAX_ENV = "SPYRE_DFLASH_FOREST_DEVICE_ARGMAX"
FIXED_W_ENV = "SPYRE_DFLASH_FOREST_FIXED_W"  # 1 (default): drafter W = ceil(max_running / TP) per rank, always
BUCKET_ENV = "SPYRE_DFLASH_FOREST_BUCKET"  # pow2 (default) | full | 0: see request_bucket
FREEZE_FILE_ENV = "SPYRE_GRAPH_SELFTEST_FREEZE_FILE"  # the bench's timed-wave flag file (see _sync_selftest_freeze)
ID_LOG_ENV = "SPYRE_DFLASH_ID_LOG"  # N: record the first N rounds' trees / target ids / paths (round log on rank 0)
ARGMAX_CHECK_ENV = "SPYRE_DFLASH_FOREST_ARGMAX_CHECK"  # tests: also run the logits path and count id mismatches
ARGMAX_FORM_ENV = "SPYRE_DFLASH_FOREST_ARGMAX_FORM"  # "local" (default: two card-proven graphs) | "pieces"
ARGMAX_PIECE_ROWS = 16  # rows per chunk-stats graph (the card-proven 16-row piece, L3_ADDEARIMM)


def enabled() -> bool:
    return os.environ.get(ENV, "0") == "1"


# ---------------------------------------------------------------------------------------------------------------
# pure helpers (host, card-free, unit-tested)
# ---------------------------------------------------------------------------------------------------------------


def split_ranges(bs: int, world: int) -> List[tuple]:
    """Each rank's contiguous request slice ``[lo, hi)``: ``ceil(bs / world)`` per rank, the tail ranks may be short
    or empty (B = 1 at TP4: rank 0 drafts, ranks 1-3 only join the collectives)."""
    per = max(1, -(-bs // world))
    return [(min(bs, r * per), min(bs, (r + 1) * per)) for r in range(world)]


def pack_trees(tokens: torch.Tensor, parents: Sequence[Sequence[int]], depth: torch.Tensor, rows: int) -> torch.Tensor:
    """``[rows, 3, n]`` int64: (token, parent, depth) per node; rows past the slice are -2 (never read)."""
    n = tokens.shape[1] if tokens.numel() else (len(parents[0]) if parents else 0)
    out = torch.full((rows, 3, n), -2, dtype=torch.int64)
    w = tokens.shape[0]
    if w:
        out[:w, 0] = tokens.long()
        out[:w, 1] = torch.tensor([list(p) for p in parents], dtype=torch.int64)
        out[:w, 2] = depth.long()
    return out


def unpack_trees(parts: Sequence[torch.Tensor], ranges: Sequence[tuple]):
    """The all-gathered ``[rows, 3, n]`` per rank -> ``(tokens [B, n], parents list of B lists, depth [B, n])``."""
    rows = [p[: hi - lo] for p, (lo, hi) in zip(parts, ranges)]
    full = torch.cat(rows, dim=0)
    return full[:, 0].clone(), [[int(x) for x in r] for r in full[:, 1]], full[:, 2].clone()


def tree_mask(parents: Sequence[Sequence[int]]) -> torch.Tensor:
    """``[B, n, n]`` bool: row ``i`` sees node ``j`` iff ``j`` is ``i`` or an ancestor of ``i``."""
    B, n = len(parents), len(parents[0])
    m = torch.zeros(B, n, n, dtype=torch.bool)
    for b, par in enumerate(parents):
        for i in range(n):
            j = i
            while j >= 0:
                m[b, i, j] = True
                j = par[j]
    return m


def retrieve_tables(parents: Sequence[Sequence[int]]):
    """sglang's ``retrieve_next_token`` / ``retrieve_next_sibling`` ``[B, n]`` int64 (for the stock mamba backend's
    ``topk > 1`` tree path; the Spyre GDN backend reads ``spyre_tree_parents`` first)."""
    B, n = len(parents), len(parents[0])
    nxt = torch.full((B, n), -1, dtype=torch.int64)
    sib = torch.full((B, n), -1, dtype=torch.int64)
    for b, par in enumerate(parents):
        last = {}
        for i in range(1, n):
            p = par[i]
            if p in last:
                sib[b, last[p]] = i
            else:
                nxt[b, p] = i
            last[p] = i
    return nxt, sib


def check_parent_first(parents: Sequence[Sequence[int]]) -> None:
    for b, par in enumerate(parents):
        if not par or par[0] != -1 or any(not (-1 < int(p) < i) for i, p in enumerate(par) if i > 0):
            raise ValueError(f"request {b}: tree rows must be parent-first with root 0, got {list(par)}")


def tree_accept(tokens: torch.Tensor, parents: Sequence[Sequence[int]], target: torch.Tensor):
    """Greedy tree accept. ``tokens [B, n]`` (node 0 = the anchor), ``target [B, n]`` = target argmax at each node.
    Returns ``(paths, accept [B], bonus [B])``. ``paths[b]`` is the accepted node list from the root ``[0, ...]``.
    Siblings hold distinct tokens, so at most one child matches."""
    B, n = tokens.shape
    paths, acc, bonus = [], [], []
    for b in range(B):
        par = parents[b]
        children = [[] for _ in range(n)]
        for i in range(1, n):
            children[par[i]].append(i)
        cur, path = 0, [0]
        while True:
            want = int(target[b, cur])
            nxt = next((c for c in children[cur] if int(tokens[b, c]) == want), None)
            if nxt is None:
                break
            cur = nxt
            path.append(cur)
        paths.append(path)
        acc.append(len(path) - 1)
        bonus.append(int(target[b, cur]))
    return paths, torch.tensor(acc, dtype=torch.int32), torch.tensor(bonus, dtype=torch.int64)


def commit_tokens(tokens: torch.Tensor, paths, bonus: torch.Tensor, block: int):
    """Upstream's ``_commit_accept`` format: ``out [B, block]`` = the accepted drafts, then the bonus, then 0;
    ``commit_lens = accept + 1``."""
    B = tokens.shape[0]
    out = torch.zeros(B, block, dtype=torch.int64)
    lens = torch.zeros(B, dtype=torch.int32)
    for b, path in enumerate(paths):
        drafts = [int(tokens[b, i]) for i in path[1:]]
        row = drafts + [int(bonus[b])]
        out[b, : len(row)] = torch.tensor(row, dtype=torch.int64)
        lens[b] = len(row)
    return out, lens


def kv_moves(cache_loc: torch.Tensor, paths):
    """``(src, dst)`` KV slots: accepted node ``path[d]`` (slot ``cache_loc[b, path[d]]``) to depth ``d``. Parent-first
    rows give ``path[d] >= d``, so no move reads a slot an earlier move of the same round wrote."""
    src, dst = [], []
    for b, path in enumerate(paths):
        for d, node in enumerate(path):
            if node != d:
                src.append(int(cache_loc[b, node]))
                dst.append(int(cache_loc[b, d]))
    return torch.tensor(src, dtype=torch.int64), torch.tensor(dst, dtype=torch.int64)


def move_width(bs: int, n: int) -> int:
    """One static move width per batch bucket: 16 (the bs1 EAGLE width) up to 16 slots, else rows padded to
    the next 64 multiple (B16 n8: 112 -> 128)."""
    env = os.environ.get(MOVE_WIDTH_ENV)
    if env:
        return int(env)
    slots = bs * (n - 1)
    return 16 if slots <= 16 else 64 * (-(-slots // 64))


# ---------------------------------------------------------------------------------------------------------------
# split drafting (one function per rank; the collectives are arguments, so a test can run it over gloo)
# ---------------------------------------------------------------------------------------------------------------


def _lattice_hook(ids, scores, anchors, ctx):  # tests replace it (the oracle); identity in serving
    return ids, scores


def contiguous_slots(bs: int, world: int) -> List[List[int]]:
    """``slot_rows`` of :func:`split_ranges` (rank ``r`` drafts batch rows ``lo .. hi - 1``)."""
    return [list(range(lo, hi)) for lo, hi in split_ranges(bs, world)]


def split_draft(drafter, rank: int, world: int, anchors: Sequence[int], pending, embeds, *, n: int, k_use: int,
                slot_rows: Optional[List[List[int]]] = None, gather_float=None, gather_int=None, to_device=None,
                ctx=None, timing=None, rows_bucket: int = 0):
    """One split-drafting round for B requests (batch order) on rank ``rank``.

    ``slot_rows[r][w]`` is the batch row whose request sits in drafter slot ``w`` of rank ``r``, or -1 for a dead
    slot (a finished request kept in place, so the drafter's shapes do not change). Default:
    :func:`contiguous_slots`. ``drafter`` holds this rank's slots; ``pending[w]`` holds slot ``w``'s newly
    committed rows. ``embeds`` is ``[B * block, H]`` (every request's block embedding, replicated), or ``None``
    to use the drafter's host token table. The collectives: ``gather_float(t)`` / ``gather_int(t)`` return the
    list of every rank's tensor; ``None`` means world 1.
    Returns ``(tokens [B, n], parents, depth [B, n])`` in batch order, identical on every rank."""
    from sglang_spyre_backend import dflash_spyre as ds
    from sglang_spyre_backend import stf_dflash_tree as sdt

    bs = len(anchors)
    blk = drafter.block
    slot_rows = contiguous_slots(bs, world) if slot_rows is None else slot_rows
    mine = slot_rows[rank]
    w_max = max(1, max(len(r) for r in slot_rows))
    t0 = time.perf_counter()
    H = drafter.cfg.hidden
    if mine:
        live = next(b for b in mine if b >= 0) if any(b >= 0 for b in mine) else None
        src = [b if b >= 0 else live for b in mine]
        if live is None:
            h_host = torch.zeros(len(mine), blk, H)
        else:
            emb = None
            if embeds is not None:
                emb = embeds.reshape(bs, blk, -1)[torch.tensor(src)].reshape(len(mine) * blk, -1)
            h = drafter.forward_block([int(anchors[b]) for b in src], list(pending), emb)
            from sglang_spyre_backend.custom_ops.utils import convert

            h_host = convert(h, device="cpu").float().reshape(len(mine), blk, -1)  # the stack's D2H (layout-aware)
    else:
        h_host = torch.zeros(0, blk, H)
    t1 = time.perf_counter()
    parts = [h_host] if world == 1 else None
    if world > 1:
        pad = torch.zeros(w_max, blk, h_host.shape[-1])
        pad[: len(mine)] = h_host
        parts = gather_float(pad)
    h_all = torch.zeros(bs, blk, h_host.shape[-1])
    for r, rows in enumerate(slot_rows):
        for w, b in enumerate(rows):
            if b >= 0:
                h_all[b] = parts[r][w]
    rb = max(bs, int(rows_bucket or 0))  # the head graphs at the request bucket's rows (zero rows past the live ones)
    x = h_all.reshape(bs * blk, -1)
    if rb > bs:
        x = torch.cat([x, torch.zeros((rb - bs) * blk, x.shape[-1])])
    x = x.to(drafter.dtype)
    x = to_device(x) if to_device is not None else x.to(drafter.device)
    ids, vals, proj = drafter.candidates(x)  # every rank, all B * block rows: the vocab-sharded head
    ids, vals, proj = ids[: bs * blk], vals[: bs * blk], proj[: bs * blk]
    t2 = time.perf_counter()
    ids, vals, proj = (t.view(bs, blk, -1)[:, 1:] for t in (ids, vals, proj))
    a = torch.tensor([int(v) for v in anchors])
    idx = [b for b in mine if b >= 0]
    packed = torch.full((w_max, 4, n), -2, dtype=torch.int64)
    if idx:
        sel = torch.tensor(idx)
        scores = ds.selector_lattice(ids[sel], vals[sel], proj[sel], a[sel], drafter.pred_table, drafter.succ_table)
        lids, scores = _lattice_hook(ids[sel].clone(), scores, a[sel], dict(ctx or {}, index=idx))
        tree = sdt.build_tree(lids, scores, a[sel], n=n, k_use=k_use)
        packed[: len(idx), :3] = pack_trees(tree.tokens, tree.parents, tree.depth, len(idx))
        packed[: len(idx), 3] = sel[:, None]
    allp = gather_int(packed) if world > 1 else [packed]
    tokens = torch.zeros(bs, n, dtype=torch.int64)
    depth = torch.zeros(bs, n, dtype=torch.int64)
    parents: List[Optional[List[int]]] = [None] * bs
    for pk in allp:
        for row in pk:
            b = int(row[3, 0])
            if b < 0:
                continue
            tokens[b], depth[b] = row[0], row[2]
            parents[b] = [int(x) for x in row[1]]
    if any(p is None for p in parents):
        raise RuntimeError(f"forest: no tree for batch rows {[b for b, p in enumerate(parents) if p is None]}")
    t3 = time.perf_counter()
    if timing is not None:
        timing.append(dict(body_ms=1e3 * (t1 - t0), head_ms=1e3 * (t2 - t1), tree_ms=1e3 * (t3 - t2)))
    return tokens, parents, depth


SHAPE_POLICY_ENV = "SPYRE_DFLASH_FOREST_SHAPE_POLICY"  # 1: per-round tree (K = k_use) vs chain (K = 1), ShapePolicy


class ShapePolicy:
    """Per-round choice between the adaptive tree (``K = k_use``) and the DFlash2 chain (``K = 1``) for the whole
    forest (blog 2026-12-16: STF must never lose to DFlash2). Both shapes fill the same ``n`` verify rows per request,
    so the drafter and the delta verify cost the same; the policy keeps the shape with the higher measured accepted
    drafts per request-round. Each kind is seeded ``seed`` rounds (alternating), then the better one runs, and the
    other is re-measured one round in every ``explore``. The decision reads only the accept results, identical on
    every TP rank, so every rank picks the same K. Lossless either way (greedy tree accept)."""

    def __init__(self, k_use: int, seed: int = 4, explore: int = 32, window: int = 64):
        self.kinds = [k_use, 1] if k_use != 1 else [1]
        self.seed, self.explore, self.window = seed, explore, window
        self.obs = {k: [] for k in self.kinds}
        self.rounds = 0
        self.picks = {k: 0 for k in self.kinds}
        self.last = self.kinds[0]

    def mean(self, k: int) -> float:
        o = self.obs[k][-self.window:]
        return sum(a for a, _ in o) / max(1, sum(n for _, n in o))

    def choose(self) -> int:
        i = self.rounds
        if len(self.kinds) == 1:
            k = self.kinds[0]
        elif i < self.seed * len(self.kinds):
            k = self.kinds[i % len(self.kinds)]
        else:
            best = max(self.kinds, key=lambda q: (self.mean(q), q == self.kinds[0]))
            other = [q for q in self.kinds if q != best][0]
            k = other if (i % self.explore) == self.explore - 1 else best
        self.last = k
        self.picks[k] += 1
        return k

    def observe(self, accepted: int, requests: int) -> None:
        self.obs[self.last].append((int(accepted), int(requests)))
        self.rounds += 1

    def stats(self) -> dict:
        return dict(picks={str(k): v for k, v in self.picks.items()},
                    mean_accept={str(k): round(self.mean(k), 3) for k in self.kinds})


def assign_slots(slots: List[List[Optional[str]]], rids: Sequence[str], cap: Optional[int] = None):
    """Sticky request -> (rank, slot) placement, identical on every rank (the same batch order everywhere).

    ``slots[r]`` is rank ``r``'s drafter slot list (a rid or None = dead). Requests that left become dead slots,
    so there is no re-seat and no new drafter shape. A joiner goes to the rank with the fewest live requests (lowest
    rank on ties), and that rank's drafter is re-seated.
    - ``cap`` given (serving: ``ceil(max_running_requests / world)``): every rank keeps exactly ``cap`` slots, and a
      joiner takes the first dead one. The drafter width W never changes, so its layer graphs compile once. Under
      refill, compaction made W 3 / 4 / 5 and each new W compiled the 5 block graphs inside the timed run
      (e4d_b16_fix: 470 s and 970 s rounds).
    - ``cap`` None: the rank compacts its live requests and appends the joiner (W = live count: a lone request, tests).
    Returns ``(slots, changed ranks, slot_rows)``."""
    live = set(rids)
    slots = [[r if r in live else None for r in rs] for rs in slots]
    changed = set()
    if cap is not None:
        # widen short lists to cap; a widened rank holding live requests is re-seated at the new W
        changed = {k for k, rs in enumerate(slots) if len(rs) < cap and any(x is not None for x in rs)}
        slots = [rs + [None] * (cap - len(rs)) if len(rs) < cap else rs for rs in slots]
    placed = {r for rs in slots for r in rs if r is not None}
    joins = [r for r in rids if r not in placed]
    for rid in joins:
        counts = [sum(x is not None for x in rs) for rs in slots]
        r = counts.index(min(counts))
        if cap is not None:
            free = [k for k, x in enumerate(slots[r]) if x is None]
            if not free:
                raise RuntimeError(f"forest: rank {r} has no free drafter slot (cap {cap})")
            slots[r][free[0]] = rid
        else:
            if r not in changed:
                slots[r] = [x for x in slots[r] if x is not None]
            slots[r].append(rid)
        changed.add(r)
    pos = {rid: b for b, rid in enumerate(rids)}
    slot_rows = [[pos[x] if x is not None else -1 for x in rs] for rs in slots]
    return slots, changed, slot_rows


# ---------------------------------------------------------------------------------------------------------------
# GDN at B > 1: the delta-form forest (one verify graph + one commit graph per layer)
# ---------------------------------------------------------------------------------------------------------------

_GDN_INSTALLED = [False]
_PAD_WARNED = [False]


def agreed_freeze(path: str, group=None) -> bool:
    """Whether the self-test re-checks are frozen this round: the flag file exists on ANY rank (a MAX all-reduce over
    ``group``, the TP cpu group; ``None`` = one process). Every rank gets the same answer at the same call."""
    flag = torch.tensor([1 if os.path.exists(path) else 0], dtype=torch.int64)
    if group is not None:
        torch.distributed.all_reduce(flag, op=torch.distributed.ReduceOp.MAX, group=group)
    return bool(int(flag.item()))


def request_bucket(nreq: int) -> int:
    """The request count the batched delta / drafter-head graphs are built for (``SPYRE_DFLASH_FOREST_BUCKET``):
    ``pow2`` (default) the next power of two >= ``nreq``, capped at max_running_requests: the body's own row buckets
    (``eagle_harness_port.spec_body_rows``: B x 8 rounded up to a power of two), so the padded verify rows are already
    there and nothing is padded on the device; ``full``: always max_running_requests (rows padded on the device when
    the body bucket is smaller); ``0``: the live B (one graph per batch size)."""
    cap = _BUCKET[0]
    mode = os.environ.get(BUCKET_ENV, "pow2")
    if not cap or mode == "0" or nreq <= 1:
        return 0
    if mode == "full":
        return cap
    b = 1
    while b < nreq:
        b *= 2
    return min(b, cap)
_BUCKET = [0]  # the forest's request bucket (max_running_requests): every delta graph is built for it (0: live B)


def install_gdn_forest() -> None:
    """``SPYRE_GDN_TREE_DELTA=1`` at B > 1: route ``SpyreGDNAttnBackend._verify_device``'s batch branch to
    ``DeltaTreeRunner.tree_verify_batch`` and ``DeviceGDNStates.commit_batch`` of a delta forest to
    ``DeltaPending.commit_rows`` (all requests in one commit graph per layer). With ``SPYRE_GDN_TREE_DELTA_DEFER=1``
    the B > 1 verify is ``DeltaTreeRunner.tree_verify_deferred`` (the previous accept folded in; accept in
    ``commit_device_verify`` -> ``accept_batch``), and a deferred commit whose batch no longer matches is materialized
    first. Batch 1 and every other path are unchanged (they run the owners' code). Idempotent."""
    if _GDN_INSTALLED[0]:
        return
    from sglang_spyre_backend import gdn_backend as gb
    from sglang_spyre_backend import gdn_device as gd
    from sglang_spyre_backend import gdn_tree_delta as gtd

    orig_verify = gb.SpyreGDNAttnBackend._verify_device

    def _verify_device(self, p, dev_params, qkvz, ba):
        step = self.step
        t = step.draft_token_num
        nreq = len(step.slots)
        deferred = getattr(gb, "gdn_delta_deferred", lambda: False)()
        if (deferred and self.dev_states is not None and gtd.runner().has_deferred(p.layer_id)
                and (nreq > 1 or step.parents is not None)):
            # the batch changed since the deferred accept (a request finished / joined, B -> 1): land that commit
            # now (one commit graph for this layer), then this verify starts from the null fold
            want = list(step.slots)
            b_ = request_bucket(nreq) if nreq > 1 else 0
            if b_ and nreq < b_:
                want += [want[0]] * (b_ - nreq)
            dp_prev = gtd.runner()._deferred[p.layer_id][0]
            if tuple(int(s) for s in want) != dp_prev.slots:
                gtd.runner().materialize(self.dev_states, [p.layer_id])
        if (gtd.delta_enabled() and nreq > 1 and step.parents is not None
                and min(step.slots) >= 0 and qkvz.shape[0] >= nreq * t):
            parents = [list(map(int, q)) for q in step.parents]
            check_parent_first(parents)
            if self.dev_states is None:
                self.dev_states = gd.DeviceGDNStates(qkvz.device)
            conv_pool, ssm_pool = self._pool_tensors(p.layer_id)
            slots, starts = list(step.slots), list(step.starts)
            bucket = request_bucket(nreq)
            rows = int(qkvz.shape[0])
            if bucket and nreq < bucket:
                # One delta verify / commit graph per bucket, not per live batch size (a draining B16 wave would
                # compile c14x8, c13x8, ... at ~150 s each). Finished requests' places are dummy requests: request
                # 0's slot (its root state, read only), a chain tree, rows past the live ones. Their outputs are
                # discarded and the batch commit never lists them, so they commit nothing.
                pad = bucket - nreq
                slots += [slots[0]] * pad
                starts = [i * t for i in range(bucket)]
                parents += [list(range(-1, t - 1))] * pad
                need = bucket * t
                if rows < need:
                    if qkvz.device.type != "cpu" and not _PAD_WARNED[0]:
                        _PAD_WARNED[0] = True
                        logger.warning("Spyre DFLASH forest: verify rows %d < bucket rows %d: padding qkvz / ba on the "
                                       "device (eager cat)", rows, need)
                    qkvz = torch.cat([qkvz, qkvz[: 1].expand(need - rows, -1)], dim=0)
                    ba = torch.cat([ba, ba[: 1].expand(need - rows, -1)], dim=0)
            if deferred:
                # SPYRE_GDN_TREE_DELTA_DEFER=1 at B > 1 (checker 2026-12-16): the previous round's accepted commit
                # folds into this verify (fold2 / SPLIT3 fold3); the null fold after a decode / prefill / batch change
                y = gtd.runner().tree_verify_deferred(self.dev_states, p.layer_id, dev_params, slots, qkvz, ba,
                                                      parents, conv_pool, ssm_pool)
            else:
                y = gtd.runner().tree_verify_batch(self.dev_states, p.layer_id, dev_params, slots, starts,
                                                   qkvz, ba, parents, conv_pool, ssm_pool)
            return y[:rows] if y.shape[0] > rows else y
        return orig_verify(self, p, dev_params, qkvz, ba)

    orig_commit = gd.DeviceGDNStates.commit_batch

    def commit_batch(self, slots, steps, src_rows=None, track_slots=None, track_steps=None):
        delta = [isinstance(v, gd.BatchPending) and isinstance(v.states, gtd.DeltaPending)
                 for v in self.pending.values()]
        if not any(delta):
            return orig_commit(self, slots, steps, src_rows, track_slots, track_steps)
        if not all(delta):
            raise RuntimeError("Spyre GDN forest: a verify mixed delta and node layers")
        if track_slots is not None and any(t >= 0 and d >= 0 for t, d in zip(track_slots, track_steps)):
            # split_commit picks one accepted row per request; a track row would need a second pick
            raise NotImplementedError("Spyre GDN radix track with the B>1 delta forest commit")
        src_rows = list(range(len(steps))) if src_rows is None else list(src_rows)
        shadow, keep = shadow_enabled(), shadow_keep()
        if shadow:
            shadow_flush("access")  # an older stash (none in the forest's order) lands before this commit
        stash, kept = [], 0
        # SPYRE_GDN_DELTA_COMMIT_LAYERS > 1 (no shadow, no split commit): several layers per commit launch
        many = [] if (gtd.commit_layers() > 1 and not shadow and os.environ.get(SPLIT_COMMIT_ENV, "0") != "1") else None
        for layer_id, pend in self.pending.items():
            dp = pend.states
            reqs, st, sl = [], [], []
            for slot, step, r in zip(slots, steps, src_rows):
                if slot < 0 or step < 0 or not 0 <= r < len(pend.slots):
                    continue
                if not step < pend.lens[r]:
                    raise ValueError(f"accepted step {step} outside request {r}'s {pend.lens[r]} verify rows")
                reqs.append(int(r))
                st.append(int(step))
                sl.append(int(slot))
            if not reqs:
                continue
            if shadow and len(stash) + kept >= keep:
                stash.append((layer_id, dp, reqs, st, sl))  # SPYRE_DFLASH_FOREST_COMMIT_SHADOW: launched later
                continue
            kept += 1
            if many is not None:
                many.append((layer_id, dp, reqs, st, sl))
                continue
            outs = split_commit(dp, reqs, st)  # one graph, or short paths + a picked long-path subset
            for slot, r in zip(sl, reqs):
                self.entries[(layer_id, slot)] = outs[r]
        if many:
            res = gtd.runner().commit_many([(dp, reqs, st) for _, dp, reqs, st, _ in many])
            for (layer_id, _, reqs, _, sl), outs in zip(many, res):
                for slot, r in zip(sl, reqs):
                    self.entries[(layer_id, slot)] = outs[r]
        self.pending.clear()
        if stash:
            shadow_put(self, stash)

    _verify_device._spyre_forest = True
    commit_batch._spyre_forest = True
    gb.SpyreGDNAttnBackend._verify_device = _verify_device
    gd.DeviceGDNStates.commit_batch = commit_batch
    _install_entries_guard(gd.DeviceGDNStates)
    _GDN_INSTALLED[0] = True
    logger.info("Spyre DFLASH forest: GDN B>1 trees -> delta form (with SPYRE_GDN_TREE_DELTA=1)")


# ---------------------------------------------------------------------------------------------------------------
# commit shadow at B > 1 (b16_drafter, 2026-11-29)
# ---------------------------------------------------------------------------------------------------------------
# Today's B16 round launches the 48 GDN commit graphs right after the accept (~289 ms of card work), and the next
# round's draft starts with an H2D, which in torch-spyre is a full host::synchronize: the drafter cannot even be
# enqueued until the commit has drained (prof_e4d_r48: 'draft.forward_block' = 172 ms of host::synchronize). The
# host's draft tail (hidden-row gather, head D2H, host top-k, candidate merge, lattice, tree build, verify prep) then
# runs with the card idle: ~100-150 ms of device idle per round.
#
# SPYRE_DFLASH_FOREST_COMMIT_SHADOW=1 keeps the commit's graphs and inputs and only moves their LAUNCH: commit_batch
# stashes the per-layer commits (after the first SPYRE_DFLASH_FOREST_COMMIT_SHADOW_KEEP layers, default 0), the draft
# runs its layer graphs and head on an otherwise empty queue, and right after the head's D2H (the drafter's
# ``_after_head_d2h`` hook) the stashed commits are launched; the host's draft tail then runs under them. Same
# graphs on the same tensors in the same per-layer order, so the committed states are bit-identical.
#
# Safety: every read of a store's ``entries`` (load, to_host, drop, the backend's slot hooks, the next verify) first
# launches a stash that is still held (``access``), so no GDN state is ever read before its commit. Freeing slots
# (``forget_slots``: the backend's mamba-allocator free/clear hooks) is not a read: it drops the slots' resident
# entries and marks them dropped in the held stash, whose launch then runs the same graphs on the same inputs and
# writes every other slot (``forgot`` counts held-stash slots dropped that way).

SHADOW_ENV = "SPYRE_DFLASH_FOREST_COMMIT_SHADOW"
SHADOW_KEEP_ENV = "SPYRE_DFLASH_FOREST_COMMIT_SHADOW_KEEP"
SHADOW_STATS = dict(stashed=0, layers=0, hook=0, access=0, late=0, forgot=0)
_SHADOW: dict = {}  # id(store) -> (store, [(layer_id, DeltaPending, reqs, steps, slots)])
_SHADOW_DROPPED: dict = {}  # id(store) -> slots freed while its stash was held (their outputs are not written)
_SHADOW_BUSY = [False]


def shadow_enabled() -> bool:
    return os.environ.get(SHADOW_ENV, "0") == "1"


def shadow_keep() -> int:
    return max(0, int(os.environ.get(SHADOW_KEEP_ENV, "0")))


def shadow_put(store, stash) -> None:
    if id(store) in _SHADOW:
        raise RuntimeError("forest commit shadow: a second stash while one is held")
    _SHADOW[id(store)] = (store, stash)
    _SHADOW_DROPPED[id(store)] = set()
    SHADOW_STATS["stashed"] += 1
    SHADOW_STATS["layers"] += len(stash)


def shadow_pending() -> bool:
    return bool(_SHADOW)


def shadow_flush(reason: str = "hook", store=None) -> None:
    """Launch the held commits (all stores, or ``store``'s), in layer order, writing their entries."""
    if _SHADOW_BUSY[0] or not _SHADOW:
        return
    keys = [k for k in list(_SHADOW) if store is None or k == id(store)]
    if not keys:
        return
    _SHADOW_BUSY[0] = True
    try:
        for k in keys:
            st, stash = _SHADOW.pop(k)
            dropped = _SHADOW_DROPPED.pop(k, set())
            SHADOW_STATS[reason] = SHADOW_STATS.get(reason, 0) + 1
            raw = st.__dict__["_forest_entries"] if "_forest_entries" in st.__dict__ else st.__dict__["entries"]
            for layer_id, dp, reqs, steps, slots in stash:
                outs = split_commit(dp, reqs, steps)  # same reqs as stashed: the same graphs, dropped slots or not
                for slot, r in zip(slots, reqs):
                    if slot not in dropped:
                        raw[(layer_id, slot)] = outs[r]
    finally:
        _SHADOW_BUSY[0] = False


def forget_slots(store, slots=None) -> None:
    """Free ``slots`` (None: every slot) of ``store`` without launching its held stash: drop their resident entries
    and mark them dropped in the stash, so its launch writes only the slots that stay live."""
    held = _SHADOW.get(id(store))
    busy = _SHADOW_BUSY[0]
    _SHADOW_BUSY[0] = True  # the entries reads below must not launch the stash
    try:
        if slots is None:
            slots = {key[1] for key in store.entries}
            if held is not None:
                slots |= {int(s) for e in held[1] for s in e[4]}
        slots = {int(s) for s in slots}
        if held is not None:
            in_stash = {int(s) for e in held[1] for s in e[4]} & slots
            new = in_stash - _SHADOW_DROPPED[id(store)]
            _SHADOW_DROPPED[id(store)] |= in_stash
            SHADOW_STATS["forgot"] += len(new)
        if slots and store.entries:
            store.drop(slots)
    finally:
        _SHADOW_BUSY[0] = busy


def _install_entries_guard(cls) -> None:
    """``DeviceGDNStates.entries`` as a property: any access launches the store's held commits first."""
    if isinstance(cls.__dict__.get("entries"), property):
        return

    def _raw(self):
        d = self.__dict__
        if "_forest_entries" not in d:
            d["_forest_entries"] = d.pop("entries", {})
        return d["_forest_entries"]

    def get(self):
        if _SHADOW and not _SHADOW_BUSY[0] and id(self) in _SHADOW:
            _raw(self)
            shadow_flush("access", self)
        return _raw(self)

    def put(self, value):
        self.__dict__.pop("entries", None)
        self.__dict__["_forest_entries"] = value

    cls.entries = property(get, put)
    cls._spyre_forget_slots = forget_slots


# ---------------------------------------------------------------------------------------------------------------
# per-request-depth commit at B > 1 (2026-11-27)
# ---------------------------------------------------------------------------------------------------------------

SPLIT_COMMIT_ENV = "SPYRE_DFLASH_FOREST_SPLIT_COMMIT"
# The picked-subset commit graph (csubH*) gave wrong numerics on the card (2026-12-16: self-test max_rel 0.10-0.42 on
# all 4 TP ranks, forest:csubH1of4x8d8). It is banned on device: split_commit is off by default, and _subset_fn
# refuses a device compile unless this explicit opt-in is set.
CSUBH_OPT_IN_ENV = "SPYRE_DFLASH_FOREST_ALLOW_CSUBH"
SPLIT_STATS = dict(single=0, split=0, units_saved=0)
SEAT_WIDTHS: set = set()  # every drafter width W a re-seat used (one drafter graph set per W)


def _pow2(n: int) -> int:
    b = 1
    while b < n:
        b *= 2
    return b


def commit_choice(lens, nreq: int):
    """``(d_short, long_index)`` minimizing the commit's state-update work. The delta commit costs ``nreq x depth``
    rank-1 full-state updates, and ``depth`` is the pow2 bucket of the LONGEST accepted path: one long path makes the
    whole forest pay. Split: every short path (len <= d) in the forest graph at depth ``d``, the long ones in a
    second graph over just those requests (pow2 count, picked rows) at their own depth. ``nreq`` is charged once more
    for the second launch. ``long_index`` empty = one graph (today's commit)."""
    dmax = _pow2(max(lens))
    best = (nreq * dmax, dmax, [])
    for d in (1, 2, 4):
        if d >= dmax:
            break
        longs = [i for i, n in enumerate(lens) if n > d]
        cost = nreq * d + (_pow2(len(longs)) * dmax + nreq if longs else 0)
        if cost < best[0]:
            best = (cost, d, longs)
    return best[1], best[2]


def pick_rows_graph(qkvz, reqsel4, reqsel5, d_hi, d_lo, k_hi, k_lo, g_hi, g_lo, nsub: int, nreq: int, width: int):
    """The W-row blocks of ``nsub`` requests of a ``nreq``-request forest, out of the verify rows and the delta scratch:
    exact one-hot masked sums over the REQUEST axis in the tensors' OWN fp16 (``reqsel4 [m, B, 1, 1]`` /
    ``reqsel5 [m, B, 1, 1, 1]``, 0/1; one nonzero term per output, so the values come back bit-exact). There is no
    dtype conversion, so every output keeps the STANDARD arrangement. The first form picked in fp32 and cast back,
    and its FP32_TO_DL16 rows met the STANDARD conv rows in the commit's x_ext cat. The card refused that: "writers
    of buf31 store mixed element arrangements ['FP32_TO_DL16', 'STANDARD']" (s1_split, 2026-11-27); launch_cutter
    reproduced and fixed it the same way."""
    n = nreq * width

    def pick(x):  # [N, HV, D] -> [m * W, HV, D]
        xb = x[:n].reshape(1, nreq, width, x.shape[1], x.shape[2])
        return (reqsel5.to(x.dtype) * xb).sum(1).reshape(nsub * width, x.shape[1], x.shape[2])

    qb = qkvz[:n].reshape(1, nreq, width, qkvz.shape[1])
    qsub = (reqsel4.to(qkvz.dtype) * qb).sum(1).reshape(nsub * width, qkvz.shape[1])
    return qsub, pick(d_hi), pick(d_lo), pick(k_hi), pick(k_lo), pick(g_hi), pick(g_lo)


def commit_subset_graph(qkvz, reqsel4, reqsel5, pathsel, lastsel, convsel, d_hi, d_lo, k_hi, k_lo, g_hi, g_lo, eye_v,
                        roots, nsub: int, nreq: int, width: int, depth: int, hk: int, hv: int, dk: int, dv: int):
    """ONE graph: :func:`pick_rows_graph` (fp16 one-hot picks), then ``gdn_tree_delta.tree_delta_commit_graph``
    unchanged on the picked rows. Same outputs as committing those requests in the forest graph (bit-equal)."""
    from sglang_spyre_backend import gdn_tree_delta as gtd

    qsub, *scr = pick_rows_graph(qkvz, reqsel4, reqsel5, d_hi, d_lo, k_hi, k_lo, g_hi, g_lo, nsub, nreq, width)
    return gtd.tree_delta_commit_graph(qsub, pathsel, lastsel, convsel, *scr, eye_v, roots, nsub, depth, hk, hv, dk, dv)


_SUBSET_FNS: dict = {}


def _subset_fn(device, tag):
    if device.type == "cpu":
        return commit_subset_graph
    if os.environ.get(CSUBH_OPT_IN_ENV, "0") != "1":
        raise RuntimeError(f"forest:{tag}: the picked-subset commit (csubH*) is banned on device (wrong numerics on "
                           f"the card, 2026-12-16); keep {SPLIT_COMMIT_ENV}=0, or set {CSUBH_OPT_IN_ENV}=1 to opt in")
    fn = _SUBSET_FNS.get(tag)
    if fn is None:
        from sglang_spyre_backend import spyre_selftest
        from sglang_spyre_backend.gdn_tree_levels import unique_code

        def make(seed, fx=False):
            t = tag if not seed else f"{tag}_s{seed}"
            return torch.compile(unique_code(commit_subset_graph, t), dynamic=False, fullgraph=True,
                                 options={"fx_graph_cache": bool(fx)})

        fn = _SUBSET_FNS[tag] = spyre_selftest.compile_verified(commit_subset_graph, "forest:" + tag, make)
    return fn


def commit_subset(dp, reqs, steps):
    """``[(conv, hi, lo)]`` for requests ``reqs`` (forest indices) of DeltaPending ``dp`` at rows ``steps``, in one
    graph over just those requests (:func:`commit_subset_graph`; pow2 padded with copies of the first: their outputs
    are dropped)."""
    from sglang_spyre_backend import gdn_tree_delta as gtd

    plan, store = dp.plan, dp.store
    w = plan.width
    m = _pow2(len(reqs))
    pr = list(reqs) + [reqs[0]] * (m - len(reqs))
    ps = list(steps) + [steps[0]] * (m - len(steps))
    dt = plan.lagsel.dtype
    sub = gtd.make_delta_plan([plan.parents[r] for r in pr], w, dt)
    cp = gtd.make_commit_plan(sub, ps, dt)
    rs = torch.zeros(m, plan.nreq)
    for k, r in enumerate(pr):
        rs[k, r] = 1
    dev = store.device
    sel4 = rs.reshape(m, plan.nreq, 1, 1).to(dp.qkvz.dtype).to(dev)
    sel5 = rs.reshape(m, plan.nreq, 1, 1, 1).to(dp.scratch[0].dtype).to(dev)
    consts = [t.to(dev) for t in (cp.pathsel, cp.lastsel, cp.convsel)]
    p, tensors = dp.params
    flat = [t for r in pr for t in dp.roots[r]]
    tag = f"csubH{m}of{plan.nreq}x{w}d{cp.depth}"  # H: the fp16-pick form (never the refused fp32 csub* plans)
    outs = _subset_fn(dev, tag)(dp.qkvz, sel4, sel5, *consts, *dp.scratch, tensors[7], flat, m, plan.nreq, w,
                                cp.depth, p.num_k_heads, p.num_v_heads, p.head_k_dim, p.head_v_dim)
    return [tuple(outs[3 * k: 3 * k + 3]) for k in range(len(reqs))]


def split_commit(dp, reqs, steps):
    """``DeltaPending.commit_rows`` with a per-request depth split (:func:`commit_choice`): the forest graph commits
    the short paths at their small depth bucket, and :func:`commit_subset` commits the long paths. Bit-equal to
    ``commit_rows`` (same state-update math, exact one-hot row picks). Off by default (one graph); opt in with
    ``SPYRE_DFLASH_FOREST_SPLIT_COMMIT=1`` (on device it also needs ``SPYRE_DFLASH_FOREST_ALLOW_CSUBH=1``)."""
    if os.environ.get(SPLIT_COMMIT_ENV, "0") != "1" or not reqs:
        return dp.commit_rows(reqs, steps)
    plan = dp.plan
    lens = [len(plan.path(r, s)) for r, s in zip(reqs, steps)]
    d, longs = commit_choice(lens, plan.nreq)
    if not longs:
        SPLIT_STATS["single"] += 1
        return dp.commit_rows(reqs, steps)
    short = [k for k in range(len(reqs)) if k not in set(longs)]
    out = dp.commit_rows([reqs[k] for k in short], [steps[k] for k in short]) if short else list(dp.roots)
    out = list(out)
    for k, st in zip(longs, commit_subset(dp, [reqs[k] for k in longs], [steps[k] for k in longs])):
        out[reqs[k]] = st
    SPLIT_STATS["split"] += 1
    SPLIT_STATS["units_saved"] += plan.nreq * _pow2(max(lens)) - (plan.nreq * d + _pow2(len(longs)) * _pow2(max(lens)))
    return out


# ---------------------------------------------------------------------------------------------------------------
# the worker
# ---------------------------------------------------------------------------------------------------------------


class VerifyArgmax:
    """``SPYRE_DFLASH_FOREST_DEVICE_ARGMAX=1``: the verify's greedy ids without the full-logits D2H.

    The target's logits processor head (``DeviceLMHead``) normally builds the ``[B·n, world·shard]`` logits on
    the card and copies them to the host: ~65 MB fp16 per round at B16 TP4. Inside the forest's verify call, this
    object stands in for the logits entry (``lp._get_logits``). It projects the verify rows with
    ``eagle_harness_port.head_greedy_stats``, the DeviceLMHead matmul plus per-64-column chunk stats (amax, first
    offset), all-gathered across ranks in the graph. That runs over the device rows in 16-row pieces, one compiled
    graph launched ``ceil(rows / 16)`` times. Only the stats come to the host (~2 MB at B16 TP4).
    ``combine_rank_stats`` then gives ``torch.max``'s first id. There is no device topk, gather or argmax.

    Upstream's own deferred-verify hook carries the ids: the worker's ``_target_logits_processor``
    (``is_deferred_shard`` / ``deferred_argmax``), whose ``target_predict`` reaches ``_accept_block``.
    ``next_token_logits`` is only a ``[rows, 1]`` placeholder. Rounds that need real logits (logprobs, grammar,
    sampling: upstream's ``_can_skip_verify_logits``), and heads it cannot serve (logit scale, soft cap, a
    non-device head), keep the logits path."""

    def __init__(self, lp, head):
        from sglang_spyre_backend import eagle_harness_port as port

        self.lp, self.head = lp, head
        self.greedy = port.DeviceGreedyStats(head)  # the compiled head_greedy_stats and the per-rank valid width
        self.port = port
        self.ids = None
        self.original = None
        self.gather = None  # TP > 1: the worker's TP cpu-group all-gather (list of every rank's tensor)
        self.stats = dict(rounds=0, fallback=0, stats_bytes=0, logits_bytes_avoided=0, pieces=0, checked=0, mismatch=0)

    # -- the logits entry, installed only around the verify ----------------------------------------------------
    def get_logits(self, hidden_states, lm_head, logits_metadata, embedding_bias=None, use_logits_buffer=True):
        head, lp = self.head, self.lp
        if (lm_head is not head.lm_head or lp.logit_scale is not None or lp.final_logit_softcapping
                or not head._eligible(hidden_states, embedding_bias)):
            self.stats["fallback"] += 1
            return self.original(hidden_states, lm_head, logits_metadata, embedding_bias, use_logits_buffer)
        self.ids = self.argmax(hidden_states)
        if os.environ.get(ARGMAX_CHECK_ENV, "0") == "1":  # tests: the logits path's ids for the same rows
            logits = self.original(hidden_states, lm_head, logits_metadata, embedding_bias, use_logits_buffer)
            org = int(getattr(lm_head, "org_vocab_size", logits.shape[-1]))
            ref = logits[:, :org].float().max(dim=-1)[1].long().to("cpu")
            self.stats["checked"] += int(ref.numel())
            self.stats["mismatch"] += int((ref != self.ids).sum())
        return torch.zeros(int(hidden_states.shape[0]), 1, dtype=torch.float16)

    def argmax(self, hidden_states) -> torch.Tensor:
        form = os.environ.get(ARGMAX_FORM_ENV, "local")
        if form == "pieces":
            return self._argmax_pieces(hidden_states)
        if form != "local":
            raise ValueError(f"{ARGMAX_FORM_ENV}={form}: 'local' or 'pieces'")
        return self._argmax_local(hidden_states)

    # -- "local" (default, 2026-11-26): two graphs, the card-proven forms ---------------------------------------
    def _local_graphs(self):
        """``(logits_fn, argmax_fn, consts)``: the DeviceLMHead matmul in its TP1 form (this rank's shard, no collective;
        the logits graph the card probe ran) and ``stf_resident.argmax_local`` (R2: card-exact at 16 and 256 rows) on its
        output, with every constant a graph input. Two graphs, because one graph that mixes the matmul's STANDARD-EA
        output with the staggered-EA masks in a pointwise op does not lower on torch-spyre (the ``pieces`` form:
        "Multi-arg pointwise with mixed EA", 2026-11-24 and -26)."""
        if getattr(self, "_local", None) is not None:
            return self._local
        from sglang_spyre_backend import stf_resident as S
        from sglang_spyre_backend.custom_ops import weight_placement as wp
        from sglang_spyre_backend.custom_ops.utils import convert

        head, g = self.head, self.greedy
        w = head.lm_head.padded_weight_t
        vp = int(w.shape[-1])
        if vp % 64:
            raise ValueError(f"forest device argmax: padded shard width {vp} is not whole 64-column chunks")
        c = vp // 64
        cols = torch.arange(vp)
        valid = g.valid(g.rank)
        consts = [(cols < valid).to(torch.float16).reshape(1, c, 64),  # keep3
                  torch.full((1, 1, 64), S.NEG, dtype=torch.float16),  # neg3 (exact in DL16)
                  torch.arange(c, dtype=torch.float16).reshape(1, c, 1),  # iota_c3 (chunk ids < 1024: exact)
                  torch.arange(64, dtype=torch.float16).reshape(1, 64)]  # iota64 (stf_resident.vocab_consts' [1, 64])
        e4 = torch.zeros(4, 64, dtype=torch.float16)
        e4[torch.arange(4), torch.arange(4)] = 1
        consts.append(e4)
        on_card = head.device.type == "spyre"
        if on_card:
            consts = [convert(t, device=head.device) for t in consts]

        def logits_body(x, w, *scale):
            return wp._head_logits(x, w, None, 1, *scale)

        def argmax_body(logits, keep3, neg3, iota_c3, iota64, e4):
            return S.argmax_local(logits, keep3, neg3, iota_c3, iota64, e4)

        if on_card:
            from sglang_spyre_backend import spyre_selftest
            from sglang_spyre_backend.gdn_tree_levels import unique_code

            def maker(fn, tag):
                def make(seed, fx=False):
                    t = tag if not seed else f"{tag}_s{seed}"
                    return torch.compile(unique_code(fn, t), dynamic=False, fullgraph=True,
                                         options={"fx_graph_cache": bool(fx)})
                return make

            logits_fn = spyre_selftest.compile_verified(logits_body, "forest:head_logits_tp1",
                                                        maker(logits_body, "forest_head_logits_tp1"))
            argmax_fn = spyre_selftest.compile_verified(argmax_body, "forest:argmax_local",
                                                        maker(argmax_body, "forest_argmax_local"))
        else:
            logits_fn, argmax_fn = logits_body, argmax_body
        self._local = (logits_fn, argmax_fn, consts)
        return self._local

    def _argmax_local(self, hidden_states) -> torch.Tensor:
        from sglang_spyre_backend.custom_ops.utils import convert

        head, g = self.head, self.greedy
        logits_fn, argmax_fn, consts = self._local_graphs()
        x, rows = head._rows_on_device(hidden_states)
        scale = head._fp8_scale() if hasattr(head, "_fp8_scale") else ()
        logits = logits_fn(x, head.lm_head.padded_weight_t, *scale)  # [Rb, Vs_pad] this rank's shard, on the card
        packed = argmax_fn(logits, *consts)  # [Rb, 64]: (value, chunk, offset) in lanes 0..2
        host = convert(packed, device="cpu")[:rows].float()
        self.stats["pieces"] += 1
        self.stats["stats_bytes"] += int(host.numel()) * 2 * head.world  # fp16 on the wire, every rank
        val = host[:, 0]
        local = (host[:, 1] * 64 + host[:, 2]).round().long()
        if g.valid(g.rank) <= 0:
            val = torch.full_like(val, float("-inf"))
        world = head.world
        if world > 1:
            if self.gather is None:
                raise RuntimeError("forest device argmax at TP > 1 needs the TP cpu-group gather")
            parts = self.gather(torch.stack([val, local.double()], dim=0).double())
            vals = torch.stack([p[0] for p in parts])  # [world, rows]
            locs = torch.stack([p[1] for p in parts]).long()
            best = vals.argmax(dim=0)  # first (lowest) rank on ties: torch.max's first id over the gathered row
            ids = best * head.shard + locs.gather(0, best[None])[0]
        else:
            ids = local
        self.stats["rounds"] += 1
        self.stats["logits_bytes_avoided"] += rows * world * head.shard * 2
        return ids.long()

    # -- "pieces" (the 2026-11-24 form; does not lower on the card: one graph mixes EA) --------------------------
    def _argmax_pieces(self, hidden_states) -> torch.Tensor:
        from sglang_spyre_backend.custom_ops.utils import convert

        head, g, port = self.head, self.greedy, self.port
        x, rows = head._rows_on_device(hidden_states)
        scale = head._fp8_scale() if hasattr(head, "_fp8_scale") else ()
        valid = g.valid(g.rank)
        ids = []
        for s in range(0, rows, ARGMAX_PIECE_ROWS):
            part = x[s: s + ARGMAX_PIECE_ROWS]
            out = g._fn(part, head.lm_head.padded_weight_t, head.coord, head.world, valid, *scale)
            host = convert(out, device="cpu")
            real = min(ARGMAX_PIECE_ROWS, rows - s)
            ids.append(port.combine_rank_stats(host, head.world, real, head.shard, g.valid))
            self.stats["pieces"] += 1
            self.stats["stats_bytes"] += host.numel() * host.element_size()
        self.stats["rounds"] += 1
        self.stats["logits_bytes_avoided"] += rows * head.world * head.shard * 2
        return torch.cat(ids).long()

    # -- upstream's deferred-verify contract (worker._target_logits_processor) --------------------------------
    def is_deferred_shard(self, logits) -> bool:
        return self.ids is not None and logits is not None and logits.dim() == 2 and logits.shape[-1] == 1

    def deferred_argmax(self, logits) -> torch.Tensor:
        ids, self.ids = self.ids, None
        return ids

    def finish_deferred_gather(self, logits):
        raise RuntimeError("forest device argmax: this verify needed real logits (it should have kept the path)")

    def materialize_deferred_logits(self, logits_output):  # SGLang 1.0.1's name for the finishing gather
        return self.finish_deferred_gather(logits_output.next_token_logits)

    # -- SGLang 1.0.1: the worker reads a deferred shard from next_token_logits_layout (kind "vocab") ------------
    def install_layout(self) -> None:
        """Around the verify only: the model's processor tags the ``[rows, 1]`` placeholder as a deferred vocab
        shard (its own ``is_deferred_shard`` / ``_deferred_vocab_layout``), so DFlashWorkerV2's verify reads the ids
        through :meth:`deferred_argmax` instead of the placeholder logits. 0.5.x asked this object directly."""
        from sglang.srt.layers.logits_layout import LogitsLayout

        lp = self.lp
        if getattr(lp, "sharded_verify", False):  # upstream's own shard path skips _get_logits: no ids here
            raise RuntimeError("forest device argmax: the target's logits processor runs sharded_verify")
        lp.is_deferred_shard = self.is_deferred_shard
        lp._deferred_vocab_layout = lambda logits: LogitsLayout(kind="vocab", group="tp",
                                                                valid_vocab_size=getattr(lp, "valid_vocab_size", None))

    def uninstall_layout(self) -> None:
        for name in ("is_deferred_shard", "_deferred_vocab_layout"):
            self.lp.__dict__.pop(name, None)


def verify_argmax_for(model) -> Optional[VerifyArgmax]:
    """The :class:`VerifyArgmax` of ``model``'s DeviceLMHead (``SPYRE_DEVICE_LM_HEAD=1``), or None."""
    lp = getattr(model, "logits_processor", None)
    head = getattr(lp, "_spyre_device_head", None)
    if head is None:
        return None
    va = getattr(lp, "_spyre_forest_argmax", None)
    if va is None:
        va = lp._spyre_forest_argmax = VerifyArgmax(lp, head)
    return va


class _ForestDraftRunner:
    """``draft_model_runner`` stand-in: one split-drafting round per decode step. It leaves the tree's node tokens
    1..n-1 in ``_draft_sampler.out``, so upstream's ``draft_tokens`` row becomes ``[anchor, nodes...]``."""

    def __init__(self, worker):
        self.worker = worker
        self.attn_backend = None

    @property
    def runner_ids(self):  # SGLang 1.0.1 (0.5.x: kv_index_translator)
        return self.worker.target_worker.model_runner.runner_ids

    def forward(self, forward_batch):
        w = self.worker
        bs, B = int(forward_batch.batch_size), int(w.block_size)
        ids = forward_batch.input_ids.reshape(bs, B).to("cpu")
        prefix = forward_batch.positions.reshape(bs, B)[:, 0].to("cpu").long()
        tokens = w._forest_draft([int(x) for x in ids[:, 0]], prefix, forward_batch.input_embeds)
        w._draft_sampler.out = tokens[:, 1:].reshape(-1).to(torch.int64).to(w.device)
        return SimpleNamespace(logits_output=None, can_run_graph=True)


def forest_worker_cls(base):
    """The B >= 1 forest worker over ``base`` (``SpyreDFlashWorker``); dflash_worker's hook calls this."""
    from sglang.srt.runtime_context import get_parallel
    from sglang.srt.speculative import dflash_worker_v2 as up

    install_gdn_forest()

    class SpyreDFlashForestWorker(base):
        """``SpyreDFlashWorker`` for any batch: split drafting, adaptive trees, tree verify (module docstring)."""

        def __init__(self, server_args, gpu_id, nccl_port, target_worker):
            super().__init__(server_args, gpu_id, nccl_port, target_worker)
            _BUCKET[0] = int(getattr(server_args, "max_running_requests", 0) or 0)
            self.n_nodes = int(os.environ.get(NODES_ENV, str(self.block_size)))
            if self.n_nodes != self.block_size:
                raise ValueError(f"forest: {self.n_nodes} tree nodes must fill the block's {self.block_size} verify rows")
            self.k_use = int(os.environ.get(K_USE_ENV, "4"))
            self._shape_policy = ShapePolicy(self.k_use) if os.environ.get(SHAPE_POLICY_ENV, "0") == "1" else None
            self.tree_n = 0  # the bs1 E2 round (SPYRE_DFLASH_TREE) is the base's; the forest runs upstream's body
            self.draft_model_runner = _ForestDraftRunner(self)
            self._hist = {}  # rid -> host fp32 [m, taps * H]: every committed tap row of the request
            self._pend = {}  # rid -> rows committed since the drafter last saw the request
            self._slots = None  # per rank: the drafter slot list (rid, or None = a dead slot); same on every rank
            self._forest = None  # this round's trees (tokens, parents, depth)
            self._paths = None
            self._cur_batch = None
            self._timing = []
            self.id_log = []  # SPYRE_DFLASH_ID_LOG rounds (tests / debugging)
            self._seen = {}  # rid -> last round the request was in a batch
            self.forest_stats = dict(rounds=0, reseats=0, moves=0, accepted=0, requests=0)
            if get_parallel().tp_rank == 0:
                logger.info("Spyre DFLASH forest: adaptive %d-node trees (K %d), split drafting over TP %d",
                            self.n_nodes, self.k_use, get_parallel().tp_size)

        # -- collectives -------------------------------------------------------------------------------------

        def _gathers(self):
            world = get_parallel().tp_size
            if world == 1:
                return None, None
            group = get_parallel().tp_group.cpu_group

            def gather(t):
                parts = [torch.empty_like(t) for _ in range(world)]
                torch.distributed.all_gather(parts, t.contiguous(), group=group)
                return parts

            return gather, gather

        # -- step ----------------------------------------------------------------------------------------------

        def _sync_selftest_freeze(self):
            """``SPYRE_GRAPH_SELFTEST_FREEZE_FILE``: the bench creates that file for its timed waves. Every rank reads it
            here, at the round start, and the ranks agree by a MAX all-reduce on the TP cpu group, so all of them
            freeze or unfreeze the self-test re-checks (spyre_selftest.freeze) at the same call boundary."""
            path = os.environ.get(FREEZE_FILE_ENV)
            if not path:
                return
            group = get_parallel().tp_group.cpu_group if get_parallel().tp_size > 1 else None
            on = agreed_freeze(path, group)
            from sglang_spyre_backend import spyre_selftest

            if hasattr(spyre_selftest, "freeze") and on != getattr(self, "_frozen", False):
                spyre_selftest.freeze(on)
                self._frozen = on
                if get_parallel().tp_rank == 0:
                    logger.warning("Spyre DFLASH forest: self-test re-checks %s", "FROZEN (timed wave)" if on else "on")

        def forward_batch_generation(self, batch, on_publish=None, pp_proxy_tensors=None):
            self._cur_batch = batch
            self._sync_selftest_freeze()
            extend = batch.forward_mode.is_extend() or batch.is_extend_in_batch
            if extend or batch.forward_mode.is_idle():
                shadow_flush("access")  # a prefill / idle step never runs on a held commit
                return super().forward_batch_generation(batch, on_publish=on_publish, pp_proxy_tensors=pp_proxy_tensors)
            worker = self
            original = up.DFlashVerifyInput

            def tree_verify_input(*, draft_token, positions, draft_token_num, custom_mask=None,
                                  capture_hidden_mode=None, **kw):
                f = worker._forest
                bs = f["tokens"].shape[0]
                prefix = positions.reshape(bs, draft_token_num)[:, :1]
                pos = (prefix + f["depth"].to(positions.device, positions.dtype)).reshape(-1)
                mask = f["mask"].reshape(-1).to(draft_token.device)
                vi = original(draft_token=draft_token, positions=pos, draft_token_num=draft_token_num,
                              custom_mask=mask, capture_hidden_mode=capture_hidden_mode, **kw)
                vi.spyre_tree_parents = f["parents"]
                vi.retrieve_next_token, vi.retrieve_next_sibling = (t.to(draft_token.device) for t in f["retrieve"])
                return vi

            up.DFlashVerifyInput = tree_verify_input
            va = self._verify_argmax(batch)
            if va is not None:
                va.original, va.ids = va.lp._get_logits, None
                va.lp._get_logits = va.get_logits
                va.install_layout()
                self._target_logits_processor = va
            try:
                # SPYRE_DFLASH_TORCH_PROF window (delta_lander 2026-11-26): profiling.dflash_round counts forest rounds
                from sglang_spyre_backend import profiling as _prof

                parent = super().forward_batch_generation
                return _prof.dflash_round(
                    self, lambda: parent(batch, on_publish=on_publish, pp_proxy_tensors=pp_proxy_tensors))
            finally:
                up.DFlashVerifyInput = original
                if va is not None:
                    va.lp._get_logits = va.original
                    va.uninstall_layout()
                    va.ids = None
                    self._target_logits_processor = None

        def _verify_argmax(self, batch):
            """The device-argmax verify (:class:`VerifyArgmax`) for this round, or None (flag off, no device
            head, or the round needs real logits)."""
            if os.environ.get(DEVICE_ARGMAX_ENV, "0") != "1":
                return None
            self._selector_sample = None
            # SGLang 1.0.1 decides on the bound VerifyStep, which reads only its ``batch`` (0.5.x: batch, info).
            if not self._can_skip_verify_logits(SimpleNamespace(batch=batch)):
                return None
            va = verify_argmax_for(self.target_worker.model_runner.model)
            if va is not None:
                va.gather = self._gathers()[0]
            if va is None and not getattr(self, "_warned_no_head", False):
                self._warned_no_head = True
                logger.warning("Spyre DFLASH forest: %s=1 but no DeviceLMHead (SPYRE_DEVICE_LM_HEAD=1): "
                               "the verify keeps the full logits", DEVICE_ARGMAX_ENV)
            return va

        # -- draft ---------------------------------------------------------------------------------------------

        def _build_drafter(self):
            """The base drafter, then its host token table as upstream's replicated draft-block embedding
            (``_full_embed_gpu``): upstream's body otherwise embeds ``[bonus, mask x 7]`` with the target's
            vocabulary-parallel embedding, an eager collective on the card outside the model forward that the E2
            worker never makes. The table is the drafter's own (``_load_host_embed``): no second copy."""
            super()._build_drafter()
            d = self._drafter
            if getattr(d, "embed", None) is None and hasattr(self, "_load_host_embed") and \
                    os.environ.get("SPYRE_DFLASH_FOREST_HOST_EMBED", "1") == "1":
                self._load_host_embed()
            if getattr(d, "embed", None) is not None:
                self._full_embed_gpu = d.embed

        def _seat(self, local: List[Optional[str]]) -> None:
            """Re-seat this rank's drafter on its slot list ``local`` (rids, None = dead), after a join: reset at
            W = len(local) + append each live request's whole history, one shared cursor. A dead slot gets one
            real context row (a live request's first) so its block rows stay finite; its drafts are dropped."""
            d = self._drafter
            live = [r for r in local if r is not None]
            if live:
                SEAT_WIDTHS.add(len(local))
                filler = self._hist[live[0]][:1]
                d.reset(len(local), self._max_rows())
                d.append([self._hist[r] if r is not None else filler for r in local])
            for r in live:
                self._pend.pop(r, None)
            self.forest_stats["reseats"] += 1

        def _forest_draft(self, anchors, prefix, embeds) -> torch.Tensor:
            par = get_parallel()
            rank, world = par.tp_rank, par.tp_size
            rids = [r.rid for r in self._cur_batch.reqs]
            self._forget_finished(rids)
            if self._slots is None:
                self._slots = [[] for _ in range(world)]
            # fixed drafter W (cap slots per rank) once B > 1; a lone request keeps W = 1 (the B=1 gate's graphs)
            cap = -(-_BUCKET[0] // world) if _BUCKET[0] > 1 and len(rids) > 1 and \
                os.environ.get(FIXED_W_ENV, "1") == "1" else None
            self._slots, changed, slot_rows = assign_slots(self._slots, rids, cap)
            mine = self._slots[rank]
            if rank in changed:
                self._seat(list(mine))
            d = self._drafter
            if getattr(d, "embed", None) is None and hasattr(self, "_load_host_embed") and \
                    os.environ.get("SPYRE_DFLASH_FOREST_HOST_EMBED", "1") == "1":
                self._load_host_embed()  # the block rows from the host table (dflash_porter's E2 form)
            if getattr(d, "embed", None) is not None:
                embeds = None
            pending = [None if r is None else self._pend.pop(r, None) for r in mine]
            for w, r in enumerate(mine):
                if r is None:
                    continue
                b = slot_rows[rank][w]
                have = d.n[w] + (0 if pending[w] is None else int(pending[w].shape[0]))
                if have != int(prefix[b]):
                    raise RuntimeError(f"forest: request {r} drafter holds {have} rows, the block starts at "
                                       f"{int(prefix[b])}")
            t0 = time.perf_counter()
            gf, gi = self._gathers()
            # commit shadow: the held GDN commits launch right after the head's D2H (the host's draft tail runs under
            # them); "late" counts rounds where the hook did not fire (then they launch here, before the verify)
            d._after_head_d2h = (lambda: shadow_flush("hook")) if shadow_enabled() else None
            tokens, parents, depth = split_draft(
                d, rank, world, anchors, pending, embeds, n=self.n_nodes,
                k_use=self._shape_policy.choose() if self._shape_policy is not None else self.k_use, slot_rows=slot_rows,
                gather_float=gf, gather_int=gi, ctx=dict(rids=rids, prefix=prefix), timing=self._timing,
                rows_bucket=request_bucket(len(rids)))
            if shadow_pending():
                shadow_flush("late")
            if shadow_enabled() and rank == 0 and self.forest_stats["rounds"] % 100 == 1:
                logger.warning("Spyre DFLASH forest: commit shadow %s", dict(SHADOW_STATS))
            check_parent_first(parents)
            if [int(x) for x in tokens[:, 0]] != [int(a) for a in anchors]:
                raise RuntimeError("forest: tree roots differ from the anchors")
            nxt, sib = retrieve_tables(parents)
            self._forest = dict(tokens=tokens, parents=parents, depth=depth, mask=tree_mask(parents),
                                retrieve=(nxt, sib))
            self._draft_ms = 1e3 * (time.perf_counter() - t0)
            return tokens

        # -- accept, KV compaction, GDN commit ---------------------------------------------------------------

        def _accept_block(self, *, candidates, next_token_logits, sampling_info, draft_input, prefix_lens, bs,
                          target_predict, cutoff_verify_lens=None, sparse_support=None):
            # SGLang 1.0.1: a planned verify cutoff (SGLANG_RAGGED_VERIFY_MODE) and the sparse verify are off here
            if cutoff_verify_lens is not None or sparse_support is not None:
                raise NotImplementedError("Spyre DFLASH forest: ragged / sparse verify is not supported")
            f = self._forest
            n = self.n_nodes
            if target_predict is None:
                target_predict = next_token_logits.to("cpu").float().argmax(dim=-1)
            target = target_predict.reshape(bs, n).to("cpu")
            paths, accept, bonus = tree_accept(f["tokens"], f["parents"], target)
            out_tokens, commit_lens = commit_tokens(f["tokens"], paths, bonus, int(self.block_size))
            self._paths = paths
            if next_token_logits is not None and next_token_logits.dim() == 2 and next_token_logits.shape[0] == bs * n \
                    and next_token_logits.shape[-1] > 1:
                # Upstream's logprobs (compute_spec_logprobs, chain_stride = block) read logits row b*n + j for committed
                # token j: put the accepted path's rows there (row b*n + j <- node path[j]; the bonus is the last node's).
                perm = torch.arange(bs * n)
                for b, path in enumerate(paths):
                    for j, node in enumerate(path):
                        perm[b * n + j] = b * n + node
                if not torch.equal(perm, torch.arange(bs * n)):
                    idx = perm.to(next_token_logits.device)
                    next_token_logits.copy_(next_token_logits.index_select(0, idx))
            if os.environ.get(ID_LOG_ENV):
                pre = prefix_lens.to("cpu").tolist()
                self._id_rec = [dict(prefix=int(pre[b]), tokens=[int(x) for x in f["tokens"][b]],
                                     parents=list(f["parents"][b]), depth=[int(x) for x in f["depth"][b]],
                                     target=[int(x) for x in target[b]], path=list(paths[b]),
                                     out=[int(x) for x in out_tokens[b, : int(commit_lens[b])]]) for b in range(bs)]
            self._move_kv(prefix_lens, paths, bs)
            st = self.forest_stats
            st["rounds"] += 1
            st["requests"] += bs
            st["accepted"] += int(accept.sum())
            if self._shape_policy is not None:
                self._shape_policy.observe(int(accept.sum()), bs)
                st["shape_policy"] = self._shape_policy.stats()
            dev = self.device
            from sglang.srt.sampling.verify_accept import BlockAccept

            # SGLang 1.0.1's accept record (0.5.x: the tuple accept, commit, bonus, out, new_seq_lens)
            commit_lens = commit_lens.to(dev)
            return BlockAccept(num_correct_drafts=accept.to(dev), bonus_tokens=bonus.to(dev), accept_lens=commit_lens,
                               tokens=out_tokens.to(dev), new_seq_lens=prefix_lens + commit_lens.to(prefix_lens.dtype))

        def _move_kv(self, prefix_lens, paths, bs):
            mr = self.model_runner
            req_to_token = mr.req_to_token_pool.req_to_token
            rpi = self._cur_batch.req_pool_indices.to("cpu").long()
            prefix = prefix_lens.to("cpu").long()
            n = self.n_nodes
            cols = prefix[:, None] + torch.arange(n)[None]
            cache_loc = req_to_token.to("cpu")[rpi[:, None], cols].long() if req_to_token.device.type != "cpu" \
                else req_to_token[rpi[:, None], cols].long()
            src, dst = kv_moves(cache_loc, paths)
            if src.numel() == 0:
                return
            self.forest_stats["moves"] += int(src.numel())
            pool = mr.token_to_kv_pool
            pool = getattr(pool, "full_kv_pool", pool)
            backend = getattr(pool, "spyre_attention_backend", None)
            if backend is None:
                pool.move_kv_cache(dst.to(self.device), src.to(self.device))
                return
            from sglang_spyre_backend import memory_pool as mp

            s, t = mp.pad_move(dst, src, move_width(bs, n))
            backend.move_kv(s, t)

        def _update_target_mamba_state_after_verify(self, *, batch, seq_lens_pre_verify, seq_lens_post_verify,
                                                    commit_lens):
            # The accepted NODE's state, not commit_lens - 1 (a chain): upstream subtracts 1 from what it gets.
            last = torch.tensor([p[-1] + 1 for p in self._paths], dtype=commit_lens.dtype).to(commit_lens.device)
            return super()._update_target_mamba_state_after_verify(
                batch=batch, seq_lens_pre_verify=seq_lens_pre_verify, seq_lens_post_verify=seq_lens_post_verify,
                commit_lens=last)

        # -- the drafter's context rows ----------------------------------------------------------------------

        def _append_target_hidden_to_draft_kv_by_loc(self, *, target_hidden, cache_loc, positions,
                                                     cache_loc_2d=None, commit_lens=None, extend_lens=None,
                                                     swa_cache_loc=None, projected=False, corrector_locs=None):
            if projected:  # SGLang 1.0.1: only the aux graph runner (never built here) pre-projects
                raise NotImplementedError("Spyre DFLASH forest: pre-projected target taps are not supported")
            if target_hidden is None or target_hidden.numel() == 0:
                return
            if self._drafter is None:
                self._build_drafter()
            hidden = target_hidden.to("cpu").float()
            reqs = self._cur_batch.reqs
            if extend_lens is not None:  # prefill (or a chunk of it), several requests
                lens = [int(x) for x in extend_lens.to("cpu").tolist()]
                pos = positions.to("cpu")
                off = 0
                for r, m in zip(reqs, lens):
                    rows = hidden[off: off + m].clone()
                    first = int(pos[off]) if m else 0
                    off += m
                    if first == 0 or r.rid not in self._hist:
                        if first != 0:
                            raise RuntimeError(f"forest: request {r.rid} chunk at {first} without its prefix")
                        self._hist[r.rid] = rows
                    else:
                        if self._hist[r.rid].shape[0] != first:
                            raise RuntimeError(f"forest: request {r.rid} chunk at {first}, history "
                                               f"{self._hist[r.rid].shape[0]}")
                        self._hist[r.rid] = torch.cat([self._hist[r.rid], rows])
                    self._pend.pop(r.rid, None)
                for r in reqs:
                    self._seen[r.rid] = self.forest_stats["rounds"]
                return
            bs = len(reqs)
            h = hidden.view(bs, int(self.block_size), -1)
            for b, r in enumerate(reqs):
                rows = h[b, torch.tensor(self._paths[b])].clone()
                self._hist[r.rid] = torch.cat([self._hist[r.rid], rows])
                p = self._pend.get(r.rid)
                self._pend[r.rid] = rows if p is None else torch.cat([p, rows])

        def _forget_finished(self, rids):
            """Drop the history of requests absent from decode for 256 rounds (finished; a chunked prefill
            in flight is never that old)."""
            now = self.forest_stats["rounds"]
            for rid in rids:
                self._seen[rid] = now
            for rid in [k for k, t in self._seen.items() if now - t > 256]:
                self._seen.pop(rid, None)
                self._hist.pop(rid, None)
                self._pend.pop(rid, None)

        def _log_round(self, result, ms):
            super()._log_round(result, ms)
            rec = getattr(self, "_id_rec", None)
            if rec is not None:  # SPYRE_DFLASH_ID_LOG: per request the tree, the target argmax per node, the path
                self.id_log.append(rec)
                self._id_rec = None
                path = os.environ.get("SPYRE_EAGLE_ROUND_LOG")
                if path and get_parallel().tp_rank == 0 and len(self.id_log) <= int(os.environ.get(ID_LOG_ENV) or 0):
                    import json

                    with open(path, "a") as fh:
                        fh.write(json.dumps(dict(forest_ids=rec)) + "\n")
            if self._timing:
                path = os.environ.get("SPYRE_EAGLE_ROUND_LOG")
                t = self._timing[-1]
                self._timing.clear()
                if path and get_parallel().tp_rank == 0:
                    import json

                    with open(path, "a") as fh:
                        fh.write(json.dumps(dict(forest=True, bs=len(self._cur_batch.reqs),
                                                 **{k: round(v, 3) for k, v in t.items()})) + "\n")

    return SpyreDFlashForestWorker


__all__ = [
    "SHADOW_STATS", "forget_slots", "shadow_enabled", "shadow_flush", "shadow_pending",
    "ShapePolicy", "VerifyArgmax", "agreed_freeze", "commit_choice", "commit_subset", "commit_subset_graph", "pick_rows_graph", "split_commit", "assign_slots", "request_bucket", "check_parent_first", "commit_tokens", "contiguous_slots", "enabled", "forest_worker_cls", "install_gdn_forest", "kv_moves",
    "move_width", "pack_trees", "retrieve_tables", "split_draft", "split_ranges", "tree_accept", "tree_mask",
    "unpack_trees",
]
