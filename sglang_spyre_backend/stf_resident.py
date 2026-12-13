"""STF-R: the shape-static, host-read-free speculative round (design ``eat-spyre/designs/dflash-spyre.md`` §7).

On Spyre the host sets the round time (EAGLE-4 Qwen: device busy ~205 ms of a 340-1000 ms round). STF-R makes a
speculative round a fixed sequence of compiled graphs whose shapes never depend on what was accepted, so the host
only enqueues them; every per-round decision (target argmax, draft == target over the tree, accepted path, bonus
token, KV validity, next positions, next tree tokens, the GDN commit selectors) is computed ON THE CARD by the graphs
below. The host reads results every N rounds (:meth:`StaticRoundProgram.readout`).

Graphs (each a plain function of tensors; one ``torch.compile(fullgraph=True, dynamic=False)`` graph each):

* :func:`argmax_local` / :func:`argmax_combine` -- exact device argmax over a vocab-parallel logits shard: the
  card-proven 64-column chunk stats (``eagle_harness_port.chunk_argmax_stats``), then a second stage over the chunks
  and, at TP > 1, an all-gather of the per-rank winners and a first-lowest-rank combine. A token never exists as an
  integer on the card: it is the exact fp16 triple ``(rank, chunk, offset)`` (all < 1024, exact in DL16's 10-bit
  significand); the host decodes ``id = rank * shard + 64 * chunk + offset`` at readout.
* :func:`topk_local` / :func:`topk_merge` -- the draft lattice's per-position top-K, by K masked argmax passes (no
  ``topk``: its fp16 indices are rounded past 2048), then an exact merge of the W x K per-rank candidates.
* :func:`tree_tokens` -- the static tree's node tokens from the lattice (node = (depth, rank)), root = last bonus.
* :func:`accept_graph` -- greedy tree accept over the STATIC topology: target-at-parent == draft per node,
  inclusive-ancestor mismatch count (one-hot fp16 matmul, small integers), accepted = deepest node with no
  mismatched ancestor (a unique score), its path mask, accepted length and bonus token.
* :func:`embed_onehot` -- token triple -> embedding row by an exact one-hot fp16 matmul over the vocab shard (one
  nonzero term per output), then the TP all-reduce (as spyre-inference's vocab-parallel embedding).
* :func:`segment_commit` -- no-move KV: the round's N KV slots are written at a shared static cursor; the path mask
  becomes their validity (one-hot placement matmul), the position offset advances, and the next round's attention
  mask and RoPE rows come out as exact one-hot picks from a per-segment host-uploaded table.
* :func:`delta_commit_selectors` -- the ``gdn_tree_delta.CommitPlan`` one-hots (pathsel / lastsel / convsel) built on
  the card from the accept outputs, so the GDN commit needs no host either.
* :func:`pick_rows` -- next-draft features of the accepted node (exact one-hot row pick).

Op-form rules (``gdn_device``'s, each a measured device constraint): no topk / gather / index_select / argmax on the
card; no fp32 matmul (the only matmuls are fp16 one-hot picks / placements, exact: one nonzero term, or small-integer
sums < 1024); whole 64-element sticks on every last dim (node axis padded to 64; vocab shard padded to a multiple of
4096 so the chunk axis is whole sticks); per-row values from last-dim ``keepdim`` reductions, row <-> column with the
eye trick; fp16-only graph boundary; slicing only on non-last dims; every write is functional (new tensors) or
shared-index (the same cursor for every request), never mixed with per-request writes.

No sglang / torch_spyre imports at module level: importable and testable card-free.
"""

from __future__ import annotations

import heapq
import math
from dataclasses import dataclass, field
from typing import Callable, Optional, Sequence

import torch

STICK = 64
NEG = -57344.0  # masked value: 1.75 * 2^15 is exact in DL16 (9 mantissa bits) AND fp16. -6e4 (the chunk-stats
# literal) is not: the card stores it as -59968 / -60032 (R2 topk_local, max_abs 32 on the pad lanes).
F16 = torch.float16
ARGMAX_CHUNK = 64
ARGMAX_SLICE_COLS = 32768
VOCAB_QUANTUM = ARGMAX_CHUNK * STICK  # 4096: the chunk axis (Vp / 64) is then whole sticks
MAX_CHUNKS = 1024  # chunk ids and the stage-2 sentinel stay exact in DL16 (10-bit significand)
KM1 = 3  # GDN conv state rows (gdn_tree_delta.KM1)


# ---------------------------------------------------------------------------
# static tree
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class StaticTree:
    """A lattice tree: node 0 is the root (the pending bonus token, verified as row 0); node ``i >= 1`` has parent
    ``parents[i] < i`` and holds candidate ``ranks[i]`` of draft position ``depth(i)`` (DFlash2's one-pass block
    draft keeps per-position candidates, so a node's token depends only on (depth, rank)). Siblings must have
    distinct ranks: then at most one child of a node can match the target, the accepted set is one path, and
    greedy tree accept is exactly a deepest-accepted-node pick."""

    parents: tuple
    ranks: tuple

    def __post_init__(self):
        p, r = tuple(int(x) for x in self.parents), tuple(int(x) for x in self.ranks)
        object.__setattr__(self, "parents", p)
        object.__setattr__(self, "ranks", r)
        if len(p) != len(r) or not p or p[0] != -1 or r[0] != -1:
            raise ValueError("node 0 must be the root (parent -1, rank -1)")
        for i in range(1, len(p)):
            if not 0 <= p[i] < i:
                raise ValueError(f"node {i}: parent {p[i]} must be an earlier node")
            if r[i] < 0:
                raise ValueError(f"node {i}: rank must be >= 0")
        seen = set()
        for i in range(1, len(p)):
            key = (p[i], r[i])
            if key in seen:
                raise ValueError(f"node {i}: duplicate rank {r[i]} under parent {p[i]}")
            seen.add(key)
        if len(p) > STICK:
            raise ValueError(f"{len(p)} nodes > {STICK} (one stick)")

    @property
    def n(self) -> int:
        return len(self.parents)

    @property
    def depths(self) -> tuple:
        d = [0]
        for i in range(1, self.n):
            d.append(d[self.parents[i]] + 1)
        return tuple(d)

    @property
    def max_depth(self) -> int:
        return max(self.depths)

    @property
    def max_rank(self) -> int:
        return max(self.ranks)

    def path(self, node: int) -> list:
        out = []
        while node >= 0:
            out.append(node)
            node = self.parents[node]
        return out[::-1]

    def rank_paths(self) -> list:
        """Per node, its rank tuple from the root (root: ())."""
        out = [()]
        for i in range(1, self.n):
            out.append(out[self.parents[i]] + (self.ranks[i],))
        return out

    @classmethod
    def from_rank_paths(cls, paths: Sequence[tuple]) -> "StaticTree":
        """A prefix-closed set of rank tuples (the root () optional) -> tree, nodes in (depth, tuple) order."""
        ps = sorted({tuple(x) for x in paths} | {()}, key=lambda t: (len(t), t))
        index = {t: i for i, t in enumerate(ps)}
        parents, ranks = [-1], [-1]
        for t in ps[1:]:
            if t[:-1] not in index:
                raise ValueError(f"rank path {t} has no parent {t[:-1]}")
            parents.append(index[t[:-1]])
            ranks.append(t[-1])
        return cls(tuple(parents), tuple(ranks))


def chain_tree(depth: int) -> StaticTree:
    return StaticTree(tuple([-1] + list(range(depth))), tuple([-1] + [0] * depth))


# Default: the 16-node tree the static-tree optimizer (``optimize_static_tree`` on rank-prefix counts) picks on the
# 256 DFlash2 golden dev lattices (H100, HumanEval 40-79, block 8): depth 7, K = 3. Measured there: realized AL
# 4.91 in sample, 4.86 +- 0.14 in 2-fold CV; top-1 chain of 7 = 4.45 (stf/iters/01/resident_architect.md).
DEFAULT_TREE16 = StaticTree.from_rank_paths([
    (0,), (1,), (2,), (0, 0), (0, 1), (1, 0), (0, 0, 0), (0, 0, 1), (0, 0, 2), (0, 1, 0), (0, 0, 0, 0),
    (0, 0, 0, 1), (0, 0, 0, 0, 0), (0, 0, 0, 0, 0, 0), (0, 0, 0, 0, 0, 0, 0),
])


# ---------------------------------------------------------------------------
# constants (host-built once per (tree, B, shapes); moved to the device once)
# ---------------------------------------------------------------------------


def _row(values, width=STICK, dtype=F16):
    out = torch.zeros(1, width, dtype=dtype)
    out[0, : len(values)] = torch.tensor(values, dtype=torch.float32).to(dtype)
    return out


@dataclass
class TreeConsts:
    """fp16 constants of one static tree at batch ``nreq`` (node axis padded to NP = 64)."""

    tree: StaticTree
    nreq: int
    e8: int  # draft rows per request (the DFlash block: positions 1..E, padded to a multiple of 8)
    eye_n: torch.Tensor  # [N, NP]   column [.., N, 1] -> row [.., NP]
    eye_p: torch.Tensor  # [NP, NP]  row -> column
    e4: torch.Tensor  # [4, 64]     unit rows e_0..e_3 (packed record columns)
    par_t: torch.Tensor  # [NP, NP]  par_t[p, c] = 1 if parent(c) = p
    anc_t: torch.Tensor  # [NP, NP]  anc_t[a, c] = 1 if a is an inclusive ancestor of c
    anc: torch.Tensor  # [NP, NP]    anc[c, a] = anc_t[a, c]
    root: torch.Tensor  # [1, NP]
    nonroot: torch.Tensor  # [1, NP] real non-root nodes
    real: torch.Tensor  # [1, NP]
    depth_row: torch.Tensor  # [1, NP]
    score_row: torch.Tensor  # [1, NP] depth * NP + (NP - i), real nodes (unique, <= 512)
    rank_sel: torch.Tensor  # [64, NP] rank_sel[k, i] = 1 if rank(i) = k (i >= 1)
    depth_sel: torch.Tensor  # [E8, NP] depth_sel[e, i] = 1 if depth(i) - 1 = e (i >= 1)
    depth_col: torch.Tensor  # [1, N, 1]
    # delta_commit_selectors (gdn_tree_delta.CommitPlan at width N, depth bucket D)
    dbucket: int = 8
    depth_oh: Optional[torch.Tensor] = None  # [D, N, 1] depth_oh[d, i] = 1 if depth(i) = d (node axis off the stick)
    shift_q: Optional[torch.Tensor] = None  # [NP, QP] node i -> q = 3 + i
    q_isconv: Optional[torch.Tensor] = None  # [1, 1, QP]
    q_r: Optional[torch.Tensor] = None  # [1, 1, QP] conv row of q (or -100)
    q_depth: Optional[torch.Tensor] = None  # [1, 1, QP] depth of node q (or -100)
    k3: Optional[torch.Tensor] = None  # [1, 3, 1] = 0, 1, 2
    conv_blk: Optional[torch.Tensor] = None  # [B, QP, 3B + B*N]

    @property
    def n(self) -> int:
        return self.tree.n

    def tensors(self) -> dict:
        return {k: v for k, v in self.__dict__.items() if isinstance(v, torch.Tensor)}

    def to(self, device) -> "TreeConsts":
        out = TreeConsts(**{k: (v.to(device) if isinstance(v, torch.Tensor) else v) for k, v in self.__dict__.items()})
        return out


def _bucket_pow2(n: int) -> int:
    b = 1
    while b < n:
        b *= 2
    return b


def tree_consts(tree: StaticTree, nreq: int, e8: Optional[int] = None, dtype=F16) -> TreeConsts:
    n, np_ = tree.n, STICK
    dep = tree.depths
    e8 = e8 or max(8, 8 * math.ceil(tree.max_depth / 8))
    if tree.max_depth > e8:
        raise ValueError(f"tree depth {tree.max_depth} > draft rows {e8}")
    if tree.max_rank >= STICK:
        raise ValueError("rank >= 64")
    z = lambda *s: torch.zeros(*s, dtype=dtype)  # noqa: E731
    eye_n = z(n, np_)
    eye_n[torch.arange(n), torch.arange(n)] = 1
    eye_p = torch.eye(np_, dtype=dtype)
    e4 = z(4, STICK)
    e4[torch.arange(4), torch.arange(4)] = 1
    par_t, anc_t = z(np_, np_), z(np_, np_)
    for c in range(1, n):
        par_t[tree.parents[c], c] = 1
    for c in range(n):
        for a in tree.path(c):
            anc_t[a, c] = 1
    root = z(1, np_)
    root[0, 0] = 1
    real = z(1, np_)
    real[0, :n] = 1
    nonroot = real - root
    depth_row = _row(dep, np_, dtype)
    score_row = _row([dep[i] * np_ + (np_ - i) for i in range(n)], np_, dtype)
    rank_sel, depth_sel = z(STICK, np_), z(e8, np_)
    for i in range(1, n):
        rank_sel[tree.ranks[i], i] = 1
        depth_sel[dep[i] - 1, i] = 1
    depth_col = torch.tensor(dep, dtype=torch.float32).to(dtype).reshape(1, n, 1)
    # delta commit selectors
    dbucket = _bucket_pow2(tree.max_depth + 1)
    depth_oh = z(dbucket, n, 1)
    for i in range(n):
        depth_oh[dep[i], i, 0] = 1
    qp = 2 * STICK  # 3 conv rows + 64 nodes, padded to two sticks
    shift_q = z(np_, qp)
    for i in range(np_):
        shift_q[i, KM1 + i] = 1
    q_isconv = z(1, 1, qp)
    q_isconv[..., :KM1] = 1
    q_r = torch.full((1, 1, qp), -100.0, dtype=dtype)
    q_r[0, 0, :KM1] = torch.arange(KM1, dtype=dtype)
    q_depth = torch.full((1, 1, qp), -100.0, dtype=dtype)
    for i in range(n):
        q_depth[0, 0, KM1 + i] = dep[i]
    k3 = torch.arange(KM1, dtype=dtype).reshape(1, KM1, 1)
    conv_blk = z(nreq, qp, KM1 * nreq + nreq * n)
    for b in range(nreq):
        for r in range(KM1):
            conv_blk[b, r, b * KM1 + r] = 1
        for i in range(n):
            conv_blk[b, KM1 + i, KM1 * nreq + b * n + i] = 1
    return TreeConsts(tree, nreq, e8, eye_n, eye_p, e4, par_t, anc_t, anc_t.t().contiguous(), root, nonroot, real,
                      depth_row, score_row, rank_sel, depth_sel, depth_col, dbucket, depth_oh, shift_q,
                      q_isconv, q_r, q_depth, k3, conv_blk)


@dataclass
class VocabConsts:
    """Per-rank vocab constants: shard of ``shard`` real ids padded to ``vp`` (multiple of 4096) columns."""

    world: int
    rank: int
    shard: int  # real ids per rank (SGLang vocab-parallel shard)
    vp: int
    valid: int  # real columns of THIS rank's shard
    iota_c: torch.Tensor  # [1, C]   chunk index 0..C-1
    chunk_of: torch.Tensor  # [1, Vp] column -> chunk
    off_of: torch.Tensor  # [1, Vp]   column -> offset in its chunk
    my_rank: torch.Tensor  # [1, 1]
    iota64: torch.Tensor  # [1, 64]
    cand_rank: torch.Tensor  # [1, 64] merged candidate column -> rank (static layout, K per rank)
    cand_shift: torch.Tensor  # [W, 64, 64] rank r's column k -> r*K + k
    cand_pad: torch.Tensor  # [1, 64] 1 for columns >= W*K
    kmask: torch.Tensor  # [1, 64] 1 for columns < K
    keep: torch.Tensor  # [1, Vp] 1 for this rank's real columns
    neg_row: torch.Tensor  # [1, Vp] NEG (the masked value, a graph input: no in-graph constant creation)
    unit: torch.Tensor  # [64, 64] eye: unit rows e_k
    keep3: torch.Tensor  # [1, C, 64] keep, chunk-major (the [R, C, 64] view of the logits)
    neg3: torch.Tensor  # [1, 1, 64] NEG
    iota_c3: torch.Tensor  # [1, C, 1] chunk index (off the stick)
    off3: torch.Tensor  # [1, 1, 64] offset index (on the stick)
    k: int

    def to(self, device) -> "VocabConsts":
        return VocabConsts(**{k: (v.to(device) if isinstance(v, torch.Tensor) else v) for k, v in self.__dict__.items()})


def vocab_consts(world: int, rank: int, shard: int, vocab: Optional[int] = None, k: int = 4, dtype=F16,
                 vp: Optional[int] = None) -> VocabConsts:
    """``vp``: the padded shard width (default: a multiple of 4096; any multiple of 64 works for ``lane_argmax``,
    e.g. DeviceLMHead's padded shard, so its logits need no copy)."""
    vocab = world * shard if vocab is None else vocab
    vp = VOCAB_QUANTUM * math.ceil(shard / VOCAB_QUANTUM) if vp is None else int(vp)
    if vp % ARGMAX_CHUNK or vp < shard:
        raise ValueError(f"padded shard {vp} must be a multiple of {ARGMAX_CHUNK} and >= the shard {shard}")
    c = vp // ARGMAX_CHUNK
    if c > MAX_CHUNKS:
        raise ValueError(f"shard {shard} -> {c} chunks > {MAX_CHUNKS} (chunk ids would not be exact in DL16)")
    if world * k > STICK:
        raise ValueError(f"world {world} x K {k} candidates > {STICK}")
    valid = max(0, min(shard, vocab - rank * shard))
    cols = torch.arange(vp)
    cand_rank = torch.zeros(1, STICK, dtype=dtype)
    cand_shift = torch.zeros(world, STICK, STICK, dtype=dtype)
    for r in range(world):
        cand_rank[0, r * k : (r + 1) * k] = r
        for j in range(k):
            cand_shift[r, j, r * k + j] = 1
    cand_pad = torch.zeros(1, STICK, dtype=dtype)
    cand_pad[0, world * k :] = 1
    kmask = torch.zeros(1, STICK, dtype=dtype)
    kmask[0, :k] = 1
    return VocabConsts(
        world, rank, shard, vp, valid,
        torch.arange(c, dtype=dtype).reshape(1, c),
        (cols // ARGMAX_CHUNK).to(dtype).reshape(1, vp),
        (cols % ARGMAX_CHUNK).to(dtype).reshape(1, vp),
        torch.full((1, 1), float(rank), dtype=dtype),
        torch.arange(STICK, dtype=dtype).reshape(1, STICK),
        cand_rank, cand_shift, cand_pad, kmask,
        (cols < valid).to(dtype).reshape(1, vp),
        torch.full((1, vp), NEG, dtype=dtype),
        torch.eye(STICK, dtype=dtype),
        (cols < valid).to(dtype).reshape(1, c, ARGMAX_CHUNK),
        torch.full((1, 1, STICK), NEG, dtype=dtype),
        torch.arange(c, dtype=dtype).reshape(1, c, 1),
        torch.arange(STICK, dtype=dtype).reshape(1, 1, STICK),
        k,
    )


# ---------------------------------------------------------------------------
# small exact helpers (in-graph)
# ---------------------------------------------------------------------------


def _mm(a, b):
    """fp16 one-hot matmul (the gate_expand precedent): exact when each output has one nonzero term, or the
    terms are small integers whose sums stay < 1024."""
    return torch.matmul(a.to(F16), b.to(F16))


def _vm(row, m):
    """Row ``[B, X]`` times a shared ``[X, Y]`` or per-request ``[B, X, Y]`` one-hot matrix -> ``[B, Y]``."""
    if m.dim() == 2:
        return _mm(row, m)
    return torch.matmul(row.unsqueeze(1).to(F16), m.to(F16))[:, 0]


def _col(x, e):
    """Column ``[.., 1]`` = the packed row ``x [.., 64]``'s field selected by the unit row ``e [1, 64]``."""
    return (x * e).sum(-1, keepdim=True)


def _row_from_cols(col, eye_n):
    """``[B, N, 1]`` -> ``[B, NP]`` (gdn_device's ``(col * eye).sum(-2)``)."""
    return (col * eye_n).sum(-2)


def _cols_from_row(row, eye_p, n):
    """``[B, NP]`` -> ``[B, N, 1]`` (``(eye * row).sum(-1, keepdim)``, then a non-stick slice)."""
    return (eye_p * row.unsqueeze(-2)).sum(-1, keepdim=True)[:, :n]


def chunk_argmax_stats(logits: torch.Tensor, valid: int, slice_cols: int = ARGMAX_SLICE_COLS) -> torch.Tensor:
    """``eagle_harness_port.chunk_argmax_stats`` (Gemma's card-proven first stage), kept verbatim:
    ``[R, Vp]`` -> ``[R, 2 * Vp / 64]`` (each chunk's max, then its first offset)."""
    rows, cols = logits.shape
    positions = torch.arange(ARGMAX_CHUNK, dtype=logits.dtype, device=logits.device)
    maxima, firsts = [], []
    for s in range(0, cols, slice_cols):
        part = logits[:, s : s + slice_cols]
        if s + part.shape[1] > valid:
            keep = (torch.arange(part.shape[1], device=logits.device) + s) < valid
            part = torch.where(keep, part, torch.full_like(part, -6.0e4))  # verbatim (card-proven form)
        grouped = part.reshape(rows, -1, ARGMAX_CHUNK)
        cmax = grouped.amax(dim=-1, keepdim=True)
        hit = (grouped == cmax).to(logits.dtype)
        first = hit * positions + (1 - hit) * float(ARGMAX_CHUNK)
        maxima.append(cmax[..., 0])
        firsts.append(first.amin(dim=-1))
    return torch.cat([*maxima, *firsts], dim=-1)


def chunk_stats(logits, keep, neg_row, iota64, slice_cols: int = ARGMAX_SLICE_COLS):
    """:func:`chunk_argmax_stats` with every constant a graph input (``keep`` / ``neg_row`` ``[1, Vp]``, ``iota64``
    ``[1, 64]``): the same ops and values (tests: bit-equal), but no in-graph ``arange`` / ``full`` (torch-spyre
    constant-folds those into eager device allocations)."""
    rows, cols = logits.shape
    maxima, firsts = [], []
    for s in range(0, cols, slice_cols):
        part = torch.where(keep[:, s : s + slice_cols] > 0, logits[:, s : s + slice_cols], neg_row[:, s : s + slice_cols])
        grouped = part.reshape(rows, -1, ARGMAX_CHUNK)
        cmax = grouped.amax(dim=-1, keepdim=True)
        hit = (grouped == cmax).to(logits.dtype)
        first = hit * iota64 + (1 - hit) * float(ARGMAX_CHUNK)
        maxima.append(cmax[..., 0])
        firsts.append(first.amin(dim=-1))
    return torch.cat([*maxima, *firsts], dim=-1)


def _stage2(stats, iota_c, e4):
    """Chunk stats ``[R, 2C]`` -> packed ``[R, 64]`` row ``(value, chunk, offset)``: the first chunk holding the
    row max (sentinel C), then its first offset by an exact one-hot sum."""
    c = iota_c.shape[-1]
    cmax, cfirst = stats[:, :c], stats[:, c:]
    m = cmax.amax(-1, keepdim=True)
    hit = (cmax == m).to(stats.dtype)
    chunk = (hit * iota_c + (1 - hit) * float(c)).amin(-1, keepdim=True)
    off = ((iota_c == chunk).to(stats.dtype) * cfirst).sum(-1, keepdim=True)
    return m * e4[0:1] + chunk * e4[1:2] + off * e4[2:3]


# ---------------------------------------------------------------------------
# graphs
# ---------------------------------------------------------------------------


def lane_argmax(x3, iota_c3, iota64, slice_chunks: int = ARGMAX_SLICE_COLS // ARGMAX_CHUNK):
    """Exact first argmax of masked logits ``x3 [R, C, 64]`` (column ``64 c + o`` at ``[r, c, o]``) without any
    re-stick: the chunk axis stays off the stick and is only reduced over (``amax`` / ``amin`` on dim -2, which
    yield ``[R, 64]`` rows); the stick axis is reduced with keepdim. Returns columns ``(max, chunk, offset)``
    ``[R, 1]``: the lowest chunk holding the max, then the lowest offset in it (= the lowest column).

    (The card-proven chunk-stats form keeps one max per chunk, a ``[R, C, 1]`` column that must be re-sticked into
    an ``[R, C]`` row: torch-spyre's cost model prices that at 67 MB of HBM traffic, 9.7 ms for 16 rows.)"""
    c = x3.shape[1]
    lane = None
    for s in range(0, c, slice_chunks):
        part = x3[:, s : s + slice_chunks].amax(-2)
        lane = part if lane is None else torch.maximum(lane, part)
    m = lane.amax(-1, keepdim=True)  # [R, 1]
    m3 = m.unsqueeze(-1)
    first = None
    for s in range(0, c, slice_chunks):
        hit = (x3[:, s : s + slice_chunks] == m3).to(x3.dtype)
        part = (hit * iota_c3[:, s : s + slice_chunks] + (1 - hit) * float(c)).amin(-2)  # per lane: first chunk
        first = part if first is None else torch.minimum(first, part)
    chunk = first.amin(-1, keepdim=True)
    on = (first == chunk).to(x3.dtype)
    off = (on * iota64 + (1 - on) * float(STICK)).amin(-1, keepdim=True)
    return m, chunk, off


def _masked3(logits, keep3, neg3):
    rows = logits.shape[0]
    return torch.where(keep3 > 0, logits.reshape(rows, -1, ARGMAX_CHUNK), neg3)


def argmax_local(logits, keep3, neg3, iota_c3, iota64, e4):
    """Per rank: logits ``[R, Vp]`` -> packed ``[R, 64]`` (value, chunk, offset) of the shard's first max."""
    m, chunk, off = lane_argmax(_masked3(logits, keep3, neg3), iota_c3, iota64)
    return m * e4[0:1] + chunk * e4[1:2] + off * e4[2:3]


def argmax_combine(gathered, e4, world: int):
    """All-gathered ``[W*R, 64]`` per-rank winners -> token rows ``[R, 64]`` = (rank, chunk, offset, value):
    the max over ranks, the lowest rank on ties (``torch.max``'s first id over the concatenated vocabulary)."""
    rows = gathered.shape[0] // world
    vals = [_col(gathered[r * rows : (r + 1) * rows], e4[0:1]) for r in range(world)]
    best = vals[0]
    for v in vals[1:]:
        best = torch.maximum(best, v)
    rank = chunk = off = None
    for r in range(world - 1, -1, -1):  # lowest rank wins ties: it is applied last
        eq = (vals[r] == best).to(best.dtype)
        rank = eq * float(r) + (1 - eq) * (float(world) if rank is None else rank)
    for r in range(world):
        g = gathered[r * rows : (r + 1) * rows]
        on = (rank == r).to(g.dtype)
        chunk = on * _col(g, e4[1:2]) if chunk is None else chunk + on * _col(g, e4[1:2])
        off = on * _col(g, e4[2:3]) if off is None else off + on * _col(g, e4[2:3])
    return rank * e4[0:1] + chunk * e4[1:2] + off * e4[2:3] + best * e4[3:4]


def topk_local(logits, keep3, neg3, iota_c3, off3, iota64, kmask, unit, k: int):
    """Per rank: the shard's top-``k`` per row by ``k`` masked argmax passes. Returns ``[3, R, 64]``: values,
    chunks, offsets in columns ``0..k-1`` (values ``NEG`` elsewhere). Ties: lowest column first (the pass masks
    exactly the winning column, found by a chunk + offset equality, never an index)."""
    x = _masked3(logits, keep3, neg3)
    vals = chunks = offs = None
    for j in range(k):
        v, c, o = lane_argmax(x, iota_c3, iota64)
        ej = unit[j : j + 1]
        vals = v * ej if vals is None else vals + v * ej
        chunks = c * ej if chunks is None else chunks + c * ej
        offs = o * ej if offs is None else offs + o * ej
        if j + 1 < k:
            hit = (iota_c3 == c.unsqueeze(-1)) & (off3 == o.unsqueeze(-1))  # exactly the winning column
            x = torch.where(hit, neg3, x)
    vals = vals + (1 - kmask) * NEG
    return torch.stack([vals, chunks, offs], dim=0)


def topk_merge(gathered, cand_shift, cand_rank, cand_pad, iota64, unit, world: int, k: int):
    """All-gathered ``[W, 3, R, 64]`` per-rank top-k -> global top-k ``[R, 4, 64]`` = (rank, chunk, offset,
    value) in columns ``0..k-1``, ordered by value desc then global id asc (a stable sort of the full row)."""
    av = ac = ao = None
    for r in range(world):
        v = _mm(gathered[r, 0], cand_shift[r])
        c = _mm(gathered[r, 1], cand_shift[r])
        o = _mm(gathered[r, 2], cand_shift[r])
        av = v if av is None else av + v
        ac = c if ac is None else ac + c
        ao = o if ao is None else ao + o
    # rank r's columns >= k were NEG, but the shift matrix drops them (zero rows): mark every unused column NEG
    av = av + cand_pad * NEG
    tr = tc = to = tv = None
    for j in range(k):
        m = av.amax(-1, keepdim=True)
        hit = (av == m).to(av.dtype)
        first = (hit * iota64 + (1 - hit) * float(STICK)).amin(-1, keepdim=True)
        oh = (iota64 == first).to(av.dtype)
        pr, pc, po = (oh * cand_rank).sum(-1, keepdim=True), (oh * ac).sum(-1, keepdim=True), (oh * ao).sum(-1, keepdim=True)
        ej = unit[j : j + 1]
        tr = pr * ej if tr is None else tr + pr * ej
        tc = pc * ej if tc is None else tc + pc * ej
        to = po * ej if to is None else to + po * ej
        tv = m * ej if tv is None else tv + m * ej
        if j + 1 < k:
            av = av * (1 - oh) + oh * NEG
    return torch.stack([tr, tc, to, tv], dim=1)


def tree_tokens(top, rec, rank_sel, depth_sel, root, e4, nreq: int):
    """Lattice top-k ``[B*E8, 4, 64]`` (row ``b*E8 + e`` = draft position ``e + 1``) and the previous round's
    record ``rec [B, 64]`` -> node tokens ``[B, 4, NP]`` (rank, chunk, offset, draft value). Node ``i`` takes
    candidate ``rank(i)`` of position ``depth(i)``; the root takes the pending bonus token."""
    e8 = top.shape[0] // nreq
    x = top.reshape(nreq, e8, 4, STICK)
    out = []
    for j in range(4):
        y = _mm(x[:, :, j, :], rank_sel)  # [B, E8, NP]
        node = (y * depth_sel).sum(-2)  # [B, NP]
        if j < 3:
            node = node + _col(rec, e4[j : j + 1]) * root
        out.append(node)
    return torch.stack(out, dim=1)


def accept_graph(tgt, dtok, eye_n, e4, par_t, anc_t, anc, root, nonroot, real, depth_row, score_row):
    """Greedy tree accept on the card.

    ``tgt [B*N, 64]``: the target's argmax token rows per verify node (:func:`argmax_combine`); ``dtok
    [B, 4, NP]``: the node tokens (:func:`tree_tokens`). Node ``c`` matches iff ``draft(c) == target(parent(c))``
    (all three token fields); it is accepted iff no inclusive ancestor mismatches (a count by one-hot fp16
    matmul, <= depth). The accepted node is the deepest accepted one (``score_row`` is unique per node).
    Returns ``sel [B, NP]`` (one-hot accepted node), ``path [B, NP]`` (its inclusive ancestors) and the record
    ``rec [B, 64]`` = (bonus rank, bonus chunk, bonus offset, accepted draft tokens)."""
    nreq = dtok.shape[0]
    n = eye_n.shape[0]
    t3 = tgt.reshape(nreq, n, STICK)
    comps = [_row_from_cols(_col(t3, e4[j : j + 1]), eye_n) for j in range(3)]  # [B, NP] each
    match = nonroot
    for j in range(3):
        tp = _vm(comps[j], par_t)  # target token at the parent of each node
        match = match * (tp == dtok[:, j, :]).to(F16)
    match = match + root
    bad = _vm(real - match, anc_t)  # mismatched inclusive ancestors
    accepted = (bad == 0).to(F16) * real
    score = accepted * score_row
    best = score.amax(-1, keepdim=True)
    sel = (score == best).to(F16)
    acc = (sel * depth_row).sum(-1, keepdim=True)
    path = _vm(sel, anc)
    rec = acc * e4[3:4]
    for j in range(3):
        rec = rec + (sel * comps[j]).sum(-1, keepdim=True) * e4[j : j + 1]
    return sel, path, rec


def node_token_cols(dtok, eye_p, n: int):
    """Node tokens ``[B, 4, NP]`` -> three ``[B*N, 1]`` columns (rank, chunk, offset), verify-row order."""
    nreq = dtok.shape[0]
    return [_cols_from_row(dtok[:, j, :], eye_p, n).reshape(nreq * n, 1) for j in range(3)]


def embed_onehot(rank_c, chunk_c, off_c, table, my_rank, chunk_of, off_of):
    """Token columns ``[R, 1]`` -> this rank's partial embedding ``[R, H]`` (zero rows for other ranks' ids):
    an exact one-hot ``[R, Vp]`` (rank, chunk and offset equalities) times the fp16 shard table ``[Vp, H]``.
    The caller sums the partials over ranks (all-reduce), as spyre-inference's vocab-parallel embedding."""
    oh = ((rank_c == my_rank) & (chunk_of == chunk_c) & (off_of == off_c)).to(table.dtype)
    if table.shape[0] < oh.shape[1]:  # the model's own shard rows (no padded copy): a whole-stick column slice
        oh = oh[:, : table.shape[0]]
    return torch.matmul(oh, table)  # in the table's dtype: fp16 on the card, the model's dtype on a host run


def embed_rec(rec, table, my_rank, chunk_of, off_of, e4):
    """The pending bonus token of each request (record ``[B, 64]``) -> partial embedding ``[B, H]``."""
    return embed_onehot(_col(rec, e4[0:1]), _col(rec, e4[1:2]), _col(rec, e4[2:3]), table, my_rank, chunk_of, off_of)


def embed_nodes(dtok, table, my_rank, chunk_of, off_of, eye_p, n: int):
    r, c, o = node_token_cols(dtok, eye_p, n)
    return embed_onehot(r, c, o, table, my_rank, chunk_of, off_of)


def segment_commit(valid, delta, path, rec, place_k, tree_next, depth_col, iota_j, rope_tab, e4):
    """No-move KV commit of round ``k`` and the inputs of round ``k + 1``.

    ``valid [B, S]``: validity of the segment's KV slots (round ``k`` wrote its N nodes at the shared slots
    ``k*N + i``); ``path @ place_k`` marks the accepted ones valid. ``delta [B, 1]``: tokens committed in the
    segment, advanced by ``accepted + 1`` (path + bonus). Next round: attention mask ``[B, N, S]`` = the valid
    slots plus the static tree block of round ``k + 1`` (``tree_next [N, S]``); RoPE rows ``[B, N, D]`` picked
    exactly from the per-segment host table ``rope_tab [B, J, D]`` (positions ``P0[b] + j``) at
    ``j = delta + depth``. Returns ``(valid, delta, mask, rope)``."""
    valid = valid + _mm(path, place_k)
    delta = delta + _col(rec, e4[3:4]) + 1
    mask = valid.unsqueeze(1) + tree_next
    rope = round_rope(delta, depth_col, iota_j, rope_tab)
    return valid, delta, mask, rope


def round_rope(delta, depth_col, iota_j, rope_tab):
    oh = ((delta.unsqueeze(-1) + depth_col) == iota_j).to(rope_tab.dtype)  # [B, N, J]
    return torch.matmul(oh, rope_tab)


def pick_rows(sel, feats, eye_p, n: int):
    """The accepted node's row of ``feats [B*N, F]`` -> ``[B, F]`` (exact: one nonzero term)."""
    nreq = sel.shape[0]
    col = _cols_from_row(sel, eye_p, n)  # [B, N, 1]
    return (col * feats.reshape(nreq, n, -1)).sum(1)


def delta_commit_selectors(sel, path, rec, e4, eye_p, depth_oh, shift_q, q_isconv, q_r, q_depth, k3, conv_blk):
    """``gdn_tree_delta.make_commit_plan(plan, steps, depth=D)`` for the accepted nodes, on the card (its
    2026-11-23 layout): ``pathsel [B, D, N, 1, 1]`` and ``lastsel [B, N, 1, 1]`` (request-local, node axis off the
    stick), ``convsel [3B, 3B + B*N]`` (fp16 one-hots)."""
    nreq = sel.shape[0]
    dbuck, n = depth_oh.shape[-3], depth_oh.shape[-2]  # [D, N, 1] shared or [B, D, N, 1] per request
    pcol = _cols_from_row(path, eye_p, n)  # [B, N, 1]
    pathsel = (pcol.unsqueeze(1) * depth_oh).reshape(nreq, dbuck, n, 1, 1)  # the path node at depth d
    lastsel = _cols_from_row(sel, eye_p, n).reshape(nreq, n, 1, 1)
    length = _col(rec, e4[3:4]) + 1  # path rows incl. the root
    lk = length.unsqueeze(-1) + k3  # [B, 3, 1]: seq position of new conv row k
    pq = _mm(path, shift_q).unsqueeze(1)  # [B, 1, QP]
    x = q_isconv * (lk == q_r).to(F16) + pq * (q_depth == lk - KM1).to(F16)
    convsel = torch.matmul(x, conv_blk).reshape(KM1 * nreq, -1)
    return pathsel, lastsel, convsel


# ---------------------------------------------------------------------------
# device-adaptive, shape-static tree (N verify rows; WHICH lattice nodes is data)
# ---------------------------------------------------------------------------

SCORE_SCALE = 8.0  # quantized edge log-prob = clamp(round(8 * log p), -SCORE_MIN, 0): integer path sums
SCORE_MIN = 146.0  # 7 edges * 146 = 1022 < 1024: every real path score is an exact integer in DL16
PADL = -2000.0  # padding lanes of the edge table (never selected: real path scores are >= -1022)
NEGF = -28672.0  # unselected / taken frontier entries (1.75 * 2^14: exact in DL16; -3e4 is not)


def quantize_edge_scores(logp: torch.Tensor, scale: float = SCORE_SCALE, floor: float = SCORE_MIN) -> torch.Tensor:
    """Host / selector side: log-probs -> exact small integers (fp16)."""
    return torch.clamp(torch.round(logp.float() * scale), -floor, 0).to(F16)


def edge_table(lq: torch.Tensor, lanes: int = STICK) -> torch.Tensor:
    """``lq [B, E, K, K]`` quantized edge scores (``lq[b, e, p, c]``: child candidate ``c`` at draft position ``e``
    after parent candidate ``p``; position 0 reads ``p = 0``) -> the graph input ``[B, E*K, 64]`` (row ``e*K + p``,
    lanes ``c < K``, other lanes PADL)."""
    b, e, k, _ = lq.shape
    out = torch.full((b, e * k, lanes), PADL, dtype=F16)
    out[:, :, :k] = lq.reshape(b, e * k, k).to(F16)
    return out


@dataclass
class AdaptiveConsts:
    n: int  # verify rows / tree nodes (root included)
    e: int  # draft positions (max depth)
    k: int  # candidates per position
    u_slot: torch.Tensor  # [N, 1, N, 1]: u_slot[t] = one-hot column of frontier slot t
    iota_s3: torch.Tensor  # [1, N, 1]
    iota_l3: torch.Tensor  # [1, 1, 64]
    iota64: torch.Tensor  # [1, 64]
    iota_r3: torch.Tensor  # [1, E*K, 1]
    unit: torch.Tensor  # [64, 64]
    negf3: torch.Tensor  # [1, 1, 64] NEGF
    par0: torch.Tensor  # [1, 64]: parent table init (root: -1)
    # topology
    iota_col: torch.Tensor  # [1, NP, 1]
    iota_row: torch.Tensor  # [1, 1, NP]
    eye_np: torch.Tensor  # [NP, NP] (real nodes on the diagonal)
    root: torch.Tensor  # [1, NP]
    nonroot: torch.Tensor
    real: torch.Tensor
    lanepos: torch.Tensor  # [1, NP] NP - i on real nodes (score tie-break)
    iota_d4: torch.Tensor  # [1, D, 1, 1]
    q_nonnode: torch.Tensor  # [1, 1, QP] 1 where q is not a node column
    lag_r: torch.Tensor  # [3, 1, 1, QP] conv row index of q (or -100), per lag (same for all lags)
    lag_l: torch.Tensor  # [3, 1, 1, 1] = 1, 2, 3
    iota_e3: torch.Tensor  # [1, E8, 1]
    iota_k3: torch.Tensor  # [1, 64, 1]
    eye5: torch.Tensor  # [1, N, N, 1, 1] (gdn_tree_delta's anc / strict layout)

    def to(self, device) -> "AdaptiveConsts":
        return AdaptiveConsts(**{k: (v.to(device) if isinstance(v, torch.Tensor) else v) for k, v in self.__dict__.items()})


def adaptive_consts(n: int = 16, e: int = 7, k: int = 16, e8: int = 8, dbucket: int = 8, dtype=F16,
                    row_offset: int = 0) -> AdaptiveConsts:
    """``row_offset``: lattice row of draft position 0 in the candidate table (0: rows = positions; 1: the DFlash
    block rows, row 0 = the anchor)."""
    if n > STICK or k > STICK or e * k > 4096:
        raise ValueError("shape out of range")
    qp = 2 * STICK
    u = torch.zeros(n, 1, n, 1, dtype=dtype)
    for t in range(n):
        u[t, 0, t, 0] = 1
    par0 = torch.zeros(1, STICK, dtype=dtype)
    par0[0, 0] = -1
    eye_np = torch.zeros(STICK, STICK, dtype=dtype)
    eye_np[torch.arange(n), torch.arange(n)] = 1
    root = torch.zeros(1, STICK, dtype=dtype)
    root[0, 0] = 1
    real = torch.zeros(1, STICK, dtype=dtype)
    real[0, :n] = 1
    lanepos = torch.zeros(1, STICK, dtype=dtype)
    lanepos[0, :n] = torch.tensor([STICK - i for i in range(n)], dtype=dtype)
    q_nonnode = torch.ones(1, 1, qp, dtype=dtype)
    q_nonnode[0, 0, KM1 : KM1 + STICK] = 0
    lag_r = torch.full((3, 1, 1, qp), -100.0, dtype=dtype)
    lag_r[:, 0, 0, :KM1] = torch.arange(KM1, dtype=dtype)
    return AdaptiveConsts(
        n, e, k, u,
        torch.arange(n, dtype=dtype).reshape(1, n, 1),
        torch.arange(STICK, dtype=dtype).reshape(1, 1, STICK),
        torch.arange(STICK, dtype=dtype).reshape(1, STICK),
        torch.arange(e * k, dtype=dtype).reshape(1, e * k, 1),
        torch.eye(STICK, dtype=dtype),
        torch.full((1, 1, STICK), NEGF, dtype=dtype),
        par0,
        torch.arange(STICK, dtype=dtype).reshape(1, STICK, 1),
        torch.arange(STICK, dtype=dtype).reshape(1, 1, STICK),
        eye_np, root, real - root, real, lanepos,
        torch.arange(dbucket, dtype=dtype).reshape(1, dbucket, 1, 1),
        q_nonnode, lag_r,
        torch.arange(1, 4, dtype=dtype).reshape(3, 1, 1, 1),
        (torch.arange(e8) - row_offset).to(dtype).reshape(1, e8, 1),
        torch.arange(STICK, dtype=dtype).reshape(1, STICK, 1),
        torch.eye(n, dtype=dtype).reshape(1, n, n, 1, 1),
    )


def adaptive_select(edges, u_slot, iota_s3, iota_l3, iota64, iota_r3, unit, negf3, par0, n: int, e: int, k: int):
    """Best-first tree of ``n`` nodes over the draft lattice, on the card, from the quantized edge table ``edges
    [B, E*K, 64]`` (:func:`edge_table`). Frontier ``F [B, N, 64]``: slot ``s`` = a selected node, lane ``c`` = its
    child with candidate ``c`` at the next position, value = the child's path score (integer sum of edge scores).
    Each of the ``n - 1`` steps: :func:`lane_argmax` over F (max score; ties: lowest slot, then lowest candidate),
    the winner becomes node ``t`` (parent = its slot, so the tree is prefix-closed and parent-first by
    construction), its entry is masked, and its own children row is written into slot ``t`` (an exact one-hot pick
    of edge row ``depth*K + cand``; none when ``depth = E``). Shared-index writes only (step ``t`` is static).

    Returns rows ``[B, 64]``: ``parent`` (root -1), ``depth``, ``cand`` (candidate rank at position depth-1) and
    ``score`` of each node, in selection order."""
    f = (1 - u_slot[0]) * negf3 + u_slot[0] * edges[:, 0:1, :]  # [B, N, 64]; slot 0 = root: position 0, p = 0
    par = par0 + edges[:, 0, :] * 0
    dep = edges[:, 0, :] * 0
    cand = dep
    score = dep
    for t in range(1, n):
        m, slot, c = lane_argmax(f, iota_s3, iota64)  # [B, 1] each
        ohs = (iota64 == slot).to(F16)  # [B, 64] over slots
        nd = (ohs * dep).sum(-1, keepdim=True) + 1
        et = unit[t : t + 1]
        par = par + slot * et
        dep = dep + nd * et
        cand = cand + c * et
        score = score + m * et
        hit = (iota_s3 == slot.unsqueeze(-1)) & (iota_l3 == c.unsqueeze(-1))
        f = torch.where(hit, negf3, f)
        if t + 1 < n:
            rowidx = (nd * float(k) + c).unsqueeze(-1)  # [B, 1, 1]
            erow = ((iota_r3 == rowidx).to(F16) * edges).sum(-2)  # [B, 64] edge row of the new node
            g = (nd < float(e)).to(F16)
            newrow = g * (m + erow) + (1 - g) * NEGF
            f = f * (1 - u_slot[t]) + u_slot[t] * newrow.unsqueeze(1)
    return par, dep, cand, score


def adaptive_topology(par, dep, iota_col, iota_row, eye_np, root, nonroot, real, lanepos, iota_d4, q_nonnode,
                      lag_r, lag_l, shift_q, conv_blk, eye5, n: int):
    """Per-request tree tensors from the node tables (:func:`adaptive_select`), all exact 0/1 or small integers:

    * accept inputs: ``par_t [B, NP, NP]`` (``par_t[b, p, c] = parent(c) == p``), ``anc_t`` / ``anc`` inclusive
      ancestor masks (``(I + P)`` squared three times with a clamp: paths <= 8), ``depth_row``, ``score_row``;
    * ``tree_block [B, N, NP]``: node ``i`` attends to node ``j`` iff ``j`` is an inclusive ancestor (the verify's
      intra-round attention mask; placed into the segment slots by :func:`adaptive_round_inputs`);
    * the delta-form plan for ``gdn_tree_delta`` (its 2026-11-23 layout): ``anc5 [B, N, N, 1, 1]``, ``strict5``,
      ``lagsel [3*B*N, 3B + B*N]``; and the commit-selector inputs ``depth_oh [B, D, N, 1]``, ``q_depth [B, 1, QP]``.
    """
    nreq = par.shape[0]
    f16 = F16
    par_t = (iota_col == par.unsqueeze(1)).to(f16) * nonroot.unsqueeze(1)  # [B, p, c]
    par_c = (eye_np * par.unsqueeze(1)).sum(-1, keepdim=True)  # [B, NP, 1]: parent of row node c (real rows)
    nonroot_c = (eye_np * nonroot.unsqueeze(1)).sum(-1, keepdim=True)  # [1, NP, 1]
    parm = (par_c == iota_row).to(f16) * nonroot_c  # [B, c, a]
    x = eye_np + parm
    y = eye_np + par_t
    for _ in range(3):
        x = torch.clamp(torch.matmul(x, x), max=1.0)
        y = torch.clamp(torch.matmul(y, y), max=1.0)
    anc, anc_t = x, y  # anc[b, c, a]; anc_t[b, a, c]
    depth_row = dep * real
    score_row = (dep * float(STICK) + lanepos) * real
    tree_block = anc[:, :n, :]  # [B, N, NP]
    # delta plan: node axis off the stick
    a4 = (eye_np * anc.unsqueeze(-2)).sum(-1, keepdim=True)  # [B, NP, NP, 1]: [b, c, a, 0] = anc[b, c, a]
    anc5 = a4[:, :n, :n].reshape(nreq, n, n, 1, 1)
    strict5 = anc5 - eye5 * anc5  # eye5 is an input: slicing eye_np on the stick forced a restickify
    dcol = (eye_np * dep.unsqueeze(1)).sum(-1, keepdim=True)  # [B, NP, 1]
    p1 = parm
    p2 = torch.matmul(p1, parm)
    p3 = torch.matmul(p2, parm)
    pw = torch.stack([p1, p2, p3], dim=0)  # [3, B, c, a]: ancestor at distance L
    nodeq = torch.matmul(pw, shift_q)  # [3, B, NP, QP]
    back_r = float(KM1) - (lag_l - dcol.unsqueeze(0))  # conv row 3 - (L - d) when L > d
    convq = (lag_r == back_r).to(f16) * (dcol.unsqueeze(0) < lag_l).to(f16)
    xq = nodeq + convq  # [3, B, NP, QP]
    lagsel = torch.matmul(xq[:, :, :n, :], conv_blk).reshape(3 * nreq * n, -1)
    depth_oh = (iota_d4 == dcol[:, :n].unsqueeze(1)).to(f16)  # [B, D, N, 1]
    q_depth = _vm(dep, shift_q).unsqueeze(1) + q_nonnode * -100.0  # [B, 1, QP]
    return par_t, anc_t, anc, depth_row, score_row, tree_block, anc5, strict5, lagsel, depth_oh, q_depth


def adaptive_tree_tokens(cands, rec, dep, cand, iota_e3, iota_k3, root, e4, nreq: int):
    """Lattice candidates ``[B*E8, 4, 64]`` (row ``b*E8 + e`` = position ``e``, lane = candidate rank) -> node
    tokens ``[B, 4, NP]``: node ``i`` = candidate ``cand(i)`` of position ``depth(i) - 1``; root = the bonus."""
    e8 = cands.shape[0] // nreq
    x = cands.reshape(nreq, e8, 4, STICK)
    pick_k = (iota_k3 == cand.unsqueeze(1)).to(F16)  # [B, 64 (k), NP]
    pick_e = (iota_e3 == (dep - 1).unsqueeze(1)).to(F16)  # [B, E8, NP]
    out = []
    for j in range(4):
        y = torch.matmul(x[:, :, j, :], pick_k)  # [B, E8, NP]
        node = (y * pick_e).sum(-2) * (1 - root)  # the root (depth 0) may match a lattice row when row_offset > 0
        if j < 3:
            node = node + _col(rec, e4[j : j + 1]) * root
        out.append(node)
    return torch.stack(out, dim=1)


def adaptive_round_inputs(valid, delta, tree_block, dep, place_k, depth_eye, iota_j, rope_tab, n: int):
    """Round ``k``'s verify mask ``[B, N, S]`` (valid slots + this round's tree block at slots ``k*N + i``) and
    RoPE rows (positions ``delta + depth``), both from the data-dependent topology."""
    mask = valid.unsqueeze(1) + torch.matmul(tree_block, place_k)
    dcol = (depth_eye * dep.unsqueeze(1)).sum(-1, keepdim=True)[:, :n]  # [B, N, 1]
    oh = ((delta.unsqueeze(-1) + dcol) == iota_j).to(rope_tab.dtype)
    return mask, torch.matmul(oh, rope_tab)


def adaptive_commit(valid, delta, path, rec, place_k, e4):
    return valid + _mm(path, place_k), delta + _col(rec, e4[3:4]) + 1


def fold_lagsel_consts(nreq: int, n: int, n_prev: int, dtype=F16):
    """Placement constants of :func:`fold_lagsel` (gdn_tree_delta's fold2 deferred form); ``n`` / ``n_prev`` are
    the forest rows (B * W) of this and the previous verify."""
    k = KM1 * nreq
    ec = torch.zeros(k + n, k, dtype=dtype)
    ec[torch.arange(k), torch.arange(k)] = 1
    fc = torch.zeros(k + n_prev, k + n_prev + n, dtype=dtype)
    fc[torch.arange(k + n_prev), torch.arange(k + n_prev)] = 1
    gx = torch.zeros(k + n, k + n_prev + n, dtype=dtype)
    gx[torch.arange(k, k + n), torch.arange(k + n_prev, k + n_prev + n)] = 1
    return ec, fc, gx


def fold_lagsel(lagsel, convsel, ec, fc, gx):
    """``gdn_tree_delta.compose_fold_lagsel`` on the card: one-hot products only (no last-dim slice / cat)."""
    return _mm(_mm(_mm(lagsel, ec), convsel), fc) + _mm(lagsel, gx)


def ref_adaptive_tree(lq: torch.Tensor, n: int):
    """Host best-first reference on the quantized edges ``lq [E, K, K]`` (exact integers): node 0 = root; each step
    takes the frontier child with the highest path score, ties to the lowest (slot, candidate). Returns
    ``[(parent, depth, cand, score)]`` in selection order."""
    E, K, _ = lq.shape
    L = lq.float().tolist()
    nodes = [(-1, 0, 0, 0.0)]
    front = {(0, c): L[0][0][c] for c in range(K)}
    while len(nodes) < n:
        (s, c), m = max(front.items(), key=lambda kv: (kv[1], -kv[0][0], -kv[0][1]))
        del front[(s, c)]
        dep = nodes[s][1] + 1
        nodes.append((s, dep, c, m))
        t = len(nodes) - 1
        if dep < E and len(nodes) < n:
            for c2 in range(K):
                front[(t, c2)] = m + L[dep][c][c2]
    return nodes


def realized_accept_nodes(nodes, truth_row) -> int:
    """Accepted drafts of a (path-)tree ``[(parent, depth, cand, ...)]`` under the truth ranks of one round."""
    cur, acc = 0, 0
    while acc < len(truth_row):
        nxt = [i for i, nd in enumerate(nodes) if nd[0] == cur and nd[2] == truth_row[acc]]
        if not nxt:
            break
        cur, acc = nxt[0], acc + 1
    return acc


# ---------------------------------------------------------------------------
# collectives (in-graph on the card; simulated on the host)
# ---------------------------------------------------------------------------


def tp_all_gather(x, world: int, group_name):
    out = torch.ops._c10d_functional.all_gather_into_tensor(x, world, group_name)
    return torch.ops._c10d_functional.wait_tensor(out)


def tp_all_reduce(x, group_name):
    out = torch.ops._c10d_functional.all_reduce(x, "sum", group_name)
    return torch.ops._c10d_functional.wait_tensor(out)


# one graph per collective step (an eager spyreccl collective costs ~190 ms: the collective sits inside the graph)
def tp_target_argmax(logits, zpad, keep3, neg3, iota_c3, iota64, e4, col0: int, cols: int, world: int, group_name):
    """This rank's slice ``[col0, col0 + cols)`` of the (all-gathered) logits (whole sticks: the shard is a multiple
    of 64), padded to Vp by the constant input ``zpad`` (or None) -> its first max -> all-gather -> the global first
    max: the same token rows on every rank."""
    part = logits[:, col0 : col0 + cols] if (col0 or cols != logits.shape[-1]) else logits
    if zpad is not None:
        part = torch.cat([part, zpad], -1)
    local = argmax_local(part, keep3, neg3, iota_c3, iota64, e4)
    return argmax_combine(tp_all_gather(local, world, group_name), e4, world)


def tp_draft_topk(logits, keep3, neg3, iota_c3, off3, iota64, kmask, unit, cand_shift, cand_rank, cand_pad, k: int,
                  world: int, group_name):
    local = topk_local(logits, keep3, neg3, iota_c3, off3, iota64, kmask, unit, k)  # [3, R, 64]
    g = tp_all_gather(local, world, group_name).reshape(world, 3, local.shape[1], STICK)
    return topk_merge(g, cand_shift, cand_rank, cand_pad, iota64, unit, world, k)


def tp_embed_nodes(dtok, table, my_rank, chunk_of, off_of, eye_p, n: int, group_name):
    return tp_all_reduce(embed_nodes(dtok, table, my_rank, chunk_of, off_of, eye_p, n), group_name)


def tp_embed_rec(rec, table, my_rank, chunk_of, off_of, e4, group_name):
    return tp_all_reduce(embed_rec(rec, table, my_rank, chunk_of, off_of, e4), group_name)


# ---------------------------------------------------------------------------
# the static round program (orchestration; zero host reads between readouts)
# ---------------------------------------------------------------------------


@dataclass
class SegmentState:
    valid: torch.Tensor  # [B, S]
    delta: torch.Tensor  # [B, 1]
    rec: torch.Tensor  # [B, 64] the pending bonus token (+ accepted count of the last round)
    mask: torch.Tensor  # [B, N, S] attention mask of the next verify over the segment slots
    rope: torch.Tensor  # [B, N, D]
    rope_tab: torch.Tensor  # [B, J, D]
    records: list = field(default_factory=list)  # per round (dtok, path, rec): device tensors, read at readout


class StaticRoundProgram:
    """Host orchestration of N static rounds per segment over W simulated (or real, one per process) ranks.

    The host never reads a device value between :meth:`start_segment` and :meth:`readout`: every call below is a
    graph enqueue with inputs that are device tensors or static constants. ``draft_fn`` and ``verify_fn`` are
    the model forwards (the DFlash2 drafter and the target verify; test stubs on the host):

    * ``draft_fn(state, anchor_emb [B, H], round_k) -> per-rank draft logits [B*E8, Vp]`` (list over ranks)
    * ``verify_fn(emb [B*N, H], mask [B, N, S], rope [B, N, D], slot_base, round_k) -> per-rank target logits
      [B*N, Vp]`` (list over ranks); it writes the round's KV at the shared slots ``slot_base + i``.

    Ranks: ``vocabs[r]`` per rank; collectives are host cat / sum here (``world`` ranks run in this process),
    in-graph functional collectives on the card (one process per rank, same graph bodies).
    """

    def __init__(self, tree: StaticTree, nreq: int, rounds: int, vocabs: Sequence[VocabConsts], tables, *,
                 rope_dim: int, k: Optional[int] = None, compile_fn: Optional[Callable] = None, device="cpu",
                 adaptive: Optional[AdaptiveConsts] = None, draft_cands: bool = False, tp: Optional[tuple] = None):
        """``adaptive``: choose the N verify nodes on the card each round (:func:`adaptive_select`); ``tree`` then
        only fixes the shapes (node count, max depth); ``draft_fn`` returns ``(logits per rank, edge table)``."""
        self.tree, self.nreq, self.rounds = tree, nreq, rounds
        self.a = None if adaptive is None else adaptive.to(device)
        self.draft_cands = draft_cands
        # tp = (group_name, world): ONE rank per process (``vocabs`` = [this rank's]); the collectives run inside
        # the graphs (tp_*). None: every rank in this process, host cat / sum (tests).
        self.tp = tp
        if self.a is not None and (self.a.n != tree.n or self.a.e < tree.max_depth):
            raise ValueError("adaptive consts do not match the shape tree")
        self.world = len(vocabs) if tp is None else int(tp[1])
        self.k = k or (tree.max_rank + 1)
        if any(v.k != self.k for v in vocabs):
            raise ValueError("vocab consts built for a different K")
        self.c = tree_consts(tree, nreq).to(device)
        self.v = [v.to(device) for v in vocabs]
        self.tables = [t.to(device) for t in tables]
        self.device = torch.device(device)
        n = tree.n
        self.slots = STICK * math.ceil(rounds * n / STICK)
        jmax = rounds * (tree.max_depth + 1) + tree.max_depth + 1
        self.jrows = STICK * math.ceil(jmax / STICK)
        self.rope_dim = rope_dim
        z = lambda *s: torch.zeros(*s, dtype=F16)  # noqa: E731
        self.place, self.tree_at = [], []
        tm = torch.zeros(n, n, dtype=F16)
        for c_ in range(n):
            for a in tree.path(c_):
                tm[c_, a] = 1
        for kk in range(rounds):
            p = z(STICK, self.slots)
            t = z(n, self.slots)
            for i in range(n):
                p[i, kk * n + i] = 1
            t[:, kk * n : kk * n + n] = tm
            self.place.append(p.to(device))
            self.tree_at.append(t.to(device))
        self.tree_zero = torch.zeros(n, self.slots, dtype=F16, device=device)
        self.iota_j = torch.arange(self.jrows, dtype=F16).reshape(1, 1, self.jrows).to(device)
        wrap = compile_fn or (lambda f: f)
        self.g_argmax_local = wrap(argmax_local)
        self.g_argmax_combine = wrap(argmax_combine)
        self.g_topk_local = wrap(topk_local)
        self.g_topk_merge = wrap(topk_merge)
        self.g_tree_tokens = wrap(tree_tokens)
        self.g_accept = wrap(accept_graph)
        self.g_embed = wrap(embed_nodes)
        self.g_embed1 = wrap(embed_rec)
        self.g_commit = wrap(segment_commit)
        self.g_rope = wrap(round_rope)
        self.g_selectors = wrap(delta_commit_selectors)
        self.g_select = wrap(adaptive_select)
        self.g_topology = wrap(adaptive_topology)
        self.g_atokens = wrap(adaptive_tree_tokens)
        self.g_rinputs = wrap(adaptive_round_inputs)
        self.g_acommit = wrap(adaptive_commit)
        self.g_tp_argmax, self.g_tp_topk = wrap(tp_target_argmax), wrap(tp_draft_topk)
        self.g_tp_embed, self.g_tp_embed1 = wrap(tp_embed_nodes), wrap(tp_embed_rec)
        self.enqueued = 0  # graph calls issued

    # -- collectives over the in-process ranks
    @staticmethod
    def _gather(parts):
        return torch.cat(parts, dim=0)

    @staticmethod
    def _reduce(parts):
        out = parts[0]
        for p in parts[1:]:
            out = out + p
        return out

    def _call(self, fn, *args):
        self.enqueued += 1
        return fn(*args)

    def target_argmax(self, logits_per_rank):
        e4 = self.c.e4
        if self.tp is not None:
            v = self.v[0]
            lg = logits_per_rank[0]
            full = lg.shape[-1] != v.vp  # the gathered full-vocab logits: this rank's columns in-graph
            cols = min(v.shard, lg.shape[-1] - v.rank * v.shard) if full else v.vp  # a short last shard
            zpad = None
            if cols < v.vp:
                key = ("zpad", lg.shape[0], v.vp - cols, lg.dtype)
                zpad = self.__dict__.setdefault("_zpads", {}).get(key)
                if zpad is None:
                    zpad = self._zpads[key] = torch.zeros(lg.shape[0], v.vp - cols, dtype=lg.dtype, device=lg.device)
            return self._call(self.g_tp_argmax, lg, zpad, v.keep3, v.neg3, v.iota_c3, v.iota64, e4,
                              v.rank * v.shard if full else 0, cols, self.world, self.tp[0])
        local = [self._call(self.g_argmax_local, lg, v.keep3, v.neg3, v.iota_c3, v.iota64, e4)
                 for lg, v in zip(logits_per_rank, self.v)]
        return self._call(self.g_argmax_combine, self._gather(local), e4, self.world)

    def draft_topk(self, logits_per_rank):
        e4 = self.c.e4
        if self.tp is not None:
            v = self.v[0]
            return self._call(self.g_tp_topk, logits_per_rank[0], v.keep3, v.neg3, v.iota_c3, v.off3, v.iota64,
                              v.kmask, v.unit, v.cand_shift, v.cand_rank, v.cand_pad, self.k, self.world, self.tp[0])
        local = [self._call(self.g_topk_local, lg, v.keep3, v.neg3, v.iota_c3, v.off3, v.iota64, v.kmask, v.unit,
                            self.k) for lg, v in zip(logits_per_rank, self.v)]
        v0 = self.v[0]
        return self._call(self.g_topk_merge, torch.stack(local, 0), v0.cand_shift, v0.cand_rank, v0.cand_pad,
                          v0.iota64, v0.unit, self.world, self.k)

    def embed_tokens(self, dtok):
        if self.tp is not None:
            v = self.v[0]
            return self._call(self.g_tp_embed, dtok, self.tables[0], v.my_rank, v.chunk_of, v.off_of, self.c.eye_p,
                              self.tree.n, self.tp[0])
        parts = [self._call(self.g_embed, dtok, t, v.my_rank, v.chunk_of, v.off_of, self.c.eye_p, self.tree.n)
                 for t, v in zip(self.tables, self.v)]
        return self._reduce(parts)

    def embed_rec(self, rec):
        if self.tp is not None:
            v = self.v[0]
            return self._call(self.g_tp_embed1, rec, self.tables[0], v.my_rank, v.chunk_of, v.off_of, self.c.e4,
                              self.tp[0])
        parts = [self._call(self.g_embed1, rec, t, v.my_rank, v.chunk_of, v.off_of, self.c.e4)
                 for t, v in zip(self.tables, self.v)]
        return self._reduce(parts)

    def start_segment(self, rec0: torch.Tensor, rope_tab: torch.Tensor) -> SegmentState:
        """``rec0 [B, 64]``: the pending token per request (host-encoded, one H2D); ``rope_tab [B, J, D]``: RoPE
        rows of positions ``P0[b] + j`` (one H2D per segment)."""
        nreq = self.nreq
        valid = torch.zeros(nreq, self.slots, dtype=F16, device=self.device)
        delta = torch.zeros(nreq, 1, dtype=F16, device=self.device)
        rope_tab = rope_tab.to(self.device)
        mask = self.tree_at[0].unsqueeze(0).expand(nreq, -1, -1).contiguous()
        rope = self._call(self.g_rope, delta, self.c.depth_col, self.iota_j, rope_tab)
        return SegmentState(valid, delta, rec0.to(self.device), mask, rope, rope_tab)

    def run_round_adaptive(self, st: SegmentState, kk: int, draft_fn, verify_fn):
        c, a, n = self.c, self.a, self.tree.n
        anchor = self.embed_rec(st.rec)
        out, edges = draft_fn(st, anchor, kk)
        # draft_fn returns per-rank logits (the program takes the lattice top-K) or, ``draft_cands``, the merged
        # candidate rows [B*E8, 4, 64] directly (a drafter that builds its own lattice, stf_e3.ResidentDrafter)
        cands = out if self.draft_cands else self.draft_topk(out)
        par, dep, cand, score = self._call(self.g_select, edges, a.u_slot, a.iota_s3, a.iota_l3, a.iota64, a.iota_r3,
                                           a.unit, a.negf3, a.par0, n, a.e, a.k)
        (par_t, anc_t, anc, depth_row, score_row, tree_block, anc5, strict5, lagsel, depth_oh,
         q_depth) = self._call(self.g_topology, par, dep, a.iota_col, a.iota_row, a.eye_np, a.root, a.nonroot, a.real,
                               a.lanepos, a.iota_d4, a.q_nonnode, a.lag_r, a.lag_l, c.shift_q, c.conv_blk, a.eye5, n)
        # the round's device topology, for a verify_fn that feeds the real target (stf_e3_worker: the delta GDN plan)
        self.round_ctx = dict(par=par, dep=dep, cand=cand, anc5=anc5, strict5=strict5, lagsel=lagsel)
        dtok = self._call(self.g_atokens, cands, st.rec, dep, cand, a.iota_e3, a.iota_k3, a.root, c.e4, self.nreq)
        mask, rope = self._call(self.g_rinputs, st.valid, st.delta, tree_block, dep, self.place[kk], a.eye_np,
                                self.iota_j, st.rope_tab, n)
        emb = self.embed_tokens(dtok)
        self.round_ctx["dtok"] = dtok
        tgt = self.target_argmax(verify_fn(emb, mask, rope, kk * n, kk))
        sel, path, rec = self._call(self.g_accept, tgt, dtok, c.eye_n, c.e4, par_t, anc_t, anc, a.root, a.nonroot,
                                    a.real, depth_row, score_row)
        sels = self._call(self.g_selectors, sel, path, rec, c.e4, c.eye_p, depth_oh, c.shift_q, c.q_isconv, c.q_r,
                          q_depth, c.k3, c.conv_blk)
        st.valid, st.delta = self._call(self.g_acommit, st.valid, st.delta, path, rec, self.place[kk], c.e4)
        st.rec = rec
        st.records.append((dtok, path, rec, sel, sels, dict(par=par, dep=dep, cand=cand, score=score, anc5=anc5,
                                                            strict5=strict5, lagsel=lagsel, mask=mask)))
        return st

    def run_round(self, st: SegmentState, kk: int, draft_fn, verify_fn, gdn_selectors: bool = True):
        if self.a is not None:
            return self.run_round_adaptive(st, kk, draft_fn, verify_fn)
        c = self.c
        anchor = self.embed_rec(st.rec)
        top = self.draft_topk(draft_fn(st, anchor, kk))
        dtok = self._call(self.g_tree_tokens, top, st.rec, c.rank_sel, c.depth_sel, c.root, c.e4, self.nreq)
        emb = self.embed_tokens(dtok)
        tgt = self.target_argmax(verify_fn(emb, st.mask, st.rope, kk * self.tree.n, kk))
        sel, path, rec = self._call(self.g_accept, tgt, dtok, c.eye_n, c.e4, c.par_t, c.anc_t, c.anc, c.root,
                                    c.nonroot, c.real, c.depth_row, c.score_row)
        sels = None
        if gdn_selectors:
            sels = self._call(self.g_selectors, sel, path, rec, c.e4, c.eye_p, c.depth_oh, c.shift_q, c.q_isconv,
                              c.q_r, c.q_depth, c.k3, c.conv_blk)
        nxt = self.tree_at[kk + 1] if kk + 1 < self.rounds else self.tree_zero
        st.valid, st.delta, st.mask, st.rope = self._call(self.g_commit, st.valid, st.delta, path, rec,
                                                          self.place[kk], nxt, c.depth_col, self.iota_j,
                                                          st.rope_tab, c.e4)
        st.rec = rec
        st.records.append((dtok, path, rec, sel, sels))
        return st

    def readout(self, st: SegmentState, eos: Optional[int] = None):
        """The one host read of the segment: per request the accepted token ids in order (path drafts by depth,
        then the bonus), cut after the first EOS (the overshoot past it is discarded: lossless)."""
        shard = self.v[0].shard
        dec = lambda r, c, o: int(r) * shard + ARGMAX_CHUNK * int(c) + int(o)  # noqa: E731
        out = [[] for _ in range(self.nreq)]
        done = [False] * self.nreq
        for dtok, path, rec, *_ in st.records:
            dt, pa, rc = dtok.to("cpu").float(), path.to("cpu").float(), rec.to("cpu").float()
            for b in range(self.nreq):
                if done[b]:
                    continue
                # parent-first node order: along one path the node index grows with depth (static and adaptive)
                nodes = [i for i in range(1, self.tree.n) if pa[b, i] > 0]
                toks = [dec(dt[b, 0, i], dt[b, 1, i], dt[b, 2, i]) for i in nodes]
                toks.append(dec(rc[b, 0], rc[b, 1], rc[b, 2]))
                for t in toks:
                    out[b].append(t)
                    if eos is not None and t == eos:
                        done[b] = True
                        break
        return out


# ---------------------------------------------------------------------------
# host references (plain integer torch; what the device graphs must equal bit for bit)
# ---------------------------------------------------------------------------


def encode_token(tok: int, shard: int):
    r, local = divmod(int(tok), shard)
    c, o = divmod(local, ARGMAX_CHUNK)
    return r, c, o


def ref_argmax(logits_full: torch.Tensor) -> torch.Tensor:
    """First index of the max over the unpadded vocabulary (``torch.max`` semantics)."""
    x = logits_full.float()
    m = x.max(dim=-1, keepdim=True).values
    idx = torch.arange(x.shape[-1]).expand_as(x)
    return torch.where(x == m, idx, torch.full_like(idx, x.shape[-1])).min(dim=-1).values


def ref_topk(logits_full: torch.Tensor, k: int):
    """Top-k ids per row, value desc then id asc (stable)."""
    x = logits_full.float()
    order = torch.sort(-x, dim=-1, stable=True).indices
    return order[:, :k]


def ref_tree_accept(tree: StaticTree, draft_ids: Sequence[int], target_ids: Sequence[int]):
    """Greedy tree accept walk (sgl-kernel VerifyTreeGreedy): from the root, move to the child whose draft token
    equals the target's argmax at the current node; returns (accepted node, path, accepted drafts, bonus)."""
    children = [[] for _ in range(tree.n)]
    for i in range(1, tree.n):
        children[tree.parents[i]].append(i)
    cur, path = 0, [0]
    while True:
        want = target_ids[cur]
        nxt = [c for c in children[cur] if draft_ids[c] == want]
        if not nxt:
            break
        cur = nxt[0]
        path.append(cur)
    return cur, path, len(path) - 1, int(target_ids[cur])


def sglang_retrieve(tree: StaticTree):
    """sglang's ``retrieve_index / next_token / next_sibling`` for one tree (node order = verify row order)."""
    nxt, sib = [-1] * tree.n, [-1] * tree.n
    last_child = {}
    for i in range(1, tree.n):
        p = tree.parents[i]
        if p in last_child:
            sib[last_child[p]] = i
        else:
            nxt[p] = i
        last_child[p] = i
    return list(range(tree.n)), nxt, sib


# ---------------------------------------------------------------------------
# static-tree optimizer (offline, host)
# ---------------------------------------------------------------------------


def rank_prefix_counts(truth: torch.Tensor, max_depth: int, weights: Optional[torch.Tensor] = None) -> dict:
    """``truth [R, E]``: per round the candidate rank (index in the position's unary-sorted top-K) of the target's
    greedy token at each draft position given the true prefix (-1: not among the candidates). Returns
    ``{rank tuple: weight}`` for every true prefix up to ``max_depth``: a static tree accepts depth ``d`` in a
    round iff the round's ``d``-prefix is a node."""
    out: dict = {}
    t = truth.tolist()
    w = [1.0] * len(t) if weights is None else weights.tolist()
    for row, wt in zip(t, w):
        pre = ()
        for r in row[:max_depth]:
            if r < 0:
                break
            pre = pre + (int(r),)
            out[pre] = out.get(pre, 0.0) + wt
    return out


def expected_prefix_mass(P: torch.Tensor, max_nodes: int, max_depth: int) -> dict:
    """Smoothed alternative: ``P [R, E, K, K]`` edge acceptance probabilities (selector_trainer's
    ``P[b, e, p, c]``; slot 0 reads row ``p = 0``) -> ``{rank tuple: sum over rounds of its path probability}``
    for the best-first frontier (enough tuples to choose ``max_nodes``)."""
    R, E, K, _ = P.shape
    mass: dict = {}
    for b in range(R):
        heap = [(-float(P[b, 0, 0, c]), (c,), float(P[b, 0, 0, c])) for c in range(K)]
        heapq.heapify(heap)
        taken = 0
        while heap and taken < 4 * max_nodes:
            _, t, pp = heapq.heappop(heap)
            mass[t] = mass.get(t, 0.0) + pp
            taken += 1
            e = len(t)
            if e < min(E, max_depth):
                for c2 in range(K):
                    q = pp * float(P[b, e, t[-1], c2])
                    heapq.heappush(heap, (-q, t + (c2,), q))
    return mass


def optimize_static_tree(mass: dict, n_nodes: int, max_depth: int = 7, max_rank: int = STICK) -> StaticTree:
    """The static tree of ``n_nodes`` (root included) maximizing the expected accepted drafts
    ``sum_{node} mass(node)``. Mass never grows along an extension (a prefix is accepted whenever its extension
    is), so taking the heaviest tuples best-first (ties: shorter, then lexicographic) is prefix-closed and
    optimal."""
    cand = [(t, m) for t, m in mass.items() if len(t) <= max_depth and max(t) < max_rank]
    chosen = set()
    frontier = [(-m, len(t), t) for t, m in cand if len(t) == 1]
    by_parent: dict = {}
    for t, m in cand:
        by_parent.setdefault(t[:-1], []).append((t, m))
    heapq.heapify(frontier)
    while frontier and len(chosen) < n_nodes - 1:
        _, _, t = heapq.heappop(frontier)
        chosen.add(t)
        for c, m in by_parent.get(t, []):
            heapq.heappush(frontier, (-m, len(c), c))
    return StaticTree.from_rank_paths(sorted(chosen))


def realized_accept(tree: StaticTree, truth: torch.Tensor) -> torch.Tensor:
    """Accepted draft tokens per round of a static tree under the truth ranks ``[R, E]``."""
    nodes = set(tree.rank_paths())
    out = []
    for row in truth.tolist():
        pre, acc = (), 0
        for r in row[: tree.max_depth]:
            if r < 0 or pre + (int(r),) not in nodes:
                break
            pre = pre + (int(r),)
            acc += 1
        out.append(acc)
    return torch.tensor(out, dtype=torch.float64)


__all__ = [
    "AdaptiveConsts", "DEFAULT_TREE16", "SegmentState", "adaptive_commit", "adaptive_consts", "adaptive_round_inputs",
    "adaptive_select", "adaptive_topology", "adaptive_tree_tokens", "edge_table", "fold_lagsel", "fold_lagsel_consts", "quantize_edge_scores",
    "realized_accept_nodes", "ref_adaptive_tree", "StaticRoundProgram", "StaticTree", "TreeConsts", "VocabConsts",
    "accept_graph", "argmax_combine", "argmax_local", "chain_tree", "chunk_argmax_stats", "chunk_stats", "lane_argmax", "delta_commit_selectors",
    "embed_nodes", "embed_onehot", "embed_rec", "encode_token", "expected_prefix_mass", "node_token_cols", "optimize_static_tree",
    "pick_rows", "rank_prefix_counts", "realized_accept", "ref_argmax", "ref_topk", "ref_tree_accept", "round_rope",
    "segment_commit", "sglang_retrieve", "topk_local", "topk_merge", "tree_consts", "tree_tokens", "vocab_consts",
]
