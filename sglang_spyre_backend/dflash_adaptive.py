"""Per-round verify shape of the Spyre DFlash2 worker, priced from live costs (``SPYRE_DFLASH_ADAPTIVE=1``).

Port of the H100 hybrid's width policy (``dflash_harness.policy.WidthPolicy`` over EAGLE-4's ``LiveCosts`` and
``CostModel.verify_num_paged``) to the Spyre E2 worker (``dflash_worker._forward_tree``). What is kept:

- the shape ladder is fixed up front and every shape is compiled before timing (``dflash_harness.config.verify_widths``
  / ``widths_at``: a small precompiled set; here ``SPYRE_DFLASH_ADAPTIVE_SHAPES``, default ``chain8,tree8,tree12,tree16``);
- live costs per shape from served rounds (``LiveCosts`` cells per (bucket, width); here per (GDN form, shape), with
  the round split into draft ms and verify ms), seeded by forcing every shape a few times (``LiveCosts.seed_width``)
  and cached on disk per setup (``cost_cache``);
- the acceptance estimate from the lattice's path probabilities (``_LaggedScores``: the cumulative path probability
  of each verify row, root first; DFlash2's selector softmax over the top-k candidates). On Spyre the round already
  syncs on the host to build the tree, so the scores are this round's, not lagged.

What is Spyre-specific:

- the shapes are (kind, n): a DFlash2 chain (``chain``, the selector's greedy walk, as E1b) or the device-adaptive
  best-first tree (``stf_dflash_tree.build_tree``) cut to ``n`` nodes. Best-first is prefix-closed and parent-first, so
  the ``n``-node tree is the first ``n`` nodes of the widest one (:func:`slice_tree`): ONE selection per round prices
  every tree budget (``E(n) = sum_{i<n} exp(score_i / 8)``).
- the decision maximizes expected committed tokens per round ms, ``(cal_s * E_s + 1) / (draft_s + verify_s)``, over
  the ladder (design §6 item 4, the launch-priced model: wall ms per shape already holds launches x host us + device
  time). ``cal_s`` is the realized / predicted accepted drafts of shape ``s`` so far (the selector softmax over the top
  k is over-confident). EAGLE-4's ratio thresholds (2.0 tokens per unit of verify-cost ratio at bs1) are a GPU tuning;
  the direct rate is the quantity the run is scored on.
- cost tables are keyed by the GDN verify form (:func:`gdn_form`: node / delta / delta-fold2 / levels / fused), so a
  run with the delta form re-prices instead of reusing node-path costs.

The verify itself is unchanged (greedy tree accept), so every shape is lossless.

Env: ``SPYRE_DFLASH_ADAPTIVE=1`` (needs ``SPYRE_DFLASH_TREE=N`` = the widest tree and ``--speculative-num-draft-tokens
N``); ``SPYRE_DFLASH_ADAPTIVE_SHAPES`` (ladder); ``SPYRE_DFLASH_ADAPTIVE_SEED`` (timed samples per shape before the
model decides, default 3; the first run of each shape is never timed: it compiles); ``SPYRE_DFLASH_ADAPTIVE_CACHE``
(directory of the per-form cost cache; default none); ``SPYRE_DFLASH_ADAPTIVE_COSTS`` (JSON ``{"tree16": [draft_ms,
verify_ms], ...}``: a fixed table, no live timing; tests and what-if runs); ``SPYRE_DFLASH_ADAPTIVE_FORCE`` (one shape
every round, timed: a static run through the same code).
"""

from __future__ import annotations

import json
import logging
import math
import os
import statistics
from collections import Counter, defaultdict, deque
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import torch

logger = logging.getLogger(__name__)

ENV = "SPYRE_DFLASH_ADAPTIVE"
DEFAULT_SHAPES = "chain8,tree8,tree12,tree16"
SCORE_SCALE = 8.0  # stf_resident.SCORE_SCALE: quantized edge score = round(8 * log p)
WINDOW = 32  # live samples kept per shape (median)
CAL_PRIOR = 64.0  # calibration shrinkage weight, in predicted accepted drafts (~16 rounds)


def enabled() -> bool:
    return os.environ.get(ENV, "0") == "1"


@dataclass(frozen=True, order=True)
class Shape:
    kind: str  # "chain" | "tree"
    n: int  # verify rows (root included)

    @property
    def name(self) -> str:
        return f"{self.kind}{self.n}"

    @staticmethod
    def parse(text: str) -> "Shape":
        text = text.strip()
        for kind in ("chain", "tree"):
            if text.startswith(kind):
                n = int(text[len(kind):])
                if n < 2:
                    raise ValueError(f"shape {text!r}: n must be >= 2")
                return Shape(kind, n)
        raise ValueError(f"shape {text!r}: expected chain<N> or tree<N>")


def parse_shapes(text: Optional[str] = None) -> Tuple[Shape, ...]:
    text = text if text is not None else os.environ.get("SPYRE_DFLASH_ADAPTIVE_SHAPES", DEFAULT_SHAPES)
    shapes = tuple(sorted({Shape.parse(t) for t in text.split(",") if t.strip()}, key=lambda s: (s.n, s.kind)))
    if not shapes:
        raise ValueError("SPYRE_DFLASH_ADAPTIVE_SHAPES is empty")
    return shapes


def verify_rows(shapes: Iterable[Shape]) -> Tuple[int, ...]:
    return tuple(sorted({s.n for s in shapes}))


def extra_verify_rows(server_args) -> Tuple[int, ...]:
    """The ladder's verify row counts, for the attention warmup's query buckets (``spec_row_counts``); () when off."""
    if not enabled():
        return ()
    algorithm = str(getattr(server_args, "speculative_algorithm", "") or "").upper()
    if "DFLASH" not in algorithm:
        return ()
    return verify_rows(parse_shapes())


def gdn_form() -> str:
    """The GDN tree-verify form the run uses (gdn_backend's dispatch order): cost tables are kept per form."""
    env = os.environ
    if env.get("SPYRE_GDN_TREE_DELTA", "0") == "1":
        return "delta-fold2" if env.get("SPYRE_GDN_TREE_DELTA_DEFER", "0") == "1" else "delta"
    if env.get("SPYRE_GDN_TREE_LEVELS", "0") == "1":
        return "levels"
    if env.get("SPYRE_GDN_TREE_FUSED", "0") == "1":
        return "fused-" + env.get("SPYRE_GDN_TREE_FUSED_MODE", "full")
    return "node" if env.get("SPYRE_GDN_DEVICE", "0") == "1" else "host"


# --------------------------------------------------------------------------- acceptance estimates


def tree_gains(score: Sequence[float], n_max: int) -> List[float]:
    """Expected accepted drafts of the best-first tree cut to ``n`` nodes, for n = 1 .. n_max (index n - 1).

    ``score``: the selection-order quantized path scores (root first, root 0). A node is accepted iff its whole path
    matches, so E[accepted] = sum of the selected nodes' path probabilities (EAGLE-4's cumulative verify score)."""
    out, acc = [0.0], 0.0
    for i in range(1, n_max):
        acc += math.exp(float(score[i]) / SCORE_SCALE) if i < len(score) else 0.0
        out.append(acc)
    return out


def tree_nodes(scores: torch.Tensor, n: int, k_use: int = 4) -> list:
    """The ``n``-node best-first tree over one request's lattice ``scores [E, K, K]`` as ``[(parent, depth, cand,
    score)]`` in selection order: the host reference (``stf_resident.ref_adaptive_tree``, bit-equal to
    ``stf_dflash_tree.build_tree``'s selection) on the same quantized, ``k_use``-cut table. Every smaller budget is a
    prefix, so one call prices every tree shape without building a tree."""
    from sglang_spyre_backend import stf_resident as S

    lq = S.quantize_edge_scores(torch.log_softmax(scores.float(), dim=-1))
    lq[..., k_use:] = -1e4
    return S.ref_adaptive_tree(lq, n)


def tree_scores(scores: torch.Tensor, n: int, k_use: int = 4) -> List[float]:
    """Selection-order path scores of :func:`tree_nodes`."""
    return [float(r[3]) for r in tree_nodes(scores, n, k_use)]


def on_chain(nodes: Sequence, path: Sequence[int]) -> List[int]:
    """Per tree node: 1 if it lies on the selector's greedy chain (its candidates along its path are the chain's),
    else 0 (a sibling branch). The root counts as on the chain."""
    out = [1]
    for parent, depth, cand, _ in nodes[1:]:
        parent, depth = int(parent), int(depth)
        out.append(int(out[parent] == 1 and depth - 1 < len(path) and int(cand) == int(path[depth - 1])))
    return out


# per-node calibration: realized acceptance of a verified node vs its predicted path probability, binned by the
# predicted log-probability and by on-chain vs sibling (the selector softmax is over-confident on its top path and
# under-confident on siblings: what a static per-shape ratio cannot express)
LOGP_EDGES = (-0.125, -0.25, -0.5, -1.0, -2.0, -3.0, -5.0)
NODE_PRIOR = 8.0  # pseudo-observations per bin at predicted = realized


class NodeCalibration:
    def __init__(self):
        self.pred = defaultdict(float)
        self.real = defaultdict(float)

    @staticmethod
    def bin(logp: float, kind: int) -> Tuple[int, int]:
        return kind, sum(1 for e in LOGP_EDGES if logp < e)

    def ratio(self, b) -> float:
        return (self.real[b] + NODE_PRIOR) / (self.pred[b] + NODE_PRIOR)

    def p(self, logp: float, kind: int) -> float:
        return min(1.0, math.exp(logp) * self.ratio(self.bin(logp, kind)))

    def update(self, logp: float, kind: int, hit: bool) -> None:
        b = self.bin(logp, kind)
        self.pred[b] += math.exp(logp)
        self.real[b] += float(hit)


@dataclass
class RoundEstimate:
    gains: Dict[Shape, float]  # raw expected accepted drafts per shape (selector path probabilities)
    nodes: Dict[Shape, List[Tuple[float, int]]]  # per shape, its non-root rows: (log path prob, on-chain)
    path: List[int]  # the greedy chain's candidate ranks
    cum: List[float]  # the chain's quantized cumulative path scores
    edges: Optional[torch.Tensor] = None  # predictor tree selection: the quantized edge table the tree is built on
    tree_nodes: Optional[list] = None  # n-gram (DForkTree) selection: the widest tree's nodes; shape n = first n
    tree_k: int = 0  # n-gram selection: candidate lanes per node


def chain_path(scores: torch.Tensor) -> Tuple[List[int], List[float]]:
    """The selector's greedy walk (``dflash_spyre.greedy_walk``) over one request's lattice ``scores [E, K, K]``, and
    the quantized cumulative path score of each position (``stf_resident.quantize_edge_scores`` of the edge
    log-softmax, the same table the tree selects from)."""
    from sglang_spyre_backend import stf_resident as S

    lq = S.quantize_edge_scores(torch.log_softmax(scores.float(), dim=-1)).float()
    idx = int(scores[0, 0].argmax())
    path, cum, total = [idx], [], float(lq[0, 0, idx])
    cum.append(total)
    for e in range(1, scores.shape[0]):
        nxt = int(scores[e, idx].argmax())
        total += float(lq[e, idx, nxt])
        idx = nxt
        path.append(idx)
        cum.append(total)
    return path, cum


def chain_gains(cum: Sequence[float], n_max: int) -> List[float]:
    """Expected accepted drafts of the chain's first ``n - 1`` positions, n = 1 .. n_max."""
    out, acc = [0.0], 0.0
    for d in range(1, n_max):
        acc += math.exp(float(cum[d - 1]) / SCORE_SCALE) if d - 1 < len(cum) else 0.0
        out.append(acc)
    return out


# --------------------------------------------------------------------------- tree shapes


def _tree(tokens, parents, depth, cand, score):
    from sglang_spyre_backend import stf_resident as S
    from sglang_spyre_backend.stf_dflash_tree import DFlashTree

    n = len(parents)
    mask = torch.zeros(1, n, n, dtype=torch.bool)
    for i in range(n):
        j = i
        while j >= 0:
            mask[0, i, j] = True
            j = parents[j]
    ri, nx, sb = S.sglang_retrieve(SimpleNamespace(parents=tuple(parents), n=n))  # needs parents only
    as_row = lambda v: torch.tensor([v], dtype=torch.long)  # noqa: E731
    return DFlashTree(tokens.reshape(1, n).long(), [list(parents)], depth.reshape(1, n).long(),
                      cand.reshape(1, n).long(), score.reshape(1, n), mask, as_row(ri), as_row(nx), as_row(sb))


def slice_tree(tree, n: int):
    """The first ``n`` nodes of a best-first tree (bs 1): the ``n``-node best-first tree (prefix-closed)."""
    if n == tree.n:
        return tree
    parents = [int(p) for p in tree.parents[0][:n]]
    if any(p >= i for i, p in enumerate(parents)):
        raise ValueError("slice_tree needs parent-first rows")
    return _tree(tree.tokens[0, :n], parents, tree.depth[0, :n], tree.cand[0, :n], tree.score[0, :n])


def build_tree_edges(cand_ids: torch.Tensor, lq: torch.Tensor, anchor: int, n: int, k_use: int = 4):
    """``stf_dflash_tree.build_tree`` (bs 1) over a given quantized edge table ``lq [E, K, K]`` (the predictor's)
    instead of the selector softmax's: the same device-adaptive selection graph (stf_resident.adaptive_select, eager
    on the host), the same outputs."""
    from sglang_spyre_backend import stf_dflash_tree as sdt
    from sglang_spyre_backend import stf_resident as S

    E, K = lq.shape[0], lq.shape[-1]
    a = sdt._consts(n, E, K, torch.device("cpu"))
    table = S.edge_table(lq[None].to(torch.float16))
    table[:, :, k_use:] = S.PADL
    par, dep, cand, score = S.adaptive_select(table, a.u_slot, a.iota_s3, a.iota_l3, a.iota64, a.iota_r3, a.unit,
                                              a.negf3, a.par0, n, E, K)
    par, dep, cand, score = (t.float()[0, :n] for t in (par, dep, cand, score))
    par_i, dep_i, cand_i = par.long(), dep.long(), cand.long()
    flat = cand_ids.long().reshape(-1)
    tokens = flat[(dep_i - 1).clamp_min(0) * K + cand_i]
    tokens[0] = int(anchor)
    return _tree(tokens, [int(x) for x in par_i], dep_i, cand_i, score)


def chain_tree(cand_ids: torch.Tensor, path: Sequence[int], cum: Sequence[float], anchor: int, n: int):
    """The DFlash2 chain (anchor + the greedy walk's first ``n - 1`` tokens) as a parent-linear tree (bs 1)."""
    E = cand_ids.shape[1]
    if n - 1 > E:
        raise ValueError(f"chain{n} needs {n - 1} draft positions, the block has {E}")
    toks = [int(anchor)] + [int(cand_ids[0, e, path[e]]) for e in range(n - 1)]
    cand = [0] + [int(path[e]) for e in range(n - 1)]
    score = [0.0] + [float(c) for c in cum[: n - 1]]
    return _tree(torch.tensor(toks), list(range(-1, n - 1)), torch.arange(n), torch.tensor(cand),
                 torch.tensor(score))


_KINDS = ("chain", "tree")


def packed_size(n_max: int) -> int:
    return 2 + 3 * n_max


def pack_tree(shape: Shape, tree, n_max: int) -> torch.Tensor:
    """Rank 0's round shape and tree as one fixed-size int64 tensor (one TP broadcast per round)."""
    k = shape.n
    out = torch.zeros(packed_size(n_max), dtype=torch.int64)
    out[0], out[1] = k, _KINDS.index(shape.kind)
    out[2 : 2 + k] = tree.tokens.reshape(-1)
    out[2 + n_max : 2 + n_max + k] = torch.tensor(tree.parents[0])
    out[2 + 2 * n_max : 2 + 2 * n_max + k] = tree.depth.reshape(-1)
    return out


def unpack_tree(packed: torch.Tensor, n_max: int):
    """:func:`pack_tree`'s inverse: ``(shape, tree)`` with tokens, parents, depth and the tree mask (the verify's
    inputs; cand / score are not sent)."""
    k = int(packed[0])
    shape = Shape(_KINDS[int(packed[1])], k)
    parents = [int(x) for x in packed[2 + n_max : 2 + n_max + k]]
    tree = _tree(packed[2 : 2 + k], parents, packed[2 + 2 * n_max : 2 + 2 * n_max + k],
                 torch.zeros(k, dtype=torch.long), torch.zeros(k))
    return shape, tree


# --------------------------------------------------------------------------- N5: explicit Spyre cost model

ROW_STEPS = ((16, 1.0), (32, 1.15), (64, 1.45), (128, 2.0))  # dense rows: flat to 16, x1.3-1.6 at 64 (32: interp.)


@dataclass
class SpyreCostModel:
    """N5 (design research-novel-drafter.md): one round's cost from Spyre's own terms instead of a latency table.

        C(shape) = draft(block) + max(H, D) + tail
        H = n_AR * c_AR + n_launch(n) * c_launch                    host: blocking all-reduces + launches
        D = dense(n) + gdn(n) + fixed_device                           device: step-function rows
        dense(n) = dense16 * step(n)            (flat to 16 rows, then the row knees in ROW_STEPS)
        gdn(n) = layers * gdn16 * (a + b n) / (a + 16 b)               (delta form: one graph per layer, row-linear)
              or layers * n * node_ms                                   (node path: one graph per node per layer)

    Defaults are the profiled E2-delta round (stf/iters/01/profile_e2d.md, tree16, TP4, rank 0): dense16 96.1 ms
    (GDN MLP/in-proj/conv/waits + attention MLP/qkv/o-proj + lm_head), gdn16 1.93 ms/layer x 48 (fold2 graph),
    fixed device 39.8 (collective waits 28 + memcpy 10.6 + attention core), 129 all-reduces at ~1 ms of host each,
    913 verify launches; the row slope of the delta graph from delta_lander's probe (0.70 / 1.50 ms per layer at 8 /
    16 rows: a = 0.6, b = 0.1). ``tail`` and the per-shape residuals are calibrated on measured rounds
    (:meth:`calibrate`); ``overhead`` (wall per round outside draft + verify) enters the decision only through the
    live throughput. Shapes never measured (24 / 32 rows, a block-16 drafter) are priced by the model."""

    form: str = "delta-fold2"
    draft: Dict[int, float] = None  # block -> draft ms (incl. the host tree build)
    n_ar: int = 129
    c_ar: float = 1.0
    n_launch: int = 913
    c_launch: float = 0.06  # exposed host ms per launch (the rest overlaps the device)
    launch_per_row: int = 0  # node path: + layers launches per verify row
    dense16: float = 96.1
    steps: Tuple = ROW_STEPS
    layers: int = 48
    gdn16: float = 1.93
    gdn_a: float = 0.6
    gdn_b: float = 0.1
    node_ms: float = 0.0  # node path: device + exposed host ms per node per layer
    fixed_device: float = 39.8
    tail: float = 11.0
    residual: Dict[str, float] = None

    def __post_init__(self):
        self.draft = dict(self.draft or {8: 46.5, 16: 49.0})
        self.residual = dict(self.residual or {})

    @staticmethod
    def for_form(form: str) -> "SpyreCostModel":
        if form.startswith("delta"):
            return SpyreCostModel(form=form)
        # node path (E1b chain8 240.1 / E2-node tree16 288.5 verify ms): one graph per node per layer
        # (fitted: per-node graphs dominate the row slope, 6.06 ms per row = 48 layers x 0.126 ms; tail = the mean
        # residual of the two measured shapes)
        return SpyreCostModel(form=form, gdn16=0.0, node_ms=0.126, n_launch=865, launch_per_row=48, tail=45.8,
                              draft={8: 44.7, 16: 47.0})

    def step(self, n: int) -> float:
        for knee, f in self.steps:
            if n <= knee:
                return f
        return self.steps[-1][1]

    def host(self, n: int) -> float:
        return self.n_ar * self.c_ar + (self.n_launch + self.launch_per_row * n) * self.c_launch

    def device(self, n: int) -> float:
        gdn = (self.layers * self.gdn16 * (self.gdn_a + self.gdn_b * n) / (self.gdn_a + 16 * self.gdn_b)
               + self.layers * n * self.node_ms)
        return self.dense16 * self.step(n) + gdn + self.fixed_device

    def verify(self, n: int) -> float:
        return max(self.host(n), self.device(n)) + self.tail

    def draft_ms(self, block: int) -> float:
        if block in self.draft:
            return self.draft[block]
        lo = max((b for b in self.draft if b <= block), default=min(self.draft))
        return self.draft[lo]

    def cost(self, shape: Shape, block: int = 8) -> Tuple[float, float]:
        """(draft ms, verify ms) of ``shape`` with a ``block``-position drafter, plus its measured residual."""
        return self.draft_ms(block), self.verify(shape.n) + self.residual.get(shape.name, 0.0)

    def calibrate(self, measured: Dict[str, Sequence[float]], block: int = 8, shrink: float = 0.5) -> Dict[str, float]:
        """Fit ``tail`` (least squares) and the draft ms to measured ``{shape: (draft, verify)}``; keep each shape's
        remaining residual, shrunk by ``shrink`` (the model's row structure carries to unmeasured shapes).
        Returns the residuals before shrinking."""
        if not measured:
            return {}
        rows = [(Shape.parse(k), float(v[0]), float(v[1])) for k, v in measured.items()]
        self.draft[block] = statistics.median(d for _, d, _ in rows)
        base = [self.verify(s.n) - self.tail for s, _, _ in rows]
        self.tail = statistics.mean(v - b for (_, _, v), b in zip(rows, base))
        res = {s.name: v - self.verify(s.n) for s, _, v in rows}
        self.residual = {k: shrink * r for k, r in res.items()}
        return res


# --------------------------------------------------------------------------- live costs


class ShapeCosts:
    """Live (draft ms, verify ms) per (GDN form, shape): the last :data:`WINDOW` timed rounds, median."""

    def __init__(self, shapes: Sequence[Shape], form: str, cache_dir: Optional[str] = None,
                 fixed: Optional[Dict[str, Sequence[float]]] = None, model: Optional[SpyreCostModel] = None,
                 block: int = 8):
        self.model, self.block = model, block
        self.shapes = tuple(shapes)
        self.form = form
        self.cache_dir = cache_dir
        self.fixed = {Shape.parse(k): (float(v[0]), float(v[1])) for k, v in (fixed or {}).items()}
        self.cells: Dict[Shape, deque] = {s: deque(maxlen=WINDOW) for s in self.shapes}
        if cache_dir:
            self.load()

    @property
    def cache_path(self) -> Optional[str]:
        return os.path.join(self.cache_dir, f"dflash-adaptive-{self.form}.json") if self.cache_dir else None

    def load(self) -> bool:
        path = self.cache_path
        if not path or not os.path.exists(path):
            return False
        with open(path) as fh:
            data = json.load(fh)
        for name, rows in data.get("cells", {}).items():
            s = Shape.parse(name)
            if s in self.cells:
                self.cells[s].extend((float(a), float(b)) for a, b in rows)
        logger.info("Spyre DFLASH adaptive: live costs (%s) loaded from %s: %s", self.form, path, self.summary())
        return True

    def save(self) -> None:
        path = self.cache_path
        if not path:
            return
        os.makedirs(os.path.dirname(path), exist_ok=True)
        tmp = path + ".tmp"
        with open(tmp, "w") as fh:
            json.dump({"form": self.form, "cells": {s.name: list(c) for s, c in self.cells.items()}}, fh)
        os.replace(tmp, path)

    def record(self, shape: Shape, draft_ms: float, verify_ms: float) -> None:
        self.cells[shape].append((float(draft_ms), float(verify_ms)))

    def cost(self, shape: Shape) -> Optional[Tuple[float, float]]:
        """A fixed table entry; else with the N5 model: the model's cost plus the shape's measured offset (median of
        live - model, shrunk by k / (k + 3) over k samples; shapes without samples take the mean offset of the
        measured ones), so measurements correct the model and unmeasured shapes stay priced; else the live median."""
        if shape in self.fixed:
            return self.fixed[shape]
        cell = self.cells[shape]
        if self.model is not None:
            d, v = self.model.cost(shape, self.block)
            offs = {}
            for s, c in self.cells.items():
                if c:
                    md, mv = self.model.cost(s, self.block)
                    offs[s] = (statistics.median(a for a, _ in c) - md, statistics.median(b for _, b in c) - mv,
                               len(c))
            if shape in offs:
                od, ov, k = offs[shape]
                w = k / (k + 3.0)
                return d + w * od, v + w * ov
            if offs:
                return (d + statistics.mean(o[0] for o in offs.values()),
                        v + statistics.mean(o[1] for o in offs.values()))
            return d, v
        if not cell:
            return None
        return statistics.median(a for a, _ in cell), statistics.median(b for _, b in cell)

    def summary(self) -> str:
        parts = []
        for s in self.shapes:
            c = self.cost(s)
            parts.append(f"{s.name}=" + ("-" if c is None else f"{c[0]:.1f}+{c[1]:.1f}ms/{len(self.cells[s])}"))
        return " ".join(parts)


# --------------------------------------------------------------------------- the policy


class ShapePolicy:
    """Chooses each round's verify shape (rank 0 decides; the worker broadcasts the tree)."""

    def __init__(self, shapes: Optional[Sequence[Shape]] = None, *, n_max: int, block: int,
                 form: Optional[str] = None, seed: Optional[int] = None, cache_dir: Optional[str] = None,
                 fixed: Optional[Dict[str, Sequence[float]]] = None, force: Optional[str] = None, predictor=None,
                 cost_model: Optional[SpyreCostModel] = None, ngram=None):
        shapes = tuple(shapes) if shapes is not None else parse_shapes()
        for s in shapes:
            if s.n > n_max:
                raise ValueError(f"shape {s.name}: more rows than SPYRE_DFLASH_TREE={n_max}")
            if s.kind == "chain" and s.n > block:
                raise ValueError(f"shape {s.name}: the DFlash2 block has {block - 1} draft positions")
        self.shapes = shapes
        self.n_max = n_max
        self.form = form or gdn_form()
        env = os.environ
        self.seed = int(seed if seed is not None else env.get("SPYRE_DFLASH_ADAPTIVE_SEED", "3"))
        if fixed is None and env.get("SPYRE_DFLASH_ADAPTIVE_COSTS"):
            fixed = json.loads(env["SPYRE_DFLASH_ADAPTIVE_COSTS"])
        if cache_dir is None:
            cache_dir = env.get("SPYRE_DFLASH_ADAPTIVE_CACHE") or None
        force = force if force is not None else (env.get("SPYRE_DFLASH_ADAPTIVE_FORCE") or None)
        self.force = Shape.parse(force) if force else None
        if self.force is not None and self.force not in self.shapes:
            raise ValueError(f"SPYRE_DFLASH_ADAPTIVE_FORCE {force} is not in the ladder")
        model = cost_model
        if model is None and env.get("SPYRE_DFLASH_ADAPTIVE_MODEL", "0") == "1":
            model = SpyreCostModel.for_form(self.form)
        self.costs = ShapeCosts(shapes, self.form, cache_dir, fixed, model=model, block=block)
        self.block = block
        self.cal_mode = env.get("SPYRE_DFLASH_ADAPTIVE_CAL", "node")
        if self.cal_mode not in ("node", "shape", "none"):
            raise ValueError(f"SPYRE_DFLASH_ADAPTIVE_CAL={self.cal_mode}: node, shape or none")
        self.node_cal = NodeCalibration()
        self.predictor = None
        pred = predictor if predictor is not None else env.get("SPYRE_DFLASH_ADAPTIVE_PREDICTOR") or None
        if pred:
            from sglang_spyre_backend.dflash_predictor import LatticeAcceptancePredictor

            self.predictor = LatticeAcceptancePredictor.load(pred, device="cpu") if isinstance(pred, str) else pred
        # which lse the predictor was trained on: "lse16" (logsumexp of the top-16 unary) or "full" (the full-vocab
        # partition; the worker then sets SPYRE_DFLASH_LSE=1 so the drafter's logits head reports it)
        self.pred_lse = "lse16"
        if isinstance(pred, str):
            meta = torch.load(pred, map_location="cpu")
            self.pred_lse = meta.get("lse_mode", "full")
        elif pred is not None:
            self.pred_lse = getattr(pred, "lse_mode", "lse16")
        self.pred_tree = self.predictor is not None and env.get("SPYRE_DFLASH_ADAPTIVE_PRED_TREE", "0") == "1"
        self._hist: Dict = {}
        self.rule = env.get("SPYRE_DFLASH_ADAPTIVE_RULE", "marginal")
        if self.rule not in ("marginal", "ratio"):
            raise ValueError(f"SPYRE_DFLASH_ADAPTIVE_RULE={self.rule}: marginal or ratio")
        self._tok: deque = deque(maxlen=4 * WINDOW)
        self._overhead: deque = deque(maxlen=4 * WINDOW)
        self._last_ms: Optional[float] = None
        oh = env.get("SPYRE_DFLASH_ADAPTIVE_OVERHEAD_MS")  # a fixed overhead (replays / when no wall is reported)
        if oh:
            self._overhead.extend([float(oh)] * 8)
        # SPYRE_DFLASH_ADAPTIVE_NGRAM=<npz>: DForkTree's n-gram PMI rescoring of the tree (dflash_ngram)
        self.ngram = ngram
        if self.ngram is None and env.get("SPYRE_DFLASH_ADAPTIVE_NGRAM"):
            from sglang_spyre_backend.dflash_ngram import NgramPMI

            self.ngram = NgramPMI(env["SPYRE_DFLASH_ADAPTIVE_NGRAM"])
        self.ngram_k = int(env.get("SPYRE_DFLASH_ADAPTIVE_NGRAM_K", "4"))
        self._ms: deque = deque(maxlen=4 * WINDOW)
        self.warm: set = set()  # shapes run at least once in this process (compiled)
        self.warm_keys: set = set()  # compile keys (:meth:`key`) run at least once
        self.pairs = self.form == "delta-fold2"
        self.prev: Optional[int] = None  # the previous round's width (fold2 keys)
        self.boundary_shape = self.shapes[-1]
        self.pred = defaultdict(float)  # per shape: sum of predicted accepted drafts
        self.real = defaultdict(float)  # per shape: sum of realized accepted drafts
        self.hist: Counter = Counter()
        self.rounds = 0
        self.last: Optional[dict] = None

    # -- estimates ------------------------------------------------------------------------------------------

    # -- the lattice acceptance predictor (the H100 hybrid's selector_trainer MLP, dflash_predictor) ------------

    def history(self, rid) -> Tuple[float, float]:
        """The predictor's (hist, hist_n): the request's mean accepted drafts over its last <= 8 rounds / 7 (0.5
        without history), min(rounds, 8) / 8."""
        h = self._hist.get(rid)
        if not h:
            return 0.5, 0.0
        return sum(h) / len(h) / 7.0, min(len(h), 8) / 8.0

    def edge_logp(self, scores: torch.Tensor, unary: torch.Tensor, rid=None,
                  lse: Optional[torch.Tensor] = None) -> torch.Tensor:
        """``[E, K, K]`` log conditional edge acceptance probabilities from the predictor. ``lse [E]``: the rows'
        full-vocab logsumexp (a "full" predictor); without it the top-16 logsumexp (lse16)."""
        hist, hist_n = self.history(rid)
        if lse is None:
            if self.pred_lse == "full" and not getattr(self, "_warned_lse", False):
                self._warned_lse = True
                logger.warning("Spyre DFLASH adaptive: a full-lse predictor without the drafter's partition "
                               "(SPYRE_DFLASH_LSE=1 and SPYRE_DFLASH_HEAD=logits): using lse16")
            lse = torch.logsumexp(unary.float(), -1)
        P = self.predictor(scores[None].float(), unary[None].float(), lse.float()[None],
                           torch.tensor([hist]), torch.tensor([hist_n]))[0]
        return torch.log(P.clamp_min(1e-9))

    def estimate(self, scores: torch.Tensor, k_use: int = 4, unary: Optional[torch.Tensor] = None,
                 rid=None, cand_ids: Optional[torch.Tensor] = None, anchor: int = 0,
                 lse: Optional[torch.Tensor] = None) -> RoundEstimate:
        """Everything the decision needs from one request's lattice ``scores [E, K, K]``. With the predictor
        (``SPYRE_DFLASH_ADAPTIVE_PREDICTOR``, needs ``unary``): node probabilities are products of its edge
        acceptance probabilities along the node's path; with ``SPYRE_DFLASH_ADAPTIVE_PRED_TREE=1`` the trees are also
        selected best-first on the predictor's (quantized) table instead of the selector softmax (the H100 hybrid's
        tree mode). The chain is always the drafter's greedy walk."""
        path, cum = chain_path(scores)
        if self.ngram is not None and cand_ids is not None:
            # DForkTree: PMI-rescored best-first tree; node and chain estimates from the rescored path probabilities
            from sglang_spyre_backend import dflash_ngram as ng

            k = max(k_use, self.ngram_k)
            nodes = ng.pmi_tree_nodes(cand_ids, scores, anchor, None, self.n_max, self.ngram, k)
            node_lp = [float(r[3]) for r in nodes]
            chain_lp = ng.chain_logq(cand_ids, scores, anchor, self.ngram, k)
            est = self.estimate_from(nodes, path, cum, node_lp, chain_lp)
            est.tree_nodes, est.tree_k = nodes, k
            return est
        if self.predictor is None or unary is None:
            return self.estimate_from(tree_nodes(scores, self.n_max, k_use), path, cum)
        from sglang_spyre_backend import stf_resident as S

        logp = self.edge_logp(scores, unary, rid, lse)
        chain_lp, acc, prev = [], 0.0, 0
        for e, c in enumerate(path):
            acc += float(logp[e, prev if e else 0, c])
            chain_lp.append(acc)
            prev = c
        if self.pred_tree:
            lq = S.quantize_edge_scores(logp)
            edges = lq.clone()
            lq[..., k_use:] = -1e4
            nodes = S.ref_adaptive_tree(lq, self.n_max)
            node_lp = [float(r[3]) / SCORE_SCALE for r in nodes]
            return self.estimate_from(nodes, path, cum, node_lp, chain_lp, edges=edges)
        nodes = tree_nodes(scores, self.n_max, k_use)
        cands = {i: (int(r[0]), int(r[1]), int(r[2])) for i, r in enumerate(nodes)}
        node_lp = [0.0]
        for i in range(1, len(nodes)):
            parent, depth, cand = cands[i]
            pc = cands[parent][2] if depth > 1 else 0
            node_lp.append(node_lp[parent] + float(logp[depth - 1, pc, cand]))
        return self.estimate_from(nodes, path, cum, node_lp, chain_lp)

    def estimate_from(self, nodes: Sequence, path: Sequence[int], cum: Sequence[float],
                      node_lp: Optional[Sequence[float]] = None, chain_lp: Optional[Sequence[float]] = None,
                      edges: Optional[torch.Tensor] = None) -> RoundEstimate:
        score = [float(r[3]) for r in nodes]
        flag = on_chain(nodes, path)
        node_lp = node_lp if node_lp is not None else [x / SCORE_SCALE for x in score]
        chain_lp = chain_lp if chain_lp is not None else [float(c) / SCORE_SCALE for c in cum]
        tree = [(float(node_lp[i]), flag[i]) for i in range(1, len(nodes))]
        chain = [(float(c), 1) for c in chain_lp]
        per = {s: (chain if s.kind == "chain" else tree)[: s.n - 1] for s in self.shapes}
        gains = {s: sum(math.exp(q) for q, _ in per[s]) for s in self.shapes}
        return RoundEstimate(gains, per, list(path), list(cum), edges)

    def gains(self, tree_score: Sequence[float], chain_cum: Sequence[float]) -> Dict[Shape, float]:
        t = tree_gains(tree_score, self.n_max)
        c = chain_gains(chain_cum, self.n_max)
        return {s: (c if s.kind == "chain" else t)[s.n - 1] for s in self.shapes}

    def calibrated(self, gains: Dict[Shape, float], nodes: Optional[Dict[Shape, list]] = None) -> Dict[Shape, float]:
        """Expected accepted drafts per shape after calibration (``SPYRE_DFLASH_ADAPTIVE_CAL``): ``node`` (default)
        sums the per-node calibrated path probabilities; ``shape`` scales the raw sum by the shape's realized ratio;
        ``none`` takes the raw sum."""
        if self.cal_mode == "node" and nodes is not None:
            return {s: sum(self.node_cal.p(q, k) for q, k in nodes[s]) for s in self.shapes}
        if self.cal_mode == "none":
            return dict(gains)
        return {s: self.calibration(s) * gains[s] for s in self.shapes}

    def calibration(self, shape: Shape) -> float:
        """Realized / predicted accepted drafts of ``shape``, shrunk toward the pooled ratio of all shapes (itself
        shrunk toward 1): a few rounds of one shape cannot swing the choice."""
        P, R = sum(self.pred.values()), sum(self.real.values())
        pooled = (R + CAL_PRIOR) / (P + CAL_PRIOR)
        return (self.real[shape] + CAL_PRIOR * pooled) / (self.pred[shape] + CAL_PRIOR)

    def amend_wall(self, wall_ms: float) -> None:
        """The previous round's wall (its start to this round's start), known only now: one overhead sample."""
        if self._last_ms is not None:
            self._overhead.append(max(0.0, float(wall_ms) - self._last_ms))
            self._last_ms = None

    def throughput(self) -> Optional[float]:
        """Committed tokens per WALL ms over the recent timed rounds (None before any). The wall of a round is the
        time from its start to the next round's start when the worker reports it (``finish(wall_ms=)``): it holds
        the scheduler's per-round work outside draft + verify (~107 ms of a 406 ms round on the card). Pricing the
        marginal rule with draft + verify only overstated lam and made the policy buy too-small trees (E2-adaptive
        13.57 vs fixed tree16 14.15 tok/s)."""
        ms = sum(self._ms)
        return sum(self._tok) / ms if ms > 0 else None

    def rates(self, gains: Dict[Shape, float], nodes: Optional[Dict[Shape, list]] = None) -> Dict[Shape, Optional[float]]:
        """The decision value per shape (argmax wins; None: not priced yet), by ``SPYRE_DFLASH_ADAPTIVE_RULE``:

        * ``marginal`` (default): ``E_s + 1 - lam * C_s``, lam = the run's recent throughput (tokens per ms). A wider
          shape is worth its extra ms iff its extra expected tokens beat what those ms earn on average: EAGLE-4's
          ``verify_num_paged`` marginal rule (gain delta / cost delta >= threshold) with the threshold set to the
          live throughput instead of the GPU-tuned constant. Long-run tokens / ms is a renewal reward, so this, not
          the round's own ratio, is the right per-round choice (hard rounds are over-represented in a walk).
          Before any timed round lam = this round's best ratio, so the choice equals the ratio rule.
        * ``ratio``: ``(E_s + 1) / C_s``.
        """
        g = self.calibrated(gains, nodes)
        cost = {s: self.costs.cost(s) for s in self.shapes}
        ratio = {s: None if c is None or c[0] + c[1] <= 0 else (g[s] + 1.0) / (c[0] + c[1]) for s, c in cost.items()}
        if self.rule == "ratio":
            return ratio
        lam = self.throughput()
        if lam is None:
            priced = [r for r in ratio.values() if r is not None]
            lam = max(priced) if priced else 0.0
        return {s: None if ratio[s] is None else g[s] + 1.0 - lam * (cost[s][0] + cost[s][1]) for s in self.shapes}

    # -- the round --------------------------------------------------------------------------------------------

    # -- compile keys ------------------------------------------------------------------------------------------

    def key(self, shape: Shape, boundary: bool = False):
        """What a round's compiled graphs depend on. Every form: the shape's row count. The fold2 delta form also
        folds the previous round's commit into this verify graph (graph per (previous width, width); the first
        round after a prefill / materialize folds a null commit): key (previous width or "b", width)."""
        if not self.pairs:
            return shape.n
        return ("b" if boundary or self.prev is None else self.prev, shape.n)

    def _warm_pick(self, boundary: bool) -> Optional[Shape]:
        """The next compiling round, or None once every key and shape has run: a shape never run, or (fold2) an
        unseen (previous width, width) pair from the current width, else a step toward a width with unseen pairs.
        The boundary round (fold2: null commit) always takes the widest shape, so one boundary key suffices."""
        if boundary:
            return self.boundary_shape
        widths = sorted({s.n for s in self.shapes})
        by_n = {n: [s for s in self.shapes if s.n == n] for n in widths}

        def pick(n):  # a not-yet-run shape of that width first, else the width's first (tree over chain: n order)
            cold = [s for s in by_n[n] if s not in self.warm]
            return (cold or by_n[n])[-1]

        if self.pairs:
            prev = "b" if self.prev is None else self.prev
            fresh = [n for n in reversed(widths) if (prev, n) not in self.warm_keys]
            if fresh:
                return pick(fresh[0])
            todo = {a for a, b in ((a, b) for a in widths for b in widths) if (a, b) not in self.warm_keys}
            if todo:
                return pick(max(todo))
        cold = [s for s in self.shapes if s not in self.warm]
        return cold[-1] if cold else None

    def choose(self, gains: Dict[Shape, float], nodes: Optional[Dict[Shape, list]] = None,
               boundary: bool = False) -> Shape:
        """This round's shape: compiling rounds first (every shape, and with fold2 every (previous width, width)
        pair; never timed), then forced seeding of shapes with fewer than ``seed`` timed samples (fewest first),
        then the best expected tokens per ms. ``boundary``: the fold2 round after a prefill / materialize (it folds a
        null commit): always :attr:`boundary_shape` (the widest), so its graphs are the warm ones."""
        self.rounds += 1
        reason = "model"
        warm = None if self.force is not None else self._warm_pick(boundary)
        if self.force is not None:
            shape, reason = self.force, "force"
        else:
            short = [s for s in self.shapes if s not in self.costs.fixed and len(self.costs.cells[s]) < self.seed]
            if warm is not None:  # a compiling round, (fold2) a step toward unseen pairs, or the boundary round
                done = warm in self.warm and self.key(warm, boundary) in self.warm_keys
                shape, reason = warm, ("boundary" if boundary and done else "warm")
            elif short:
                shape, reason = min(short, key=lambda s: (len(self.costs.cells[s]), -s.n, s.kind)), "seed"
            else:
                rates = self.rates(gains, nodes)
                priced = {s: r for s, r in rates.items() if r is not None}
                shape = max(priced, key=lambda s: (priced[s], -s.n)) if priced else self.shapes[-1]
        k = self.key(shape, boundary)
        self.last = dict(shape=shape, reason=reason, gain=gains[shape], key=k,
                         timed=shape in self.warm and k in self.warm_keys,
                         nodes=None if nodes is None else nodes[shape])
        return shape

    def finish(self, shape: Shape, draft_ms: float, round_ms: float, accepted: int,
               hits: Optional[Iterable[int]] = None, rid=None, wall_ms: Optional[float] = None) -> None:
        """After the round: time it (unless it was the shape's first, compiling run) and update the calibrations.
        ``hits``: the accepted verify rows (node ids, root excluded); default the chain's first ``accepted``."""
        self._hist.setdefault(rid, deque(maxlen=8)).append(int(accepted))
        if len(self._hist) > 256:
            self._hist.pop(next(iter(self._hist)))
        k = self.last.get("key", self.key(shape)) if self.last is not None and self.last["shape"] == shape \
            else self.key(shape)
        timed = shape in self.warm and k in self.warm_keys
        self.warm.add(shape)
        self.warm_keys.add(k)
        self.prev = shape.n
        if timed and shape not in self.costs.fixed:
            self.costs.record(shape, draft_ms, round_ms - draft_ms)
            if self.costs.cache_dir and (len(self.costs.cells[shape]) == self.seed or self.rounds % 64 == 0):
                try:
                    self.costs.save()
                except OSError as e:
                    logger.warning("Spyre DFLASH adaptive: could not write the cost cache: %s", e)
        if self.last is not None and self.last["shape"] == shape:
            self.pred[shape] += float(self.last["gain"])
            self.real[shape] += float(accepted)
            nodes = self.last.get("nodes")
            if nodes is not None:
                hit = set(range(1, accepted + 1)) if hits is None else {int(h) for h in hits}
                for i, (q, k) in enumerate(nodes, start=1):
                    self.node_cal.update(q, k, i in hit)
        if timed:  # the throughput window (compiling rounds excluded); a fixed table prices its own rounds
            c = self.costs.fixed.get(shape)
            ms = c[0] + c[1] if c is not None else round_ms
            if wall_ms is not None:
                self._overhead.append(max(0.0, wall_ms - round_ms))
            if self._overhead:  # the run's per-round work outside draft + verify
                ms += statistics.median(self._overhead)
            self._tok.append(accepted + 1)
            self._ms.append(ms)
        self._last_ms = float(round_ms)
        self.hist[shape] += 1
        if self.rounds % 64 == 0:
            logger.info("Spyre DFLASH adaptive (%s): rounds %s; costs %s; calibration %s", self.form,
                        {s.name: k for s, k in sorted(self.hist.items())}, self.costs.summary(),
                        {s.name: round(self.calibration(s), 3) for s in self.shapes})


__all__ = ["Shape", "ShapeCosts", "ShapePolicy", "chain_gains", "chain_path", "chain_tree", "enabled",
           "extra_verify_rows", "gdn_form", "NodeCalibration", "on_chain", "pack_tree", "RoundEstimate", "tree_nodes", "packed_size", "parse_shapes", "slice_tree", "tree_gains", "tree_scores", "unpack_tree", "verify_rows"]
