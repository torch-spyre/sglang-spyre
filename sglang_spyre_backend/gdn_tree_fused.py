"""One compiled Spyre graph per GDN layer for the whole EAGLE tree verify
(``SPYRE_GDN_TREE_FUSED=1``).

The card-proven verify (:meth:`gdn_device.DeviceGDNStates.tree_verify`) runs
every tree node as its own graph launch (``gdn_device._tree_node_graph``): per
layer and width 16 that is 16 launches + 16 Dynamo lookups + per-node Python,
~3.65 ms. Here the ``N`` nodes (``N`` a static slot count) are unrolled in
parent-first order inside ONE graph:

* slot ``s`` runs the proven decode body (:func:`gdn_device.gdn_decode_step_hilo`)
  on the verify row picked by an fp16 one-hot ``rowsel[s]`` ``[R, 1]`` (the
  same masked row sum as ``_tree_node_graph``);
* its parent state (conv window, ssm ``hi``, ssm ``lo``) is picked from the
  *candidate list* -- the ``C`` carried-in states (the committed root, last) followed
  by the states of the earlier slots -- with an fp16 one-hot ``parsel[s, e]``
  (``[1, 1]`` scalars): ``sum_e parsel[s, e] * cand_e``. Exactly one term is
  nonzero, so the selection is exact in fp16 (hi / lo are fp16 values), and
  the fused graph is bit-identical to the node-by-node form, which passes the
  same fp16 ``hi`` / ``lo`` through memory;
* ``y`` lands in its row as ``y_acc + rowsel[s] * y`` (functional, exact);
* every slot's ``(conv, hi, lo)`` is a separate graph output (no ``cat`` /
  ``stack`` / in-place write into one shared buffer: multi-target writes into one
  tensor miscomputed on Spyre). The commit picks the accepted node's three
  tensors, which are whole tensors (not views), like the node-by-node form's.

Inputs are whole padded tensors (the ``[R, W]`` projections, ``[N, R, 1]`` /
``[N, C + N, 1, 1]`` one-hot tables uploaded once per round and shared by all
48 layers), all fp16 (the fp16-only graph boundary of ``gdn_device``).

Candidate window ``W``: slot ``s`` only looks at the last ``W`` candidates
(``None``: all). The one-hot pick reads every candidate state, so its cost
grows as ``sum_s min(C + s, W)``. A tree fits a window if, in the BFS order
(:func:`bfs_order`), every node's parent is at most ``W`` candidates back.

Modes (:class:`FusedTreeRunner`):

* ``full``: one graph per width bucket ``N`` in (8, 16, 32), ``C = 1`` (the root),
  all candidates. One launch per layer; one compile per bucket.
* ``window``: as ``full`` with ``C = 1`` and a window of ``W = 8`` candidates
  (``SPYRE_GDN_TREE_FUSED_WINDOW``): one launch per layer, the pick reads
  ``min(s + 1, W)`` states per slot instead of ``s + 1`` (w32: 228 instead of 528).
  A tree that does not fit falls back to ``full`` (one more compile per bucket).
* ``chunk``: one graph with ``N = C = W = 8``, launched ``ceil(T / 8)`` times
  per layer; the 8 states of the previous chunk are the next chunk's carry
  (the first chunk's carry: 7 zero dummies + the root). One compile serves every
  width; it needs a tree in which every BFS parent is at most 8 candidates back
  (otherwise that verify falls back to ``full``).

No sglang / torch_spyre imports: importable and testable card-free.
"""

from __future__ import annotations

import importlib.util
import os
import pathlib
import sys
from collections import deque
from dataclasses import dataclass
from typing import Optional

import torch

try:  # package import (serving, probes)
    from . import gdn_device as dev
except ImportError:  # loaded by file path (card-free tests)
    _name = "_gdn_device_for_tree_fused"
    dev = sys.modules.get(_name)
    if dev is None:
        _spec = importlib.util.spec_from_file_location(
            _name, pathlib.Path(__file__).resolve().parent / "gdn_device.py")
        dev = importlib.util.module_from_spec(_spec)
        sys.modules[_name] = dev
        _spec.loader.exec_module(dev)

BUCKETS = (8, 16, 32)
CHUNK = 8
WINDOW = 8
MODES = ("full", "window", "chunk")


def fused_mode() -> Optional[str]:
    """``SPYRE_GDN_TREE_FUSED=1``: ``SPYRE_GDN_TREE_FUSED_MODE`` (``full`` default, ``window``
    or ``chunk``); else None."""
    if os.environ.get("SPYRE_GDN_TREE_FUSED", "0") != "1":
        return None
    mode = os.environ.get("SPYRE_GDN_TREE_FUSED_MODE", "full")
    if mode not in MODES:
        raise ValueError(f"SPYRE_GDN_TREE_FUSED_MODE={mode!r}: expected one of {MODES}")
    return mode


# ---------------------------------------------------------------------------
# host plan: slot order + one-hot tables
# ---------------------------------------------------------------------------


def bfs_order(parents) -> list:
    """Rows in BFS order with siblings grouped under their parent (queue order),
    so parents appear before children and parent positions never decrease.
    ``parents[i] = -1``: a child of the committed state."""
    t = len(parents)
    children = [[] for _ in range(t)]
    roots = []
    for i, p in enumerate(parents):
        p = int(p)
        if p < 0:
            roots.append(i)
        elif p < t and p != i:
            children[p].append(i)
        else:
            raise ValueError(f"bad verify tree parent {p} of row {i}: parents {list(parents)}")
    order, q = [], deque(roots)
    while q:
        n = q.popleft()
        order.append(n)
        q.extend(children[n])
    if len(order) != t:
        raise ValueError(f"verify tree is not a forest rooted at -1: parents {list(parents)}")
    return order


@dataclass(frozen=True)
class FusedTreePlan:
    """Static-shape description of one verify tree in ``n_slots`` slots.

    Candidate index ``e``: ``0 .. C-2`` dummies, ``C-1`` the root, ``C + s`` slot ``s``.
    """

    n_slots: int
    n_carry: int
    window: Optional[int]
    rows: int
    slot_row: tuple  # slot -> verify row (-1: padding slot)
    slot_parent: tuple  # slot -> candidate index of its parent

    def cand_range(self, s: int) -> range:
        hi = self.n_carry + s
        lo = 0 if self.window is None else max(0, hi - self.window)
        return range(lo, hi)

    @property
    def select_terms(self) -> int:
        """Candidate states read by the one-hot picks (the pick's cost)."""
        return sum(len(self.cand_range(s)) for s in range(self.n_slots))

    def rowsel(self, dtype=torch.float16) -> torch.Tensor:
        t = torch.zeros(self.n_slots, self.rows, 1, dtype=dtype)
        for s, r in enumerate(self.slot_row):
            if r >= 0:
                t[s, r, 0] = 1
        return t

    def parsel(self, dtype=torch.float16) -> torch.Tensor:
        t = torch.zeros(self.n_slots, self.n_carry + self.n_slots, 1, 1, dtype=dtype)
        for s, e in enumerate(self.slot_parent):
            t[s, e, 0, 0] = 1
        return t

    def row_slots(self, t: int) -> list:
        """Verify row -> slot for rows ``0..t-1``."""
        out = [-1] * t
        for s, r in enumerate(self.slot_row):
            if r >= 0:
                out[r] = s
        return out


def make_plan(parents, n_slots: int, rows: int, *, n_carry: int = 1,
              window: Optional[int] = None) -> Optional[FusedTreePlan]:
    """Slots in BFS order; ``None`` if the tree has more than ``n_slots`` nodes,
    more rows than ``rows``, or a parent outside its slot's candidate window."""
    t = len(parents)
    if t > n_slots or t > rows:
        return None
    order = bfs_order(parents)
    slot_of = {r: s for s, r in enumerate(order)}
    root = n_carry - 1
    slot_row, slot_parent = [], []
    plan = FusedTreePlan(n_slots, n_carry, window, rows, (), ())
    for s in range(n_slots):
        cands = plan.cand_range(s)
        if s < t:
            r = order[s]
            p = int(parents[r])
            e = root if p < 0 else n_carry + slot_of[p]
            if e not in cands:
                return None
        else:  # padding slot: a zero row from any candidate (root if visible)
            r = -1
            e = root if root in cands else cands[-1]
        slot_row.append(r)
        slot_parent.append(e)
    return FusedTreePlan(n_slots, n_carry, window, rows, tuple(slot_row), tuple(slot_parent))


def chunk_tables(plan: FusedTreePlan, chunk: int = CHUNK, dtype=torch.float16) -> list:
    """Per-launch ``(rowsel [chunk, R, 1], parsel [chunk, 2*chunk, 1, 1])`` of a
    ``n_carry = window = chunk`` plan (``n_slots`` a multiple of ``chunk``).
    Chunk ``c``'s local candidate ``e`` is global candidate ``chunk * c + e``."""
    if plan.n_carry != chunk or plan.window != chunk or plan.n_slots % chunk:
        raise ValueError("chunk tables need n_carry == window == chunk | n_slots")
    rs, ps = plan.rowsel(dtype), plan.parsel(dtype)
    out = []
    for c in range(plan.n_slots // chunk):
        sl = slice(c * chunk, (c + 1) * chunk)
        out.append((rs[sl].contiguous(), ps[sl, c * chunk : c * chunk + 2 * chunk].contiguous()))
    return out


# ---------------------------------------------------------------------------
# the graph
# ---------------------------------------------------------------------------


def _pick(parsel, s, cands, idx, which):
    """``sum_e parsel[s, e] * cands[e][which]`` over ``idx`` (fp16, exact one-hot)."""
    if len(idx) == 1:  # the only candidate is the parent
        return cands[idx[0]][which]
    acc = None
    for e in idx:
        term = parsel[s, e] * cands[e][which]
        acc = term if acc is None else acc + term
    return acc


def fused_tree_graph(qkvz, ba, rowsel, parsel, y_acc, carry, params, window: int,
                     hk: int, hv: int, dk: int, dv: int, norm_eps: float):
    """All ``N`` slots of one verify tree (or one chunk of it), one graph.

    Args:
        qkvz ``[R, W]``, ba ``[R, BA]``: the whole verify projections (fp16).
        rowsel ``[N, R, 1]``, parsel ``[N, C + N, 1, 1]``: fp16 one-hot tables.
        y_acc ``[R, HV*Dv]``: rows already produced (zeros for the first launch).
        carry: flat ``[conv_0, hi_0, lo_0, ..., conv_{C-1}, hi_{C-1}, lo_{C-1}]``.
        params: the 10 fp16 tensors of :func:`gdn_device.hilo_params`.
        window: candidate window (0: all candidates).
    Returns:
        ``(y_acc, conv_0, hi_0, lo_0, ..., conv_{N-1}, hi_{N-1}, lo_{N-1})``.
    """
    n = rowsel.shape[0]
    c = len(carry) // 3
    cands = [(carry[3 * i], carry[3 * i + 1], carry[3 * i + 2]) for i in range(c)]
    outs = []
    for s in range(n):
        top = c + s
        lo_e = 0 if not window else max(0, top - window)
        idx = list(range(lo_e, top))
        conv = _pick(parsel, s, cands, idx, 0)
        hi = _pick(parsel, s, cands, idx, 1)
        lo = _pick(parsel, s, cands, idx, 2)
        sel = rowsel[s]  # [R, 1]
        x = (qkvz * sel).sum(0, keepdim=True)
        b = (ba * sel).sum(0, keepdim=True)
        y, conv_n, hi_n, lo_n = dev.gdn_decode_step_hilo(
            x, b, conv, hi, lo, *params, hk=hk, hv=hv, dk=dk, dv=dv, norm_eps=norm_eps)
        y_acc = y_acc + sel * y
        cands.append((conv_n, hi_n, lo_n))
        outs.extend((conv_n, hi_n, lo_n))
    return (y_acc, *outs)


_compiled: dict = {}


def compiled_graph(backend: Optional[str] = None):
    """The compiled :func:`fused_tree_graph` (one code object; one cache entry per
    ``(N, C, window)``), optionally under ``SPYRE_GUARD_SKIP`` as ``gdn_device``."""
    key = backend or "default"
    fn = _compiled.get(key)
    if fn is None:
        kw = {} if backend is None else {"backend": backend}
        fn = torch.compile(fused_tree_graph, dynamic=False, fullgraph=True, **kw)
        if backend is None:
            fn = dev._maybe_guard_skip(fn)
        _compiled[key] = fn
    return fn


# ---------------------------------------------------------------------------
# runtime: DeviceGDNStates.tree_verify replacement
# ---------------------------------------------------------------------------


class FusedTreeRunner:
    """Runs :meth:`gdn_device.DeviceGDNStates.tree_verify` as fused graphs.

    The plan and its device tables depend only on the tree (and the row
    bucket), so they are built and uploaded once per verify round and reused
    by every layer. ``store.pending[layer_id]`` gets the same per-row
    ``(conv, hi, lo)`` list as the node-by-node form, so ``commit`` is unchanged.
    """

    def __init__(self, mode: str = "full", buckets=BUCKETS, chunk: int = CHUNK,
                 graph=None, window: int = WINDOW):
        if mode not in MODES:
            raise ValueError(mode)
        self.mode = mode
        self.buckets = tuple(sorted(buckets))
        self.chunk = chunk
        self.window = window
        self._graph = graph  # override (tests: eager / inductor on CPU)
        self._tables: dict = {}
        self._dummies: dict = {}
        self.launches = 0
        self.fallbacks = 0

    def _fn(self, store):
        if self._graph is not None:
            return self._graph
        return fused_tree_graph if store.device.type == "cpu" else compiled_graph()

    def bucket(self, t: int) -> Optional[int]:
        for n in self.buckets:
            if t <= n:
                return n
        return None

    def plan(self, parents, rows: int):
        """``(kind, plan)``: kind ``"chunk"`` / ``"window"`` / ``"full"``, or ``(None, None)``."""
        t = len(parents)
        if self.mode == "chunk":
            n = self.chunk * -(-t // self.chunk)
            p = make_plan(parents, n, rows, n_carry=self.chunk, window=self.chunk)
            if p is not None:
                return "chunk", p
        n = self.bucket(t)
        if n is None or n > rows:
            return None, None
        if self.mode == "window":
            p = make_plan(parents, n, rows, window=self.window)
            if p is not None:
                return "window", p
        return "full", make_plan(parents, n, rows)

    def _device_tables(self, store, parents, rows, dtype):
        key = (store.device, rows, dtype, tuple(int(p) for p in parents), self.mode)
        hit = self._tables.get(key)
        if hit is None:
            if len(self._tables) > 256:
                self._tables.clear()
            kind, plan = self.plan(parents, rows)
            if plan is None:
                hit = (None, None, None)
            else:
                if kind == "chunk":
                    tabs = chunk_tables(plan, self.chunk, dtype)
                else:
                    tabs = [(plan.rowsel(dtype), plan.parsel(dtype))]
                tabs = [(r.to(store.device), p.to(store.device)) for r, p in tabs]
                hit = (kind, plan, tabs)
            self._tables[key] = hit
        return hit

    def _dummy_carry(self, store, root) -> list:
        """``C - 1`` distinct zero states (never selected) ahead of the root."""
        key = (store.device, tuple((t.shape, t.dtype) for t in root))
        d = self._dummies.get(key)
        if d is None:
            d = [tuple(torch.zeros(t.shape, dtype=t.dtype).to(store.device) for t in root)
                 for _ in range(self.chunk - 1)]
            self._dummies[key] = d
        return d

    def tree_verify(self, store, layer_id, host_params, slot, qkvz, ba, parents,
                    conv_pool, ssm_pool):
        """Same contract as ``DeviceGDNStates.tree_verify``; falls back to it for
        trees no fused plan covers (more than the largest bucket)."""
        dt = qkvz.dtype
        if store._dl16:
            ba = ba.to(torch.float16)
        rows = qkvz.shape[0]
        kind, plan, tabs = self._device_tables(store, parents, rows, ba.dtype)
        if plan is None:
            self.fallbacks += 1
            return store.tree_verify(layer_id, host_params, slot, qkvz, ba, parents,
                                     conv_pool, ssm_pool)
        p, tensors = store.layer_params(layer_id, host_params)
        root = store.load(layer_id, slot, conv_pool, ssm_pool)
        out_dim = p.num_v_heads * p.head_v_dim
        y = store._const(("zeros", rows, out_dim, dt), lambda: torch.zeros(rows, out_dim, dtype=dt))
        static = (p.num_k_heads, p.num_v_heads, p.head_k_dim, p.head_v_dim, p.norm_eps)
        fn = self._fn(store)
        slot_states = []
        if kind == "chunk":
            carry = [*self._dummy_carry(store, root), root]
            for rowsel, parsel in tabs:
                res = fn(qkvz, ba, rowsel, parsel, y, [t for st in carry for t in st],
                         list(tensors), self.chunk, *static)
                self.launches += 1
                y = res[0]
                carry = [tuple(res[1 + 3 * i : 4 + 3 * i]) for i in range(self.chunk)]
                slot_states.extend(carry)
        else:
            rowsel, parsel = tabs[0]
            res = fn(qkvz, ba, rowsel, parsel, y, list(root), list(tensors), plan.window or 0,
                     *static)
            self.launches += 1
            y = res[0]
            slot_states = [tuple(res[1 + 3 * i : 4 + 3 * i]) for i in range(plan.n_slots)]
        t = len(parents)
        states = [slot_states[s] for s in plan.row_slots(t)]
        store.pending[layer_id] = (slot, states)
        store.tree_verifies += 1
        return y


_RUNNER: dict = {}


def runner(mode: Optional[str] = None) -> FusedTreeRunner:
    """The process-wide runner (``SPYRE_GDN_TREE_FUSED_CHUNK`` / ``_WINDOW``, default 8)."""
    mode = mode or fused_mode() or "full"
    r = _RUNNER.get(mode)
    if r is None:
        chunk = int(os.environ.get("SPYRE_GDN_TREE_FUSED_CHUNK", str(CHUNK)))
        window = int(os.environ.get("SPYRE_GDN_TREE_FUSED_WINDOW", str(WINDOW)))
        r = _RUNNER[mode] = FusedTreeRunner(mode, chunk=chunk, window=window)
    return r


__all__ = [
    "BUCKETS",
    "CHUNK",
    "MODES",
    "WINDOW",
    "FusedTreePlan",
    "FusedTreeRunner",
    "bfs_order",
    "chunk_tables",
    "compiled_graph",
    "fused_mode",
    "fused_tree_graph",
    "make_plan",
    "runner",
]
