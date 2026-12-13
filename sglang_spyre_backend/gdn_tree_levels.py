"""GDN EAGLE tree verify as one compiled Spyre graph per BFS level (``SPYRE_GDN_TREE_LEVELS=1``).

Why: the node path (:meth:`gdn_device.DeviceGDNStates.tree_verify`) launches one graph per tree
node (16 per layer at w16, ~207 us host per node against ~84 us device). The one-graph fused tree
(:mod:`gdn_tree_fused`) cut the launches but its in-graph one-hot *parent pick* (a sum over 8-16
candidate states) ran ~6x below bandwidth on the card: 12.3 ms/layer vs 3.86 for the node path.

Here the host, which knows the tree, does the parent pick: it hands each launch the parent state
tensors themselves. One launch per (part of a) BFS level:

* a launch has ``P`` parent slots and ``c`` child slots per parent (``k = P * c`` decode slots,
  ``(P, c)`` from a small static set of shapes, :data:`DEFAULT_SHAPES`); parent ``p`` is passed as
  its own three whole fp16 tensors ``(conv, hi, lo)`` -- no stacking, no views, no in-graph pick;
* child slot ``(p, j)`` runs the card-proven decode body (:func:`gdn_device.gdn_decode_step_hilo`,
  fp16-only boundary, hi/lo fp32 state, Newton exp, near-one decay) on parent ``p``'s state and on
  the verify row picked by the exact fp16 one-hot ``rowsel[p * c + j]`` (``[R, 1]``, the
  ``_tree_node_graph`` row select);
* ``y`` lands in its row as ``y_acc + rowsel * y`` (exact; ``y_acc`` chains through the launches);
* every slot's ``(conv, hi, lo)`` is a separate graph output (``1 + 3k`` outputs).

Why ``P x c`` instead of ``k`` slots with ``k`` parent inputs: siblings share a parent, and the same
tensor passed as two graph inputs makes Dynamo guard (and compile) per aliasing pattern. With one
input per *distinct* parent no launch ever aliases. Padding:

* a family with fewer than ``c`` children fills its free child slots with a zero row from its own
  (real) parent: finite, discarded;
* a launch with fewer than ``P`` families takes *spare* states as dummy parents: states already
  computed in this verify that are not parents in that launch (they have the level-graph output
  layout, so no extra layout guard), else zero tensors (:meth:`LevelTreeRunner._zero_state`).

The root (committed state, host-uploaded or decode-graph output) is only ever an input of the
depth-0 launches (``P = 1``), so the producer-dependent root layout touches only those variants.

Plan (:func:`make_level_plan`): depth per row; per depth, families (children grouped by parent),
sorted by size, partitioned into launches by a small DP over ``launch_us + slots * slot_us``.
The plan and its ``rowsel`` tables depend only on the tree and the row bucket: built and uploaded
once per round, shared by all 48 layers. Every ``(P, c)`` shape is its own code object (one Dynamo
cache per shape, no cross-shape cache scans).

No sglang / torch_spyre imports at module scope: importable and testable card-free.
"""

from __future__ import annotations

import importlib.util
import os
import pathlib
import sys
import types
from dataclasses import dataclass
from typing import Optional

import torch

try:  # package import (serving, probes)
    from . import gdn_device as dev
except ImportError:  # loaded by file path (card-free tests)
    _name = "_gdn_device_for_tree_levels"
    dev = sys.modules.get(_name)
    if dev is None:
        _spec = importlib.util.spec_from_file_location(
            _name, pathlib.Path(__file__).resolve().parent / "gdn_device.py")
        dev = importlib.util.module_from_spec(_spec)
        sys.modules[_name] = dev
        _spec.loader.exec_module(dev)

SLOT_BUCKETS = (1, 2, 4, 8, 16)
MAX_SLOTS = 16
# Every (P, c) with P, c powers of two and P * c <= 16.
ALL_SHAPES = tuple((p, c) for p in SLOT_BUCKETS for c in SLOT_BUCKETS if p * c <= MAX_SLOTS)
# Default set (each shape is one Spyre compile, ~2-20 min): covers EAGLE-like trees with at most a few
# extra slots. See iters/02/gdn_level_batcher.md for the shape histogram it was chosen from.
DEFAULT_SHAPES = ((1, 1), (1, 2), (1, 4), (1, 8), (1, 16), (2, 1), (2, 2), (2, 4), (4, 1), (4, 2),
                  (8, 1))
LAUNCH_US = 200.0  # host per launch (dynamo lookup + wrapper + launch + runner Python)
SLOT_US = 80.0  # device per decode slot (node kernel ~81 us; level kernels likely below)

ROOT = -1  # state reference: the committed slot state


def zero_ref(i: int) -> int:
    """State reference of zero dummy ``i`` (``-2 - i``)."""
    return -2 - i


def levels_enabled() -> bool:
    return os.environ.get("SPYRE_GDN_TREE_LEVELS", "0") == "1"


def parse_shapes(text: Optional[str]) -> tuple:
    """``"1x1,1x4,2x2"`` (``PxC``) -> ``((1, 1), (1, 4), (2, 2))``; ``all`` -> :data:`ALL_SHAPES`."""
    if not text:
        return DEFAULT_SHAPES
    if text.strip() == "all":
        return ALL_SHAPES
    out = []
    for tok in text.split(","):
        p, c = (int(x) for x in tok.strip().lower().split("x"))
        out.append((p, c))
    if (1, 1) not in out:
        raise ValueError("SPYRE_GDN_TREE_LEVELS_SHAPES must contain 1x1 (covers any tree)")
    return tuple(sorted(set(out)))


# ---------------------------------------------------------------------------
# host plan
# ---------------------------------------------------------------------------


def tree_depths(parents) -> list:
    """Depth of every row (a child of the committed state has depth 0)."""
    t = len(parents)
    depth = [-1] * t
    for i in range(t):
        chain, j = [], i
        while j >= 0 and depth[j] < 0:
            if len(chain) > t:
                raise ValueError(f"cyclic verify tree: parents {list(parents)}")
            chain.append(j)
            p = int(parents[j])
            if p >= t or p == j or p < -1:
                raise ValueError(f"bad verify tree parent {p} of row {j}: parents {list(parents)}")
            j = p
        d = -1 if j < 0 else depth[j]
        for n in reversed(chain):
            d += 1
            depth[n] = d
    return depth


@dataclass(frozen=True)
class Launch:
    n_parents: int  # P
    n_children: int  # c
    parents: tuple  # P state refs: row >= 0, ROOT, or zero_ref(i)
    slot_rows: tuple  # P * c verify rows (-1: padding slot)

    @property
    def slots(self) -> int:
        return self.n_parents * self.n_children

    @property
    def shape(self) -> tuple:
        return (self.n_parents, self.n_children)

    def rowsel(self, rows: int, dtype=torch.float16) -> torch.Tensor:
        t = torch.zeros(self.slots, rows, 1, dtype=dtype)
        for s, r in enumerate(self.slot_rows):
            if r >= 0:
                t[s, r, 0] = 1
        return t


@dataclass(frozen=True)
class LevelPlan:
    rows: int
    t: int
    depth: int  # number of BFS levels
    launches: tuple

    @property
    def slots(self) -> int:
        return sum(lc.slots for lc in self.launches)

    @property
    def n_zero_dummies(self) -> int:
        return max([0] + [-1 - e for lc in self.launches for e in lc.parents if e <= -2])

    def cost_us(self, launch_us=LAUNCH_US, slot_us=SLOT_US) -> float:
        return len(self.launches) * launch_us + self.slots * slot_us


def _bucket(n: int, sizes) -> Optional[int]:
    for b in sizes:
        if n <= b:
            return b
    return None


def _best_shape(n_fam: int, max_kids: int, shapes) -> Optional[tuple]:
    """Smallest-slot allowed ``(P, c)`` with ``P >= n_fam`` and ``c >= max_kids``."""
    best = None
    for p, c in shapes:
        if p >= n_fam and c >= max_kids and (best is None or p * c < best[0] * best[1]
                                             or (p * c == best[0] * best[1] and p < best[0])):
            best = (p, c)
    return best


def make_level_plan(parents, rows: int, shapes=DEFAULT_SHAPES, launch_us=LAUNCH_US,
                    slot_us=SLOT_US) -> LevelPlan:
    """Launch plan of one verify tree (``parents[i] = -1``: child of the committed state)."""
    t = len(parents)
    if t > rows:
        raise ValueError(f"{t} tree rows > row bucket {rows}")
    if t == 0:
        return LevelPlan(rows, 0, 0, ())
    shapes = tuple(sorted(set(shapes)))
    max_c = max(c for _, c in shapes)
    depth = tree_depths(parents)
    n_levels = max(depth) + 1
    launches = []
    done: list = []  # rows computed by earlier levels, in order (spare dummy parents)
    n_zero = 0
    for d in range(n_levels):
        level = [i for i in range(t) if depth[i] == d]
        fam: dict = {}
        for i in level:
            fam.setdefault(int(parents[i]), []).append(i)
        # families larger than the widest child bucket are split (pieces never share a launch)
        pieces = []
        for par, kids in fam.items():
            for k in range(0, len(kids), max_c):
                pieces.append((par, tuple(kids[k : k + max_c])))
        pieces.sort(key=lambda pk: (-len(pk[1]), pk[1][0]))
        n = len(pieces)
        inf = float("inf")
        best = [0.0] + [inf] * n
        choice: list = [None] * (n + 1)
        for i in range(1, n + 1):
            for j in range(i):
                grp = pieces[j:i]
                if len({par for par, _ in grp}) != len(grp):
                    continue
                shp = _best_shape(len(grp), len(grp[0][1]), shapes)
                if shp is None:
                    continue
                cost = best[j] + launch_us + shp[0] * shp[1] * slot_us
                if cost < best[i]:
                    best[i], choice[i] = cost, (j, shp)
        if best[n] == inf:
            raise ValueError(f"no launch shape in {shapes} covers level {d} of {list(parents)}")
        groups = []
        i = n
        while i > 0:
            j, shp = choice[i]
            groups.append((pieces[j:i], shp))
            i = j
        for grp, (pb, cb) in reversed(groups):
            par_refs = [par if par >= 0 else ROOT for par, _ in grp]
            used = set(par_refs)
            spares = [r for r in reversed(done) if r not in used]
            while len(par_refs) < pb:
                if spares:
                    par_refs.append(spares.pop(0))
                else:
                    par_refs.append(zero_ref(n_zero))
                    n_zero += 1
            slot_rows = []
            for p in range(pb):
                kids = grp[p][1] if p < len(grp) else ()
                slot_rows.extend(list(kids) + [-1] * (cb - len(kids)))
            launches.append(Launch(pb, cb, tuple(par_refs), tuple(slot_rows)))
            n_zero = 0  # zero dummies are reusable across launches (never aliased within one)
        done.extend(level)
    return LevelPlan(rows, t, n_levels, tuple(launches))


# ---------------------------------------------------------------------------
# the graph
# ---------------------------------------------------------------------------


def level_graph(qkvz, ba, rowsel, y_acc, parent_states, params, n_children: int,
                hk: int, hv: int, dk: int, dv: int, norm_eps: float):
    """``P * c`` independent decode slots of one tree level, one graph.

    Args:
        qkvz ``[R, W]``, ba ``[R, BA]``: the whole verify projections (fp16).
        rowsel ``[P * c, R, 1]``: fp16 one-hot row of every slot (zero: padding slot).
        y_acc ``[R, HV*Dv]``: rows produced by earlier launches (zeros for the first).
        parent_states: flat ``[conv_0, hi_0, lo_0, ..., conv_{P-1}, hi_{P-1}, lo_{P-1}]``, each a
            whole tensor (distinct objects).
        params: the 10 fp16 tensors of :func:`gdn_device.hilo_params`.
        n_children: ``c``; slot ``p * c + j`` is child ``j`` of parent ``p``.
    Returns:
        ``(y_acc, conv_0, hi_0, lo_0, ..., conv_{k-1}, hi_{k-1}, lo_{k-1})``.
    """
    n_par = len(parent_states) // 3
    outs = []
    for p in range(n_par):
        conv, hi, lo = parent_states[3 * p], parent_states[3 * p + 1], parent_states[3 * p + 2]
        for j in range(n_children):
            sel = rowsel[p * n_children + j]  # [R, 1]
            x = (qkvz * sel).sum(0, keepdim=True)
            b = (ba * sel).sum(0, keepdim=True)
            y, conv_n, hi_n, lo_n = dev.gdn_decode_step_hilo(
                x, b, conv, hi, lo, *params, hk=hk, hv=hv, dk=dk, dv=dv, norm_eps=norm_eps)
            y_acc = y_acc + sel * y
            outs.extend((conv_n, hi_n, lo_n))
    return (y_acc, *outs)


def unique_code(fn, tag: str):
    """Copy of ``fn`` with its own code object (Dynamo keeps one cache per code object);
    same as ``model_wrapper.unique_code`` (not imported: card-free)."""
    code = fn.__code__.replace(co_name=f"{fn.__code__.co_name}__{tag}")
    clone = types.FunctionType(code, fn.__globals__, code.co_name, fn.__defaults__, fn.__closure__)
    clone.__qualname__ = f"{fn.__qualname__}__{tag}"
    return clone


def _tensor_sig(v):
    if isinstance(v, torch.Tensor):
        return ("T", tuple(v.shape), tuple(v.stride()), v.storage_offset(), v.dtype, v.device.type,
                dev._layout_key(v))
    if isinstance(v, (list, tuple)):
        return tuple(_tensor_sig(x) for x in v)
    if isinstance(v, (int, float, bool, str, type(None))):
        return (type(v).__name__, v)
    return ("obj", type(v).__name__)


def layout_signature(*args, **kwargs):
    """Shape / stride / dtype plus the Spyre layout of EVERY tensor, list elements included (the
    parent states and ``y_acc`` come from different producers)."""
    return tuple(_tensor_sig(a) for a in args), tuple((k, _tensor_sig(v)) for k, v in sorted(kwargs.items()))


_compiled: dict = {}


def shape_graph(shape: tuple):
    """The eager per-shape function (own code object): ``level_graph`` renamed ``_PxC``."""
    return unique_code(level_graph, f"{shape[0]}x{shape[1]}")


def compiled_graph(shape: tuple, backend: Optional[str] = None):
    """Compiled per-shape graph (one code object per ``(P, c)``). With ``SPYRE_GUARD_SKIP_GDN=1``
    wrapped in ``model_wrapper.guard_skip`` keyed by :func:`layout_signature`."""
    key = (shape, backend or "default")
    fn = _compiled.get(key)
    if fn is None:
        kw = {} if backend is None else {"backend": backend}
        fn = torch.compile(shape_graph(shape), dynamic=False, fullgraph=True, **kw)
        if backend is None and os.environ.get("SPYRE_GUARD_SKIP_GDN", "0") == "1":
            from sglang_spyre_backend.model_wrapper import guard_skip

            fn = guard_skip(fn, layout_signature)
        _compiled[key] = fn
    return fn


# ---------------------------------------------------------------------------
# runtime: DeviceGDNStates.tree_verify replacement
# ---------------------------------------------------------------------------


class LevelTreeRunner:
    """Runs :meth:`gdn_device.DeviceGDNStates.tree_verify` as one launch per (part of a) BFS level.

    ``store.pending[layer_id]`` gets the same per-row ``(conv, hi, lo)`` list as the node path, so
    ``DeviceGDNStates.commit`` / ``gdn_backend.commit_device_verify`` are unchanged.
    """

    def __init__(self, shapes=None, launch_us=LAUNCH_US, slot_us=SLOT_US, graph=None,
                 backend: Optional[str] = None):
        self.shapes = tuple(shapes) if shapes is not None else parse_shapes(
            os.environ.get("SPYRE_GDN_TREE_LEVELS_SHAPES"))
        self.launch_us, self.slot_us = launch_us, slot_us
        self._graph = graph  # callable(shape) -> fn override (tests)
        self._backend = backend
        self._plans: dict = {}
        self._zeros: dict = {}
        self.launches = 0
        self.verifies = 0
        self.shape_counts: dict = {}

    def _fn(self, store, shape):
        if self._graph is not None:
            return self._graph(shape)
        if store.device.type == "cpu" and self._backend is None:
            fn = _compiled.get((shape, "eager"))
            if fn is None:
                fn = _compiled[(shape, "eager")] = shape_graph(shape)
            return fn
        return compiled_graph(shape, self._backend)

    def plan(self, parents, rows: int) -> LevelPlan:
        return make_level_plan(parents, rows, self.shapes, self.launch_us, self.slot_us)

    def _device_plan(self, store, parents, rows, dtype):
        key = (store.device, rows, dtype, tuple(int(p) for p in parents))
        hit = self._plans.get(key)
        if hit is None:
            if len(self._plans) > 256:
                self._plans.clear()
            plan = self.plan(parents, rows)
            tabs = tuple(lc.rowsel(rows, dtype).to(store.device) for lc in plan.launches)
            hit = self._plans[key] = (plan, tabs)
        return hit

    def _zero_state(self, store, root, i):
        key = (store.device, i, tuple((t.shape, t.dtype) for t in root))
        z = self._zeros.get(key)
        if z is None:
            z = self._zeros[key] = tuple(torch.zeros(t.shape, dtype=t.dtype).to(store.device)
                                         for t in root)
        return z

    def tree_verify(self, store, layer_id, host_params, slot, qkvz, ba, parents, conv_pool, ssm_pool):
        """Same contract as ``DeviceGDNStates.tree_verify``: returns ``y [R, HV*Dv]`` (rows past
        ``T`` zero) and leaves the per-row states pending for ``commit``."""
        dt = qkvz.dtype
        if store._dl16:
            ba = ba.to(torch.float16)
        rows = qkvz.shape[0]
        plan, tabs = self._device_plan(store, parents, rows, ba.dtype)
        p, tensors = store.layer_params(layer_id, host_params)
        root = store.load(layer_id, slot, conv_pool, ssm_pool)
        out_dim = p.num_v_heads * p.head_v_dim
        y = store._const(("zeros", rows, out_dim, dt), lambda: torch.zeros(rows, out_dim, dtype=dt))
        static = (p.num_k_heads, p.num_v_heads, p.head_k_dim, p.head_v_dim, p.norm_eps)
        params = list(tensors)
        states: list = [None] * plan.t
        for lc, rowsel in zip(plan.launches, tabs):
            ins = []
            for e in lc.parents:
                if e >= 0:
                    ins.extend(states[e])
                elif e == ROOT:
                    ins.extend(root)
                else:
                    ins.extend(self._zero_state(store, root, -2 - e))
            res = self._fn(store, lc.shape)(qkvz, ba, rowsel, y, ins, params, lc.n_children, *static)
            y = res[0]
            for s, r in enumerate(lc.slot_rows):
                if r >= 0:
                    states[r] = (res[1 + 3 * s], res[2 + 3 * s], res[3 + 3 * s])
            self.launches += 1
            self.shape_counts[lc.shape] = self.shape_counts.get(lc.shape, 0) + 1
        store.pending[layer_id] = (slot, states)
        store.tree_verifies += 1
        self.verifies += 1
        return y


_RUNNER: Optional[LevelTreeRunner] = None


def runner() -> LevelTreeRunner:
    """The process-wide runner (``SPYRE_GDN_TREE_LEVELS_SHAPES``, ``_LAUNCH_US``, ``_SLOT_US``)."""
    global _RUNNER
    if _RUNNER is None:
        _RUNNER = LevelTreeRunner(
            launch_us=float(os.environ.get("SPYRE_GDN_TREE_LEVELS_LAUNCH_US", LAUNCH_US)),
            slot_us=float(os.environ.get("SPYRE_GDN_TREE_LEVELS_SLOT_US", SLOT_US)))
    return _RUNNER


__all__ = [
    "ALL_SHAPES",
    "DEFAULT_SHAPES",
    "Launch",
    "LevelPlan",
    "LevelTreeRunner",
    "ROOT",
    "compiled_graph",
    "layout_signature",
    "level_graph",
    "levels_enabled",
    "make_level_plan",
    "parse_shapes",
    "runner",
    "shape_graph",
    "tree_depths",
    "zero_ref",
]
