"""Card-free: the level-batched GDN tree verify (``gdn_tree_levels.py``) vs the card-proven
node-by-node form (``gdn_device.DeviceGDNStates.tree_verify``, emulated on CPU) and the fp32 host
reference (``qwen3_5_gdn.py``).

Modules are loaded by file path (no sglang, no torch_spyre). Real Qwen3.8 weights / activations:
``tests/spyre_gdn_tree_levels_probe.py --part cpureal`` (and :func:`test_real_layer_tree` when
``GDN_TREE_LEVELS_REAL=1``).
"""

from __future__ import annotations

import importlib.util
import os
import pathlib
import sys
import time

import pytest
import torch

_PKG = pathlib.Path(__file__).resolve().parents[1] / "sglang_spyre_backend"


def _load(name):
    spec = importlib.util.spec_from_file_location(f"_{name}_under_test_lvl", _PKG / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


gdn = _load("qwen3_5_gdn")
lvl = _load("gdn_tree_levels")
dev = lvl.dev  # the gdn_device copy the level module runs on

torch.set_num_threads(int(os.environ.get("GDN_TEST_THREADS", "4")))


def random_tree(t, gen, topk=4, deep=0.6):
    """EAGLE-like tree of ``t`` nodes (<= ``topk`` children each, biased to extend the newest
    nodes), rows randomly relabelled (parents may come after their children). Same generator as
    ``test_gdn_tree_fused.random_tree``."""
    par, kids = [], {-1: 0}
    for i in range(t):
        while True:
            if torch.rand(1, generator=gen).item() < deep and i > 0:
                lo = max(-1, i - 1 - int(torch.randint(0, 3, (1,), generator=gen)))
                p = int(torch.randint(lo, i, (1,), generator=gen))
            else:
                p = int(torch.randint(-1, i, (1,), generator=gen))
            if kids.get(p, 0) < topk:
                break
        kids[p] = kids.get(p, 0) + 1
        kids[i] = 0
        par.append(p)
    perm = torch.randperm(t, generator=gen).tolist()
    out = [0] * t
    for i, p in enumerate(par):
        out[perm[i]] = -1 if p < 0 else perm[p]
    return out


def eagle_tree(t, gen, topk=4):
    """EAGLE verify shape: row 0 is the last accepted token (child of the committed state), the
    rest a random top-``topk`` expansion under it."""
    sub = random_tree(t - 1, gen, topk=topk) if t > 1 else []
    return [-1] + [0 if p < 0 else p + 1 for p in sub]


def chain(t):
    return list(range(-1, t - 1))


def star(t):
    return [-1] * t


class _Layer:
    def __init__(self, hk, hv, dk, dv, kconv=4, seed=0, act=torch.float16):
        g = torch.Generator().manual_seed(seed)
        self.hk, self.hv, self.dk, self.dv, self.act = hk, hv, dk, dv, act
        self.c = 2 * hk * dk + hv * dv
        self.conv_w = torch.randn(self.c, 1, kconv, generator=g) * 0.4
        self.A_log = torch.empty(hv).uniform_(0.01, 3.0, generator=g).log()
        self.dt_bias = torch.randn(hv, generator=g) * 0.5
        self.norm_w = 1.0 + 0.2 * torch.randn(dv, generator=g)
        self.consts = gdn.prepare_gdn_conv_constants(self.conv_w, dtype=torch.float32)
        self.params = dev.prepare_device_params(
            conv_weight=self.conv_w, A_log=self.A_log, dt_bias=self.dt_bias,
            norm_weight=self.norm_w, norm_eps=1e-6, num_k_heads=hk, num_v_heads=hv,
            head_k_dim=dk, head_v_dim=dv,
        )
        self.g = g

    def rows(self, t, r):
        w = 2 * self.hk * self.dk + 2 * self.hv * self.dv
        qkvz = torch.randn(t, w, generator=self.g).to(self.act)
        ba = (torch.randn(t, 2 * self.hv, generator=self.g) * 1.5).to(self.act)
        width, off = dev.ba_layout(self.hv)
        bap = ba.new_zeros(t, width)
        bap[:, : self.hv], bap[:, off : off + self.hv] = ba[:, : self.hv], ba[:, self.hv :]
        pad = lambda x: torch.cat([x, x.new_zeros(r - t, x.shape[1])])  # noqa: E731
        return pad(qkvz), pad(bap), qkvz, ba

    def pools(self, seed=3):
        g = torch.Generator().manual_seed(seed)
        conv_pool = torch.randn(3, self.c, 3, generator=g).half()
        ssm_pool = 0.2 * torch.randn(3, self.hv, self.dv, self.dk, generator=g)
        return conv_pool, ssm_pool

    def host(self, qkvz, ba, conv, ssm):
        return gdn.gdn_layer_forward(
            qkvz, ba, conv, ssm, conv_consts=self.consts, A_log=self.A_log,
            dt_bias=self.dt_bias, norm_weight=self.norm_w, norm_eps=1e-6,
            num_k_heads=self.hk, num_v_heads=self.hv, head_k_dim=self.dk,
            head_v_dim=self.dv, recurrence="loop",
        )


def _close(a, b, tol):
    err = (a.float() - b.float()).abs().max().item()
    scale = max(b.float().abs().max().item(), 1.0)
    assert err <= tol * scale, f"max abs err {err:.3e} (ref max {scale:.3e})"


def _same_states(sa, sb):
    assert len(sa) == len(sb)
    for a, b in zip(sa, sb):
        for x, y in zip(a, b):
            assert x.shape == y.shape and torch.equal(x, y)


def _trees(t, seed):
    g = torch.Generator().manual_seed(seed)
    out = [random_tree(t, g) for _ in range(3)] + [eagle_tree(t, g) for _ in range(3)]
    return out + [chain(t), star(t)]


# ---------------------------------------------------------------------------
# plan
# ---------------------------------------------------------------------------


def test_tree_depths():
    assert lvl.tree_depths([-1, 0, 0, 1, 3]) == [0, 1, 1, 2, 3]
    assert lvl.tree_depths([2, -1, 1]) == [2, 0, 1]
    with pytest.raises(ValueError):
        lvl.tree_depths([1, 0])
    with pytest.raises(ValueError):
        lvl.tree_depths([-1, 5])


def _check_plan(plan, parents, shapes):
    t = len(parents)
    depth = lvl.tree_depths(parents)
    seen, done_at = set(), {}
    for li, lc in enumerate(plan.launches):
        assert lc.shape in shapes
        assert len(lc.parents) == lc.n_parents and len(lc.slot_rows) == lc.slots
        assert len(set(lc.parents)) == lc.n_parents, "aliased parent inputs"
        for e in lc.parents:  # every parent input exists before the launch
            assert e == lvl.ROOT or e <= -2 or done_at.get(e, li) < li
        for s, r in enumerate(lc.slot_rows):
            if r < 0:
                continue
            assert r not in seen
            seen.add(r)
            par = lc.parents[s // lc.n_children]
            assert par == (parents[r] if parents[r] >= 0 else lvl.ROOT)
        for r in lc.slot_rows:
            if r >= 0:
                done_at[r] = li
        assert len({depth[r] for r in lc.slot_rows if r >= 0}) == 1  # one level per launch
    assert seen == set(range(t))
    assert len(plan.launches) >= plan.depth == max(depth) + 1


@pytest.mark.parametrize("shapes", [lvl.DEFAULT_SHAPES, lvl.ALL_SHAPES, ((1, 1),), ((1, 1), (4, 1), (1, 4))])
def test_plan_valid(shapes):
    g = torch.Generator().manual_seed(0)
    for t in (1, 2, 5, 8, 13, 16, 24, 32, 48):
        trees = [random_tree(t, g) for _ in range(20)] + [eagle_tree(t, g) for _ in range(20)]
        for parents in trees + [chain(t), star(t)]:
            _check_plan(lvl.make_level_plan(parents, max(t, 1), shapes), parents, shapes)


def test_plan_launch_counts():
    p = lvl.make_level_plan(chain(8), 8)
    assert len(p.launches) == 8 and p.slots == 8  # a chain is the node path
    p = lvl.make_level_plan(star(16), 16)
    assert [lc.shape for lc in p.launches] == [(1, 16)]
    p = lvl.make_level_plan(star(20), 32)  # root fan-out wider than 16: two launches
    assert sorted(lc.slots for lc in p.launches) == [4, 16] and p.depth == 1
    p = lvl.make_level_plan([-1, 0, 0, 0, 0, 1, 2, 3, 4], 16)  # 1 + 4 + 4 distinct parents
    assert [lc.shape for lc in p.launches] == [(1, 1), (1, 4), (4, 1)]


def test_plan_zero_dummies_only_without_spares():
    parents = [-1, -1, -1, 0, 1, 2]
    p = lvl.make_level_plan(parents, 8, ((1, 1), (4, 1)))
    last = p.launches[-1]
    assert last.shape == (4, 1) and last.parents[:3] == (0, 1, 2) and last.parents[3] == lvl.zero_ref(0)
    # with a spare state available (row 3 is a leaf at depth 1) it is used instead of a zero
    parents = [-1, 0, 0, 0, 0, 1, 2, 3]
    p = lvl.make_level_plan(parents, 8, ((1, 1), (1, 4), (4, 1)))
    last = p.launches[-1]
    assert p.n_zero_dummies == 0 and last.parents == (1, 2, 3, 4)  # row 4: a leaf, the spare


def test_eagle_shape_histogram():
    """Which (P, c) shapes EAGLE-like trees use, and how many launches / slots (printed for the report)."""
    for t in (8, 16, 32):
        g = torch.Generator().manual_seed(t)
        hist, launches, slots, depth, dflt, dslots = {}, 0, 0, 0, 0, 0
        n = 200
        for _ in range(n):
            tree = eagle_tree(t, g)
            plan = lvl.make_level_plan(tree, t, lvl.ALL_SHAPES)
            launches += len(plan.launches)
            slots += plan.slots
            depth += plan.depth
            for lc in plan.launches:
                hist[lc.shape] = hist.get(lc.shape, 0) + 1
            dp = lvl.make_level_plan(tree, t)
            dflt += len(dp.launches)
            dslots += dp.slots
        print(f"t={t}: depth {depth / n:.2f} | all shapes: launches {launches / n:.2f} slots {slots / n:.2f} "
              f"| default shapes: launches {dflt / n:.2f} slots {dslots / n:.2f} "
              f"| shape use {sorted(hist.items(), key=lambda kv: -kv[1])}")
        assert launches / n < t


# ---------------------------------------------------------------------------
# level runner == node-by-node (bit exact) == host fp32 (tolerance)
# ---------------------------------------------------------------------------


def _verify_both(layer, parents, rows, shapes=None, graph=None):
    t = len(parents)
    qkvz, ba, q_raw, ba_raw = layer.rows(t, rows)
    conv_pool, ssm_pool = layer.pools()
    ref_store = dev.DeviceGDNStates("cpu")
    y_ref = ref_store.tree_verify(0, layer.params, 1, qkvz, ba, parents, conv_pool, ssm_pool)
    store = dev.DeviceGDNStates("cpu")
    run = lvl.LevelTreeRunner(shapes, graph=graph)
    y = run.tree_verify(store, 0, layer.params, 1, qkvz, ba, parents, conv_pool, ssm_pool)
    return y, store, y_ref, ref_store, run, (q_raw, ba_raw, conv_pool, ssm_pool)


def _host_check(layer, parents, y, states, raw):
    q_raw, ba_raw, conv_pool, ssm_pool = raw
    for node in range(len(parents)):
        path, j = [], node
        while j >= 0:
            path.append(j)
            j = parents[j]
        conv, ssm = conv_pool[1:2].float(), ssm_pool[1:2].clone()
        for r in reversed(path):
            ref = layer.host(q_raw[None, r : r + 1].float(), ba_raw[None, r : r + 1].float(), conv, ssm)
            conv, ssm = ref.conv_state, ref.ssm_state
        _close(y[node].float(), ref.output[0, 0].half().float(), 2e-3)
        c_d, hi, lo = states[node]
        _close(dev.join_hilo(hi, lo), ssm, 2e-6)
        assert torch.equal(dev.conv_state_from_device(c_d).float(), conv)


@pytest.mark.parametrize("t,rows", [(1, 8), (5, 8), (8, 8), (13, 16), (16, 16), (32, 32), (40, 48)])
def test_levels_equal_node_by_node_and_host(t, rows):
    layer = _Layer(1, 3, 16, 8, seed=t)
    for parents in _trees(t, 100 + t):
        y, store, y_ref, ref_store, run, raw = _verify_both(layer, parents, rows)
        assert y.shape == y_ref.shape and torch.equal(y, y_ref)
        if rows > t:
            assert y[t:].abs().max().item() == 0
        _same_states(store.pending[0][1], ref_store.pending[0][1])
        if t <= 16:
            _host_check(layer, parents, y, store.pending[0][1], raw)
        assert run.launches == len(run.plan(parents, rows).launches)


def test_zero_dummy_and_restricted_shapes_exact():
    layer = _Layer(1, 3, 16, 8, seed=5)
    for shapes in (((1, 1), (4, 1)), ((1, 1),), lvl.ALL_SHAPES):
        for parents in ([-1, -1, -1, 0, 1, 2], [-1, 0, 0, 0, 1, 2, 3, 3, 4, 5]):
            y, store, y_ref, ref_store, run, _ = _verify_both(layer, parents, 16, shapes)
            assert torch.equal(y, y_ref)
            _same_states(store.pending[0][1], ref_store.pending[0][1])


def test_commit_and_next_decode():
    """The accepted node's state is committed; the next decode, the next verify (whose root is
    a level-graph output) and a write-back to the pool agree with the node path."""
    layer = _Layer(1, 3, 16, 8, seed=9)
    g = torch.Generator().manual_seed(9)
    parents = eagle_tree(16, g)
    for step in (0, 7, 15):
        y, store, y_ref, ref_store, run, raw = _verify_both(layer, parents, 16)
        store.commit(1, step)
        ref_store.commit(1, step)
        assert not store.pending
        conv_pool, ssm_pool = raw[2], raw[3]
        qkvz, ba, _, _ = layer.rows(1, 8)
        y1 = store.decode(0, layer.params, 1, qkvz, ba, conv_pool, ssm_pool)
        y1_ref = ref_store.decode(0, layer.params, 1, qkvz, ba, conv_pool, ssm_pool)
        assert torch.equal(y1, y1_ref)
        # a second verify round from the decoded state
        q2, b2, _, _ = layer.rows(16, 16)
        p2 = eagle_tree(16, g)
        y2 = run.tree_verify(store, 0, layer.params, 1, q2, b2, p2, conv_pool, ssm_pool)
        y2_ref = ref_store.tree_verify(0, layer.params, 1, q2, b2, p2, conv_pool, ssm_pool)
        assert torch.equal(y2, y2_ref)
        store.commit(1, 3)
        ref_store.commit(1, 3)
        cp, sp = conv_pool.clone(), ssm_pool.clone()
        cr, sr = conv_pool.clone(), ssm_pool.clone()
        store.to_host(0, [1], cp, sp)
        ref_store.to_host(0, [1], cr, sr)
        assert torch.equal(cp, cr) and torch.equal(sp, sr)


def test_multi_layer_pending():
    """Several layers verified with one runner (shared plan / tables), then one commit."""
    layers = [_Layer(1, 3, 16, 8, seed=s) for s in (1, 2, 3)]
    g = torch.Generator().manual_seed(4)
    parents = eagle_tree(16, g)
    store, ref = dev.DeviceGDNStates("cpu"), dev.DeviceGDNStates("cpu")
    run = lvl.LevelTreeRunner()
    for li, layer in enumerate(layers):
        qkvz, ba, _, _ = layer.rows(16, 16)
        cp, sp = layer.pools()
        assert torch.equal(run.tree_verify(store, li, layer.params, 1, qkvz, ba, parents, cp, sp),
                           ref.tree_verify(li, layer.params, 1, qkvz, ba, parents, cp, sp))
    assert len(run._plans) == 1
    store.commit(1, 5)
    ref.commit(1, 5)
    for li in range(3):
        for a, b in zip(store.entries[(li, 1)], ref.entries[(li, 1)]):
            assert torch.equal(a, b)


# ---------------------------------------------------------------------------
# torch.compile (inductor, CPU): one graph per shape, no breaks
# ---------------------------------------------------------------------------


def _graph_args(layer, shape, rows, seed=0):
    p_n, c_n = shape
    g = torch.Generator().manual_seed(seed)
    qkvz, ba, _, _ = layer.rows(rows, rows)
    store = dev.DeviceGDNStates("cpu")
    _, tensors = store.layer_params(0, layer.params)
    states = []
    for i in range(p_n):
        conv = torch.randn(1, 3, layer.c, generator=g).half()
        hi, lo = dev.split_hilo(0.2 * torch.randn(1, layer.hv, layer.dv, layer.dk, generator=g))
        states += [conv, hi, lo]
    perm = torch.randperm(rows, generator=g).tolist()
    rowsel = torch.zeros(p_n * c_n, rows, 1, dtype=torch.float16)
    for s in range(p_n * c_n - 1):  # last slot: padding
        rowsel[s, perm[s % rows], 0] = 1
    p = layer.params
    y0 = torch.zeros(rows, p.num_v_heads * p.head_v_dim, dtype=qkvz.dtype)
    return (qkvz, ba, rowsel, y0, states, list(tensors), c_n,
            p.num_k_heads, p.num_v_heads, p.head_k_dim, p.head_v_dim, p.norm_eps)


@pytest.mark.parametrize("shape", [(1, 4), (4, 1), (2, 2)])
def test_inductor_one_graph_no_breaks(shape):
    import torch._dynamo as dynamo
    import torch._inductor.config as icfg

    layer = _Layer(1, 3, 16, 8, seed=shape[0] * 10 + shape[1])
    args = _graph_args(layer, shape, 8)
    fn_eager = lvl.shape_graph(shape)
    dynamo.reset()
    ex = dynamo.explain(fn_eager)(*args)
    assert ex.graph_count == 1 and ex.graph_break_count == 0, ex
    dynamo.reset()
    # Inductor keeps fused fp16 intermediates in fp32 unless told to round them (the in-graph hi/lo
    # split then gives lo = 0). Spyre rounds every cast.
    icfg.emulate_precision_casts = True
    fn = torch.compile(lvl.shape_graph(shape), backend="inductor", fullgraph=True, dynamic=False)
    t0 = time.perf_counter()
    out = fn(*args)
    print(f"inductor CPU compile {shape} (small layer): {time.perf_counter() - t0:.1f}s")
    ref = fn_eager(*args)
    k = shape[0] * shape[1]
    assert len(out) == len(ref) == 1 + 3 * k
    _close(out[0], ref[0], 2e-3)
    for s in range(k):
        _close(dev.join_hilo(out[2 + 3 * s], out[3 + 3 * s]), dev.join_hilo(ref[2 + 3 * s], ref[3 + 3 * s]), 1e-5)
        assert torch.equal(out[1 + 3 * s], ref[1 + 3 * s])
    from torch._dynamo.utils import counters

    before = counters["stats"]["unique_graphs"]
    fn(*_graph_args(layer, shape, 8, seed=1))  # new values, same shapes: no recompile
    assert counters["stats"]["unique_graphs"] == before


def test_runner_under_inductor_matches_eager():
    """The runner with CPU-inductor graphs (one compile per used shape) vs the eager runner."""
    import torch._inductor.config as icfg

    icfg.emulate_precision_casts = True
    layer = _Layer(1, 3, 16, 8, seed=21)
    g = torch.Generator().manual_seed(21)
    parents = eagle_tree(16, g)
    cache = {}

    def graph(shape):
        if shape not in cache:
            cache[shape] = torch.compile(lvl.shape_graph(shape), backend="inductor", fullgraph=True,
                                         dynamic=False)
        return cache[shape]

    y, store, y_ref, ref_store, run, _ = _verify_both(layer, parents, 16, graph=graph)
    _close(y, y_ref, 2e-3)
    for a, b in zip(store.pending[0][1], ref_store.pending[0][1]):
        assert torch.equal(a[0], b[0])
        _close(dev.join_hilo(a[1], a[2]), dev.join_hilo(b[1], b[2]), 1e-5)


# ---------------------------------------------------------------------------
# real Qwen3.8 layer (pod only): GDN_TREE_LEVELS_REAL=1
# ---------------------------------------------------------------------------


@pytest.mark.skipif(os.environ.get("GDN_TREE_LEVELS_REAL") != "1", reason="real weights: pod only")
def test_real_layer_tree():
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
    import spyre_gdn_tree_levels_probe as probe

    res = probe.cpu_real_check(layer=48, rank=0, widths=(8, 16, 32), trees=3, prefix=256,
                               acts=os.environ.get("GDN_ACTS", "study/acts.pt"))
    for r in res:
        assert r["levels_vs_node_bitexact"], r
        assert r["commit_decode_equal_node"] is True, r
        assert r["y_rel_vs_fp32"] < 3e-3 and r["ssm_rel_vs_fp32"] < 1e-5, r
