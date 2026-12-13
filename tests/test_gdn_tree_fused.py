"""Card-free: the fused GDN tree verify (``gdn_tree_fused.py``) vs the card-proven
node-by-node form (``gdn_device.DeviceGDNStates.tree_verify``, emulated on CPU)
and the fp32 host reference (``qwen3_5_gdn.py``).

Modules are loaded by file path (no sglang, no torch_spyre). Real Qwen3.8
weights / activations: ``tests/spyre_gdn_tree_fused_probe.py --cpu-dry-run``
(and :func:`test_real_layer_tree` when ``GDN_TREE_FUSED_REAL=1``).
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
    spec = importlib.util.spec_from_file_location(f"_{name}_under_test", _PKG / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


gdn = _load("qwen3_5_gdn")
fused = _load("gdn_tree_fused")
dev = fused.dev  # the gdn_device copy the fused module runs on

torch.set_num_threads(int(os.environ.get("GDN_TEST_THREADS", "8")))


def random_tree(t, gen, topk=4, deep=0.6):
    """EAGLE-like tree of ``t`` nodes (each node <= ``topk`` children, biased
    to extend the newest nodes), rows randomly relabelled (parents may come
    after their children)."""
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
    perm = torch.randperm(t, generator=gen).tolist()  # new label of node i
    out = [0] * t
    for i, p in enumerate(par):
        out[perm[i]] = -1 if p < 0 else perm[p]
    return out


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


# ---------------------------------------------------------------------------
# plan
# ---------------------------------------------------------------------------


def test_bfs_order_is_parent_first_with_monotone_parents():
    g = torch.Generator().manual_seed(0)
    for t in (1, 5, 8, 16, 32):
        for _ in range(50):
            par = random_tree(t, g)
            order = fused.bfs_order(par)
            pos = {r: s for s, r in enumerate(order)}
            assert sorted(order) == list(range(t))
            ppos = [-1 if par[r] < 0 else pos[par[r]] for r in order]
            assert all(ppos[s] < s for s in range(t))
            assert ppos == sorted(ppos)
    with pytest.raises(ValueError):
        fused.bfs_order([1, 0])  # cycle


def test_plan_tables_are_one_hot_and_windows():
    par = [-1, 0, 0, 1, 1, 2, 4, 6]
    p = fused.make_plan(par, 16, 24)
    rs, ps = p.rowsel(), p.parsel()
    assert rs.shape == (16, 24, 1) and ps.shape == (16, 17, 1, 1)
    assert rs.sum().item() == 8 and (rs.sum(1) <= 1).all()
    assert (ps.sum(1) == 1).all()
    for s in range(16):  # parent is visible and earlier
        e = int(ps[s, :, 0, 0].argmax())
        assert e in p.cand_range(s) and e < p.n_carry + s
    assert p.select_terms == sum(range(1, 17))
    assert fused.make_plan(star(9), 16, 16, n_carry=1, window=8) is None  # root 9 back
    assert fused.make_plan(chain(16), 16, 16, n_carry=1, window=1) is not None
    assert fused.make_plan(chain(17), 16, 32) is None


def test_chunk_window_coverage_of_eagle_trees():
    """How often an EAGLE-like tree fits the chunk graph (window 8 over BFS order)."""
    g = torch.Generator().manual_seed(1)
    for t in (8, 16, 32):
        fits = sum(fused.make_plan(random_tree(t, g), 8 * -(-t // 8), 32, n_carry=8, window=8)
                   is not None for _ in range(200))
        print(f"window-8 fit t={t}: {fits}/200")
        assert fits > 100


# ---------------------------------------------------------------------------
# fused == node-by-node (bit exact) == host fp32 (tolerance)
# ---------------------------------------------------------------------------


def _verify_both(layer, parents, rows, mode, graph=None):
    t = len(parents)
    qkvz, ba, q_raw, ba_raw = layer.rows(t, rows)
    conv_pool, ssm_pool = layer.pools()
    ref_store = dev.DeviceGDNStates("cpu")
    y_ref = ref_store.tree_verify(0, layer.params, 1, qkvz, ba, parents, conv_pool, ssm_pool)
    store = dev.DeviceGDNStates("cpu")
    run = fused.FusedTreeRunner(mode, graph=graph)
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


@pytest.mark.parametrize("mode", ["full", "window", "chunk"])
@pytest.mark.parametrize("t,rows", [(8, 8), (16, 16), (13, 16), (32, 32), (5, 8)])
def test_fused_equals_node_by_node_and_host(mode, t, rows):
    layer = _Layer(1, 3, 16, 8, seed=t)
    g = torch.Generator().manual_seed(100 + t)
    trees = [random_tree(t, g) for _ in range(3)]
    if mode != "chunk":
        trees += [chain(t), star(t)]  # star(>8) does not fit window 8: falls back to full
    for parents in trees:
        y, store, y_ref, ref_store, run, raw = _verify_both(layer, parents, rows, mode)
        assert y.shape == y_ref.shape and torch.equal(y, y_ref)
        assert y[t:].abs().max().item() == 0 if rows > t else True
        _same_states(store.pending[0][1], ref_store.pending[0][1])
        _host_check(layer, parents, y, store.pending[0][1], raw)
        assert run.fallbacks == 0


@pytest.mark.parametrize("mode", ["window", "chunk"])
def test_windowed_modes_fall_back_to_full_for_wide_levels(mode):
    layer = _Layer(1, 3, 16, 8, seed=4)
    parents = star(4) + [0] * 4 + [1] * 4 + [2] * 4  # BFS distance > 8 at level 2
    assert fused.make_plan(parents, 16, 16, n_carry=8, window=8) is None
    assert fused.make_plan(parents, 16, 16, window=8) is None
    y, store, y_ref, ref_store, run, _ = _verify_both(layer, parents, 16, mode)
    assert torch.equal(y, y_ref)
    _same_states(store.pending[0][1], ref_store.pending[0][1])
    assert run.launches == 1 and run.plan(parents, 16)[0] == "full"


def test_pick_terms_per_mode():
    tree = chain(32)
    assert fused.make_plan(tree, 32, 32).select_terms == 528
    assert fused.make_plan(tree, 32, 32, window=8).select_terms == 36 + 24 * 8
    assert fused.make_plan(tree, 32, 32, n_carry=8, window=8).select_terms == 32 * 8


def test_commit_and_next_decode():
    """The accepted node's state is committed as the slot state; the next decode
    and a write-back to the pool agree with the node-by-node form."""
    layer = _Layer(1, 3, 16, 8, seed=9)
    g = torch.Generator().manual_seed(9)
    parents = random_tree(16, g)
    for step in (0, 7, 15):
        y, store, y_ref, ref_store, run, raw = _verify_both(layer, parents, 16, "full")
        store.commit(1, step)
        ref_store.commit(1, step)
        assert not store.pending
        qkvz, ba, _, _ = layer.rows(1, 8)
        conv_pool, ssm_pool = raw[2], raw[3]
        y1 = store.decode(0, layer.params, 1, qkvz, ba, conv_pool, ssm_pool)
        y1_ref = ref_store.decode(0, layer.params, 1, qkvz, ba, conv_pool, ssm_pool)
        assert torch.equal(y1, y1_ref)
        cp, sp = conv_pool.clone(), ssm_pool.clone()
        cr, sr = conv_pool.clone(), ssm_pool.clone()
        store.to_host(0, [1], cp, sp)
        ref_store.to_host(0, [1], cr, sr)
        assert torch.equal(cp, cr) and torch.equal(sp, sr)


def test_fallback_beyond_largest_bucket():
    layer = _Layer(1, 3, 16, 8, seed=2)
    y, store, y_ref, ref_store, run, _ = _verify_both(layer, chain(33), 40, "full")
    assert run.fallbacks == 1 and torch.equal(y, y_ref)


# ---------------------------------------------------------------------------
# torch.compile (inductor, CPU): one graph, no breaks
# ---------------------------------------------------------------------------


def _graph_args(layer, parents, n, rows, n_carry=1, window=None):
    t = len(parents)
    qkvz, ba, _, _ = layer.rows(t, rows)
    conv_pool, ssm_pool = layer.pools()
    plan = fused.make_plan(parents, n, rows, n_carry=n_carry, window=window)
    store = dev.DeviceGDNStates("cpu")
    _, tensors = store.layer_params(0, layer.params)
    root = store.load(0, 1, conv_pool, ssm_pool)
    carry = [torch.zeros_like(x) for _ in range(n_carry - 1) for x in root] + list(root)
    p = layer.params
    y0 = torch.zeros(rows, p.num_v_heads * p.head_v_dim, dtype=qkvz.dtype)
    return (qkvz, ba, plan.rowsel(), plan.parsel(), y0, carry, list(tensors), window or 0,
            p.num_k_heads, p.num_v_heads, p.head_k_dim, p.head_v_dim, p.norm_eps)


@pytest.mark.parametrize("n", [8, 16])
def test_inductor_one_graph_no_breaks(n):
    import torch._dynamo as dynamo

    layer = _Layer(1, 3, 16, 8, seed=n)
    g = torch.Generator().manual_seed(n)
    args = _graph_args(layer, random_tree(n, g), n, n)
    dynamo.reset()
    ex = dynamo.explain(fused.fused_tree_graph)(*args)
    assert ex.graph_count == 1 and ex.graph_break_count == 0, ex
    dynamo.reset()
    # Inductor keeps fused fp16 intermediates in fp32 unless told to round them; then the in-graph
    # (hi, lo) split collapses (lo = 0, 1e-4 state error). Spyre rounds every cast.
    import torch._inductor.config as icfg

    icfg.emulate_precision_casts = True
    fn = torch.compile(fused.fused_tree_graph, backend="inductor", fullgraph=True, dynamic=False)
    t0 = time.perf_counter()
    out = fn(*args)
    print(f"inductor CPU compile n={n} (small layer): {time.perf_counter() - t0:.1f}s")
    ref = fused.fused_tree_graph(*args)
    assert len(out) == len(ref) == 1 + 3 * n
    _close(out[0], ref[0], 2e-3)
    for s in range(n):  # states: inductor reassociation only (hi exact up to 1 ulp)
        _close(dev.join_hilo(out[2 + 3 * s], out[3 + 3 * s]), dev.join_hilo(ref[2 + 3 * s], ref[3 + 3 * s]), 1e-5)
        assert torch.equal(out[1 + 3 * s], ref[1 + 3 * s])  # conv window: a copy
    # a second tree of the same width reuses the graph (no recompile)
    from torch._dynamo.utils import counters

    before = counters["stats"]["unique_graphs"]
    fn(*_graph_args(layer, random_tree(n, g), n, n))
    assert counters["stats"]["unique_graphs"] == before


# ---------------------------------------------------------------------------
# real Qwen3.8 layer (pod only): GDN_TREE_FUSED_REAL=1
# ---------------------------------------------------------------------------


@pytest.mark.skipif(os.environ.get("GDN_TREE_FUSED_REAL") != "1", reason="real weights: pod only")
def test_real_layer_tree():
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
    import spyre_gdn_tree_fused_probe as probe

    res = probe.cpu_real_check(layer=48, rank=0, widths=(8, 16, 32), trees=3, prefix=256,
                               acts=os.environ.get("GDN_ACTS", "study/acts.pt"))
    for r in res:
        assert r["fused_vs_node_bitexact"], r
        assert r["y_rel_vs_fp32"] < 3e-3 and r["ssm_rel_vs_fp32"] < 1e-5, r
