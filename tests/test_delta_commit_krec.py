"""Checker commit forms (2026-12-16, card-free):

* ``SPYRE_GDN_DELTA_COMMIT_KREC=1`` (:func:`gdn_tree_delta.tree_delta_commit_krec_graph`): the commit recomputes its
  path's k rows from the kept qkvz + the roots' conv rows instead of reading the verify's k scratch (the one commit
  input the canonical-layout mode copies). Equal to the scratch commit when the scratch k is the verify front's k.
* ``SPYRE_GDN_DELTA_COMMIT_LAYERS=L`` (:meth:`DeltaTreeRunner.commit_many`): L layers' commits in one graph, bit-equal
  to one launch per layer, and the launch count drops to ceil(layers / L)."""

import random
from types import SimpleNamespace

import pytest
import torch

from sglang_spyre_backend import gdn_device as dev
from sglang_spyre_backend import gdn_tree_delta as dl

HK, HV, DK, DV = 2, 4, 8, 8


def _tree(n, rng):
    return [-1] + [rng.randrange(0, i) for i in range(1, n)]


def _case(trees, seed, width=None):
    """Plan, qkvz, roots, scratch (d, k, g hi/lo; k = the verify front's k of these rows), params."""
    g = torch.Generator().manual_seed(seed)
    w = width or max(len(t) for t in trees)
    plan = dl.make_delta_plan([list(t) for t in trees], w, torch.float32)
    nreq, n = plan.nreq, plan.rows
    conv_dim = 2 * HK * DK + HV * DV
    qkvz = torch.randn(n + 3, conv_dim + 16, generator=g)  # padded rows past B*W, as serving's row buckets
    roots = []
    for _ in range(nreq):
        s0 = torch.randn(1, HV, DV, DK, generator=g)
        roots.append((torch.randn(1, dl.KM1, conv_dim, generator=g), *dev._split_in_graph(s0)))
    taps = torch.randn(dl.KM1 + 1, conv_dim, generator=g) * 0.5
    taps_hi, taps_lo = dev._split_in_graph(taps)
    x_head = torch.cat([r[0][0] for r in roots], dim=0)
    k_hi, k_lo, _, _ = dl._kq_front(qkvz, plan.lagsel, x_head, torch.float32, taps_hi, taps_lo, nreq, w, HK, HV, DK, DV)
    d = torch.randn(n, HV, DV, generator=g) * 0.3
    gate = torch.zeros(n, HV)
    for b, par in enumerate(plan.parents):
        for j, pj in enumerate(par):
            step = -torch.rand(HV, generator=g) * 0.2
            gate[b * w + j] = step + (gate[b * w + pj] if pj >= 0 else 0.0)
    gl = gate.unsqueeze(-1).expand(n, HV, DV).contiguous()
    scratch = [*dev._split_in_graph(d), k_hi, k_lo, *dev._split_in_graph(gl)]
    params = (SimpleNamespace(num_k_heads=HK, num_v_heads=HV, head_k_dim=DK, head_v_dim=DV, norm_eps=1e-6),
              [taps_hi, taps_lo] + [None] * 5 + [torch.eye(DV)])
    return plan, qkvz, roots, scratch, params


def _pend(run, case, layer=0):
    plan, qkvz, roots, scratch, params = case
    store = SimpleNamespace(device=torch.device("cpu"))
    return dl.DeltaPending(run, store, layer, plan, qkvz, roots, scratch, params)


def _state_close(a, b, tol):
    assert torch.equal(a[0], b[0])  # conv rows: exact one-hot picks
    sa, sb = dev.join_hilo(a[1], a[2]), dev.join_hilo(b[1], b[2])
    assert ((sa - sb).norm() / sb.norm()).item() <= tol


def test_ksel_matches_lagsel():
    rng = random.Random(3)
    plan = dl.make_delta_plan([_tree(8, rng), _tree(6, rng)], 8, torch.float32)
    cp = dl.make_commit_plan(plan, [7, 4], torch.float32, 8)
    ksel = dl.make_commit_ksel(plan, cp, torch.float32)
    bd = plan.nreq * cp.depth
    assert ksel.shape == ((dl.KM1 + 1) * bd, dl.KM1 * plan.nreq + plan.rows)
    for b, s in enumerate([7, 4]):
        path = plan.path(b, s)
        for d in range(cp.depth):
            rows = [ksel[l_ * bd + b * cp.depth + d] for l_ in range(dl.KM1 + 1)]
            if d >= len(path):
                assert all(r.sum() == 0 for r in rows)
                continue
            j = path[d]
            assert rows[0][dl.KM1 * plan.nreq + b * plan.width + j] == 1 and rows[0].sum() == 1
            for l_ in range(1, dl.KM1 + 1):
                assert torch.equal(rows[l_], plan.lagsel[(l_ - 1) * plan.rows + b * plan.width + j])


@pytest.mark.parametrize("nreq", [1, 2, 4, 8])
@pytest.mark.parametrize("fold_depth", [None, 8])
def test_krec_commit_equals_scratch_commit(nreq, fold_depth, monkeypatch):
    rng = random.Random(nreq * 7 + (fold_depth or 0))
    for trial in range(4):
        trees = [_tree(8, rng) for _ in range(nreq)]
        case = _case(trees, trial)
        plan = case[0]
        steps = [rng.randrange(0, 8) for _ in range(nreq)]
        if trial == 0:
            steps[0] = max(range(8), key=lambda i: len(plan.path(0, i)))
        outs = {}
        for krec in ("0", "1"):
            monkeypatch.setenv("SPYRE_GDN_DELTA_COMMIT_KREC", krec)
            run = dl.DeltaTreeRunner(eager=True)
            run.fold_depth = fold_depth
            outs[krec] = _pend(run, case).commit_rows(list(range(nreq)), steps)
            assert run.commits == 1
        for a, b in zip(outs["1"], outs["0"]):
            # the scratch k is the hi/lo split of the same fp32 k: equal up to the lo half's rounding
            _state_close(a, b, 1e-6)


def test_krec_commit_tag(monkeypatch):
    seen = []
    orig = dl.DeltaTreeRunner._fn

    def spy(self, store, which, tag):
        seen.append((which, tag))
        return orig(self, store, which, tag)

    monkeypatch.setattr(dl.DeltaTreeRunner, "_fn", spy)
    monkeypatch.setenv("SPYRE_GDN_DELTA_COMMIT_KREC", "1")
    case = _case([_tree(8, random.Random(1))], 0)
    _pend(dl.DeltaTreeRunner(eager=True), case).commit_rows([0], [3])
    assert seen and seen[0][0] == "commit_krec" and "K" in seen[0][1]


@pytest.mark.parametrize("krec", ["0", "1"])
@pytest.mark.parametrize("layers", [2, 4, 48])
@pytest.mark.parametrize("nreq", [1, 4])
def test_commit_layers_equals_per_layer(krec, layers, nreq, monkeypatch):
    monkeypatch.setenv("SPYRE_GDN_DELTA_COMMIT_KREC", krec)
    rng = random.Random(layers + nreq)
    nlay = 6
    trees = [_tree(8, rng) for _ in range(nreq)]
    cases = [_case(trees, 100 + i) for i in range(nlay)]  # same forest (one round), per-layer tensors differ
    steps = [rng.randrange(0, 8) for _ in range(nreq)]
    reqs = list(range(nreq))
    monkeypatch.setenv("SPYRE_GDN_DELTA_COMMIT_LAYERS", "1")
    run1 = dl.DeltaTreeRunner(eager=True)
    ref = run1.commit_many([(_pend(run1, c, i), reqs, steps) for i, c in enumerate(cases)])
    assert run1.commits == nlay
    monkeypatch.setenv("SPYRE_GDN_DELTA_COMMIT_LAYERS", str(layers))
    run2 = dl.DeltaTreeRunner(eager=True)
    got = run2.commit_many([(_pend(run2, c, i), reqs, steps) for i, c in enumerate(cases)])
    assert run2.commits == -(-nlay // layers)
    for gl, rl in zip(got, ref):
        for a, b in zip(gl, rl):
            for x, y in zip(a, b):
                assert torch.equal(x, y)


def test_commit_layers_partial_requests(monkeypatch):
    """Unlisted requests keep their roots in the multi-layer commit too."""
    monkeypatch.setenv("SPYRE_GDN_DELTA_COMMIT_LAYERS", "4")
    rng = random.Random(5)
    trees = [_tree(8, rng) for _ in range(4)]
    cases = [_case(trees, 200 + i) for i in range(3)]
    run = dl.DeltaTreeRunner(eager=True)
    pends = [_pend(run, c, i) for i, c in enumerate(cases)]
    got = run.commit_many([(p, [0, 2], [5, 1]) for p in pends])
    assert run.commits == 1
    for p, res in zip(pends, got):
        assert res[1] is p.roots[1] and res[3] is p.roots[3]
        ref = p.commit_rows([0, 2], [5, 1])
        for r in (0, 2):
            for x, y in zip(res[r], ref[r]):
                assert torch.equal(x, y)


def test_commit_layers_env(monkeypatch):
    monkeypatch.setenv("SPYRE_GDN_DELTA_COMMIT_LAYERS", "0")
    with pytest.raises(ValueError):
        dl.commit_layers()
    monkeypatch.delenv("SPYRE_GDN_DELTA_COMMIT_LAYERS")
    assert dl.commit_layers() == 1
    monkeypatch.delenv("SPYRE_GDN_DELTA_COMMIT_KREC", raising=False)
    assert not dl.commit_krec_enabled()
