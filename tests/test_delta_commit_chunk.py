"""SPYRE_GDN_DELTA_COMMIT_CHUNK (gdn_tree_delta._commit_chunked): an accepted path committed as ceil(len / c) depth-c
chunk launches, each on the previous chunk's state, equals the one-launch commit of the whole path (the pf3
delta:c1x16d8sV3 alternative form). Card-free, synthetic scratch with consistent cumulative gates."""

import random
from types import SimpleNamespace

import pytest
import torch

from sglang_spyre_backend import gdn_device as dev
from sglang_spyre_backend import gdn_tree_delta as dl

HK, HV, DK, DV = 2, 4, 8, 8


def _tree(n, rng):
    return [-1] + [rng.randrange(0, i) for i in range(1, n)]


def _case(trees, seed):
    """Plan, qkvz, roots, scratch (d, k, g hi/lo) for ``trees``; g = cumulative log decay from the root (the verify's)."""
    g = torch.Generator().manual_seed(seed)
    w = max(len(t) for t in trees)
    plan = dl.make_delta_plan([list(t) for t in trees], w, torch.float32)
    nreq, n = plan.nreq, plan.rows
    conv_dim = 2 * HK * DK + HV * DV
    qkvz = torch.randn(n, conv_dim + 16, generator=g)
    d = torch.randn(n, HV, DV, generator=g) * 0.3
    k = torch.randn(n, HV, DK, generator=g) * 0.3
    gate = torch.zeros(n, HV)
    for b, par in enumerate(plan.parents):
        for j, pj in enumerate(par):
            step = -torch.rand(HV, generator=g) * 0.2
            gate[b * w + j] = step + (gate[b * w + pj] if pj >= 0 else 0.0)
    gl = gate.unsqueeze(-1).expand(n, HV, DV).contiguous()  # lane-replicated
    scratch = [*dev._split_in_graph(d), *dev._split_in_graph(k), *dev._split_in_graph(gl)]
    roots = []
    for _ in range(nreq):
        s0 = torch.randn(1, HV, DV, DK, generator=g)
        roots.append((torch.randn(1, dl.KM1, conv_dim, generator=g), *dev._split_in_graph(s0)))
    params = (SimpleNamespace(num_k_heads=HK, num_v_heads=HV, head_k_dim=DK, head_v_dim=DV, norm_eps=1e-6),
              [None] * 7 + [torch.eye(DV)])
    return plan, qkvz, roots, scratch, params


def _commit(plan, qkvz, roots, scratch, params, steps, monkeypatch, chunk):
    monkeypatch.setenv("SPYRE_GDN_DELTA_CANON_COMMIT", "1")
    monkeypatch.setenv("SPYRE_GDN_DELTA_COMMIT_CHUNK", str(chunk))
    run = dl.DeltaTreeRunner(eager=True)
    store = SimpleNamespace(device=torch.device("cpu"))
    pend = dl.DeltaPending(run, store, 0, plan, qkvz, roots, scratch, params)
    return pend.commit_rows(list(range(plan.nreq)), steps), run.commits


@pytest.mark.parametrize("chunk", [1, 2, 4])
@pytest.mark.parametrize("nreq", [1, 2])
def test_chunked_commit_equals_one_launch(chunk, nreq, monkeypatch):
    rng = random.Random(chunk * 10 + nreq)
    for trial in range(6):
        trees = [_tree(16, rng) for _ in range(nreq)]
        case = _case(trees, trial)
        plan = case[0]
        steps = [rng.randrange(0, 16) for _ in range(nreq)]
        if trial == 0:
            steps[0] = max(range(16), key=lambda i: len(plan.path(0, i)))  # the deepest row
        ref, n_ref = _commit(*case, steps, monkeypatch, 0)
        got, n_got = _commit(*case, steps, monkeypatch, chunk)
        assert n_ref == 1
        assert n_got == -(-max(len(plan.path(b, s)) for b, s in enumerate(steps)) // chunk)
        for a, b in zip(got, ref):
            assert torch.equal(a[0], b[0])  # conv rows: exact picks
            sa, sb = dev.join_hilo(a[1], a[2]), dev.join_hilo(b[1], b[2])
            assert ((sa - sb).norm() / sb.norm()).item() < 1e-5


def test_chunk_needs_canon(monkeypatch):
    case = _case([_tree(8, random.Random(0))], 0)
    monkeypatch.setenv("SPYRE_GDN_DELTA_CANON_COMMIT", "0")
    monkeypatch.setenv("SPYRE_GDN_DELTA_COMMIT_CHUNK", "4")
    run = dl.DeltaTreeRunner(eager=True)
    pend = dl.DeltaPending(run, SimpleNamespace(device=torch.device("cpu")), 0, *case[:1], *case[1:4], case[4])
    with pytest.raises(RuntimeError, match="CANON"):
        pend.commit_rows([0], [3])


def test_bad_chunk_value(monkeypatch):
    monkeypatch.setenv("SPYRE_GDN_DELTA_COMMIT_CHUNK", "3")
    with pytest.raises(ValueError):
        dl.commit_chunk()
