"""Card-free: spyre_selftest.compile_verified keeps TP ranks in LOCKSTEP around graphs with in-graph collectives.

4 rank threads of one process, one computing at a time (dflash_tp_mlp_cpu.Ring style, with a barrier TIMEOUT so a
desynchronised collective shows up as BrokenBarrierError instead of a hang). The toy graph has an in-graph
collective (a custom op all-sum over the ring), as the drafter's TP_MLP all-gather / the target's all-reduce.

Injected one-rank faults (the card's cc_tpmlp_prof 22:52 hang had a per-rank seed map: d2|r1 = -1, others 2):
  A. one rank's first-seed self-test mismatches -> every rank retries the next seed together;
  B. one rank's seed map says "known bad" -> every rank routes around together (agree= given, and the TP default);
  C. one rank's late recheck mismatches -> every rank re-seeds together;
  D. one rank's compile raises -> every rank stops together;
  control: B without lockstep (SPYRE_GRAPH_SELFTEST_LOCKSTEP=0, no agree) desynchronises the collective.
Per scenario: no broken barrier, every rank ran the collective the same number of times, same seeds tried.
"""

import os
import sys
import threading
import types

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from sglang_spyre_backend import spyre_selftest as S  # noqa: E402

WORLD = 4
_T = threading.local()


class Ring:
    def __init__(self, world, timeout=20.0):
        self.world, self.slots = world, [None] * world
        self.bar = threading.Barrier(world, timeout=timeout)
        self.run = threading.Lock()
        self.calls = [0] * world

    def gather(self, rank, t):
        self.slots[rank] = t.clone()
        self.run.release()
        try:
            self.bar.wait()
        finally:
            self.run.acquire()
        out = torch.stack(list(self.slots))
        self.run.release()
        try:
            self.bar.wait()
        finally:
            self.run.acquire()
        return out


_R = {}


@torch.library.custom_op("cctest::ring_sum", mutates_args=())
def ring_sum(x: torch.Tensor, rank: int) -> torch.Tensor:
    ring = _R["ring"]
    ring.calls[rank] += 1
    return ring.gather(rank, x).sum(0)


@ring_sum.register_fake
def _(x, rank):
    return torch.empty_like(x)


def agree_for(rank):
    return lambda ok: bool(_R["ring"].gather(rank, torch.tensor([0.0 if ok else 1.0])).sum() == 0)


def body(x, w, rank: int):
    return ring_sum(x @ w, rank)


def run_ranks(fn_per_rank, timeout=20.0):
    ring = _R["ring"] = Ring(WORLD, timeout)
    res, errs = [None] * WORLD, [None] * WORLD

    def go(r):
        _T.rank = r
        ring.run.acquire()
        try:
            res[r] = fn_per_rank(r)
        except BaseException as e:  # noqa: BLE001  (no barrier abort: a desync shows up as the barrier TIMEOUT)
            errs[r] = e
        finally:
            ring.run.release()

    ts = [threading.Thread(target=go, args=(r,)) for r in range(WORLD)]
    for t in ts:
        t.start()
    for t in ts:
        t.join(120)
    return res, errs, ring


@pytest.fixture(autouse=True)
def env(tmp_path, monkeypatch):
    monkeypatch.setenv("SPYRE_GRAPH_SELFTEST", "1")
    monkeypatch.setenv("SPYRE_CPSAT_SEED_MAP", str(tmp_path / "seed_map.json"))
    monkeypatch.setenv("SPYRE_GRAPH_SELFTEST_LOG", str(tmp_path / "st.jsonl"))
    monkeypatch.setenv("SPYRE_GRAPH_SELFTEST_RECHECKS", "4")
    monkeypatch.setattr(S, "_rank", lambda: getattr(_T, "rank", 0))  # per-thread rank (seed-map keys |r<rank>)
    monkeypatch.setattr(torch.accelerator, "is_available", lambda: False)  # host-only compile (no Spyre runtime)
    monkeypatch.setattr(S, "_REF", ThreadRefs())  # one process per rank on the card: one reference stack per rank
    return tmp_path


class ThreadRefs:
    def __init__(self):
        self.t = threading.local()

    def _l(self):
        if not hasattr(self.t, "l"):
            self.t.l = []
        return self.t.l

    def __bool__(self):
        return bool(self._l())

    def __getitem__(self, i):
        return self._l()[i]

    def append(self, x):
        self._l().append(x)

    def pop(self):
        return self._l().pop()


def make_runner(rank, agree, seeds_tried, boom=False):
    def make(seed):
        seeds_tried.append(seed)
        if boom:
            raise RuntimeError(f"injected compile failure on rank {rank}")
        f = types.FunctionType(body.__code__.replace(co_name=f"lockstep_s{seed}_r{rank}"), body.__globals__)
        return torch.compile(f, backend="eager", fullgraph=True, dynamic=False)

    return S.compile_verified(body, "lockstep:toy", make, agree=agree)


def inputs():
    g = torch.Generator().manual_seed(0)
    return torch.randn(4, 8, generator=g), torch.randn(8, 8, generator=g)


def inject_compare(monkeypatch, bad_rank, bad_calls):
    """``compare`` returns a huge error for ``bad_rank``'s calls numbered in ``bad_calls`` (0-based, per rank)."""
    orig, n = S.compare, [0] * WORLD

    def compare(out, ref):
        r = _T.rank
        i = n[r]
        n[r] += 1
        worst, per = orig(out, ref)
        return (1.0, [1.0]) if (r == bad_rank and i in bad_calls) else (worst, per)

    monkeypatch.setattr(S, "compare", compare)


def assert_lockstep(errs, ring, seeds=None):
    broken = [e for e in errs if isinstance(e, threading.BrokenBarrierError)]
    assert not broken, f"collective desynchronised: {errs}"
    assert len(set(ring.calls)) == 1, f"collective calls per rank differ: {ring.calls}"
    if seeds is not None:
        assert all(s == seeds[0] for s in seeds), seeds


def test_A_one_rank_first_try_mismatch_retries_together(monkeypatch):
    inject_compare(monkeypatch, bad_rank=2, bad_calls={0})
    seeds = [[] for _ in range(WORLD)]
    x, w = inputs()

    def rank_fn(r):
        run = make_runner(r, agree_for(r), seeds[r])
        return [run(x, w, r) for _ in range(3)]

    res, errs, ring = run_ranks(rank_fn)
    assert errs == [None] * WORLD, errs
    assert_lockstep(errs, ring, seeds)
    assert seeds[0] == [0, 1], seeds  # every rank moved to seed 1 because rank 2's seed 0 failed


@pytest.mark.parametrize("how", ["agree", "tp_default"])
def test_B_one_rank_known_bad_routes_all_around(monkeypatch, how):
    x, w = inputs()
    key_of = {}

    def rank_fn(r):
        _T.rank = r
        key_of[r] = S.seed_key("lockstep:toy", (x, w, r), {})
        return None

    run_ranks(rank_fn)
    for r in range(WORLD):
        S.seed_store(key_of[r], -1 if r == 1 else 0)
    if how == "tp_default":  # agree=None in a TP>1 job: compile_verified's default lockstep agree
        import torch.distributed as dist

        monkeypatch.setattr(dist, "is_initialized", lambda: True)
        monkeypatch.setattr(dist, "get_world_size", lambda *a, **k: WORLD)
        monkeypatch.setattr(S, "tp_agree", lambda: agree_for(_T.rank))
    seeds = [[] for _ in range(WORLD)]

    def rank_fn2(r):
        run = make_runner(r, agree_for(r) if how == "agree" else None, seeds[r])
        try:
            out = run(x, w, r)
            routed = False
        except S.SelftestFailure:
            routed = True
            out = body(x, w, r)  # the caller's route-around (an eager collective here, the same on every rank)
        return routed, out

    res, errs, ring = run_ranks(rank_fn2)
    assert errs == [None] * WORLD, errs
    assert [r[0] for r in res] == [True] * WORLD  # every rank routed around, not only rank 1
    assert_lockstep(errs, ring)


def test_B_control_without_lockstep_desynchronises(monkeypatch):
    """The failure mode itself: rank 1 alone routes around (a different collective sequence) -> broken barrier."""
    monkeypatch.setenv("SPYRE_GRAPH_SELFTEST_LOCKSTEP", "0")
    x, w = inputs()
    for r in range(WORLD):
        _T.rank = r
        S.seed_store(S.seed_key("lockstep:toy", (x, w, r), {}), -1 if r == 1 else 0)
    seeds = [[] for _ in range(WORLD)]

    def rank_fn(r):
        run = make_runner(r, None, seeds[r])
        try:
            run(x, w, r)
        except S.SelftestFailure:
            return "routed"  # route-around with NO collective (e.g. a host path): sequences now differ
        run(x, w, r)
        return "card"

    res, errs, ring = run_ranks(rank_fn, timeout=5.0)
    assert any(isinstance(e, threading.BrokenBarrierError) for e in errs) or len(set(ring.calls)) > 1, (res, ring.calls)


def test_C_one_rank_late_recheck_reseeds_together(monkeypatch):
    seeds = [[] for _ in range(WORLD)]
    x, w = inputs()
    orig_pairs = S.compare_pairs
    n = [0] * WORLD

    def compare_pairs(pairs):
        r = _T.rank
        i = n[r]
        n[r] += 1
        worst, per, names = orig_pairs(pairs)
        return ((1.0, [1.0], names) if (r == 3 and i == 2) else (worst, per, names))  # rank 3, its 2nd recheck

    monkeypatch.setattr(S, "compare_pairs", compare_pairs)

    def rank_fn(r):
        run = make_runner(r, agree_for(r), seeds[r])
        outs = []
        for _ in range(5):
            ref = S.reference(lambda: body(x, w, r), lambda out, data: [("y", out, data)])
            with ref:
                outs.append(run(x, w, r))
        return outs

    res, errs, ring = run_ranks(rank_fn)
    assert errs == [None] * WORLD, errs
    assert_lockstep(errs, ring, seeds)
    assert seeds[0][:2] == [0, 1], seeds  # the late mismatch on rank 3 re-seeded every rank


def test_D_one_rank_compile_error_stops_all(monkeypatch):
    seeds = [[] for _ in range(WORLD)]
    x, w = inputs()

    def rank_fn(r):
        return make_runner(r, agree_for(r), seeds[r], boom=(r == 0))(x, w, r)

    res, errs, ring = run_ranks(rank_fn)
    assert not any(isinstance(e, threading.BrokenBarrierError) for e in errs), errs
    assert all(e is not None for e in errs), errs  # every rank stopped (rank 0 its error, the others SelftestFailure)
    assert len(set(ring.calls)) == 1, ring.calls
