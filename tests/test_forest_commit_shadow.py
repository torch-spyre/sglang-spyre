"""Card-free: the B16 forest's commit shadow (``SPYRE_DFLASH_FOREST_COMMIT_SHADOW=1``, b16_drafter 2026-11-29).

The GDN commit's launch moves from right after the accept to right after the next draft's head D2H; graphs and
inputs are unchanged. Through the in-process sglang Scheduler (tiny Qwen3.5 GDN target + tiny DFlash2, 16 greedy
requests, delta-form forest GDN, oracle lattices so paths run deep and through late node indices):

1. token-equal to spec-free per request, with the stash launched by the head hook every round (no late flushes);
2. the same with ``SPYRE_GDN_TREE_DELTA_SPLIT3=1`` (the 3-graph verify at B16);
3. refill joins mid-decode (prefill steps and slot clears between a stash and its launch: the ``access`` path);
4. a slot freed while its commit is held (a finished request): dropped from the stash, the stash is not launched,
   and the launch writes every other slot.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ["SPYRE_DFLASH"] = "1"
import eagle_harness_cpu as cpu  # noqa: E402,F401  (sglang first, card guard)

import tempfile  # noqa: E402

import pytest  # noqa: E402

import test_dflash_forest as T  # noqa: E402
import test_dflash_worker_e2e as e2e  # noqa: E402
from test_dflash_forest import _env, _forest_run, _prompts, BS  # noqa: E402

F = T.F


@pytest.fixture(scope="module")
def models():
    root = tempfile.mkdtemp(prefix="dflash-shadow-")
    return cpu.write_target(os.path.join(root, "target")), e2e.write_dflash_draft(os.path.join(root, "draft"))


def _run(models, late=0, **env):
    target, draft = models
    prompts = _prompts()
    for k in F.SHADOW_STATS:
        F.SHADOW_STATS[k] = 0
    with _env(SPYRE_DFLASH_FOREST_COMMIT_SHADOW="1", **env):
        want, got, sizes, worker, (verifies, commits) = _forest_run(target, draft, prompts, True, "delta", BS,
                                                                    late=late)
    bad = [i for i in range(BS) if got[i] != want[i]]
    st = dict(F.SHADOW_STATS)
    print(f"\nshadow {env} late={late}: {st}, forest {worker.forest_stats}, batch sizes {sorted(set(sizes))}")
    assert not bad, f"requests {bad} differ from spec-free: {[(got[i], want[i]) for i in bad[:2]]}"
    assert verifies > 0 and commits > 0
    assert st["stashed"] > 0 and st["layers"] >= st["stashed"], st
    held = F.shadow_pending()  # the last round's stash may still be held when every request has finished
    F.shadow_flush("access")
    print(f"stash held at the end of the run: {held}")
    return st, worker


def test_shadow_b16_lossless(models):
    st, worker = _run(models)
    assert st["late"] == 0, f"the head hook did not launch the stash in some rounds: {st}"
    assert st["hook"] >= st["stashed"] - 1, st  # the last round's stash may land at the run's end (access)
    # requests finished (their mamba slots freed) while a stash was held: the free dropped them from the stash
    # instead of launching it, and every live request stayed token-equal (checked in _run)
    assert st["forgot"] > 0, st
    assert worker.forest_stats["accepted"] > 0 and worker.forest_stats["moves"] > 10


def test_shadow_b16_split3_lossless(models):
    st, _ = _run(models, SPYRE_GDN_TREE_DELTA_SPLIT3="1")
    assert st["late"] == 0, st


def test_shadow_b16_refill_lossless(models):
    st, worker = _run(models, late=6)
    assert worker.forest_stats["reseats"] >= 2


def test_free_while_held_drops_only_the_freed_slot(monkeypatch):
    """forget_slots on a held stash: no launch, the freed slot's resident entries go, and the later launch runs the
    stashed commit unchanged (same reqs) and writes every live slot but not the freed one."""

    class Store:
        def __init__(self):
            self.entries = {}

        def drop(self, slots):
            for key in [k for k in self.entries if k[1] in set(slots)]:
                del self.entries[key]

    F._install_entries_guard(Store)
    calls = []

    def fake_split(dp, reqs, steps):
        calls.append((dp, list(reqs), list(steps)))
        return {r: f"{dp}:r{r}s{s}" for r, s in zip(reqs, steps)}

    monkeypatch.setattr(F, "split_commit", fake_split)
    for k in F.SHADOW_STATS:
        F.SHADOW_STATS[k] = 0
    st = Store()
    st.entries[(0, 7)] = "old7"
    st.entries[(0, 9)] = "old9"
    F.shadow_put(st, [(0, "L0", [0, 1, 2], [1, 0, 2], [5, 7, 9]), (1, "L1", [0, 1, 2], [1, 0, 2], [5, 7, 9])])
    try:
        F.forget_slots(st, [7])
        assert F.shadow_pending() and calls == [] and F.SHADOW_STATS["access"] == 0
        assert F.SHADOW_STATS["forgot"] == 1
        assert (0, 7) not in st.__dict__["_forest_entries"] and (0, 9) in st.__dict__["_forest_entries"]
        F.shadow_flush("hook")
    finally:
        F._SHADOW.clear()
        F._SHADOW_DROPPED.clear()
    assert calls == [("L0", [0, 1, 2], [1, 0, 2]), ("L1", [0, 1, 2], [1, 0, 2])]
    assert st.entries == {(0, 5): "L0:r0s1", (0, 9): "L0:r2s2", (1, 5): "L1:r0s1", (1, 9): "L1:r2s2"}
    F.forget_slots(st)  # clear with nothing held: drops everything
    assert st.entries == {}
