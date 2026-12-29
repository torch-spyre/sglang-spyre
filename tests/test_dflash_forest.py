"""Card-free: the STF bs16 forest (``SPYRE_DFLASH_FOREST=1``, sglang_spyre_backend.dflash_forest).

1. Helpers: greedy tree accept against a brute-force walk, the KV compaction moves, and the tree pack / unpack.
2. Split drafting over 4 gloo ranks (each drafts its 4 of 16 requests, then one hidden gather and one int64 tree
   gather) gives the same trees as one rank drafting all 16.
3. End to end through an in-process sglang ``Scheduler`` (eagle_harness_cpu's tiny Qwen3.5 GDN target, the tiny
   DFlash2 draft of test_dflash_worker_e2e): 16 concurrent greedy requests, adaptive 8-node trees, tree verify,
   KV compaction and the GDN commit. The output must be token-equal to spec-free, per request, with
   - the drafter's own lattice (random weights: mostly rejected), and
   - an oracle lattice that plants the target's continuation at a random candidate rank (0..2) of the first k
     positions and raises its edge scores, half the time below a decoy sibling. Accepted paths then run through
     non-first siblings and late node indices, so KV moves and node-index GDN commits happen;
   for GDN in device mode (``SPYRE_GDN_DEVICE=1``, the card's code eager on the host) on the node path (B·n node
   graphs, the iter-03 baseline) and on the delta form (``SPYRE_GDN_TREE_DELTA=1``: one forest graph + one
   commit graph per layer). (The host GDN path needs a topk > 1 MambaPool layout, which DFLASH does not build.)
4. B = 1 through the same worker equals spec-free.

Card safety: eagle_harness_cpu blocks ``torch_spyre._C.start_runtime``; nothing asks for ``device="spyre"``.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ["SPYRE_DFLASH"] = "1"
import eagle_harness_cpu as cpu  # noqa: E402  (sglang first, card guard)

import random  # noqa: E402
import tempfile  # noqa: E402
from array import array  # noqa: E402
from contextlib import contextmanager  # noqa: E402
from unittest.mock import patch  # noqa: E402

import pytest  # noqa: E402
import torch  # noqa: E402

import test_dflash_worker_e2e as e2e  # noqa: E402

torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "4")))  # quiet pod: pf and pf2 share a node


def _pin_numa():
    """Pinned to hyperthread siblings (pf2 cores 136,137 at nice 19), sglang's physical-core NUMA probe finds no node
    (its rank check asserts, its memory probe divides by zero): report one node holding the pinned cores."""
    import sglang.srt.utils as sgl_utils
    from sglang.srt.utils import numa_utils

    if sgl_utils.get_cpu_ids_by_node():
        return
    cores = ",".join(str(c) for c in sorted(os.sched_getaffinity(0)))
    # SGLang 1.0.1 defines it in utils.device (0.5.23: utils.common); patch the defining module and its importers.
    owner = sys.modules[sgl_utils.get_cpu_ids_by_node.__module__]
    owner.get_cpu_ids_by_node = sgl_utils.get_cpu_ids_by_node = numa_utils.get_cpu_ids_by_node = lambda: [cores]


_pin_numa()
from sglang_spyre_backend import dflash_forest as F  # noqa: E402

BS = 16
NEW = 24


def _prompts(bs=BS, seed=3):
    rng = random.Random(seed)
    return [[rng.randrange(3, cpu.VOCAB - 2) for _ in range(8 + 3 * (b % 7))] for b in range(bs)]


# --------------------------------------------------------------------------- 1. helpers


def _brute_accept(tokens, parents, target):
    """Deepest node whose every path node's token equals the target at its parent."""
    n = len(parents)
    best = 0
    for i in range(n):
        ok, j = True, i
        while j > 0:
            if int(tokens[j]) != int(target[parents[j]]):
                ok = False
                break
            j = parents[j]
        if ok and (_depth(parents, i) > _depth(parents, best)):
            best = i
    path, j = [], best
    while j >= 0:
        path.append(j)
        j = parents[j]
    return path[::-1]


def _depth(parents, i):
    d = 0
    while parents[i] >= 0:
        i, d = parents[i], d + 1
    return d


def _random_tree(n, rng):
    parents = [-1] + [rng.randrange(0, i) for i in range(1, n)]
    return parents


def test_tree_accept_matches_brute_force():
    rng = random.Random(0)
    for _ in range(300):
        n = 8
        parents = _random_tree(n, rng)
        tokens = torch.zeros(1, n, dtype=torch.long)
        for i in range(1, n):  # distinct tokens among siblings
            sib = {int(tokens[0, j]) for j in range(1, i) if parents[j] == parents[i]}
            t = rng.randrange(0, 4)
            while t in sib:
                t = rng.randrange(0, 6)
            tokens[0, i] = t
        tokens[0, 0] = 9
        target = torch.tensor([[rng.randrange(0, 4) for _ in range(n)]])
        paths, acc, bonus = F.tree_accept(tokens, [parents], target)
        want = _brute_accept(tokens[0], parents, target[0])
        assert paths[0] == want
        assert int(acc[0]) == len(want) - 1 and int(bonus[0]) == int(target[0, want[-1]])
        out, lens = F.commit_tokens(tokens, paths, bonus, n)
        assert int(lens[0]) == len(want)
        assert out[0, : len(want) - 1].tolist() == [int(tokens[0, i]) for i in want[1:]]


def test_kv_moves_and_pack():
    cache = torch.arange(100, 116).view(2, 8)
    paths = [[0, 2, 5], [0, 1, 3]]
    src, dst = F.kv_moves(cache, paths)
    assert src.tolist() == [102, 105, 111] and dst.tolist() == [101, 102, 110]
    assert F.split_ranges(16, 4) == [(0, 4), (4, 8), (8, 12), (12, 16)]
    assert F.split_ranges(1, 4) == [(0, 1), (1, 1), (1, 1), (1, 1)]
    assert F.split_ranges(6, 4) == [(0, 2), (2, 4), (4, 6), (6, 6)]
    tok = torch.arange(16).view(2, 8)
    par = [[-1, 0, 0, 1, 1, 2, 3, 4], [-1, 0, 1, 2, 3, 4, 5, 6]]
    dep = torch.tensor([[0, 1, 1, 2, 2, 2, 3, 3], list(range(8))])
    a = F.pack_trees(tok[:1], par[:1], dep[:1], 2)
    b = F.pack_trees(tok[1:], par[1:], dep[1:], 2)
    t2, p2, d2 = F.unpack_trees([a, b], [(0, 1), (1, 2)])
    assert torch.equal(t2, tok) and p2 == par and torch.equal(d2, dep)
    m = F.tree_mask(par)
    assert m[0, 6].nonzero().flatten().tolist() == [0, 1, 3, 6]
    nxt, sib = F.retrieve_tables(par)
    assert nxt[0].tolist()[:3] == [1, 3, 5] and sib[0, 1] == 2 and sib[0, 3] == 4
    assert F.move_width(1, 8) == 16 and F.move_width(16, 8) == 128


def test_assign_slots_sticky():
    rids = [f"q{i}" for i in range(16)]
    slots, changed, rows = F.assign_slots([[] for _ in range(4)], rids)
    assert changed == {0, 1, 2, 3} and [len(s) for s in slots] == [4, 4, 4, 4]
    assert sorted(b for r in rows for b in r) == list(range(16))
    # q5 and q6 finish: dead slots, nothing re-seated, the other rows renumbered to the new batch order
    left = [r for r in rids if r not in ("q5", "q6")]
    slots2, changed2, rows2 = F.assign_slots(slots, left)
    assert changed2 == set() and [len(s) for s in slots2] == [4, 4, 4, 4]
    assert sum(b < 0 for r in rows2 for b in r) == 2
    assert sorted(b for r in rows2 for b in r if b >= 0) == list(range(14))
    # a join compacts and re-seats only the rank that takes it
    slots3, changed3, rows3 = F.assign_slots(slots2, left + ["q16"])
    assert len(changed3) == 1 and sum(x is not None for s in slots3 for x in s) == 15
    r = next(iter(changed3))
    assert None not in slots3[r] and "q16" in slots3[r]  # the joined rank is compacted


def test_assign_slots_fixed_cap():
    """Serving (cap = ceil(bucket / world)): W stays cap on every rank through drains and refill joins."""
    slots, changed, rows = F.assign_slots([[] for _ in range(4)], ["a"])  # a lone request: W = 1
    assert slots[0] == ["a"] and changed == {0}
    rids = ["a"] + [f"q{i}" for i in range(13)]
    slots, changed, rows = F.assign_slots(slots, rids, 4)  # B > 1: rank 0 widened to 4 and re-seated
    assert [len(s) for s in slots] == [4, 4, 4, 4] and changed == {0, 1, 2, 3}
    assert sorted(b for r in rows for b in r if b >= 0) == list(range(14))
    for step in range(30):  # refill: one leaves, one joins, every round
        rids = rids[1:] + [f"j{step}"]
        slots, changed, rows = F.assign_slots(slots, rids, 4)
        assert [len(s) for s in slots] == [4, 4, 4, 4] and len(changed) == 1
        assert sorted(b for r in rows for b in r if b >= 0) == list(range(len(rids)))
    rids = rids + ["x0", "x1"]
    slots, _, _ = F.assign_slots(slots, rids, 4)
    assert sum(x is not None for s in slots for x in s) == 16
    with pytest.raises(RuntimeError):
        F.assign_slots(slots, rids + ["x2"], 4)


def test_selftest_freeze_skips_rechecks(tmp_path, monkeypatch):
    """spyre_selftest.freeze(): a verified graph's RE-checks (card-reference checks on later calls) stop while frozen
    and resume after; the first-call check is not affected."""
    from sglang_spyre_backend import spyre_selftest as st

    monkeypatch.setenv("SPYRE_GRAPH_SELFTEST", "1")
    monkeypatch.setenv("SPYRE_CPSAT_SEED_MAP", str(tmp_path / "seeds.json"))
    monkeypatch.setenv("SPYRE_GRAPH_SELFTEST_RECHECKS", "100")
    monkeypatch.setenv("SPYRE_GRAPH_SELFTEST_LOCKSTEP", "0")
    fn = lambda x: x * 2  # noqa: E731
    run = st.compile_verified(fn, "forest:freeze_test", lambda seed, fx=False: fn)
    builds = []

    def build():
        builds.append(1)
        return None

    def pairs(out, data):
        return [("y", out, out)]

    x = torch.ones(4)
    with st.reference(build, pairs):
        run(x)  # first call: compile + check
        first = len(builds)
        for _ in range(3):
            run(x)  # re-checks
        rechecked = len(builds) - first
        st.freeze(True)
        try:
            for _ in range(5):
                run(x)
            frozen_checks = len(builds) - first - rechecked
        finally:
            st.freeze(False)
        run(x)
        after = len(builds) - first - rechecked - frozen_checks
    assert first >= 1 and rechecked == 3 and frozen_checks == 0 and after == 1


def test_freeze_agreed_on_all_ranks(tmp_path):
    import torch.multiprocessing as mp

    init = f"file://{tmp_path}/pgf"
    mp.start_processes(_spawn_freeze, args=(4, init, str(tmp_path)), nprocs=4, join=True, start_method="spawn")
    for rank in range(4):
        r = torch.load(os.path.join(tmp_path, f"freeze{rank}.pt"))
        assert r == dict(on=True, off=False), f"rank {rank}: {r}"


def _spawn_freeze(rank, world, init, out_dir):
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import _forest_split_worker as sw

    sw.freeze_rank(rank, world, init, out_dir)


# --------------------------------------------------------------------------- 2. split drafting over 4 ranks


def test_split_draft_tp4_equals_tp1(tmp_path):
    import torch.multiprocessing as mp

    import _forest_split_worker as sw

    ref = sw.run_rounds(0, 1, BS)
    init = f"file://{tmp_path}/pg"
    mp.start_processes(_spawn_entry, args=(4, BS, init, str(tmp_path)), nprocs=4, join=True, start_method="spawn")
    for rank in range(4):
        got = torch.load(os.path.join(tmp_path, f"rank{rank}.pt"))
        for (t0, p0, d0), (t1, p1, d1) in zip(ref, got):
            assert torch.equal(t0, t1), f"rank {rank}: tree tokens differ"
            assert p0 == p1 and torch.equal(d0, d1), f"rank {rank}: tree shapes differ"
    # the trees are real: several shapes, some branching
    shapes = {tuple(p) for (_, ps, _) in ref for p in ps}
    assert len(shapes) > 1 and any(len(set(p[1:])) < len(p) - 1 for p in shapes)


def test_split_draft_tp4_dead_slots_equal_tp1(tmp_path):
    """Serving layout on 4 gloo ranks: cap 4 slots per rank, 2 dead slots after finishes. The 14 live trees equal
    the one-rank (cap 16) run's."""
    import torch.multiprocessing as mp

    import _forest_split_worker as sw

    ref = sw.run_rounds_slots(0, 1)
    init = f"file://{tmp_path}/pg"
    mp.start_processes(_spawn_entry, args=(4, -1, init, str(tmp_path)), nprocs=4, join=True, start_method="spawn")
    for rank in range(4):
        got = torch.load(os.path.join(tmp_path, f"rank{rank}.pt"))
        for (t0, p0, d0), (t1, p1, d1) in zip(ref, got):
            assert t0.shape[0] == 14 and torch.equal(t0, t1), f"rank {rank}: tree tokens differ"
            assert p0 == p1 and torch.equal(d0, d1), f"rank {rank}: tree shapes differ"


def _spawn_entry(rank, world, bs, init, out_dir):
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import _forest_split_worker as sw

    sw.gloo_rank(rank, world, bs, init, out_dir)


# --------------------------------------------------------------------------- 3./4. end to end


@pytest.fixture(scope="module")
def models():
    root = tempfile.mkdtemp(prefix="dflash-forest-")
    return cpu.write_target(os.path.join(root, "target")), e2e.write_dflash_draft(os.path.join(root, "draft"))


def generate_batch(scheduler, prompts, max_new_tokens, max_steps=20_000, late=0, late_after=3):
    """Greedy-generate all ``prompts`` concurrently through the scheduler's own loop.

    ``late`` > 0 holds back the last ``late`` prompts until ``late_after`` decode rounds ran (refill joins).
    """
    from sglang.srt.managers.io_struct import TokenizedGenerateReqInput
    from sglang.srt.sampling.sampling_params import SamplingParams

    reqs = {}
    pending = list(enumerate(prompts))[len(prompts) - late:] if late else []

    def submit(i, prompt):
        params = SamplingParams(max_new_tokens=max_new_tokens, temperature=0.0, ignore_eos=True)
        params.normalize(None)
        params.verify(cpu.VOCAB)
        rid = f"r{i}"
        scheduler.handle_generate_request(TokenizedGenerateReqInput(
            rid=rid, input_text=None, input_ids=array("q", prompt), input_embeds=None, mm_inputs=None,
            token_type_ids=None, sampling_params=params, return_logprob=False, logprob_start_len=-1,
            top_logprobs_num=0, token_ids_logprob=None, stream=False))
        for r in scheduler.waiting_queue:
            reqs[r.rid] = r

    for i, prompt in list(enumerate(prompts))[:len(prompts) - late]:
        submit(i, prompt)
    batch_sizes = []
    for _ in range(max_steps):
        if pending and len(batch_sizes) >= late_after:
            for i, prompt in pending:
                submit(i, prompt)
            pending = []
        plan = scheduler.get_next_batch_to_run(running_batch=scheduler.running_batch, last_batch=scheduler.last_batch)
        scheduler.running_batch = plan.running_batch
        batch = plan.batch_to_run
        if batch:
            if not (batch.forward_mode.is_extend() or batch.is_extend_in_batch):
                batch_sizes.append(len(batch.reqs))
            result = scheduler.run_batch(batch)
            scheduler.process_batch_result(batch, result)
        scheduler.last_batch = batch
        if not pending and all(r.finished() for r in reqs.values()):
            # sglang emits output_ids[:finished_len]: a spec run may append past max_new_tokens in its last round
            return [_emitted(reqs[f"r{i}"]) for i in range(len(prompts))], batch_sizes
    raise RuntimeError("requests did not finish")


def _emitted(req):
    n = req.finished_len if getattr(req, "finished_len", None) is not None else len(req.output_ids)
    return list(req.output_ids[:n])


_REF = {}


def _spec_free(target, prompts, device_head=False):
    key = (target, tuple(map(tuple, prompts)), device_head)
    if key not in _REF:
        cpu.load_plugins()
        outs = []
        head_ctx = _null_ctx()
        if device_head:  # the same fp16 SpyreLMHead / DeviceLMHead logits as the forest run under test
            from test_device_lm_head import host_spyre_head

            head_ctx = host_spyre_head(True, False)
        with cpu.host_spyre_kernels(), head_ctx:
            for p in prompts:  # one request at a time: the per-request greedy truth
                sched = cpu.build_scheduler(cpu.server_args(target, None))
                outs.append(cpu.generate(sched, p, NEW))
        _REF[key] = outs
    return _REF[key]


def _oracle(references, seed):
    g = random.Random(seed)

    def hook(ids, scores, anchors, ctx):
        for j, b in enumerate(ctx["index"]):
            ref = references[ctx["rids"][b]]
            pos = int(ctx["prefix"][b])  # the anchor is ref[pos]; drafts are ref[pos + 1 ..]
            k = g.randrange(0, ids.shape[1] + 1)
            prev = 0
            for e in range(min(k, len(ref) - pos - 1)):
                want = ref[pos + 1 + e]
                c = g.randrange(0, 3)
                row = ids[j, e]
                hit = (row == want).nonzero().flatten()
                if hit.numel():
                    h = int(hit[0])
                    row[h], row[c] = row[c].clone(), row[h].clone()
                    scores[j, e, :, [h, c]] = scores[j, e, :, [c, h]]
                else:
                    row[c] = want
                top = scores[j, e, prev].max()
                scores[j, e, prev, c] = top + 3.0
                if g.random() < 0.5:  # a decoy sibling ranked above it: the true path gets later node indices
                    decoy = (c + 1 + g.randrange(0, 2)) % 3
                    scores[j, e, prev, decoy] = top + 4.0
                prev = c
        return ids, scores

    return hook


@contextmanager
def _env(**kw):
    old = {k: os.environ.get(k) for k in kw}
    os.environ.update({k: str(v) for k, v in kw.items()})
    try:
        yield
    finally:
        for k, v in old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


GDN_MODES = {
    "node": dict(SPYRE_GDN_DEVICE="1", SPYRE_GDN_TREE_DELTA="0"),
    "delta": dict(SPYRE_GDN_DEVICE="1", SPYRE_GDN_TREE_DELTA="1"),
    # the serving form: fold2 deferred commit; and its 3-graph split (launch_cutter)
    "delta3": dict(SPYRE_GDN_DEVICE="1", SPYRE_GDN_TREE_DELTA="1", SPYRE_GDN_TREE_DELTA_DEFER="0",
                   SPYRE_GDN_TREE_DELTA_SPLIT3="1"),
    "fold2": dict(SPYRE_GDN_DEVICE="1", SPYRE_GDN_TREE_DELTA="1", SPYRE_GDN_TREE_DELTA_DEFER="1",
                  SPYRE_GDN_TREE_DELTA_SPLIT3="0"),
    "fold2b": dict(SPYRE_GDN_DEVICE="1", SPYRE_GDN_TREE_DELTA="1", SPYRE_GDN_TREE_DELTA_DEFER="1",
                   SPYRE_GDN_TREE_DELTA_SPLIT3="0"),  # fold2 again in the same process (state-carryover check)
    "fold3": dict(SPYRE_GDN_DEVICE="1", SPYRE_GDN_TREE_DELTA="1", SPYRE_GDN_TREE_DELTA_DEFER="1",
                  SPYRE_GDN_TREE_DELTA_SPLIT3="1"),
    # checker forms (2026-12-16): delta3 + the commit without the k scratch (KREC), + several layers per commit launch
    "delta3k": dict(SPYRE_GDN_DEVICE="1", SPYRE_GDN_TREE_DELTA="1", SPYRE_GDN_TREE_DELTA_DEFER="0",
                    SPYRE_GDN_TREE_DELTA_SPLIT3="1", SPYRE_GDN_DELTA_COMMIT_KREC="1"),
    "delta3kl": dict(SPYRE_GDN_DEVICE="1", SPYRE_GDN_TREE_DELTA="1", SPYRE_GDN_TREE_DELTA_DEFER="0",
                     SPYRE_GDN_TREE_DELTA_SPLIT3="1", SPYRE_GDN_DELTA_COMMIT_KREC="1", SPYRE_GDN_DELTA_COMMIT_LAYERS="8"),
}


def _forest_run(target, draft, prompts, oracle, gdn, bs, device_argmax=False, late=0):
    want = _spec_free(target, prompts, device_head=device_argmax)
    references = {f"r{i}": prompts[i] + want[i] for i in range(len(prompts))}
    from sglang_spyre_backend import gdn_tree_delta as gtd

    hook = _oracle(references, seed=5) if oracle else F._lattice_hook
    # a fresh runner per run: the module singleton keeps deferred (fold2) commits of the previous run's slots, which a
    # new scheduler's first verify would fold in (fold2 after fold2 in one process failed this way, launch_cutter)
    gtd._RUNNER = None
    runner = gtd.runner()
    v0, c0 = runner.verifies + runner.deferred_verifies, runner.commits
    f0, g0 = gtd.FOLD3_CALLS[0], gtd.VERIFY3_CALLS[0]
    cpu.load_plugins()
    head_ctx = _null_ctx()
    if device_argmax:  # the target head through DeviceLMHead (on the host), as SPYRE_DEVICE_LM_HEAD=1 serves it
        from test_device_lm_head import host_spyre_head

        head_ctx = host_spyre_head(True, False)
    flags = dict(SPYRE_DFLASH_FOREST_DEVICE_ARGMAX="1" if device_argmax else "0",
                 SPYRE_DFLASH_FOREST_ARGMAX_CHECK="1" if device_argmax else "0")
    with _env(SPYRE_DFLASH_FOREST="1", **flags, **GDN_MODES[gdn]), cpu.host_spyre_kernels(), \
            patch.object(F, "_lattice_hook", hook), head_ctx:
        args = e2e._args(target, draft)
        args.max_running_requests = bs
        sched = cpu.build_scheduler(args)
        worker = sched.draft_worker if hasattr(sched, "draft_worker") else None
        got, sizes = generate_batch(sched, prompts, NEW, late=late)
        va = getattr(sched.tp_worker.model_runner.model.logits_processor, "_spyre_forest_argmax", None)
        if worker is not None:
            worker._va_stats = None if va is None else dict(va.stats)
    if gdn == "delta3":
        assert gtd.VERIFY3_CALLS[0] > g0, "the 3-graph plain verify did not run"
        print(f"\nverify3 calls: {gtd.VERIFY3_CALLS[0] - g0}")
    if gdn == "fold3":
        assert gtd.FOLD3_CALLS[0] > f0, "the 3-graph fold2 path did not run"
        print(f"\nfold3 calls: {gtd.FOLD3_CALLS[0] - f0}")
    return want, got, sizes, worker, (runner.verifies + runner.deferred_verifies - v0, runner.commits - c0)


@contextmanager
def _null_ctx():
    yield None


# (B > 1 with SPYRE_GDN_TREE_DELTA_DEFER=1: the deferred fold through the forest hook, test_forest_checker_forms_lossless)
@pytest.mark.parametrize("gdn", ["node", "delta", "delta3"])
@pytest.mark.parametrize("oracle", [False, True])
def test_forest_b16_is_lossless(models, oracle, gdn):
    target, draft = models
    prompts = _prompts()
    want, got, sizes, worker, (verifies, commits) = _forest_run(target, draft, prompts, oracle, gdn, BS)
    bad = [i for i in range(BS) if got[i] != want[i]]
    assert not bad, f"requests {bad} differ from spec-free: {[(got[i], want[i]) for i in bad[:2]]}"
    assert max(sizes) == BS, f"decode batch sizes {sorted(set(sizes))}"
    st = getattr(worker, "forest_stats", None)
    if st is not None:
        assert type(worker).__name__ == "SpyreDFlashForestWorker"
        assert st["rounds"] > 0
        print(f"\nforest {gdn} oracle={oracle}: {st}, verify rounds {len(sizes)}, "
              f"mean accepted/request-round {st['accepted'] / max(1, st['requests']):.2f}")
        if oracle:
            assert st["accepted"] > 0 and st["moves"] > 10
            assert len(sizes) < NEW, "the oracle's accepted drafts should shorten the run"
    if gdn in ("delta", "delta3"):
        assert verifies > 0 and commits > 0, "the delta-form forest did not run"
        from sglang_spyre_backend import gdn_tree_delta as gtd

        sizes_seen = {len(k[3]) for k in gtd.runner()._plans}
        print(f"delta forest request counts compiled: {sorted(sizes_seen)}; split commits {F.SPLIT_STATS}")
        assert sizes_seen <= {1, 2, 4, 8, 16}, f"a draining batch built per-B delta graphs: {sorted(sizes_seen)}"
    if gdn in ("fold2", "fold3"):
        assert verifies > 0, "the delta-form forest did not run"


@pytest.mark.parametrize("gdn", ["delta3k", "delta3kl", "fold2", "fold3"])
@pytest.mark.parametrize("bs", [1, 4, 8])
def test_forest_checker_forms_lossless(models, bs, gdn):
    """Checker forms (2026-12-16) token-equal to spec-free at B = 1, 4, 8 (oracle drafts, so paths get accepted):
    KREC commit, KREC + 8 layers per commit launch, and the deferred fold (fold2 / SPLIT3 fold3), which at B > 1 now
    runs through the forest's delta hook (tree_verify_deferred + accept_batch) instead of the node forest."""
    from sglang_spyre_backend import gdn_tree_delta as gtd

    target, draft = models
    prompts = _prompts(bs=bs) if bs > 1 else _prompts(1, seed=9)
    want, got, sizes, worker, (verifies, commits) = _forest_run(target, draft, prompts, True, gdn, bs)
    bad = [i for i in range(bs) if got[i] != want[i]]
    assert not bad, f"requests {bad} differ from spec-free: {[(got[i], want[i]) for i in bad[:2]]}"
    assert max(sizes) == bs
    run = gtd.runner()
    sizes_seen = {len(k[3]) for k in run._plans if len(k) > 3 and isinstance(k[3], tuple)}
    assert sizes_seen <= {1, 2, 4, 8, 16}, f"per-B delta graphs: {sorted(sizes_seen)}"
    if gdn.startswith("fold"):
        assert run.deferred_verifies > 0, "the deferred fold did not run"
        if bs > 1:
            assert run.batch_accepts > 0, "no B > 1 accept was deferred into a fold"
    else:
        assert verifies > 0 and commits > 0, "the delta forest did not run"
    print(f"\nchecker {gdn} B={bs}: verifies {verifies} commits {commits} deferred {run.deferred_verifies} "
          f"batch accepts {run.batch_accepts} materialized {run.materialized} fold forms {dict(gtd.FOLD_FORMS)} stats {getattr(worker, 'forest_stats', None)}")


@pytest.mark.parametrize("bs", [4, 8])
def test_forest_chain_k1_node_is_lossless(models, bs):
    """The batched DFlash2 chain baseline (blog 2026-12-16): K = 1 (every tree a chain of the block's top-1 tokens,
    the upstream DFlash2 recipe's proposal) through the node-path GDN forest, at B = 4 and 8."""
    target, draft = models
    prompts = _prompts(bs=bs)
    with _env(SPYRE_DFLASH_FOREST_K="1"):
        want, got, sizes, worker, _ = _forest_run(target, draft, prompts, True, "node", bs)
    bad = [i for i in range(bs) if got[i] != want[i]]
    assert not bad, f"requests {bad} differ from spec-free"
    assert max(sizes) == bs
    print(f"\nchain K=1 B={bs}: {getattr(worker, 'forest_stats', None)}")


@pytest.mark.parametrize("bs", [1, 4, 8])
def test_forest_chain_k1_delta_is_lossless(models, bs):
    """The fair batched DFlash2 chain (blog 2026-12-16): K = 1 chains through the SAME delta verifier STF uses
    (SPLIT3 3-graph verify + the single forest commit, split commit off), so DFlash2 vs STF differs only in the
    drafter / tree. Token-equal to spec-free at B = 1, 4, 8."""
    from sglang_spyre_backend import gdn_tree_delta as gtd

    target, draft = models
    prompts = _prompts(bs=bs) if bs > 1 else _prompts(1, seed=9)
    g0, s0 = gtd.VERIFY3_CALLS[0], F.SPLIT_STATS["split"]
    with _env(SPYRE_DFLASH_FOREST_K="1", SPYRE_DFLASH_FOREST_SPLIT_COMMIT="0"):
        want, got, sizes, worker, (verifies, commits) = _forest_run(target, draft, prompts, True, "delta3", bs)
    bad = [i for i in range(bs) if got[i] != want[i]]
    assert not bad, f"requests {bad} differ from spec-free"
    assert max(sizes) == bs
    assert verifies > 0 and commits > 0, "the delta forest did not run"
    assert gtd.VERIFY3_CALLS[0] > g0, "the 3-graph verify did not run"
    assert F.SPLIT_STATS["split"] == s0, "the split (csubH) commit ran"
    print(f"\nchain K=1 delta B={bs}: {getattr(worker, 'forest_stats', None)}")


def test_shape_policy_picks_the_better_kind():
    """ShapePolicy: seeds both kinds, then runs the one with more accepted drafts per request-round, re-measuring the
    other one round in every ``explore``; with one kind (K = 1) it always returns it."""
    pol = F.ShapePolicy(4, seed=2, explore=8)
    seq = []
    for _ in range(40):
        k = pol.choose()
        seq.append(k)
        pol.observe(3 if k == 1 else 1, 1)  # the chain accepts more here
    assert seq[:4] == [4, 1, 4, 1]
    tail = seq[4:]
    assert tail.count(1) > 0.8 * len(tail) and 4 in tail, seq
    pol = F.ShapePolicy(4, seed=2, explore=8)
    for _ in range(40):
        k = pol.choose()
        pol.observe(3 if k == 4 else 1, 1)
    assert pol.picks[4] > pol.picks[1]
    one = F.ShapePolicy(1)
    assert {one.choose() for _ in range(5)} == {1}


@pytest.mark.parametrize("bs", [1, 4])
def test_forest_shape_policy_delta_is_lossless(models, bs):
    """STF with the tree-vs-chain shape policy through the delta verifier: token-equal, both kinds ran."""
    target, draft = models
    prompts = _prompts(bs=bs) if bs > 1 else _prompts(1, seed=9)
    with _env(SPYRE_DFLASH_FOREST_SHAPE_POLICY="1", SPYRE_DFLASH_FOREST_SPLIT_COMMIT="0"):
        want, got, sizes, worker, (verifies, commits) = _forest_run(target, draft, prompts, True, "delta3", bs)
    bad = [i for i in range(bs) if got[i] != want[i]]
    assert not bad, f"requests {bad} differ from spec-free"
    assert verifies > 0 and commits > 0
    sp = worker.forest_stats["shape_policy"]
    assert all(v > 0 for v in sp["picks"].values()), sp
    print(f"\nshape policy B={bs}: {sp}")


def test_forest_b16_refill_joins_keep_drafter_width(models):
    """Refill: 6 requests join mid-decode (dead slots taken, no compaction). Token-equal, and the drafter is only
    ever seated at W = 16 (world 1, bucket 16), so serving compiles one drafter graph set."""
    target, draft = models
    prompts = _prompts()
    F.SEAT_WIDTHS.clear()
    want, got, sizes, worker, (verifies, commits) = _forest_run(target, draft, prompts, True, "delta", BS, late=6)
    bad = [i for i in range(BS) if got[i] != want[i]]
    assert not bad, f"requests {bad} differ from spec-free"
    assert verifies > 0 and commits > 0
    print(f"\nrefill: batch sizes {sorted(set(sizes))}, seat widths {sorted(F.SEAT_WIDTHS)}, {worker.forest_stats}")
    assert F.SEAT_WIDTHS == {BS}, sorted(F.SEAT_WIDTHS)
    assert worker.forest_stats["reseats"] >= 2


@pytest.mark.parametrize("gdn", ["node", "delta", "delta3", "fold2", "fold2b", "fold3"])
def test_forest_b1_is_lossless(models, gdn):
    target, draft = models
    prompts = _prompts(1, seed=9)
    want, got, sizes, worker, _ = _forest_run(target, draft, prompts, True, gdn, 1)
    assert got == want
    st = worker.forest_stats
    print(f"\nforest B=1 {gdn}: {st}, verify rounds {len(sizes)}")
    assert st["accepted"] > 0 and st["moves"] > 0
    assert set(sizes) == {1}


@pytest.mark.parametrize("bs", [1, BS])
def test_forest_device_argmax_is_lossless(models, bs):
    """SPYRE_DFLASH_FOREST_DEVICE_ARGMAX=1: the verify's ids from 16-row chunk-stats pieces, no full logits.
    Check mode also runs the logits path on the same rows: every id must match it. The spec-free reference uses
    the same fp16 SpyreLMHead / DeviceLMHead, so both sides round the head alike."""
    target, draft = models
    prompts = _prompts(bs, seed=9 if bs == 1 else 3)
    want, got, sizes, worker, _ = _forest_run(target, draft, prompts, True, "delta", bs, device_argmax=True)
    va, st = worker._va_stats, worker.forest_stats
    print(f"\nforest device argmax B={bs}: {va}, {st}")
    assert va["checked"] > 0 and va["mismatch"] == 0, "stats ids != the logits path's ids on the same rows"
    bad = [i for i in range(bs) if got[i] != want[i]]
    assert not bad, f"requests {bad} differ from spec-free (same fp16 device head)"
    assert va is not None and va["fallback"] == 0
    assert va["rounds"] == st["rounds"] > 0, "every verify round took the stats path"
    if os.environ.get("SPYRE_DFLASH_FOREST_ARGMAX_FORM", "local") == "pieces":
        assert va["pieces"] >= -(-st["requests"] * 8 // 16), "16-row pieces cover every verify row"
    else:  # "local": one logits graph + one argmax_local graph per round, all rows at once
        assert va["pieces"] == va["rounds"]
    assert st["accepted"] > 0 and st["moves"] > 0


ACTS = "/home/galbloch/sgl-tp/agent-gdn/study/acts.pt"


@pytest.mark.skipif(not os.path.exists(ACTS), reason="real Qwen3.8 GDN layer activations (pf2 study data)")
def test_split_commit_bit_equal_real_layer(monkeypatch):
    """The per-request-depth commit (short paths in the forest graph at a small depth + the long paths in a picked
    subset graph) is bit-equal to the one-graph commit, on a real Qwen3.8 GDN layer (48, TP4 rank 0), B=16, n=8."""
    import spyre_gdn_tree_delta_probe as pr

    from sglang_spyre_backend import gdn_device as dev
    from sglang_spyre_backend import gdn_tree_delta as dl

    monkeypatch.setenv(F.SPLIT_COMMIT_ENV, "1")  # CPU: the eager subset graph (the device form is banned)
    study, cfg, w, acts = pr._real_layer(48, 0, ACTS)
    nreq, n = 16, 8
    qkvz, ba, conv_pool, ssm_pool = pr.build_case(study, cfg, w, acts, nreq, n, 64)
    plist = pr.trees_for(n, nreq, 0)
    slots = list(range(1, nreq + 1))
    store = dev.DeviceGDNStates("cpu")
    pr.delta_verify(dl.DeltaTreeRunner(eager=True), store, w, slots, qkvz, ba, plist, conv_pool, ssm_pool)
    dp = pr.delta_pending(store)
    deepest = [max(range(n), key=lambda i: pr._depth(p, i)) for p in plist]
    gen = torch.Generator().manual_seed(3)
    draws = [[0] * nreq, deepest]
    for k in range(6):  # mostly root / shallow rows, a few deepest rows: the split's case
        st = [0 if torch.rand(1, generator=gen) < 0.7 else int(torch.randint(1, 3, (1,), generator=gen)) for _ in plist]
        for j in torch.randperm(nreq, generator=gen)[: 1 + k % 3].tolist():
            st[j] = deepest[j]
        draws.append(st)
    split_seen = 0
    for st in draws:
        reqs = list(range(nreq))
        before = F.SPLIT_STATS["split"]
        got = F.split_commit(dp, reqs, st)
        split_seen += F.SPLIT_STATS["split"] - before
        want = dp.commit_rows(reqs, st)
        for b in range(nreq):
            for g, e in zip(got[b], want[b]):
                assert torch.equal(g, e), f"request {b} step {st[b]}: split commit differs"
    assert split_seen >= 3, f"the split path ran {split_seen} times"
    print(f"\nsplit commit: {F.SPLIT_STATS}")


def test_split_commit_off_by_default(monkeypatch):
    """No default path reaches the banned picked-subset commit (csubH*): split_commit is the one-graph commit unless
    SPYRE_DFLASH_FOREST_SPLIT_COMMIT=1."""
    monkeypatch.delenv(F.SPLIT_COMMIT_ENV, raising=False)

    class DP:
        roots = ["r0", "r1"]

        def commit_rows(self, reqs, steps):
            return ["one-graph"] * len(reqs)

    def banned(*a, **k):
        raise AssertionError("commit_subset reached by default")

    monkeypatch.setattr(F, "commit_subset", banned)
    assert F.split_commit(DP(), [0, 1], [0, 7]) == ["one-graph", "one-graph"]


def test_csubh_device_compile_refused_without_opt_in(monkeypatch):
    """On a non-CPU device the csubH* graph raises unless SPYRE_DFLASH_FOREST_ALLOW_CSUBH=1 (wrong numerics on the card,
    2026-12-16)."""
    monkeypatch.delenv(F.CSUBH_OPT_IN_ENV, raising=False)
    with pytest.raises(RuntimeError, match="banned on device"):
        F._subset_fn(torch.device("meta"), "csubH1of4x8d8")
    monkeypatch.setenv(F.CSUBH_OPT_IN_ENV, "0")
    with pytest.raises(RuntimeError, match="banned on device"):
        F._subset_fn(torch.device("meta"), "csubH2of8x8d4")
    assert F._subset_fn(torch.device("cpu"), "csubH1of4x8d8") is F.commit_subset_graph
