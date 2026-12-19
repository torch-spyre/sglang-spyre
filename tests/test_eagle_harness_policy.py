"""Card-free: the port's served-policy fixes (iters/01/policy.md §4.3, eagle_harness_port), one flag each.

- P1 ``SPYRE_EAGLE_TURNOVER_FIX`` (default on): a native-decode choice at the end of one request does not route the
  next request natively (the turnover reset runs before ``NativeDecode.select``);
- P2 ``SPYRE_EAGLE_SPEC_ONLY``: every batch key speculates, nothing saved;
- P3 ``SPYRE_EAGLE_FOLD_ROUND``: a verify cell holds the verify plus the draft extend; native decode is priced
  without the extend;
- P4 ``SPYRE_EAGLE_NO_LAG``: every round takes the drafter's same-round width branch;
- the KV-move width follows ``--speculative-num-draft-tokens`` / ``--speculative-num-steps``;
- P6: ``tests/run_eagle4_tp4.sh`` passes DT/STEPS/TOPK and the flags, gives each variant its own cost cache and
  deletes the stale default cache.

The unit tests drive the harness's real ``ServedTreePolicy`` / ``ChainRounds`` / ``NativeDecode`` / ``RoundTimer``
/ ``LiveCosts``; the end-to-end ones run the real harness worker in an in-process scheduler on host pages
(eagle_harness_cpu.py, card guarded) and check every output token against target-only greedy.
"""

import os
import subprocess
import sys
import time
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import eagle_harness_cpu as cpu  # noqa: E402  (sglang first, card guard)

import pytest  # noqa: E402


pytestmark = pytest.mark.skipif(
    (reason := cpu.harness_unusable_reason()) is not None, reason=reason or ""
)
import torch  # noqa: E402

cpu.load_plugins()


def _guard_card() -> None:
    """Card guard: torch_spyre's runtime never starts in this process (whatever imported torch_spyre)."""
    ts = sys.modules.get("torch_spyre")
    c = None if ts is None else vars(ts).get("_C")
    if c is not None:
        c.start_runtime = cpu._refuse_card


_guard_card()

from sglang_spyre_backend import eagle_harness_port as port  # noqa: E402

_guard_card()

HERE = os.path.dirname(os.path.abspath(__file__))
FLAGS = (port.TURNOVER_FIX_ENV, port.SPEC_ONLY_ENV, port.FOLD_ROUND_ENV, port.NO_LAG_ENV, port.KV_MOVE_WIDTH_ENV,
         port.WARM_NATIVE_ENV, port.WARM_NATIVE_TAIL_ENV)


@pytest.fixture(autouse=True)
def _clean_flags(monkeypatch):
    for name in FLAGS:
        monkeypatch.delenv(name, raising=False)


def _worker_cls():
    return port.stats_worker_cls()


# --------------------------------------------------------------------------- policy fixtures (unit)


class _Req:
    def __init__(self, rid):
        self.rid = rid


class _Batch:
    def __init__(self, rid):
        self.reqs = [_Req(rid)]
        self.forward_mode = SimpleNamespace(is_idle=lambda: False)


def _served(native_us=lambda bs: 1e-3, cache_path=None):
    """The harness's served-tree policy, its ChainRounds and NativeDecode at batch size 1 (one rank)."""
    from eagle_harness.sglang.chain_rounds import ChainRounds, ServedTreePolicy
    from eagle_harness.sglang.plain_decode import NativeDecode

    pol = ServedTreePolicy(16, torch.device("cpu"), max_batch_size=1, writer=True, sync=lambda step: step,
                           cache_path=cache_path, native_us=native_us)
    rounds = ChainRounds(None, None, lambda batch: 100, pol)
    nd = NativeDecode(None, torch.zeros(2, 8, dtype=torch.int32), rounds, enabled=True)
    return pol, rounds, nd


def _serve_rounds(rounds, nd, batch, n, accept=1):
    """``n`` decode rounds as the worker routes them; returns how many decoded natively."""
    native = 0
    for _ in range(n):
        if nd.select(batch):
            rounds.round_start(1, 0, batch)  # NativeDecode.run
            native += 1
        else:
            rounds.round_start(1, 16, batch, settled=True)
            rounds.accepted(16, torch.tensor([accept], dtype=torch.int32))
    return native


@pytest.mark.parametrize("fix", ["1", "0"])
def test_p1_native_choice_does_not_leak_into_the_next_request(fix, monkeypatch):
    from eagle_harness.sglang.chain_rounds import EXPLORE_ROUNDS

    monkeypatch.setenv(port.TURNOVER_FIX_ENV, fix)
    pol, rounds, nd = _served()  # native decode priced ~free: speculation loses the estimate check
    _worker_cls()._spyre_install_policy_fixes(SimpleNamespace(_chain_rounds=rounds, _native_decode=nd))
    a = _Batch("a")
    # Request A: its 33rd settled period has the policy try native decode (as high_school_physics' warmup did);
    # A ends before native decode has its own 32 periods, so nothing is decided.
    native_a = _serve_rounds(rounds, nd, a, EXPLORE_ROUNDS + 1 + 10)
    assert native_a == 10 and pol._pair[1] == (16, 0) and not pol.decided
    b = _Batch("b")
    native_b = _serve_rounds(rounds, nd, b, 5)
    if fix == "1":
        assert native_b == 0, "request B inherited A's native-decode choice"
    else:
        assert native_b == 5  # the bug the fix removes: B decodes natively for life


def test_p1_keeps_a_decided_native_choice_and_same_request_rounds(monkeypatch):
    pol, rounds, nd = _served()
    _worker_cls()._spyre_install_policy_fixes(SimpleNamespace(_chain_rounds=rounds, _native_decode=nd))
    pol._start_from({1: 0}, "test")  # a decision (measured or cached) is not a turnover's to undo
    assert _serve_rounds(rounds, nd, _Batch("a"), 3) == 3
    assert _serve_rounds(rounds, nd, _Batch("b"), 3) == 3


def test_p2_spec_only_pins_speculation_without_saving(tmp_path, monkeypatch):
    monkeypatch.setenv(port.SPEC_ONLY_ENV, "1")
    cache = tmp_path / "tree.json"
    pol, rounds, nd = _served(cache_path=str(cache))
    _worker_cls()._spyre_install_policy_fixes(SimpleNamespace(_chain_rounds=rounds, _native_decode=nd))
    assert pol.decided == {1: 16}
    assert _serve_rounds(rounds, nd, _Batch("a"), 60) == 0
    assert not cache.exists()


# --------------------------------------------------------------------------- native-decode warmup (unit)


class _GenReq(_Req):
    def __init__(self, rid, limit, done):
        super().__init__(rid)
        self.sampling_params = SimpleNamespace(max_new_tokens=limit)
        self.output_ids = [0] * done


class _GenBatch(_Batch):
    def __init__(self, req):
        self.reqs = [req]
        self.forward_mode = SimpleNamespace(is_idle=lambda: False)


def _warm_worker(monkeypatch, tail="4"):
    monkeypatch.setenv(port.WARM_NATIVE_TAIL_ENV, tail)
    pol, rounds, nd = _served(native_us=None)
    ran = []

    def run(batch, grammar_barrier=None):  # NativeDecode.run without the target forward
        rounds.round_start(len(batch.reqs), 0, batch)
        ran.append(batch.reqs[0].rid)
        return "native"

    nd.run = run
    worker = SimpleNamespace(_chain_rounds=rounds, _native_decode=nd)
    _worker_cls()._spyre_install_warm_native(worker)
    return worker, pol, rounds, nd, ran


def _decode(worker, rounds, nd, req, commit):
    """One decode round of ``req`` as the worker routes it; ``commit`` tokens if it speculates, 1 natively."""
    batch = _GenBatch(req)
    if nd.select(batch):
        nd.run(batch)
        req.output_ids.append(0)
        return True
    rounds.round_start(1, 16, batch, settled=True)
    rounds.accepted(16, torch.tensor([commit], dtype=torch.int32))
    req.output_ids.extend([0] * commit)
    return False


def test_warm_native_runs_once_at_the_first_requests_tail(monkeypatch):
    worker, pol, rounds, nd, ran = _warm_worker(monkeypatch, tail="4")
    a = _GenReq("a", limit=20, done=0)
    routes = []
    while len(a.output_ids) < 20:
        routes.append(_decode(worker, rounds, nd, a, commit=3))
    # Speculation until at most 4 tokens are left, then native to the end (exact tokens, sticky).
    assert routes[:6] == [False] * 6 and all(routes[6:]) and 1 <= sum(routes) <= 4
    assert worker._spyre_warm["done"] and worker._spyre_warm["rounds"] == sum(routes)
    assert pol._cells.get((1, 0), [0.0, 0, 0]) == [0.0, 0, 0] and not pol._samples.get((1, 0))
    assert not pol.decided
    b = _GenReq("b", limit=20, done=0)
    routes_b = []
    while len(b.output_ids) < 20:
        routes_b.append(_decode(worker, rounds, nd, b, commit=3))
    assert not any(routes_b)  # once only
    assert ran == ["a"] * sum(routes)


def test_warm_native_is_done_by_a_policy_native_round(monkeypatch):
    worker, pol, rounds, nd, ran = _warm_worker(monkeypatch)
    pol._start_from({1: 0}, "test")  # the policy decodes natively itself: the forward gets warm there
    a = _GenReq("a", limit=10, done=0)
    assert _decode(worker, rounds, nd, a, 1)
    assert worker._spyre_warm["done"] and worker._spyre_warm["rids"] is None


def test_warm_native_without_native_decode_is_a_no_op(monkeypatch):
    nd = SimpleNamespace(_requests=None, select=lambda batch: False)
    worker = SimpleNamespace(_native_decode=nd, _chain_rounds=None)
    _worker_cls()._spyre_install_warm_native(worker)
    assert not hasattr(worker, "_spyre_warm")


# --------------------------------------------------------------------------- P3 fold (unit)


def _timed_round(timer, worker, verify_s, extend_s, width=16):
    start = timer.start()
    time.sleep(verify_s)
    timer.stop(start, 1, width, 100)
    worker._draft_worker.extend_after_verify(extend_s)
    worker._drafter.draft(None)  # the next round's drain


def _fold_worker(fold: bool, monkeypatch):
    from eagle_harness.core.live_costs import LiveCosts
    from eagle_harness.sglang.drafter import RoundTimer

    live = LiveCosts(widths=lambda bucket: [16, 8, 1])
    timer = RoundTimer(live)
    pol, rounds, nd = _served(native_us=lambda bs: live.verify_us(1, 1))
    worker = SimpleNamespace(
        _drafter=SimpleNamespace(timer=timer, draft=lambda batch: timer.drain(wait=True), _chain_width=None),
        _draft_worker=SimpleNamespace(extend_after_verify=lambda seconds: time.sleep(seconds)),
        _chain_rounds=rounds,
        _native_decode=nd,
    )
    if fold:
        monkeypatch.setenv(port.FOLD_ROUND_ENV, "1")
        _worker_cls()._spyre_install_fold_round(worker)
    return worker, live, pol, timer


@pytest.mark.parametrize("fold", [True, False])
def test_p3_verify_cells_include_the_draft_extend(fold, monkeypatch):
    worker, live, pol, timer = _fold_worker(fold, monkeypatch)
    verify_s, extend_s = 0.02, 0.03
    for width in (1, 1, 1, 16, 16, 16):
        _timed_round(timer, worker, verify_s, extend_s, width)
    cell_ms = live.verify_us(1, 1) / 1000.0
    if fold:
        assert verify_s + extend_s <= cell_ms / 1000.0 < verify_s + extend_s + 0.015, cell_ms
        over = worker._spyre_fold["over_us"] / 1000.0
        assert extend_s <= over / 1000.0 < extend_s + 0.015, over
        assert worker._spyre_fold["folded"] == 6
        # Native decode runs no extend: priced as the folded w1 cell less the extend.
        native_ms = pol._native_us(1) / 1000.0
        assert abs(native_ms - (cell_ms - over)) < 1e-6 and native_ms < (verify_s + 0.012) * 1000.0
    else:
        assert verify_s <= cell_ms / 1000.0 < verify_s + 0.012, cell_ms
        assert pol._native_us(1) == live.verify_us(1, 1)


def test_p3_draft_step_spans_pass_through_and_a_missed_extend_keeps_the_verify_span(monkeypatch):
    worker, live, pol, timer = _fold_worker(True, monkeypatch)
    start = timer.start()
    time.sleep(0.02)
    timer.stop(start, 1, 0, 100, 4)  # 4 draft steps: priced per step, never deferred
    assert len(timer._pending) == 1 and not worker._spyre_fold["pending"]
    start = timer.start()
    time.sleep(0.01)
    timer.stop(start, 1, 8, 100)
    worker._drafter.draft(None)  # no extend ran (e.g. the batch went native): the verify span alone
    cell = live.cells[(1, 8, live.interval(100))]
    assert 10.0 <= cell.us / 1000.0 < 20.0
    assert worker._spyre_fold["folded"] == 0
    assert 5.0 <= live.cells[(1, 0, live.interval(100))].us / 1000.0 < 9.0  # 20 ms over 4 steps


def test_p3_without_live_costs_is_a_no_op(monkeypatch):
    worker = SimpleNamespace(_drafter=SimpleNamespace(timer=None))
    _worker_cls()._spyre_install_fold_round(worker)
    assert not hasattr(worker, "_spyre_fold")


# --------------------------------------------------------------------------- P4 (unit)


def test_p4_every_round_takes_the_same_round_width_branch():
    seen = []
    drafter = SimpleNamespace(_have_lagged=True, _chain_width=None)

    def draft(batch):
        seen.append(drafter._have_lagged)
        drafter._have_lagged = True  # the harness sets it after its first round
        return batch

    drafter.draft = draft
    _worker_cls()._spyre_install_no_lag(SimpleNamespace(_drafter=drafter))
    for i in range(3):
        assert drafter.draft(i) == i
    assert seen == [False, False, False]


# --------------------------------------------------------------------------- KV-move width, shapes


@pytest.mark.parametrize(
    "dt,steps,want", [(16, 12, 16), (16, 15, 16), (32, 15, 16), (32, 16, 32), (32, 31, 32), (8, 12, 16), (64, 40, 64)]
)
def test_kv_move_width_follows_draft_tokens_and_steps(dt, steps, want):
    assert port.kv_move_width(dt, steps) == want


def test_kv_move_width_env_override(monkeypatch):
    monkeypatch.setenv(port.KV_MOVE_WIDTH_ENV, "32")
    assert port.kv_move_width(16, 12) == 32


def test_install_kv_move_width_pads_this_pool_only():
    from sglang_spyre_backend.memory_pool import SpyreMHATokenToKVPool

    def pool():
        p = object.__new__(SpyreMHATokenToKVPool)
        p.calls = []
        p.spyre_attention_backend = SimpleNamespace(move_kv=lambda s, d, _p=p: _p.calls.append((s, d)))
        return p

    wide, other = pool(), pool()
    hybrid = SimpleNamespace(full_kv_pool=wide)
    assert port.install_kv_move_width(hybrid, 32) == [wide]
    wide.move_kv_cache(torch.tensor([10, 11, 12]), torch.tensor([20, 22, 21]))
    other.move_kv_cache(torch.tensor([10, 11, 12]), torch.tensor([20, 22, 21]))
    (src, dst), = wide.calls
    assert src.shape == dst.shape == (32,) and src[:3].tolist() == [20, 22, 21] and not src[3:].any()
    assert other.calls[0][0].shape == (16,)
    wide.move_kv_cache(torch.arange(20), torch.arange(20))
    assert wide.calls[-1][0].shape == (32,)
    wide.move_kv_cache(torch.empty(0, dtype=torch.int64), torch.empty(0, dtype=torch.int64))
    assert len(wide.calls) == 2
    port.install_kv_move_width(wide, 16)  # back to the class method
    assert "move_kv_cache" not in vars(wide)


def test_spec_row_counts_at_32_draft_tokens():
    args = SimpleNamespace(speculative_algorithm="EAGLE_HARNESS", speculative_num_draft_tokens=32,
                           speculative_algorithm_config='{"mode": "serve"}', max_running_requests=1,
                           speculative_eagle_topk=4)
    assert port.spec_row_counts(args) == (4, 8, 16, 32)


# --------------------------------------------------------------------------- P6: the launcher


def _launch(tmp_path, **env):
    """Run tests/run_eagle4_tp4.sh with a stub interpreter that records the bench's argv and SPYRE_* env."""
    stub = tmp_path / "py"
    stub.write_text(
        "#!/bin/bash\n"
        f'if [ "$1" = "-c" ]; then exec {sys.executable} "$@"; fi\n'
        f'printf "%s\\n" "$@" > {tmp_path}/argv\n'
        f"env | grep -E '^SPYRE_' | sort > {tmp_path}/env\n"
    )
    stub.chmod(0o755)
    src = tmp_path / "src"
    (src / "results").mkdir(parents=True, exist_ok=True)
    home = tmp_path / "home"
    default = home / ".cache" / "eagle-harness" / "costs"
    default.mkdir(parents=True, exist_ok=True)
    (default / "cceb0ffb7de186f5.json").write_text("{}")
    (default / "cceb0ffb7de186f5-tree.json").write_text("{}")
    full = {k: v for k, v in os.environ.items() if not k.startswith("SPYRE_")}
    full.update(PY=str(stub), SRC=str(src), HOME=str(home), CACHE_ROOT=str(tmp_path / "cc"), TMO="60", **env)
    out = subprocess.run(["bash", os.path.join(HERE, "run_eagle4_tp4.sh")], env=full, capture_output=True, text=True,
                         timeout=120)
    assert "EAGLE_DONE rc=0" in out.stdout, out.stdout + out.stderr
    argv = (tmp_path / "argv").read_text().splitlines()
    spyre = dict(line.split("=", 1) for line in (tmp_path / "env").read_text().splitlines())
    return argv, spyre, default, out.stdout


def _arg(argv, name):
    return argv[argv.index(name) + 1]


def test_p6_launcher_flags_shapes_and_per_variant_cache(tmp_path):
    import json

    stale = tmp_path / "cc" / "n32" / "old.json"
    stale.parent.mkdir(parents=True)
    stale.write_text("{}")
    argv, spyre, default, stdout = _launch(
        tmp_path, TAG="n32", DT="32", STEPS="15", TOPK="4", HCFG='{"mode": "serve"}', TURNOVER="1", SPEC_ONLY="1",
        FOLD="1", NOLAG="1", KVW="32",
    )
    assert (_arg(argv, "--draft-tokens"), _arg(argv, "--steps"), _arg(argv, "--topk")) == ("32", "15", "4")
    cfg = json.loads(_arg(argv, "--harness-config"))
    assert cfg == {"mode": "serve", "cost_cache": str(tmp_path / "cc" / "n32")}
    assert not stale.exists() and os.path.isdir(cfg["cost_cache"])  # FRESH_CACHE=1 by default
    assert not list(default.iterdir()), "the stale default cost cache was not deleted"
    for name, value in ((port.TURNOVER_FIX_ENV, "1"), (port.SPEC_ONLY_ENV, "1"), (port.FOLD_ROUND_ENV, "1"),
                        (port.NO_LAG_ENV, "1"), (port.KV_MOVE_WIDTH_ENV, "32")):
        assert spyre.get(name) == value, (name, spyre)
    assert "deleting stale default cost cache" in stdout


def test_p6_launcher_defaults_and_explicit_cache(tmp_path):
    import json

    keep = tmp_path / "mine"
    argv, spyre, default, _ = _launch(
        tmp_path, TAG="x", DTOK="16", HCFG=json.dumps({"mode": "serve", "cost_cache": str(keep)}),
        KEEP_DEFAULT_CACHE="1",
    )
    assert (_arg(argv, "--draft-tokens"), _arg(argv, "--steps"), _arg(argv, "--topk")) == ("16", "12", "4")
    assert json.loads(_arg(argv, "--harness-config"))["cost_cache"] == str(keep)
    assert len(list(default.iterdir())) == 2
    assert not any(k in spyre for k in (port.SPEC_ONLY_ENV, port.FOLD_ROUND_ENV, port.NO_LAG_ENV))
    argv, spyre, _, _ = _launch(tmp_path, TAG="ns", NOSPEC="1")
    assert "--no-spec" in argv and "cost_cache" not in _arg(argv, "--harness-config")


# --------------------------------------------------------------------------- end to end (in-process scheduler)


NEW_TOKENS = 64
SERVE_TOKENS = 120
REFERENCE_TOKENS = 220
PATTERN = [0.001] * 6 + [0.6] * 5 + [0.97] * 3


@pytest.fixture(scope="module")
def setup(tmp_path_factory):
    root = tmp_path_factory.mktemp("eagle-policy")
    target = cpu.write_target(str(root / "target"))
    draft = cpu.write_draft(str(root / "draft"))
    prompt = torch.randint(3, cpu.VOCAB, (37,), generator=torch.Generator().manual_seed(5)).tolist()
    with cpu.host_spyre_kernels(), torch.no_grad():
        sched = cpu.build_scheduler(cpu.server_args(target, None))
        reference = cpu.generate(sched, prompt, REFERENCE_TOKENS)
    yield dict(root=root, target=target, draft=draft, prompt=prompt, reference=reference)
    cpu.teardown_scheduler()


def _assert_lossless(out, reference, new_tokens):
    assert len(out) >= new_tokens
    assert out == reference[: len(out)]


def _run(setup, tag, requests, harness_config, confidence=lambda r: PATTERN[r % len(PATTERN)], **kw):
    """Serve ``requests`` ((rid, new tokens), ...) back to back on one scheduler; outputs, round log, the worker."""
    log = str(setup["root"] / f"{tag}.rounds.jsonl")
    os.environ["SPYRE_EAGLE_ROUND_LOG"] = log
    full = setup["prompt"] + setup["reference"]
    workers, outs, marks = [], [], []
    cls = _worker_cls()
    install = cls._spyre_install_policy_fixes

    def capture(self):
        workers.append(self)
        return install(self)

    try:
        with cpu.host_spyre_kernels(), torch.no_grad(), cpu.oracle_draft(full, confidence), \
                cpu.kv_move_spy() as moved, patch.object(cls, "_spyre_install_policy_fixes", capture):
            sched = cpu.build_scheduler(
                cpu.server_args(setup["target"], setup["draft"], harness_config=harness_config, **kw)
            )
            for rid, n in requests:
                outs.append(cpu.generate(sched, setup["prompt"], n, rid=rid))
                marks.append(len(cpu.read_rounds(log)))
    finally:
        os.environ.pop("SPYRE_EAGLE_ROUND_LOG", None)
    rounds = cpu.read_rounds(log)
    split = [rounds[a:b] for a, b in zip([0] + marks[:-1], marks)]
    return outs, split, workers[0], moved[0]


@pytest.mark.parametrize("fix", ["1", "0"])
def test_p1_e2e_second_request_speculates_after_the_first_went_native(setup, fix, monkeypatch):
    """Request A switches to native decode after its seed sweep (the policy state high_school_physics' warmup ended
    in: speculation's 32 periods measured, native decode next, nothing decided); request B must speculate."""
    from eagle_harness.sglang.chain_rounds import EXPLORE_ROUNDS, ServedTreePolicy

    monkeypatch.setenv(port.TURNOVER_FIX_ENV, fix)
    monkeypatch.setenv(port.WARM_NATIVE_ENV, "0")  # A goes native through the injected policy state only
    original = ServedTreePolicy.round_start
    armed = [True]

    def round_start(self, bs, width, requests, settled=True):
        original(self, bs, width, requests, settled)
        if armed[0] and width and settled and {r.rid for r in requests} == {"a"}:
            armed[0] = False
            key = self._key[bs]
            self._pair[key] = (self.widths[0], 0)
            self._cells.setdefault((key, self.widths[0]), [0.0, 0, 0])[2] = EXPLORE_ROUNDS
            self._native_checked.add(key)

    with patch.object(ServedTreePolicy, "round_start", round_start):
        (out_a, out_b), (rounds_a, rounds_b), worker, _ = _run(
            setup, f"p1-{fix}", [("a", 40), ("b", 40)], {"mode": "serve", "cost_cache": str(setup["root"] / f"p1-{fix}")}
        )
    _assert_lossless(out_a, setup["reference"], 40)
    _assert_lossless(out_b, setup["reference"], 40)
    pol = worker._chain_rounds._policy
    assert isinstance(pol, ServedTreePolicy) and not pol.decided
    assert any(r["native"] for r in rounds_a) and not rounds_a[0]["native"], "request A never went native"
    assert sum(r["native"] for r in rounds_a) < EXPLORE_ROUNDS
    assert "policy" in rounds_a[0] and "policy" in rounds_b[0]  # P5: logged once per request
    if fix == "1":
        assert not rounds_b[0]["native"] and sum(not r["native"] for r in rounds_b) >= 3, [r["native"] for r in rounds_b]
        assert rounds_b[0]["policy"]["pair"]["1"] == [16, 0]
    else:
        assert all(r["native"] for r in rounds_b)


def test_e2e_warm_native_on_the_first_requests_tail(setup):
    """Default serve: the first request's last tokens decode natively once (the native forward compiles in prompt
    1), lossless; the next request speculates from its first round and never warms again."""
    from eagle_harness.sglang.chain_rounds import ServedTreePolicy

    (out_a, out_b), (rounds_a, rounds_b), worker, _ = _run(
        setup, "warm", [("a", 60), ("b", 60)], {"mode": "serve", "cost_cache": str(setup["root"] / "warm-cache")}
    )
    _assert_lossless(out_a, setup["reference"], 60)
    _assert_lossless(out_b, setup["reference"], 60)
    warm = worker._spyre_warm
    native_a = [r["native"] for r in rounds_a]
    assert warm["done"] and warm["rids"] == frozenset({"a"}) and warm["rounds"] == sum(native_a) >= 1
    assert sum(native_a) <= warm["tail"] == 13
    first = native_a.index(True)
    assert all(native_a[first:]) and not any(native_a[:first])  # the tail only, then the request ends
    assert not rounds_b[0]["native"]
    pol = worker._chain_rounds._policy
    assert isinstance(pol, ServedTreePolicy) and not pol.decided


@pytest.mark.parametrize("warm,fold", [("1", "0"), ("0", "1"), ("1", "1")])
def test_e2e_warm_native_and_fold_install_independently(setup, warm, fold, monkeypatch):
    """WARM_NATIVE alone, FOLD alone and both: each installs only its own state, serve stays lossless."""
    monkeypatch.setenv(port.WARM_NATIVE_ENV, warm)
    monkeypatch.setenv(port.FOLD_ROUND_ENV, fold)
    (out,), (rounds,), worker, _ = _run(
        setup, f"wf-{warm}{fold}", [("r0", 48)], {"mode": "serve", "cost_cache": str(setup["root"] / f"wf-{warm}{fold}")}
    )
    _assert_lossless(out, setup["reference"], 48)
    assert hasattr(worker, "_spyre_warm") == (warm == "1")
    assert hasattr(worker, "_spyre_fold") == (fold == "1")
    if warm == "1":
        assert worker._spyre_warm["done"] and any(r["native"] for r in rounds)
    else:
        assert not any(r["native"] for r in rounds)
    if fold == "1":
        assert worker._spyre_fold["folded"] > 0


def test_warm_native_install_leaves_the_fold_alone(monkeypatch):
    worker, *_ = _warm_worker(monkeypatch)
    assert hasattr(worker, "_spyre_warm") and not hasattr(worker, "_spyre_fold")
    assert callable(getattr(_worker_cls(), "_spyre_install_fold_round", None))


def test_e2e_serve_flags_on_stay_lossless(setup, monkeypatch):
    """Live costs with P1 + P3 + P4: lossless, every width seeded, the folded extend measured and the cached
    verify cells larger than it."""
    import json

    for name in (port.TURNOVER_FIX_ENV, port.FOLD_ROUND_ENV, port.NO_LAG_ENV):
        monkeypatch.setenv(name, "1")
    cache = str(setup["root"] / "flags-cache")
    (out,), (rounds,), worker, _ = _run(setup, "flags", [("r0", SERVE_TOKENS)], {"mode": "serve", "cost_cache": cache})
    _assert_lossless(out, setup["reference"], SERVE_TOKENS)
    assert {1, 8, 16} <= {r["width"] for r in rounds if not r["native"]}
    fold = worker._spyre_fold
    assert fold["folded"] > 0 and fold["over_us"] > 0
    files = [f for f in os.listdir(cache) if not f.endswith("-tree.json")]
    cells = json.load(open(os.path.join(cache, files[0])))["cells"]
    assert all(us > 0 for _b, w, _i, us, _n in cells)


def test_e2e_32_draft_tokens_all_flags_stay_lossless(setup, monkeypatch):
    """``--speculative-num-draft-tokens 32 --speculative-num-steps 15``: verify widths {32, 16, 8, 1} seeded and
    served, P1-P4 on, lossless; the KV move stays 16 wide."""
    for name in (port.TURNOVER_FIX_ENV, port.SPEC_ONLY_ENV, port.FOLD_ROUND_ENV, port.NO_LAG_ENV):
        monkeypatch.setenv(name, "1")
    monkeypatch.setenv(port.WARM_NATIVE_ENV, "0")  # no native round at all under P2
    (out,), (rounds,), worker, moved = _run(
        setup, "n32", [("r0", SERVE_TOKENS)], {"mode": "serve", "cost_cache": str(setup["root"] / "n32-cache")},
        speculative_num_draft_tokens=32, speculative_num_steps=15,
    )
    _assert_lossless(out, setup["reference"], SERVE_TOKENS)
    widths = {r["width"] for r in rounds}
    assert {1, 8, 16, 32} <= widths and widths <= {1, 8, 16, 32}, widths
    assert not any(r["native"] for r in rounds)  # P2
    assert worker._chain_rounds._policy.decided == {1: 32}  # the served tree's one action: the widest width
    assert worker._spyre_kv_move_width == 16 and moved > 0


def test_e2e_static_32_wide_kv_move_is_lossless(setup):
    """Static full depth 20 at 32 draft tokens: accept paths of up to 21 slots, each move one 32-slot shape."""
    from sglang_spyre_backend import attention as spyre_attn

    shapes = []
    original = spyre_attn.SpyreAttentionBackend.move_kv

    def move_kv(self, src, dst):
        shapes.append(int(src.numel()))
        return original(self, src, dst)

    with patch.object(spyre_attn.SpyreAttentionBackend, "move_kv", move_kv):
        (out,), (rounds,), worker, moved = _run(
            setup, "static32", [("r0", NEW_TOKENS)], {"mode": "static"}, confidence=lambda r: 0.95,
            speculative_num_draft_tokens=32, speculative_num_steps=20,
        )
    _assert_lossless(out, setup["reference"], NEW_TOKENS)
    assert {r["width"] for r in rounds} == {32}
    assert worker._spyre_kv_move_width == 32 and shapes and set(shapes) == {32}
    assert max(a for r in rounds for a in r["accept"]) > 16
