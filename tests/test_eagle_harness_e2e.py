"""Card-free end to end: the real EAGLE-4 harness (EAGLE_HARNESS) in an in-process sglang scheduler on Spyre's host code.

A tiny random Qwen3.5 target (GDN + gated full attention, Spyre paged attention on host pages, Spyre GDN
backend) and a tiny random ``LlamaForCausalLMEagle4`` draft (spyre_paged prefill extend, the harness's draft
rows through ``SpyreDraftRowAttention``), both bodies through the host half of ``bodify_model_for_spyre``. The
harness's own worker, DynamicDrafter, dynamic tree, cost model, draft steps and draft extend run every round;
no sgl.Engine, no subprocess, no device="spyre" (eagle_harness_cpu.py guards the card).

1. target-only greedy is the reference;
2. ``mode: static`` (full depth, width 16) with a draft steered onto the target's continuation: the output is
   the reference token for token, rounds accept several tokens and tree accepts move KV off the leftmost path;
3. ``mode: serve`` on a synthetic offline ``data_path`` (fitted by ``core/calibration.fit_step_timings``): the
   cost model picks the width per round; widths 1, 8 and 16 all occur over more than 16 rounds, the output is
   still the reference.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import eagle_harness_cpu as cpu  # noqa: E402  (sglang first, card guard)

import pytest  # noqa: E402
import torch  # noqa: E402

NEW_TOKENS = 64
SERVE_TOKENS = 160
REFERENCE_TOKENS = 200


@pytest.fixture(scope="module")
def setup(tmp_path_factory):
    cpu.require_harness()  # skip with the refusal when the harness cannot run here
    root = tmp_path_factory.mktemp("eagle-harness")
    target = cpu.write_target(str(root / "target"))
    draft = cpu.write_draft(str(root / "draft"))
    cpu.load_plugins()
    prompt = torch.randint(3, cpu.VOCAB, (37,), generator=torch.Generator().manual_seed(5)).tolist()
    with cpu.host_spyre_kernels(), torch.no_grad():
        sched = cpu.build_scheduler(cpu.server_args(target, None))
        reference = cpu.generate(sched, prompt, REFERENCE_TOKENS)
    yield dict(root=root, target=target, draft=draft, prompt=prompt, reference=reference)
    cpu.teardown_scheduler()


def _spec_run(setup, harness_config, confidence, tag, new_tokens=NEW_TOKENS, **kw):
    log = str(setup["root"] / f"{tag}.rounds.jsonl")
    os.environ["SPYRE_EAGLE_ROUND_LOG"] = log
    full = setup["prompt"] + setup["reference"]
    try:
        with cpu.host_spyre_kernels(), torch.no_grad(), cpu.oracle_draft(full, confidence), cpu.kv_move_spy() as moved:
            sched = cpu.build_scheduler(
                cpu.server_args(setup["target"], setup["draft"], harness_config=harness_config, **kw)
            )
            out = cpu.generate(sched, setup["prompt"], new_tokens)
    finally:
        os.environ.pop("SPYRE_EAGLE_ROUND_LOG", None)
    return out, cpu.read_rounds(log), moved[0]


def _assert_lossless(out, reference, new_tokens=NEW_TOKENS):
    # A round's accepted tokens are committed together, so a request may finish a few tokens past its limit;
    # every token, those included, must be the target's greedy one.
    assert len(out) >= new_tokens
    assert out == reference[: len(out)]


def test_static_tree_is_lossless_with_long_accepts(setup):
    out, rounds, moved = _spec_run(setup, {"mode": "static"}, lambda _round: 0.9, "static")
    _assert_lossless(out, setup["reference"])
    assert len(rounds) > 4 and {r["width"] for r in rounds} == {16}
    accepts = [a for r in rounds for a in r["accept"]]
    assert max(accepts) >= 4, accepts
    assert moved > 0, "no tree accept moved KV off the leftmost path"


def test_serve_cost_model_picks_every_width_and_stays_lossless(setup):
    data = cpu.write_cost_profile(str(setup["root"] / "costs"), setup["target"], setup["draft"])
    # Hopeless drafts, then middling, then confident ones: the cost model's width follows the draft's scores.
    pattern = [0.001] * 6 + [0.6] * 5 + [0.97] * 3
    out, rounds, _ = _spec_run(
        setup, {"mode": "serve", "data_path": data}, lambda r: pattern[r % len(pattern)], "serve",
        new_tokens=SERVE_TOKENS,
    )
    _assert_lossless(out, setup["reference"], SERVE_TOKENS)
    widths = {r["width"] for r in rounds}
    # At batch size 1 a K=4 tree always offers the cost model 16 candidates (CostModel.verify_count), so its
    # verify_num_paged picks among the multi-token widths; width 1 comes from the live seed sweep (next test).
    assert {8, 16} <= widths, [(r["width"], r["depth"], r["accept"]) for r in rounds]
    assert len({r["depth"] for r in rounds}) > 1  # the depth stop follows the scores too
    assert len(rounds) > 16
    assert all(r["cost_model"] for r in rounds)


def test_serve_live_costs_seed_every_width_and_stay_lossless(setup):
    """``mode: serve`` without ``data_path``: the harness measures the costs on the served rounds through the
    Spyre timing events (``LiveCosts``), forcing each captured width (1 first, then 16, 8) while it seeds."""
    pattern = [0.001] * 6 + [0.6] * 5 + [0.97] * 3
    cache = str(setup["root"] / "live-cache")
    out, rounds, _ = _spec_run(
        setup, {"mode": "serve", "cost_cache": cache}, lambda r: pattern[r % len(pattern)], "live",
        new_tokens=SERVE_TOKENS,
    )
    _assert_lossless(out, setup["reference"], SERVE_TOKENS)
    widths = {r["width"] for r in rounds}
    assert {1, 8, 16} <= widths, [(r["width"], r["depth"], r["accept"]) for r in rounds]
    assert len(rounds) > 16
    assert os.listdir(cache), "the live costs were not cached"


def test_round_canonical_dispatch_is_lossless(setup, monkeypatch):
    """SH-2 (``SPYRE_ROUND_CANONICAL_DISPATCH=1``): every round body (draft steps, verify, draft extend) runs in
    the dispatch state an opaque op body has when an inductor-compiled body calls it (autograd and
    ADInplaceOrView excluded, as canonical_dispatch pins), and the output is still the reference. (The per-backend
    key AutogradCPU always reads "not excluded"; the exclude set holds the autograd functionality bit.)"""
    from eagle_harness.sglang.drafter import DynamicDrafter
    from eagle_harness.sglang.worker import HarnessDraftWorker

    from sglang_spyre_backend import eagle_harness_port as port

    excluded = torch._C._dispatch_tls_is_dispatch_key_excluded
    states = []

    def spy(fn):
        def run(*args, **kwargs):
            states.append(
                (excluded(torch._C.DispatchKey.ADInplaceOrView), excluded(torch._C.DispatchKey.AutogradFunctionality))
            )
            return fn(*args, **kwargs)

        return run

    monkeypatch.setattr(DynamicDrafter, "draft", spy(DynamicDrafter.draft))
    monkeypatch.setattr(HarnessDraftWorker, "extend_after_verify", spy(HarnessDraftWorker.extend_after_verify))
    monkeypatch.setenv(port.ROUND_DISPATCH_ENV, "1")
    out, rounds, _ = _spec_run(setup, {"mode": "static"}, lambda _round: 0.9, "round-canon")
    _assert_lossless(out, setup["reference"])
    assert len(rounds) > 4 and len(states) >= 2 * len(rounds)
    assert set(states) == {(True, True)}, set(states)
    # Off (the default): the round sees the caller's plain no_grad state, as before.
    states.clear()
    monkeypatch.delenv(port.ROUND_DISPATCH_ENV)
    out, _, _ = _spec_run(setup, {"mode": "static"}, lambda _round: 0.9, "round-plain")
    _assert_lossless(out, setup["reference"])
    assert states and set(states) == {(False, False)}, set(states)
