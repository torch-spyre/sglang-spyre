"""Card-free end to end at B > 1: B concurrent requests through the real EAGLE-4 harness (EAGLE_HARNESS) in an
in-process sglang scheduler on Spyre's host code (iter 03, throughput_architect).

Same setup as ``test_eagle_harness_e2e.py`` (tiny random Qwen3.5 target: GDN + gated full attention on the Spyre
paged backend; tiny random EAGLE-4 draft on the harness's draft rows through ``SpyreDraftRowAttention``), but
``max_running_requests = B`` and B requests of different prompt lengths queued together, so every decode round of
the scheduler carries several requests: the Spyre pieces that are batch-1 only today (draft row tables, the GDN
state pool and its device-form verify / commit, padded verify rows, KV moves of several requests) run at bs > 1.

Each request's output must be its own target-only greedy continuation (computed at B = 1), token for token.
``SPYRE_GDN_DEVICE=1`` (the serving default, ``tests/run_eagle4_tp4.sh``) runs the GDN layers in their card form
(``gdn_device.DeviceGDNStates``) on host tensors: the tests also check that the batched rounds took that form and
did not fall back to the host GDN path.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import eagle_harness_cpu as cpu  # noqa: E402  (sglang first, card guard)

from array import array  # noqa: E402
from contextlib import contextmanager  # noqa: E402
from unittest.mock import patch  # noqa: E402

import pytest  # noqa: E402
import torch  # noqa: E402

NEW_TOKENS = 48
PROMPT_LENS = (37, 23, 51, 30)


@contextmanager
def _gdn_device(on: bool):
    old = os.environ.get("SPYRE_GDN_DEVICE")
    os.environ["SPYRE_GDN_DEVICE"] = "1" if on else "0"
    try:
        yield
    finally:
        if old is None:
            os.environ.pop("SPYRE_GDN_DEVICE", None)
        else:
            os.environ["SPYRE_GDN_DEVICE"] = old


def generate_many(scheduler, prompts, max_new_tokens, max_steps=20_000, registry=None):
    """Greedy-generate every prompt through one scheduler loop: all requests are queued before the first step, so
    the running batch holds them together. Returns ``(outputs, batch_sizes)``: the output ids per prompt and the
    number of requests of every decode batch the scheduler ran."""
    from sglang.srt.managers.io_struct import TokenizedGenerateReqInput
    from sglang.srt.sampling.sampling_params import SamplingParams

    reqs = []
    for i, prompt in enumerate(prompts):
        params = SamplingParams(max_new_tokens=max_new_tokens, temperature=0.0, ignore_eos=True)
        params.normalize(None)
        params.verify(cpu.VOCAB)
        scheduler.handle_generate_request(
            TokenizedGenerateReqInput(
                rid=f"b{i}", input_text=None, input_ids=array("q", prompt), input_embeds=None, mm_inputs=None,
                token_type_ids=None, sampling_params=params, return_logprob=False, logprob_start_len=-1,
                top_logprobs_num=0, token_ids_logprob=None, stream=False,
            )
        )
    tracked = {r.rid: r for r in scheduler.waiting_queue}
    order = [tracked[f"b{i}"] for i in range(len(prompts))]
    if registry is not None:
        registry[:] = order
    sizes = []
    for _ in range(max_steps):
        plan = scheduler.get_next_batch_to_run(running_batch=scheduler.running_batch, last_batch=scheduler.last_batch)
        scheduler.running_batch = plan.running_batch
        batch = plan.batch_to_run
        if batch:
            if batch.forward_mode.is_decode():
                sizes.append(len(batch.reqs))
            result = scheduler.run_batch(batch)
            scheduler.process_batch_result(batch, result)
        scheduler.last_batch = batch
        if all(r.finished() for r in order):
            return [list(r.output_ids) for r in order], sizes
    raise RuntimeError(f"requests did not finish in {max_steps} steps: {[len(r.output_ids) for r in order]}")


@contextmanager
def batched_oracle(registry, references, confidence):
    """``cpu.oracle_draft`` for B requests: a draft row of request ``r`` at position ``p`` proposes token
    ``references[r][p + 2]`` first (``references[r]`` = prompt + greedy output of request r). Rows are
    request-major (``bs * rows_per_request``); a row's request comes from the row tables' ``req_pool_indices``,
    mapped to the prompt through the scheduler's requests (``registry``: request i is prompt i)."""
    from eagle_harness.sglang import draft_extend, draft_steps

    from sglang_spyre_backend import eagle_harness_port as port

    cls = port.spyre_draft_row_attention_cls()
    state: dict = {}
    tree_rows, extend_rows = cls.build_tree_rows, cls.build_extend_rows
    original_topk = draft_steps.draft_topk

    def pool_to_ref(req_pool_indices, bs):
        by_pool = {}
        for i, r in enumerate(registry):
            idx = getattr(getattr(r, "kv", None), "req_pool_idx", None)  # sglang 0.5.21: Req.kv.req_pool_idx
            if idx is not None and not r.finished():
                by_pool[int(idx)] = references[i]
        return [by_pool.get(int(i)) for i in req_pool_indices[:bs].tolist()]

    def build_tree_rows(self, ancestors, seq_lens, req, slots, positions, *, bs, step):
        tree_rows(self, ancestors, seq_lens, req, slots, positions, bs=bs, step=step)
        state.update(pos=positions[: bs * ancestors.shape[1]].clone(), last=None, per=ancestors.shape[1],
                     refs=pool_to_ref(req, bs))

    def build_extend_rows(self, seq_lens, req, accept_lens, slots, positions, last, *, bs, width):
        extend_rows(self, seq_lens, req, accept_lens, slots, positions, last, bs=bs, width=width)
        state.update(pos=positions[: bs * width].clone(), last=last[:bs].clone(), per=width,
                     refs=pool_to_ref(req, bs))
        state["round"] = state.get("round", 0) + 1

    def draft_topk(model, hidden, k):
        probs, tokens = original_topk(model, hidden, k)
        pos, per, refs = state["pos"], state["per"], state["refs"]
        if state["last"] is not None:  # extend: one row per request, its last accepted position
            rows = [(int(r), refs[r]) for r in range(len(refs))]
            pos = pos[state["last"].long()]
        else:
            rows = [(r // per, refs[r // per]) for r in range(pos.shape[0])]
        out_t, out_p = tokens.clone(), probs.clone()
        for row, p in enumerate(pos.tolist()):
            if row >= out_t.shape[0]:
                break
            ref = rows[row][1] if row < len(rows) else None
            if ref is None or p + 2 >= len(ref):
                continue
            # confidence(round, request): per request, so one verify mixes accept lengths
            conf = float(confidence(state.get("round", 0), references.index(ref)))
            want = ref[p + 2]
            rest = [t for t in tokens[row].tolist() if t != want][: k - 1]
            out_t[row] = torch.tensor([want] + rest, dtype=tokens.dtype)
            tail = torch.linspace(1.0, 0.5, k - 1) if k > 1 else torch.zeros(0)
            tail = min(conf, 1.0 - conf) * tail / max(float(tail.sum()), 1e-9)
            out_p[row] = torch.cat([torch.tensor([conf]), tail]).to(probs.dtype)
        return out_p, out_t

    with (
        patch.object(cls, "build_tree_rows", build_tree_rows),
        patch.object(cls, "build_extend_rows", build_extend_rows),
        patch.object(draft_steps, "draft_topk", draft_topk),
        patch.object(draft_extend, "draft_topk", draft_topk),
    ):
        yield


@contextmanager
def gdn_paths():
    """Count GDN verify / decode calls by path: the card form (``DeviceGDNStates``) vs the host fallback."""
    from sglang_spyre_backend import gdn_device

    cls = gdn_device.DeviceGDNStates
    seen = {name: 0 for name in ("tree_verify", "tree_verify_batch", "decode", "decode_batch", "commit_batch")}
    patches = []
    for name in seen:
        original = getattr(cls, name)

        def spy(self, *a, _name=name, _orig=original, **k):
            seen[_name] += 1
            return _orig(self, *a, **k)

        patches.append(patch.object(cls, name, spy))
    for p in patches:
        p.start()
    try:
        yield seen
    finally:
        for p in patches:
            p.stop()


@pytest.fixture(scope="module")
def setup(tmp_path_factory):
    root = tmp_path_factory.mktemp("eagle-harness-batched")
    target = cpu.write_target(str(root / "target"))
    draft = cpu.write_draft(str(root / "draft"))
    cpu.load_plugins()
    g = torch.Generator().manual_seed(7)
    prompts = [torch.randint(3, cpu.VOCAB, (n,), generator=g).tolist() for n in PROMPT_LENS]
    with _gdn_device(True), cpu.host_spyre_kernels(), torch.no_grad():
        sched = cpu.build_scheduler(cpu.server_args(target, None))
        refs = [cpu.generate(sched, p, NEW_TOKENS + 24, rid=f"ref{i}") for i, p in enumerate(prompts)]
    yield dict(root=root, target=target, draft=draft, prompts=prompts, refs=refs)
    cpu.teardown_scheduler()


def _run(setup, b, harness_config, confidence, tag, gdn_device=True, spec=True, **kw):
    log = str(setup["root"] / f"{tag}.rounds.jsonl")
    os.environ["SPYRE_EAGLE_ROUND_LOG"] = log
    prompts = setup["prompts"][:b]
    full = [p + r for p, r in zip(prompts, setup["refs"])]
    registry = []
    try:
        with _gdn_device(gdn_device), cpu.host_spyre_kernels(), torch.no_grad(), gdn_paths() as paths, \
                batched_oracle(registry, full, confidence):
            args = cpu.server_args(setup["target"], setup["draft"] if spec else None,
                                   harness_config=harness_config, max_running_requests=b,
                                   max_total_tokens=max(8, 4 * b) * cpu.CTX, **kw)
            sched = cpu.build_scheduler(args)
            outs, sizes = generate_many(sched, prompts, NEW_TOKENS, registry=registry)
    finally:
        os.environ.pop("SPYRE_EAGLE_ROUND_LOG", None)
    return outs, sizes, cpu.read_rounds(log), paths


def _assert_lossless(outs, refs):
    for i, (o, r) in enumerate(zip(outs, refs)):
        assert len(o) >= NEW_TOKENS, (i, len(o))
        assert o == r[: len(o)], f"request {i}: first divergence at {next(j for j, (a, c) in enumerate(zip(o, r)) if a != c)}"


@pytest.mark.parametrize("b", [2, 4])
def test_spec_free_batched_decode_is_lossless(setup, b):
    """Plain decode at B (the NOSPEC reference path): every request equals its B = 1 greedy output."""
    outs, sizes, _, paths = _run(setup, b, None, lambda _r, _q: 0.9, f"nospec{b}", spec=False)
    _assert_lossless(outs, setup["refs"])
    assert max(sizes) == b, sizes
    assert paths["decode_batch"] > 0, paths  # the B > 1 decode ran in its card form


@pytest.mark.parametrize("b", [1, 2, 4])
def test_static_tree_batched_is_lossless(setup, b):
    """``mode: static`` (width 16, full depth) with B requests in every round: lossless per request, long accepts,
    rounds really batched (the round log's ``seq_len`` has one entry per request)."""
    outs, sizes, rounds, paths = _run(setup, b, {"mode": "static"}, lambda _r, _q: 0.9, f"static{b}")
    _assert_lossless(outs, setup["refs"])
    assert max(len(r["seq_len"]) for r in rounds) == b, [len(r["seq_len"]) for r in rounds]
    accepts = [a for r in rounds for a in r["accept"]]
    assert max(accepts) >= 4, accepts
    # The GDN verify ran in its card form (DeviceGDNStates) for every round, batched or not: no host fallback.
    if b == 1:
        assert paths["tree_verify"] > 0 and paths["tree_verify_batch"] == 0, paths
    else:
        assert paths["tree_verify_batch"] > 0 and paths["commit_batch"] > 0, paths


@pytest.mark.parametrize("b", [2, 4])
def test_static_tree_batched_mixed_accepts(setup, b):
    """Requests whose drafts are right and wrong in the same round (confidence alternates per round): different
    accept lengths per request in one verify, the tree KV moves and GDN commits of several requests at once."""
    pattern = [0.95, 0.3, 0.001, 0.8]
    outs, sizes, rounds, _ = _run(setup, b, {"mode": "static"}, lambda r, q: pattern[(r + q) % len(pattern)],
                                  f"mixed{b}")
    _assert_lossless(outs, setup["refs"])
    assert any(len(set(r["accept"])) > 1 for r in rounds if len(r["accept"]) > 1), [r["accept"] for r in rounds]


@pytest.mark.parametrize("b", [4])
def test_serve_live_costs_batched_is_lossless(setup, b):
    """``mode: serve`` (live costs, the eval's policy) at B: lossless; the policy may pick any width per round."""
    cache = str(setup["root"] / f"live-cache-{b}")
    pattern = [0.001] * 3 + [0.6] * 3 + [0.97] * 3
    outs, sizes, rounds, _ = _run(setup, b, {"mode": "serve", "cost_cache": cache},
                                  lambda r, q: pattern[(r + 2 * q) % len(pattern)], f"serve{b}")
    _assert_lossless(outs, setup["refs"])
    assert max(sizes) == b, sizes


ITER02_FLAGS = {
    # the iter-02 levers that are flag-gated (README / iters/02): draft rows, draft head, dispatch state, GDN tree
    "SPYRE_EAGLE_ROW_CACHE": "1",
    "SPYRE_EAGLE_TRACED_DRAFT_KV": "1",
    "SPYRE_EAGLE_DRAFT_SPAN_TRIM": "1",
    "SPYRE_EAGLE_DRAFT_HOST_FAST": "1",
    "SPYRE_EAGLE4_FUSED_HEAD": "1",
    "SPYRE_EAGLE4_COMPILE_NORM": "1",
    "SPYRE_CANONICAL_DISPATCH": "1",
    "SPYRE_ROUND_CANONICAL_DISPATCH": "1",
    "SPYRE_GDN_TREE_LEVELS": "1",
}


@pytest.mark.parametrize("b", [1, 4])
def test_static_tree_batched_with_iter02_flags(setup, b, monkeypatch):
    """The batched path with every flag-gated iter-02 lever on (traced draft KV, span trim, host-fast draft rows,
    fused head, compiled norm, canonical dispatch, GDN level batching): lossless per request at B = 1 and B = 4.
    (GDN level batching serves batch 1 only; at B > 1 the verify takes the batched node forest.)"""
    for k, v in ITER02_FLAGS.items():
        monkeypatch.setenv(k, v)
    pattern = [0.95, 0.3, 0.001, 0.8]
    outs, sizes, rounds, paths = _run(setup, b, {"mode": "static"}, lambda r, q: pattern[(r + q) % len(pattern)],
                                      f"flags{b}")
    _assert_lossless(outs, setup["refs"])
    assert max(len(r["seq_len"]) for r in rounds) == b
    if b > 1:
        assert paths["tree_verify_batch"] > 0, paths


DELTA_FLAGS = {"SPYRE_GDN_TREE_DELTA": "1", "SPYRE_GDN_TREE_DELTA_DEFER": "0", "SPYRE_GDN_TREE_DELTA_SPLIT3": "1",
               "SPYRE_DFLASH_FOREST_SPLIT_COMMIT": "0"}


@pytest.mark.parametrize("b", [1, 2, 4])
def test_static_tree_delta_verifier_is_lossless(setup, b, monkeypatch):
    """EAGLE-4 through the SAME GDN verifier as the DFlash forest and STF (blog 2026-12-16): the delta form (SPLIT3
    3-graph verify, single forest commit, split commit off); B = 1 via gdn_backend's delta branch, B > 1 via the
    forest's delta hook. Lossless per request, the delta verify really ran, no node-path verify, no csubH commit."""
    from sglang_spyre_backend import dflash_forest as F
    from sglang_spyre_backend import gdn_tree_delta as gtd

    for k, v in DELTA_FLAGS.items():
        monkeypatch.setenv(k, v)
    F.install_gdn_forest()
    g0, s0 = gtd.VERIFY3_CALLS[0], F.SPLIT_STATS["split"]
    pattern = [0.95, 0.3, 0.001, 0.8]
    outs, sizes, rounds, paths = _run(setup, b, {"mode": "static"}, lambda r, q: pattern[(r + q) % len(pattern)],
                                      f"delta{b}")
    _assert_lossless(outs, setup["refs"])
    assert max(len(r["seq_len"]) for r in rounds) == b
    assert gtd.VERIFY3_CALLS[0] > g0, "the 3-graph delta verify did not run"
    assert F.SPLIT_STATS["split"] == s0, "the split (csubH) commit ran"
    assert paths["tree_verify"] == 0 and paths["tree_verify_batch"] == 0, paths  # no node-path verify


def test_batched_body_buckets(setup):
    """At B > 1 the body gets B x the per-request verify / draft rows on a power-of-two ladder, so a B = 4 width-16
    verify (64 rows) runs at a 64-row bucket, not the 512-row prefill bucket; batch 1 adds nothing."""
    from types import SimpleNamespace

    from sglang_spyre_backend import custom_ops
    from sglang_spyre_backend.eagle_harness_port import spec_body_rows

    def buckets(b):
        args = cpu.server_args(setup["target"], setup["draft"], max_running_requests=b, chunked_prefill_size=512)
        runner = SimpleNamespace(server_args=args, model_config=SimpleNamespace(context_len=cpu.CTX))
        return args, custom_ops._body_buckets(runner)

    args1, b1 = buckets(1)
    assert spec_body_rows(args1) == ()
    args4, b4 = buckets(4)
    assert 64 in b4 and 32 in b4, b4
    assert set(b1) <= set(b4) and max(b4) == 512, (b1, b4)
    from sglang_spyre_backend.model_wrapper import _BodyBuckets

    assert _BodyBuckets(b4, device=torch.device("cpu")).bucket(4 * 16) == 64
    assert _BodyBuckets(b1, device=torch.device("cpu")).bucket(4 * 16) == 512  # what B = 4 ran at before
