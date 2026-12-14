"""Card-free: the traced KV write (graph_diff #1, ``SPYRE_TRACED_KV``) is equivalent to the eager opaque op.

spyre-inference's ``Attention.forward`` split (``v1/attention/attn_layer.py``), ported as
``opaque._traced_kv_attention`` + ``SpyreAttentionBackend.prepare_traced_layers`` / ``_publish_slots`` /
``_forward_core``: the KV write, the query staging copy and the output read sit in the block graph and only the
attention core is opaque. Every run here goes through a real in-process sglang ``Scheduler`` on the Spyre paged
attention backend's host code (``eagle_harness_cpu.host_spyre_kernels``) and compares ``SPYRE_TRACED_KV=0`` with
``=1``:

1. a tiny Granite (plain decoder) and the tiny Qwen3.5 target (GDN + gated full attention): prefill + decode
   greedy tokens are identical, and the traced path really ran (``_forward_core`` calls, no target
   ``_forward_impl`` calls);
2. the Granite blocks compiled (dynamo, ``fullgraph``): one graph per block with the per-head ``index_copy_``
   KV write and exactly one ``unified_attention_with_output`` node, same tokens as eager;
3. EAGLE-4 ``mode: static`` (TARGET_VERIFY width 16, tree KV moves, the draft extend) and ``mode: serve`` live
   (widths 1 / 8 / 16) with the traced write on are lossless against the traced-off target greedy.

Card safety: eagle_harness_cpu blocks ``torch_spyre._C.start_runtime``; nothing asks for ``device="spyre"``.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import eagle_harness_cpu as cpu  # noqa: E402  (sglang first, card guard)

from contextlib import contextmanager  # noqa: E402
from unittest.mock import patch  # noqa: E402

import pytest  # noqa: E402
import torch  # noqa: E402

NEW_TOKENS = 40


def write_granite(path: str, seed: int = 21) -> str:
    """A tiny random GraniteForCausalLM (head_dim 64: whole sticks) with non-trivial Granite multipliers."""
    from transformers import GraniteConfig, GraniteForCausalLM

    config = GraniteConfig(
        vocab_size=cpu.VOCAB,
        hidden_size=256,
        intermediate_size=256,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=cpu.CTX,
        rms_norm_eps=1e-6,
        embedding_multiplier=2.0,
        residual_multiplier=0.5,
        logits_scaling=4.0,
        attention_multiplier=0.125,
        tie_word_embeddings=False,
        bos_token_id=1,
        eos_token_id=2,
        torch_dtype="float32",
    )
    model = GraniteForCausalLM(config).float()
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for name, p in model.named_parameters():
            if "norm" in name:
                p.copy_(1.0 + 0.1 * torch.randn(p.shape, generator=g))
            else:
                p.copy_(torch.randn(p.shape, generator=g) / max(p.shape[-1], 1) ** 0.5)
    model.save_pretrained(path, safe_serialization=True)
    return path


@contextmanager
def traced(on: bool):
    """``SPYRE_TRACED_KV`` for the backends built inside, plus call counters of the two attention paths."""
    from sglang_spyre_backend import attention as spyre_attn

    calls = {"core": 0, "eager": 0}
    core, eager = spyre_attn.SpyreAttentionBackend._forward_core, spyre_attn.SpyreAttentionBackend._forward_impl

    def count_core(self, *a, **k):
        calls["core"] += 1
        return core(self, *a, **k)

    def count_eager(self, *a, **k):
        if not getattr(self.model_runner, "is_draft_worker", False):
            calls["eager"] += 1
        return eager(self, *a, **k)

    old = os.environ.get("SPYRE_TRACED_KV")
    os.environ["SPYRE_TRACED_KV"] = "1" if on else "0"
    try:
        with (
            patch.object(spyre_attn.SpyreAttentionBackend, "_forward_core", count_core),
            patch.object(spyre_attn.SpyreAttentionBackend, "_forward_impl", count_eager),
        ):
            yield calls
    finally:
        if old is None:
            os.environ.pop("SPYRE_TRACED_KV", None)
        else:
            os.environ["SPYRE_TRACED_KV"] = old


@pytest.fixture(scope="module")
def setup(tmp_path_factory):
    root = tmp_path_factory.mktemp("traced-kv")
    cpu.load_plugins()
    prompt = torch.randint(3, cpu.VOCAB, (37,), generator=torch.Generator().manual_seed(5)).tolist()
    yield dict(
        root=root,
        granite=write_granite(str(root / "granite")),
        qwen=cpu.write_target(str(root / "qwen")),
        draft=cpu.write_draft(str(root / "draft")),
        prompt=prompt,
    )
    cpu.teardown_scheduler()


def _greedy(model_path, prompt, new_tokens, *, on: bool, compile_blocks=None, **kw):
    with cpu.host_spyre_kernels(), torch.no_grad(), traced(on) as calls:
        sched = cpu.build_scheduler(cpu.server_args(model_path, None, **kw))
        if compile_blocks is not None:
            compile_blocks(sched.tp_worker.model_runner.model)
        out = cpu.generate(sched, prompt, new_tokens)
    return out, calls


@pytest.mark.parametrize("model", ["granite", "qwen"])
def test_traced_kv_matches_eager_prefill_and_decode(setup, model):
    ref, off = _greedy(setup[model], setup["prompt"], NEW_TOKENS, on=False)
    out, on = _greedy(setup[model], setup["prompt"], NEW_TOKENS, on=True)
    assert off["core"] == 0 and off["eager"] > 0
    assert on["core"] > 0 and on["eager"] == 0, on
    assert out == ref


def test_traced_kv_chunked_prefill_matches_eager(setup):
    """A prompt longer than the chunk: the first chunk runs at its token count (above the largest body bucket),
    the continuation at the prefill bucket, then decode at bucket 1."""
    prompt = torch.randint(3, cpu.VOCAB, (300,), generator=torch.Generator().manual_seed(7)).tolist()
    ref, _ = _greedy(setup["granite"], prompt, 8, on=False, chunked_prefill_size=128)
    out, on = _greedy(setup["granite"], prompt, 8, on=True, chunked_prefill_size=128)
    assert on["core"] > 0 and on["eager"] == 0
    assert out == ref


@pytest.mark.parametrize(
    "backend_name",
    [
        "inductor",
        pytest.param(
            "aot_eager",
            marks=pytest.mark.xfail(
                strict=True, reason="no re-inplacing: the KV write lands in the epilogue, after the opaque core"
            ),
        ),
    ],
)
def test_traced_kv_compiles_into_the_block_graph(setup, backend_name):
    """The Granite decoder blocks under dynamo (the per-block compile's ``fullgraph=False``, here required to
    produce one graph): the write and the staging copy are traced, the core is the only opaque node.

    inductor is what the card runs: it re-inplaces the ``index_copy_`` into the page view (a graph input) before
    the opaque core, which reads the pages through the backend and is ordered after the write by
    ``kv_cache_dummy_dep``. aot_eager does not re-inplace; it keeps the functional copy and writes the input
    back in the graph epilogue, after the core."""
    graphs = []

    def backend(gm, example_inputs):
        graphs.append(gm)
        if backend_name == "inductor":
            from torch._inductor.compile_fx import compile_fx

            return compile_fx(gm, example_inputs)
        from torch._dynamo.backends.debugging import aot_eager

        return aot_eager(gm, example_inputs)

    def compile_blocks(model):
        for layer in model.model.layers:
            layer.compile(backend=backend, fullgraph=True, dynamic=False)

    ref, _ = _greedy(setup["granite"], setup["prompt"], 12, on=False)
    torch._dynamo.reset()
    with patch("torch.accelerator.is_available", return_value=False):
        out, on = _greedy(setup["granite"], setup["prompt"], 12, on=True, compile_blocks=compile_blocks)
    torch._dynamo.reset()
    assert out == ref
    assert on["core"] > 0 and on["eager"] == 0
    assert graphs, "no block was compiled"
    core_ops = (
        torch.ops.sglang_spyre.unified_attention_with_output,
        torch.ops.sglang_spyre.unified_attention_with_output.default,
    )
    old_ops = (torch.ops.sglang_spyre.unified_attention, torch.ops.sglang_spyre.unified_attention.default)
    for gm in graphs:
        nodes = [n for n in gm.graph.nodes if n.op in ("call_function", "call_method")]
        targets = [n.target for n in nodes]
        assert sum(t in core_ops for t in targets) == 1
        assert not any(t in old_ops for t in targets)
        writes = [t for t in targets if t in ("index_copy_", torch.Tensor.index_copy_) or "index_copy" in str(t)]
        assert len(writes) == 2 * 2, targets  # K and V, one per KV head (torch-spyre#3851)


def _spec(setup, harness_config, confidence, tag, new_tokens, reference):
    log = str(setup["root"] / f"{tag}.rounds.jsonl")
    os.environ["SPYRE_EAGLE_ROUND_LOG"] = log
    full = setup["prompt"] + reference
    try:
        with (
            cpu.host_spyre_kernels(),
            torch.no_grad(),
            traced(True) as calls,
            cpu.oracle_draft(full, confidence),
            cpu.kv_move_spy() as moved,
        ):
            sched = cpu.build_scheduler(
                cpu.server_args(setup["qwen"], setup["draft"], harness_config=harness_config)
            )
            out = cpu.generate(sched, setup["prompt"], new_tokens)
    finally:
        os.environ.pop("SPYRE_EAGLE_ROUND_LOG", None)
    return out, cpu.read_rounds(log), moved[0], calls


@pytest.fixture(scope="module")
def qwen_reference(setup):
    ref, _ = _greedy(setup["qwen"], setup["prompt"], 200, on=False)
    return ref


def test_eagle_static_verify_and_kv_move_lossless_with_traced_kv(setup, qwen_reference):
    out, rounds, moved, calls = _spec(setup, {"mode": "static"}, lambda _r: 0.9, "static", 64, qwen_reference)
    assert len(out) >= 64 and out == qwen_reference[: len(out)]
    assert {r["width"] for r in rounds} == {16}
    assert moved > 0, "no tree accept moved KV off the leftmost path"
    assert calls["core"] > 0 and calls["eager"] == 0, calls


def test_eagle_serve_every_width_lossless_with_traced_kv(setup, qwen_reference):
    pattern = [0.001] * 6 + [0.6] * 5 + [0.97] * 3
    cache = str(setup["root"] / "live-cache")
    out, rounds, _, calls = _spec(
        setup, {"mode": "serve", "cost_cache": cache}, lambda r: pattern[r % len(pattern)], "serve", 160,
        qwen_reference,
    )
    assert len(out) >= 160 and out == qwen_reference[: len(out)]
    assert {1, 8, 16} <= {r["width"] for r in rounds}
    assert calls["core"] > 0 and calls["eager"] == 0, calls
