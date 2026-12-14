"""Card-free: the Qwen3 plain decoder (sglang_spyre_backend.qwen3_dense) on a tiny random Qwen3 target through the
sglang Scheduler on the Spyre paged attention backend's host code.

1. Greedy tokens and top-2 logprobs equal SGLang's own layer_boundary forwards (SPYRE_QWEN3_PLAIN_DECODER=0).
2. Every decoder layer traces as ONE graph: each layer compiled with ``fullgraph=True`` (any graph break raises)
   serves the same tokens; the counting backend sees one graph per layer and token bucket.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import eagle_harness_cpu as cpu  # noqa: E402  (sglang first, card guard)

import tempfile  # noqa: E402
from unittest.mock import patch  # noqa: E402

import pytest  # noqa: E402
import torch  # noqa: E402

import test_xpress_worker_e2e as tx  # noqa: E402

PROMPT = tx.PROMPT
NEW = 24


@pytest.fixture(scope="module")
def target():
    return tx.write_target(os.path.join(tempfile.mkdtemp(prefix="qwen3-plain-"), "target"))


def _run(target, plain: bool, compile_layers=None, logits=None):
    from sglang_spyre_backend import qwen3_dense
    from sglang.srt.models import qwen3 as qmod

    cpu.load_plugins()
    fwd_layer = qwen3_dense.layer_forward if plain else qmod.Qwen3DecoderLayer._sglang_forward
    fwd_model = qwen3_dense.model_forward if plain else qmod.Qwen3Model._sglang_forward
    with cpu.host_spyre_kernels(), patch.object(qmod.Qwen3DecoderLayer, "forward", fwd_layer), \
            patch.object(qmod.Qwen3Model, "forward", fwd_model):
        sched = cpu.build_scheduler(cpu.server_args(target, None))
        model = sched.tp_worker.model_runner.model if hasattr(sched, "tp_worker") else sched.model_worker.model_runner.model
        if logits is not None:  # every forward's next-token logits (prefill last row, each decode row)
            model.logits_processor.register_forward_hook(
                lambda m, a, out: logits.append(out.next_token_logits.detach().float().clone()))
        if compile_layers is not None:
            for layer in model.model.layers:
                layer.compile(backend=compile_layers, fullgraph=True, dynamic=False)
        return cpu.generate(sched, PROMPT, NEW)


def test_plain_decoder_tokens_and_logits_equal_sglang_forward(target):
    a, b = [], []
    assert _run(target, plain=True, logits=a) == _run(target, plain=False, logits=b)
    assert len(a) == len(b) > 0
    for x, y in zip(a, b):  # same math, same op order: fp32 logits equal to rounding
        torch.testing.assert_close(x, y, rtol=1e-5, atol=1e-5)
        lx, ly = torch.log_softmax(x, -1).topk(2, -1), torch.log_softmax(y, -1).topk(2, -1)
        assert torch.equal(lx.indices, ly.indices)


class _Count:
    def __init__(self):
        self.graphs = 0

    def __call__(self, gm, example_inputs):
        self.graphs += 1
        return gm.forward


def test_each_layer_is_one_graph(target):
    want = _run(target, plain=False)
    counter = _Count()
    with patch("torch.accelerator.is_available", return_value=False):
        got = _run(target, plain=True, compile_layers=counter)  # fullgraph=True: a graph break raises
    assert got == want
    assert counter.graphs > 0
