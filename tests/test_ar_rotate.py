"""Card-free: SPYRE_AR_ROTATE moves each MLP all-reduce to the head of the next decoder block.

The tiny Qwen3.5 of test_qwen3_5_sglang runs at TP=1, where ``_reduce`` is the
identity, so it is replaced by a counting, non-trivial linear stand-in (a
deferred reduce that was dropped or applied twice would change the output).
Plain vs rotated decoder loops must then agree bit for bit, with the same
number of reductions.
"""

import sglang.srt.utils.common  # noqa: F401  isort: skip

from types import SimpleNamespace

import pytest
import torch

import test_qwen3_5_sglang as tq  # noqa: E402  (helpers: tiny config, pools, backends)
from sglang_spyre_backend import distributed as sd  # noqa: E402
from sglang_spyre_backend import qwen3_5  # noqa: E402


@pytest.fixture(scope="module", autouse=True)
def _installed():
    qwen3_5.install()
    yield


def _layers(n, capture=()):
    return [SimpleNamespace(_is_layer_to_capture=(i in capture)) for i in range(n)]


def test_plan_defers_all_but_last_and_pre_capture_layers():
    layers = _layers(6, capture=(3,))
    sig = sd.plan_ar_rotation(layers, tp_size=4)
    # layer 2 feeds capture layer 3 (the loop reads hidden + residual there); layer 5 feeds the final norm
    assert sig == (True, True, False, True, True, False)
    assert [getattr(l, sd.REDUCE_INPUT_ATTR) for l in layers] == [False, True, True, False, True, True]


def test_plan_is_a_no_op_at_tp1():
    layers = _layers(4)
    assert sd.plan_ar_rotation(layers, tp_size=1) == (False,) * 4
    assert not any(getattr(l, sd.REDUCE_INPUT_ATTR) for l in layers)


def test_changed_capture_layers_after_freeze_raise():
    model = SimpleNamespace()
    layers = _layers(4)
    sd.ensure_ar_rotation(model, layers, tp_size=2)
    sd.ensure_ar_rotation(model, layers, tp_size=2)  # unchanged: fine
    layers[2]._is_layer_to_capture = True
    with pytest.raises(RuntimeError, match="capture layers changed"):
        sd.ensure_ar_rotation(model, layers, tp_size=2)


def _run_tiny_lm(rotate, monkeypatch):
    from sglang.srt.layers.attention.hybrid_linear_attn_backend import HybridLinearAttnBackend
    from sglang.srt.model_executor.forward_context import ForwardContext, forward_context
    from sglang.srt.models.qwen3_5 import Qwen3_5ForCausalLM

    hf_cfg = tq._hf_config(num_layers=4, interval=2)
    hf_model = tq.hf.Qwen3_5ForCausalLM(hf_cfg).float().eval()
    tq._randomize(hf_model, seed=11)
    prompt, steps = 9, 3
    ids = torch.randint(0, 96, (prompt + steps,), generator=torch.Generator().manual_seed(12))
    calls = [0]

    def fake_reduce(x):  # stands in for the TP all-reduce: linear, not the identity
        calls[0] += 1
        return x * 0.75

    monkeypatch.setattr(qwen3_5, "_reduce", fake_reduce)
    monkeypatch.setenv(sd.AR_ROTATE_ENV, "1" if rotate else "0")
    with tq.sglang_rank(1, 0) as server:
        from sglang.srt.runtime_context import get_parallel

        get_parallel().override_permanently(
            pp_group=SimpleNamespace(world_size=1, rank_in_group=0, is_first_rank=True, is_last_rank=True)
        )
        cfg = tq._sgl_config(num_layers=4, interval=2)
        with tq._host_device_module():
            model = Qwen3_5ForCausalLM(cfg).float().eval()
        weights = [(k[len("model."):], v.detach().clone()) for k, v in hf_model.state_dict().items()
                   if k.startswith("model.")]
        model.load_weights(weights)
        qwen3_5.post_load(model)
        body = model  # Qwen3_5ForCausalLM.forward is spyre_text_model_forward: the decoder loop lives here
        if rotate:  # TP=1 here: force the TP>1 plan before the first forward (the forward then keeps it)
            sd.ensure_ar_rotation(body, body.layers[body.start_layer : body.end_layer], tp_size=2)
            assert body._spyre_ar_rotation[1] == (True, True, True, False)
        pool = tq._make_pool(cfg)
        pool.req_index_to_mamba_index_mapping[torch.tensor([1])] = torch.tensor([2]).to(
            pool.req_index_to_mamba_index_mapping.dtype
        )
        linear = tq._make_backend(pool, server)
        full = tq._HostFullAttnBackend(pool)
        hybrid = HybridLinearAttnBackend(full, linear, list(cfg.full_attention_layer_ids))
        outs = []
        with torch.no_grad(), forward_context(ForwardContext(attn_backend=hybrid)):
            fb = tq._batch(tq.ForwardMode.EXTEND, [1], lens=[prompt], prefix=[0])
            fb.positions = torch.arange(prompt)
            hybrid.init_forward_metadata(fb)
            outs.append(model(ids[:prompt], fb.positions, fb))
            for t in range(prompt, prompt + steps):
                fb = tq._batch(tq.ForwardMode.DECODE, [1])
                fb.positions = torch.tensor([t])
                hybrid.init_forward_metadata(fb)
                outs.append(model(ids[t : t + 1], fb.positions, fb))
    return torch.cat(outs), calls[0]


def test_rotated_decoder_loop_is_bit_identical(monkeypatch):
    with monkeypatch.context() as m:
        plain, n_plain = _run_tiny_lm(False, m)
    with monkeypatch.context() as m:
        rot, n_rot = _run_tiny_lm(True, m)
    assert n_plain == n_rot == 2 * 4 * 4  # 2 reductions x 4 layers x 4 forwards: moved, never dropped or doubled
    assert torch.equal(plain, rot)
