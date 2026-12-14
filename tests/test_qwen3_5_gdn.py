"""Card-free: Qwen3.5 Gated DeltaNet math vs the HuggingFace torch fallback.

Imports only torch, transformers and ``sglang_spyre_backend/qwen3_5_gdn.py``
(loaded by file path, so neither the package ``__init__`` nor sglang is
imported). Everything runs on CPU in fp32.
"""

from __future__ import annotations

import importlib.util
import os
import pathlib
import sys
import time

import pytest
import torch
import torch.nn.functional as F

_MOD_PATH = pathlib.Path(__file__).resolve().parents[1] / "sglang_spyre_backend" / "qwen3_5_gdn.py"
_spec = importlib.util.spec_from_file_location("_qwen3_5_gdn_under_test", _MOD_PATH)
gdn = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = gdn  # dataclasses resolve annotations via sys.modules
_spec.loader.exec_module(gdn)

# Stay polite to whatever else runs on the host.
torch.set_num_threads(int(os.environ.get("GDN_TEST_THREADS", "8")))

transformers = pytest.importorskip("transformers")
from transformers import DynamicCache  # noqa: E402
from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig  # noqa: E402
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5GatedDeltaNet  # noqa: E402

# Same head ratio as Qwen3.8-27B (16 k-heads / 48 v-heads), scaled down, so
# tp=4 gives 1 k-head and 3 v-heads per rank (real TP4: 4 and 12).
HK, HV, DK, DV, HIDDEN, KCONV = 4, 12, 16, 8, 32, 4


def _config():
    return Qwen3_5TextConfig(
        hidden_size=HIDDEN,
        intermediate_size=64,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=16,
        linear_num_key_heads=HK,
        linear_num_value_heads=HV,
        linear_key_head_dim=DK,
        linear_value_head_dim=DV,
        linear_conv_kernel_dim=KCONV,
        layer_types=["linear_attention"],
        rms_norm_eps=1e-6,
        hidden_act="silu",
        vocab_size=128,
    )


def _hf_module(seed=0):
    torch.manual_seed(seed)
    cfg = _config()
    mod = Qwen3_5GatedDeltaNet(cfg, layer_idx=0).float().eval()
    with torch.no_grad():
        for p in mod.parameters():
            p.normal_(0.0, 0.3)
        mod.A_log.copy_(torch.empty(HV).uniform_(0.01, 2.0).log())
        mod.dt_bias.normal_(0.0, 0.5)
        mod.norm.weight.copy_(1.0 + 0.2 * torch.randn(DV))
    return cfg, mod


def _hf_weights(mod):
    return dict(
        in_proj_qkv=mod.in_proj_qkv.weight.detach(),
        in_proj_z=mod.in_proj_z.weight.detach(),
        in_proj_b=mod.in_proj_b.weight.detach(),
        in_proj_a=mod.in_proj_a.weight.detach(),
        conv_weight=mod.conv1d.weight.detach(),  # [C, 1, K]
        A_log=mod.A_log.detach(),
        dt_bias=mod.dt_bias.detach(),
        out_proj=mod.out_proj.weight.detach(),
    )


class _Rank:
    """One TP rank of the GDN layer, driven by our module."""

    def __init__(self, mod, tp_size, tp_rank, batch):
        w = gdn.shard_gdn_weights(
            **_hf_weights(mod), num_k_heads=HK, num_v_heads=HV, head_k_dim=DK,
            head_v_dim=DV, tp_size=tp_size, tp_rank=tp_rank,
        )
        self.w = w
        self.consts = gdn.prepare_gdn_conv_constants(w["conv_weight"])
        c_local = w["conv_weight"].shape[0]
        self.conv_state = torch.zeros(batch, c_local, KCONV - 1)
        self.ssm_state = torch.zeros(batch, w["num_v_heads"], DV, DK)
        self.norm_weight = mod.norm.weight.detach()
        self.eps = mod.norm.variance_epsilon

    def step(self, h, recurrence="auto", out_proj=True, **kw):
        qkvz = h @ self.w["in_proj_qkvz"].t()
        ba = h @ self.w["in_proj_ba"].t()
        res = gdn.gdn_layer_forward(
            qkvz, ba, self.conv_state, self.ssm_state,
            conv_consts=self.consts, A_log=self.w["A_log"], dt_bias=self.w["dt_bias"],
            norm_weight=self.norm_weight, norm_eps=self.eps,
            num_k_heads=self.w["num_k_heads"], num_v_heads=self.w["num_v_heads"],
            head_k_dim=DK, head_v_dim=DV, recurrence=recurrence,
            out_proj_weight=self.w["out_proj"] if out_proj else None, **kw,
        )
        self.conv_state, self.ssm_state = res.conv_state, res.ssm_state
        return res


def _close(a, b, tol=2e-5):
    assert a.shape == b.shape, (a.shape, b.shape)
    err = (a - b).abs().max().item()
    scale = max(b.abs().max().item(), 1.0)
    assert err <= tol * scale, f"max abs err {err:.3e} (ref max {scale:.3e})"


@pytest.mark.parametrize("prefill_len", [2, 37, 70])
@pytest.mark.parametrize("recurrence", ["loop", "chunked"])
def test_layer_matches_hf_prefill_then_decode(prefill_len, recurrence):
    cfg, mod = _hf_module()
    batch, decode_steps = 2, 4
    torch.manual_seed(1)
    h = torch.randn(batch, prefill_len + decode_steps, HIDDEN)

    cache = DynamicCache(config=cfg)
    with torch.no_grad():
        ref = [mod(h[:, :prefill_len], cache_params=cache)]
        for i in range(decode_steps):
            t = prefill_len + i
            ref.append(mod(h[:, t : t + 1], cache_params=cache))
        ref_full = mod(h)  # no cache: whole sequence at once
    ref = torch.cat(ref, dim=1)
    _close(ref, ref_full)

    rank = _Rank(mod, 1, 0, batch)
    with torch.no_grad():
        ours = [rank.step(h[:, :prefill_len], recurrence=recurrence).output]
        for i in range(decode_steps):
            t = prefill_len + i
            ours.append(rank.step(h[:, t : t + 1]).output)
    _close(torch.cat(ours, dim=1), ref)

    # States: HF conv cache keeps the last K inputs, SGLang K-1; HF ssm is
    # [B, HV, K, V], SGLang [B, HV, V, K].
    hf_layer = cache.layers[0]
    _close(rank.conv_state, hf_layer.conv_states[0][..., 1:])
    _close(rank.ssm_state, hf_layer.recurrent_states[0].transpose(-1, -2))


@pytest.mark.parametrize("tp_size", [2, 4])
def test_tp_sharded_partials_sum_to_unsharded(tp_size):
    cfg, mod = _hf_module(seed=3)
    batch, prefill_len, decode_steps = 2, 21, 3
    torch.manual_seed(4)
    h = torch.randn(batch, prefill_len + decode_steps, HIDDEN)
    with torch.no_grad():
        ref_hf = mod(h)
        full = _Rank(mod, 1, 0, batch)
        ranks = [_Rank(mod, tp_size, r, batch) for r in range(tp_size)]
        chunks = [(0, prefill_len)] + [(t, t + 1) for t in range(prefill_len, prefill_len + decode_steps)]
        for s, e in chunks:
            ref_pre = full.step(h[:, s:e], out_proj=False).output
            ref_out = ref_pre @ full.w["out_proj"].t()
            pre = [rk.step(h[:, s:e], out_proj=False).output for rk in ranks]
            # concatenated pre-out_proj activations == unsharded
            _close(torch.cat(pre, dim=-1), ref_pre)
            # summed row-parallel partials == unsharded (and == HF)
            partial = sum(p @ rk.w["out_proj"].t() for p, rk in zip(pre, ranks))
            _close(partial, ref_out)
            _close(partial, ref_hf[:, s:e])
        _close(torch.cat([rk.ssm_state for rk in ranks], dim=1), full.ssm_state)
        _close(torch.cat([rk.conv_state[:, : rk.w["num_k_heads"] * DK] for rk in ranks], dim=1),
               full.conv_state[:, : HK * DK])


def _random_recurrence_inputs(batch, seq_len, heads, dk, dv, seed=0):
    g = torch.Generator().manual_seed(seed)
    q = F.normalize(torch.randn(batch, seq_len, heads, dk, generator=g), dim=-1)
    k = F.normalize(torch.randn(batch, seq_len, heads, dk, generator=g), dim=-1)
    v = torch.randn(batch, seq_len, heads, dv, generator=g)
    logdecay = -F.softplus(torch.randn(batch, seq_len, heads, generator=g)) * 0.5
    beta = torch.sigmoid(torch.randn(batch, seq_len, heads, generator=g))
    state = 0.3 * torch.randn(batch, heads, dv, dk, generator=g)
    return q, k, v, logdecay, beta, state


@pytest.mark.parametrize("seq_len,chunk", [(1, 64), (7, 64), (64, 64), (150, 64), (45, 16)])
def test_chunked_matches_loop(seq_len, chunk):
    inputs = _random_recurrence_inputs(2, seq_len, 6, 16, 8, seed=seq_len)
    out_l, st_l, int_l = gdn.gdn_recurrence(*inputs, return_intermediate_states=True)
    out_c, st_c, int_c = gdn.gdn_chunked_prefill(*inputs, chunk_size=chunk, return_intermediate_states=True)
    _close(out_c, out_l, 1e-4)
    _close(st_c, st_l, 1e-4)
    _close(int_c, int_l, 1e-4)
    out_c2, st_c2 = gdn.gdn_chunked_prefill(*inputs, chunk_size=chunk)
    _close(out_c2, out_c, 1e-6)
    _close(st_c2, st_c, 1e-6)


def test_chunked_matches_hf_chunk_rule():
    from transformers.models.qwen3_5.modeling_qwen3_5 import torch_chunk_gated_delta_rule

    q, k, v, logdecay, beta, state = _random_recurrence_inputs(1, 100, 6, 16, 8, seed=9)
    out, st = gdn.gdn_chunked_prefill(q, k, v, logdecay, beta, state)
    ref_out, ref_st = torch_chunk_gated_delta_rule(
        q, k, v, g=logdecay, beta=beta, initial_state=state.transpose(-1, -2),
        output_final_state=True, use_qk_l2norm_in_kernel=False,
    )
    _close(out, ref_out, 1e-4)
    _close(st, ref_st.transpose(-1, -2), 1e-4)


@pytest.mark.parametrize("fn", ["loop", "chunked"])
def test_intermediate_states_support_rollback(fn):
    """intermediate[t] == state after the first t+1 tokens; resuming from it
    reproduces the rest of the sequence (speculative-verify rollback)."""
    q, k, v, logdecay, beta, state = _random_recurrence_inputs(2, 6, 4, 16, 8, seed=5)
    run = gdn.gdn_recurrence if fn == "loop" else (lambda *a, **kw: gdn.gdn_chunked_prefill(*a, chunk_size=4, **kw))
    out, final, inter = run(q, k, v, logdecay, beta, state, return_intermediate_states=True)
    assert inter.shape == (2, 6, 4, 8, 16)
    _close(inter[:, -1], final, 1e-5)
    for t in range(6):
        _, st_t = gdn.gdn_recurrence(q[:, : t + 1], k[:, : t + 1], v[:, : t + 1],
                                     logdecay[:, : t + 1], beta[:, : t + 1], state)
        _close(inter[:, t], st_t, 1e-5)
        if t < 5:
            rest, _ = gdn.gdn_recurrence(q[:, t + 1 :], k[:, t + 1 :], v[:, t + 1 :],
                                         logdecay[:, t + 1 :], beta[:, t + 1 :], inter[:, t])
            _close(rest, out[:, t + 1 :], 1e-5)


def test_conv_paths_match_reference_and_intermediate_windows():
    torch.manual_seed(7)
    batch, chans, seq_len = 3, 20, 9
    weight = torch.randn(chans, 1, KCONV)
    consts = gdn.prepare_gdn_conv_constants(weight)
    x = torch.randn(batch, seq_len, chans)
    state0 = torch.randn(batch, chans, KCONV - 1)

    ref = F.silu(F.conv1d(torch.cat([state0, x.transpose(1, 2)], -1), weight, groups=chans)).transpose(1, 2)
    out, new_state, windows = gdn.gdn_conv_prefill(x, state0, consts, return_intermediate_states=True)
    _close(out, ref, 1e-6)
    _close(new_state, torch.cat([state0, x.transpose(1, 2)], -1)[..., -(KCONV - 1) :], 0)

    # decode matmul form, token by token, equals prefill
    st = state0
    for t in range(seq_len):
        o, st = gdn.gdn_conv_decode(x[:, t], st, consts)
        _close(o, ref[:, t], 1e-6)
        _close(st, windows[:, t], 0)
    # short prefill (T < K-1) keeps old history in the state
    out2, st2 = gdn.gdn_conv_prefill(x[:, :2], state0, consts)
    _close(st2, torch.cat([state0, x[:, :2].transpose(1, 2)], -1)[..., -(KCONV - 1) :], 0)


def test_verify_intermediates_match_sequential_decode():
    """T>1 verify step with intermediates == running each token as decode."""
    cfg, mod = _hf_module(seed=11)
    batch = 2
    torch.manual_seed(12)
    h = torch.randn(batch, 13, HIDDEN)
    with torch.no_grad():
        a, b = _Rank(mod, 2, 1, batch), _Rank(mod, 2, 1, batch)
        a.step(h[:, :9]); b.step(h[:, :9])
        res = a.step(h[:, 9:], return_intermediate_states=True)
        for i, t in enumerate(range(9, 13)):
            o = b.step(h[:, t : t + 1])
            _close(res.output[:, i : i + 1], o.output)
            _close(res.intermediate_ssm_states[:, i], b.ssm_state)
            _close(res.intermediate_conv_states[:, i], b.conv_state)


def test_chunked_prefill_timing_t512():
    """Qwen3.8 TP4 per-rank shape: 12 v-heads, head dim 128, T=512."""
    inputs = _random_recurrence_inputs(1, 512, 12, 128, 128, seed=0)

    def best(fn, reps=3):
        times = []
        for _ in range(reps):
            t0 = time.perf_counter()
            res = fn()
            times.append(time.perf_counter() - t0)
        return min(times), res

    t_loop, (out_l, st_l) = best(lambda: gdn.gdn_recurrence(*inputs))
    t_chunk, (out_c, st_c) = best(lambda: gdn.gdn_chunked_prefill(*inputs))
    _close(out_c, out_l, 1e-4)
    _close(st_c, st_l, 1e-4)
    print(f"\n[gdn timing T=512 HV=12 D=128 threads={torch.get_num_threads()}] "
          f"loop {t_loop * 1e3:.1f} ms, chunked {t_chunk * 1e3:.1f} ms, "
          f"speedup {t_loop / t_chunk:.1f}x")
    assert t_chunk < t_loop
