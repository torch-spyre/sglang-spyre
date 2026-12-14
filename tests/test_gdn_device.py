"""Card-free: Spyre device forms of the GDN core (``gdn_device.py``) vs the fp32
host reference (``qwen3_5_gdn.py``).

Both modules are loaded by file path (no sglang, no torch_spyre). Everything
runs on CPU; fp32 device forms must match the host reference to fp32 noise.
"""

from __future__ import annotations

import importlib.util
import os
import pathlib
import sys

import pytest
import torch
import torch.nn.functional as F

_PKG = pathlib.Path(__file__).resolve().parents[1] / "sglang_spyre_backend"


def _load(name):
    spec = importlib.util.spec_from_file_location(f"_{name}_under_test", _PKG / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


gdn = _load("qwen3_5_gdn")
dev = _load("gdn_device")

torch.set_num_threads(int(os.environ.get("GDN_TEST_THREADS", "8")))


def _close(a, b, tol):
    assert a.shape == b.shape, (a.shape, b.shape)
    err = (a.float() - b.float()).abs().max().item()
    scale = max(b.float().abs().max().item(), 1.0)
    assert err <= tol * scale, f"max abs err {err:.3e} (ref max {scale:.3e})"


class _Layer:
    """Random per-rank GDN layer parameters + both state layouts."""

    def __init__(self, hk, hv, dk, dv, kconv=4, seed=0, act=torch.float16):
        g = torch.Generator().manual_seed(seed)
        self.hk, self.hv, self.dk, self.dv, self.kconv, self.act = hk, hv, dk, dv, kconv, act
        self.c = 2 * hk * dk + hv * dv
        self.conv_w = torch.randn(self.c, 1, kconv, generator=g) * 0.4
        self.A_log = torch.empty(hv).uniform_(0.01, 3.0, generator=g).log()
        self.dt_bias = torch.randn(hv, generator=g) * 0.5
        self.norm_w = 1.0 + 0.2 * torch.randn(dv, generator=g)
        self.consts = gdn.prepare_gdn_conv_constants(self.conv_w, dtype=torch.float32)
        self.params = dev.prepare_device_params(
            conv_weight=self.conv_w, A_log=self.A_log, dt_bias=self.dt_bias,
            norm_weight=self.norm_w, norm_eps=1e-6, num_k_heads=hk, num_v_heads=hv,
            head_k_dim=dk, head_v_dim=dv,
        )
        self.g = g

    def inputs(self, batch, steps, scale=1.0):
        w = 2 * self.hk * self.dk + 2 * self.hv * self.dv
        qkvz = (torch.randn(batch, steps, w, generator=self.g) * scale).to(self.act)
        ba = (torch.randn(batch, steps, 2 * self.hv, generator=self.g) * 1.5).to(self.act)
        return qkvz, ba

    def host(self, qkvz, ba, conv_state, ssm_state, **kw):
        return gdn.gdn_layer_forward(
            qkvz, ba, conv_state, ssm_state, conv_consts=self.consts, A_log=self.A_log,
            dt_bias=self.dt_bias, norm_weight=self.norm_w, norm_eps=1e-6,
            num_k_heads=self.hk, num_v_heads=self.hv, head_k_dim=self.dk, head_v_dim=self.dv,
            recurrence="loop", **kw,
        )

    def pad_ba(self, ba):
        width, off = dev.ba_layout(self.hv)
        out = ba.new_zeros((*ba.shape[:-1], width))
        out[..., : self.hv] = ba[..., : self.hv]
        out[..., off : off + self.hv] = ba[..., self.hv :]
        return out


def test_ba_padding_and_gate_expansion_are_exact():
    hv, hidden = 12, 40
    g = torch.Generator().manual_seed(0)
    w = torch.randn(2 * hv, hidden, generator=g)
    wp = dev.pad_ba_weight(w, hv)
    assert wp.shape == (64, hidden)
    x = torch.randn(3, hidden, generator=g)
    b, a = dev.unpad_ba(x @ wp.t(), hv)
    _close(torch.cat([b, a], -1), x @ w.t(), 0)
    assert dev.ba_layout(48) == (128, 64)  # TP1: 48 v-heads
    ba = (x @ wp.t()).half()
    e = dev.gate_expand_matrix(hv, 128, 128)
    ab = ba @ e
    b2, a2 = dev.unpad_ba(ba, hv)
    assert torch.equal(ab[:, : hv * 128].view(3, hv, 128), a2.unsqueeze(-1).expand(3, hv, 128))
    assert torch.equal(ab[:, hv * 128 :].view(3, hv, 128), b2.unsqueeze(-1).expand(3, hv, 128))


@pytest.mark.parametrize("hk,hv,dk,dv", [(1, 3, 16, 8), (4, 12, 128, 128)])
def test_decode_step_matches_host_reference(hk, hv, dk, dv):
    layer = _Layer(hk, hv, dk, dv, seed=hk)
    batch, steps = 2, 6
    qkvz, ba = layer.inputs(batch, steps)
    g = torch.Generator().manual_seed(9)
    conv0 = torch.randn(batch, layer.c, 3, generator=g).half()
    ssm0 = 0.2 * torch.randn(batch, hv, dv, dk, generator=g)
    conv_h, ssm_h = conv0.float(), ssm0.clone()
    conv_d, ssm_d = dev.conv_state_to_device(conv0), ssm0.clone()
    for t in range(steps):
        ref = layer.host(qkvz[:, t : t + 1].float(), ba[:, t : t + 1].float(), conv_h, ssm_h)
        conv_h, ssm_h = ref.conv_state, ref.ssm_state
        y, conv_d, ssm_d = dev.decode_step_from_params(
            qkvz[:, t], layer.pad_ba(ba[:, t]), conv_d, ssm_d, layer.params
        )
        assert y.dtype == torch.float16 and conv_d.dtype == torch.float16
        # host output is fp32 (fp32 inputs); the device rounds to the activation dtype
        _close(y.float(), ref.output[:, 0].half().float(), 2e-3)
        _close(ssm_d, ssm_h, 2e-6)
        assert torch.equal(dev.conv_state_from_device(conv_d).float(), conv_h)


def test_decode_steps_unrolled_give_verify_intermediates():
    layer = _Layer(1, 3, 16, 8, seed=4)
    qkvz, ba = layer.inputs(2, 5)
    conv0 = torch.zeros(2, 3, layer.c, dtype=torch.float16)
    ssm0 = torch.zeros(2, 3, 8, 16)
    y, convs, ssms = dev.gdn_decode_steps(qkvz, layer.pad_ba(ba), conv0, ssm0, layer.params)
    ref = layer.host(qkvz.float(), ba.float(), torch.zeros(2, layer.c, 3), ssm0,
                     return_intermediate_states=True)
    _close(y.float(), ref.output.half().float(), 2e-3)
    _close(ssms, ref.intermediate_ssm_states, 2e-6)
    assert torch.equal(dev.conv_state_from_device(convs).float(), ref.intermediate_conv_states)


def _rand_qkvgb(b, h, t, dk, dv, seed):
    g = torch.Generator().manual_seed(seed)
    q = F.normalize(torch.randn(b, t, h, dk, generator=g), dim=-1)
    k = F.normalize(torch.randn(b, t, h, dk, generator=g), dim=-1)
    v = torch.randn(b, t, h, dv, generator=g)
    lg = -F.softplus(torch.randn(b, t, h, generator=g)) * 0.5
    beta = torch.sigmoid(torch.randn(b, t, h, generator=g))
    s0 = 0.3 * torch.randn(b, h, dv, dk, generator=g)
    return q, k, v, lg, beta, s0


def test_nilpotent_inverse_is_exact():
    g = torch.Generator().manual_seed(1)
    for t in (1, 2, 5, 16, 64):
        a = (torch.randn(3, t, t, generator=g) * 0.3).tril(-1).double()
        rhs = torch.randn(3, t, 7, generator=g).double()
        ref = torch.linalg.solve_triangular(torch.eye(t, dtype=a.dtype) + a, rhs, upper=False,
                                            unitriangular=True)
        _close(dev.nilpotent_inverse_apply(a, rhs), ref, 1e-10)


def test_block_inverse_is_stable_where_power_series_overflows():
    """Correlated keys, beta ~ 1, decay ~ 1 (what real Qwen3.8 chunks look like):
    sum (-A)^n overflows in fp32, the recursive block inverse stays exact."""
    g = torch.Generator().manual_seed(2)
    t = 64
    base = F.normalize(torch.randn(1, 128, generator=g), dim=-1)
    k = F.normalize(base + 0.05 * torch.randn(t, 128, generator=g), dim=-1)
    a = (0.99 * k @ k.t()).tril(-1)[None]
    rhs = torch.randn(1, t, 8, generator=g)
    ref = torch.linalg.solve_triangular(
        (torch.eye(t) + a).double(), rhs.double(), upper=False, unitriangular=True
    )
    blk = dev.unit_lower_inverse(a) @ rhs
    _close(blk, ref, 1e-4)
    nil = dev.nilpotent_inverse_apply(a, rhs)
    assert not torch.isfinite(nil).all() or (nil - ref).abs().max() > 1.0


def test_block_inverse_odd_sizes():
    g = torch.Generator().manual_seed(3)
    for t in (1, 3, 16, 33, 64):
        a = (torch.randn(2, t, t, generator=g) * 0.5).tril(-1).double()
        ref = torch.linalg.inv(torch.eye(t, dtype=a.dtype) + a)
        _close(dev.unit_lower_inverse(a), ref, 1e-10)


@pytest.mark.parametrize("seq", [1, 7, 64, 150])
def test_prefill_device_matches_loop(seq):
    q, k, v, lg, beta, s0 = _rand_qkvgb(2, 4, seq, 32, 16, seed=seq)
    out_ref, st_ref = gdn.gdn_recurrence(q, k, v, lg, beta, s0)
    out, st = dev.gdn_prefill_device(q, k, v, lg, beta, s0)
    _close(out, out_ref, 2e-5)
    _close(st, st_ref, 2e-5)


def test_chunk_device_intermediate_states():
    q, k, v, lg, beta, s0 = _rand_qkvgb(1, 3, 9, 16, 8, seed=3)
    _, _, inter_ref = gdn.gdn_recurrence(q, k, v, lg, beta, s0, return_intermediate_states=True)
    tr = lambda x: x.transpose(1, 2)  # noqa: E731
    out, final, states = dev.gdn_chunk_device(
        tr(q), tr(k), tr(v), tr(lg.unsqueeze(-1)), tr(beta.unsqueeze(-1)), s0,
        dev.causal_mask(9), return_states=True,
    )
    _close(states.transpose(1, 2), inter_ref, 2e-5)
    _close(final, inter_ref[:, -1], 2e-5)


def test_tree_chunk_follows_ancestor_paths():
    """EAGLE tree in parent-first order: each node == sequential recurrence along
    its root path (the host backend's tree verify semantics)."""
    parents = [-1, 0, 0, 1, 1, 2, 3, -1]
    t = len(parents)
    q, k, v, lg, beta, s0 = _rand_qkvgb(2, 3, t, 16, 8, seed=7)
    tr = lambda x: x.transpose(1, 2)  # noqa: E731
    out, _, states = dev.gdn_chunk_device(
        tr(q), tr(k), tr(v), tr(lg.unsqueeze(-1)), tr(beta.unsqueeze(-1)), s0,
        dev.ancestor_mask(parents), return_states=True, final_row=None,
    )
    for node in range(t):
        path, j = [], node
        while j >= 0:
            path.append(j)
            j = parents[j]
        idx = torch.tensor(path[::-1])
        o_ref, s_ref = gdn.gdn_recurrence(q[:, idx], k[:, idx], v[:, idx], lg[:, idx], beta[:, idx], s0)
        _close(out[:, :, node], o_ref[:, -1], 2e-5)
        _close(states[:, :, node], s_ref, 2e-5)


def test_round_dl16():
    x = torch.tensor([1.0, 1.0 + 2**-9, 1.0 + 2**-10, 1.0 + 3 * 2**-10, -3.14159, 0.0])
    r = dev.round_dl16(x)
    assert r[0] == 1.0 and r[1] == 1.0 + 2**-9
    assert r[2] == 1.0  # tie to even
    assert r[3] == 1.0 + 2 * 2**-9  # tie to even (odd lsb rounds up)
    assert abs(r[4].item() + 3.14159) < 2**-8 * 4


def test_decode_graph_traces_fullgraph_and_store_round_trips():
    """Dynamo traces the module-level (fp16-boundary, hi/lo) decode graph in one
    piece, and DeviceGDNStates uploads / writes back pool slots in SGLang's layouts."""
    layer = _Layer(1, 3, 16, 8, seed=6)
    qkvz, ba = layer.inputs(1, 3)
    p = layer.params
    conv_pool = torch.randn(4, layer.c, 3).half().float()
    ssm_pool = torch.randn(4, 3, 8, 16)
    store = dev.DeviceGDNStates("cpu")
    conv_h, ssm_h = conv_pool[2:3].clone(), ssm_pool[2:3].clone()
    for t in range(3):
        y = store.decode(0, p, 2, qkvz[:, t], layer.pad_ba(ba[:, t]), conv_pool, ssm_pool)
        ref = layer.host(qkvz[:, t : t + 1].float(), ba[:, t : t + 1].float(), conv_h, ssm_h)
        conv_h, ssm_h = ref.conv_state, ref.ssm_state
        _close(y.float(), ref.output[:, 0].half().float(), 2e-3)
    args = (qkvz[:, 0], layer.pad_ba(ba[:, 0]), dev.conv_state_to_device(conv_pool[2:3]).half(),
            *dev.split_hilo(ssm_pool[2:3]), *dev.hilo_params(p), p.num_k_heads, p.num_v_heads,
            p.head_k_dim, p.head_v_dim, p.norm_eps)
    compiled = torch.compile(dev._decode_graph, backend="eager", fullgraph=True, dynamic=False)
    assert all(torch.equal(a, b) for a, b in zip(compiled(*args), dev._decode_graph(*args)))
    assert store.uploads == 1
    store.to_host(0, [2], conv_pool, ssm_pool)
    assert not store.entries and store.downloads == 1
    _close(conv_pool[2:3], conv_h, 0)
    _close(ssm_pool[2:3], ssm_h, 2e-6)


def test_softplus_from_spyre_fp32_ops():
    x = torch.cat([torch.linspace(-60, 60, 4001), torch.tensor([19.9, 20.0, 20.1, 0.0, -1e-6])])
    _close(dev._softplus(x), F.softplus(x), 2e-7)


def test_refined_transcendentals_match_torch():
    x = torch.linspace(-40, 40, 8001)
    _close(dev._exp(torch.clamp(x, max=0)), torch.exp(torch.clamp(x, max=0)), 3e-7)
    _close(dev._sigmoid(x), torch.sigmoid(x), 3e-7)
    _close(dev._silu(x), F.silu(x), 3e-7)
    # one Newton step squares a low-precision exp's error (the card's exp: 4e-4)
    rough = torch.exp(x.clamp(-20, 0)) * (1 + 4e-4 * torch.sin(37 * x))
    refined = rough * (1 + (x.clamp(-20, 0) - torch.log(rough)))
    _close(refined, torch.exp(x.clamp(-20, 0)), 3e-7)


def test_exp_nonpos_is_accurate_near_one():
    x = -torch.cat([torch.logspace(-8, 0, 2000), torch.linspace(0, 40, 2000)])
    e = dev._exp_nonpos(x).double()
    ref = torch.exp(x.double())
    near = x > -0.5  # within ~1 fp32 ulp of the true value (unbiased near 1)
    assert (e - ref)[near].abs().max() < 1.2e-7
    mid = (x <= -0.5) & (x >= -20)
    assert ((e - ref)[mid].abs() / ref[mid]).max() < 3e-7
    assert (e - ref)[x < -20].abs().max() < 2.1e-9  # clamped: exp(-20) stands in


def test_tree_node_graph_matches_host_tree():
    """DeviceGDNStates.tree_verify (the card's per-node graph) on an EAGLE tree ==
    the host recurrence along each root path; commit keeps the accepted node."""
    layer = _Layer(1, 3, 16, 8, seed=8)
    parents = [-1, 0, 0, 1, 1, 2, 4, 6]
    t = len(parents)
    qkvz, ba = layer.inputs(1, t)
    qkvz, ba = qkvz[0], layer.pad_ba(ba[0])  # [T, W]: the verify rows
    rows = torch.cat([qkvz, qkvz.new_zeros(8, qkvz.shape[1])])  # R = 16 (padding rows)
    ba_rows = torch.cat([ba, ba.new_zeros(8, ba.shape[1])])
    g = torch.Generator().manual_seed(3)
    conv_pool = torch.randn(3, layer.c, 3, generator=g).half()
    ssm_pool = 0.2 * torch.randn(3, 3, 8, 16, generator=g)
    store = dev.DeviceGDNStates("cpu")
    y = store.tree_verify(0, layer.params, 1, rows, ba_rows, parents, conv_pool, ssm_pool)
    assert y.shape == (16, 3 * 8) and y[t:].abs().max() == 0
    for node in range(t):
        path, j = [], node
        while j >= 0:
            path.append(j)
            j = parents[j]
        conv, ssm = conv_pool[1:2].float(), ssm_pool[1:2].clone()
        for r in reversed(path):
            ref = layer.host(qkvz[None, r : r + 1].float(),
                             torch.cat(dev.unpad_ba(ba[None, r : r + 1], 3), -1).float(), conv, ssm)
            conv, ssm = ref.conv_state, ref.ssm_state
        _close(y[node].float(), ref.output[0, 0].half().float(), 2e-3)
        c_d, hi, lo = store.pending[0][1][node]
        _close(dev.join_hilo(hi, lo), ssm, 2e-6)
        assert torch.equal(dev.conv_state_from_device(c_d).float(), conv)
    store.commit(1, 6)
    assert not store.pending
    store.to_host(0, [1], conv_pool, ssm_pool)
