"""Card-free: SPYRE_GDN_PREFILL_DEVICE, the GDN prefill on the card, against the fp32 host recurrence (the path prefill
takes today). Both forms: ``node`` (DeviceGDNStates.prefill_chain, agent-dyn's chain of the node graph) and ``chunk``
(speed_pusher's DeviceGDNStates.prefill_chunks, K tokens per _prefill_chunk_graph launch, K = 1 / 4 / 16 / 32).

1. Small shapes: one request's prefill, unseeded and as two chunked-prefill pieces (seeded continuation), padding
   rows: y per row and the final (conv, ssm) state equal the host recurrence (conv exact, ssm within the hi/lo
   split, y at the fp16 output rounding); padding rows stay zero.
2. Qwen3.8-27B TP4 rank shapes (HK 4, HV 12, Dk = Dv 128, conv 4), T = 69 / 192 in the 256-row prefill bucket, fp16
   inputs as the card gets them: the DL16-aware gate (LEARNINGS: max(4*host16, 2*DL16-emulation, 5e-3) for y)
   plus the final-state gate, and the decode steps after the prefill continue from the device state equal to the
   host's.
"""

from __future__ import annotations

import pytest
import torch

import test_gdn_device as t  # its module-path loaders and the random-layer helper

dev, gdn, _Layer = t.dev, t.gdn, t._Layer


def _rel(a, b):
    return float((a.float() - b.float()).norm() / b.float().norm().clamp_min(1e-30))


def _host_prefill(layer, qkvz, ba_unpadded, conv, ssm):
    ref = layer.host(qkvz[None].float(), ba_unpadded[None].float(), conv, ssm)
    return ref.output[0], ref.conv_state, ref.ssm_state


FORMS = [("node", None), ("chunk", 16), ("chunk", 4), ("chunk", 1), ("chunk", 32)]


def _run(layer, T, R, chunks, slot=1, seed=5, form=("node", None), monkeypatch=None):
    if form[1] is not None:
        monkeypatch.setenv("SPYRE_GDN_PREFILL_K", str(form[1]))
    qkvz, ba = layer.inputs(1, T)
    qkvz, ba = qkvz[0], ba[0]
    bap = layer.pad_ba(ba)
    g = torch.Generator().manual_seed(seed)
    conv_pool = torch.randn(3, layer.c, 3, generator=g).half()  # stale slot contents: must be ignored when unseeded
    ssm_pool = 0.2 * torch.randn(3, layer.hv, layer.dv, layer.dk, generator=g)
    store = dev.DeviceGDNStates("cpu")
    ys, off = [], 0
    for n in chunks:
        rows = torch.zeros(R, qkvz.shape[1], dtype=qkvz.dtype)
        rows[:n] = qkvz[off : off + n]
        ba_rows = torch.zeros(R, bap.shape[1], dtype=bap.dtype)
        ba_rows[:n] = bap[off : off + n]
        fn = store.prefill_chain if form[0] == "node" else store.prefill_chunks
        y = fn(0, layer.params, slot, rows, ba_rows, 0, n, off > 0, conv_pool, ssm_pool)
        assert y.shape[0] == R and (R == n or y[n:].abs().max() == 0)
        ys.append(y[:n])
        off += n
    zc = torch.zeros(1, layer.c, 3)
    zs = torch.zeros(1, layer.hv, layer.dv, layer.dk)
    out, conv, ssm = _host_prefill(layer, qkvz, ba, zc, zs)
    c_d, hi, lo = store.entries[(0, slot)]
    return torch.cat(ys), out, dev.conv_state_from_device(c_d).float(), conv, dev.join_hilo(hi, lo), ssm, store, \
        conv_pool, ssm_pool


@pytest.mark.parametrize("form", FORMS)
@pytest.mark.parametrize("T,R,chunks", [(12, 16, [12]), (16, 16, [16]), (21, 32, [13, 8]), (40, 64, [40]),
                                        (2, 16, [2]), (37, 64, [1, 2, 34])])
def test_prefill_matches_host(T, R, chunks, form, monkeypatch):
    layer = _Layer(1, 3, 16, 8, seed=11)
    y, ref_y, conv, ref_conv, ssm, ref_ssm, *_ = _run(layer, T, R, chunks, form=form, monkeypatch=monkeypatch)
    t._close(y.float(), ref_y.half().float(), 2e-3)
    assert torch.equal(conv, ref_conv)
    t._close(ssm, ref_ssm, 2e-6)


@pytest.mark.parametrize("form", [("node", None), ("chunk", 16), ("chunk", 32)])
@pytest.mark.parametrize("T", [69, 192])
def test_qwen38_rank_shapes_dl16_gate(T, form, monkeypatch):
    layer = _Layer(4, 12, 128, 128, seed=3)
    y, ref_y, conv, ref_conv, ssm, ref_ssm, store, conv_pool, ssm_pool = _run(layer, T, 256, [T], form=form,
                                                                              monkeypatch=monkeypatch)
    y_rel, s_rel = _rel(y, ref_y), _rel(ssm, ref_ssm)
    # DL16 emulation of the host output (the card stores y as DLFloat16): the gate's 2*DL16 term
    dl16 = _rel(dev.round_dl16(ref_y.float()), ref_y)
    gate = max(2 * dl16, 5e-3)
    print(f"{form} T={T}: y rel {y_rel:.2e} (gate {gate:.2e}, DL16 emu {dl16:.2e}), state rel {s_rel:.2e}")
    assert y_rel <= gate
    assert s_rel <= 1e-5
    assert torch.equal(conv, ref_conv)
    # the following tokens: 4 decode steps from the resident device state == the host from its own state
    qkvz, ba = layer.inputs(1, 4)
    hc, hs = ref_conv.clone(), ref_ssm.clone()
    for j in range(4):
        row = torch.zeros(8, qkvz.shape[2], dtype=qkvz.dtype)
        row[0] = qkvz[0, j]
        brow = torch.zeros(8, dev.ba_layout(12)[0], dtype=qkvz.dtype)
        brow[0] = layer.pad_ba(ba[0, j : j + 1])[0]
        yd = store.decode(0, layer.params, 1, row, brow, conv_pool, ssm_pool)
        ref = layer.host(qkvz[:, j : j + 1].float(), ba[:, j : j + 1].float(), hc, hs)
        hc, hs = ref.conv_state, ref.ssm_state
        assert _rel(yd[0], ref.output[0, 0]) <= gate
    c_d, hi, lo = store.entries[(0, 1)]
    assert _rel(dev.join_hilo(hi, lo), hs) <= 1e-5
