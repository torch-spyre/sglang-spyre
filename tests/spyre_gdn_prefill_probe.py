"""Single-card probe of the GDN card prefill (``SPYRE_GDN_PREFILL_DEVICE=1``, ``SPYRE_GDN_PREFILL_FORM=chunk``,
``SPYRE_GDN_PREFILL_K`` 16: ``DeviceGDNStates.prefill_chunks``) at Qwen3.8-27B TP4 rank shapes (HK 4, HV 12,
Dk = Dv 128, conv 4) against the fp32 host recurrence (``qwen3_5_gdn.gdn_layer_forward``, the path prefill takes
today), with tests/test_gdn_prefill_device.py's gates:

- y (every real row): rel <= max(2 * DL16 emulation of the host output, 5e-3); padding rows exactly zero;
- final state: conv exact, ssm rel <= 1e-5;
- then 4 card decode steps from the resident state vs the host from its own state (y gate, final ssm rel <= 1e-5).

Those state gates hold for the CPU dry run. On the card (coordinator decision 2026-12-16, after the 19:17 card-3
probe: prefill graph self-test 3e-7..1.3e-5 vs its CPU run, state error at the card decode level 7.6e-4, not
growing over decode), the card gate is: ssm rel <= CARD_STATE_GATE 1.6e-3 (2x the measured card decode level) after
prefill and after the decode steps, y gate as above, conv max_abs reported, all finite, pad rows zero.

Cases (rows = the extend bucket the backend gets): T 69 / 192 / 457 in 512 rows, T 192 in 256 rows, and a seeded
continuation (a 512-token chunk, then 300 more tokens from the card state: chunked prefill across chunks).
Stops at the first case outside its gate (no further card work). One PROBE_RESULT json line.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

os.environ.setdefault("TORCH_DEVICE_BACKEND_AUTOLOAD", "0")
for _k, _v in dict(RANK="0", WORLD_SIZE="1", LOCAL_RANK="0", LOCAL_WORLD_SIZE="1").items():
    os.environ.setdefault(_k, _v)
os.environ.pop("SPYRE_KERNEL_CACHE", None)
os.environ.setdefault("SPYRE_GDN_PREFILL_FORM", "chunk")
os.environ.setdefault("SPYRE_GDN_PREFILL_K", "16")

import torch  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from sglang_spyre_backend import gdn_device as dev  # noqa: E402
from sglang_spyre_backend import qwen3_5_gdn as gdn  # noqa: E402

HK, HV, DK, DV, KCONV = 4, 12, 128, 128, 4


def mark(msg):
    print(f"PROBE_MARK {time.strftime('%H:%M:%S')} {msg}", flush=True)


def rel(a, b):
    return float((a.float() - b.float()).norm() / b.float().norm().clamp_min(1e-30))


class Layer:
    """Random TP4-rank GDN layer (tests/test_gdn_device.py's _Layer, package modules)."""

    def __init__(self, seed=3):
        g = self.g = torch.Generator().manual_seed(seed)
        self.c = 2 * HK * DK + HV * DV
        self.conv_w = torch.randn(self.c, 1, KCONV, generator=g) * 0.4
        self.A_log = torch.empty(HV).uniform_(0.01, 3.0, generator=g).log()
        self.dt_bias = torch.randn(HV, generator=g) * 0.5
        self.norm_w = 1.0 + 0.2 * torch.randn(DV, generator=g)
        self.consts = gdn.prepare_gdn_conv_constants(self.conv_w, dtype=torch.float32)
        self.params = dev.prepare_device_params(
            conv_weight=self.conv_w, A_log=self.A_log, dt_bias=self.dt_bias, norm_weight=self.norm_w,
            norm_eps=1e-6, num_k_heads=HK, num_v_heads=HV, head_k_dim=DK, head_v_dim=DV)

    def inputs(self, steps):
        w = 2 * HK * DK + 2 * HV * DV
        qkvz = torch.randn(steps, w, generator=self.g).half()
        ba = (torch.randn(steps, 2 * HV, generator=self.g) * 1.5).half()
        return qkvz, ba

    def host(self, qkvz, ba, conv, ssm):
        r = gdn.gdn_layer_forward(
            qkvz[None].float(), ba[None].float(), conv, ssm, conv_consts=self.consts, A_log=self.A_log,
            dt_bias=self.dt_bias, norm_weight=self.norm_w, norm_eps=1e-6, num_k_heads=HK, num_v_heads=HV,
            head_k_dim=DK, head_v_dim=DV, recurrence="loop")
        return r.output[0], r.conv_state, r.ssm_state

    def pad_ba(self, ba):
        width, off = dev.ba_layout(HV)
        out = ba.new_zeros((*ba.shape[:-1], width))
        out[..., :HV] = ba[..., :HV]
        out[..., off: off + HV] = ba[..., HV:]
        return out


CARD_STATE_GATE = 1.6e-3


def run_case(store, layer, device, name, T, R, chunks, slot, card_gate=False):
    qkvz, ba = layer.inputs(T)
    bap = layer.pad_ba(ba)
    conv_pool = torch.zeros(8, layer.c, KCONV - 1)
    ssm_pool = torch.zeros(8, HV, DV, DK)
    ys, off, pad_ok = [], 0, True
    for n in chunks:
        rows = torch.zeros(R, qkvz.shape[1], dtype=qkvz.dtype)
        rows[:n] = qkvz[off: off + n]
        brows = torch.zeros(R, bap.shape[1], dtype=bap.dtype)
        brows[:n] = bap[off: off + n]
        y = store.prefill_chunks(0, layer.params, slot, rows.to(device), brows.to(device), 0, n, off > 0,
                                 conv_pool, ssm_pool).to("cpu")
        pad_ok &= bool(n == R or y[n:].abs().max().item() == 0)
        ys.append(y[:n])
        off += n
    y = torch.cat(ys)
    ref_y, ref_conv, ref_ssm = layer.host(qkvz, ba, torch.zeros(1, layer.c, KCONV - 1),
                                          torch.zeros(1, HV, DV, DK))
    c_d, hi, lo = (t.to("cpu") for t in store.entries[(0, slot)])
    conv = dev.conv_state_from_device(c_d).float()
    ssm = dev.join_hilo(hi, lo)
    dl16 = rel(dev.round_dl16(ref_y.float()), ref_y)
    gate = max(2 * dl16, 5e-3)
    res = {"case": name, "T": T, "R": R, "chunks": chunks, "y_rel": rel(y, ref_y), "y_gate": gate, "dl16": dl16,
           "ssm_rel": rel(ssm, ref_ssm), "conv_exact": bool(torch.equal(conv, ref_conv)),
           "conv_max_abs": float((conv - ref_conv).abs().max()), "pad_zero": pad_ok,
           "finite": bool(torch.isfinite(y).all() and torch.isfinite(ssm).all())}
    # 4 decode steps from the resident card state vs the host from its own state
    hc, hs, dec = ref_conv.clone(), ref_ssm.clone(), []
    q2, b2 = layer.inputs(4)
    for j in range(4):
        row = torch.zeros(8, q2.shape[1], dtype=q2.dtype)
        row[0] = q2[j]
        brow = torch.zeros(8, dev.ba_layout(HV)[0], dtype=q2.dtype)
        brow[0] = layer.pad_ba(b2[j: j + 1])[0]
        yd = store.decode(0, layer.params, slot, row.to(device), brow.to(device), conv_pool, ssm_pool).to("cpu")
        hy, hc, hs = layer.host(q2[j: j + 1], b2[j: j + 1], hc, hs)
        dec.append(rel(yd[0], hy[0]))
    c_d, hi, lo = (t.to("cpu") for t in store.entries[(0, slot)])
    res.update(decode_y_rel_max=max(dec), decode_ssm_rel=rel(dev.join_hilo(hi, lo), hs))
    s_gate = CARD_STATE_GATE if card_gate else 1e-5
    res.update(state_gate=s_gate, gate_kind="card" if card_gate else "cpu")
    res["ok"] = (res["finite"] and res["pad_zero"] and (card_gate or res["conv_exact"]) and res["y_rel"] <= gate
                 and res["ssm_rel"] <= s_gate and res["decode_y_rel_max"] <= gate and res["decode_ssm_rel"] <= s_gate)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cpu-dry-run", action="store_true")
    args = ap.parse_args()
    if args.cpu_dry_run:
        device = torch.device("cpu")
    else:
        import warnings

        import torch_spyre

        torch_spyre._autoload()
        from torch_spyre.ops.fallbacks import FallbackWarning

        warnings.simplefilter("error", FallbackWarning)
        device = torch.device("spyre")
    mark(f"start device={device} form={dev.prefill_form()} K={dev.prefill_chunk_k()}")
    layer = Layer()
    store = dev.DeviceGDNStates(device)
    cases = [("T69_R512", 69, 512, [69]), ("T192_R512", 192, 512, [192]), ("T457_R512", 457, 512, [457]),
             ("T192_R256", 192, 256, [192]), ("T812_R512_seeded", 812, 512, [512, 300])]
    out = {"form": dev.prefill_form(), "k": dev.prefill_chunk_k(), "cases": []}
    for i, (name, T, R, chunks) in enumerate(cases):
        r = run_case(store, layer, device, name, T, R, chunks, slot=1 + i % 6, card_gate=not args.cpu_dry_run)
        out["cases"].append(r)
        mark(f"{name}: y_rel {r['y_rel']:.2e} (gate {r['y_gate']:.2e}) ssm_rel {r['ssm_rel']:.2e} conv_exact "
             f"{r['conv_exact']} decode y {r['decode_y_rel_max']:.2e} ssm {r['decode_ssm_rel']:.2e} ok {r['ok']}")
        if not r["ok"]:
            out["stopped"] = f"{name} outside its gate"
            break
    out["verdict"] = "PASS" if all(c["ok"] for c in out["cases"]) and "stopped" not in out else "FAIL"
    print("PROBE_RESULT=" + json.dumps(out), flush=True)
    mark("done")


if __name__ == "__main__":
    main()
