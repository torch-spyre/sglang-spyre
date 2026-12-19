"""Single-card probe of the GDN radix state ops on the card (``DeviceGDNStates`` as serving drives it).

The radix track snapshot and the copy-on-write restore are entry ALIASES of the card state, not copies
(gdn_device.DeviceGDNStates.alias): they are correct only if no graph writes a state tensor in place. Checked on
one card with the serving decode graph (``_compiled_decode``, TP4 rank shapes HK=4, HV=12, Dk=Dv=128):

1. ``--steps`` card-resident decode steps of slot 1; after step ``--track-at`` slot 2 aliases slot 1 (the decode
   track). At the end, slot 2's tensors must be bit-identical to their copy taken at the alias (snapshot intact),
   and equal to the fp32 host trajectory's state at that step (rel, conv exact) -- same bound as the decode probe.
2. Restore on a hit: slot 3 aliases slot 2 (COW, card), slot 4 is the host route (slot 2 written back to the pool,
   copied on the host, uploaded on first use). ``--resume`` decode steps from both on the same inputs must give
   bit-identical outputs, equal states (conv exact; ssm joined from hi/lo, the host route re-splits it), and match the fp32
   host continuation from the snapshot.
3. Slot 1 kept decoding after the alias: still on the fp32 trajectory.

Card 3 by default via SPYRE_DEVICES (pinguard); one PROBE_RESULT json line; stops at the first wrong number.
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

import torch  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import spyre_gdn_probe as P  # noqa: E402
from sglang_spyre_backend import gdn_device as dev  # noqa: E402


def mark(msg):
    print(f"PROBE_MARK {time.strftime('%H:%M:%S')} {msg}", flush=True)


def _host_state(entry):
    conv, hi, lo = (t.to("cpu") for t in entry)  # conv in the device layout [1, K-1, C]
    return conv.float(), dev.join_hilo(hi, lo)


def _bits(entry):
    return [t.to("cpu").clone() for t in entry]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=24)
    ap.add_argument("--track-at", type=int, default=8)
    ap.add_argument("--resume", type=int, default=8)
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
    mark(f"start device={device}")
    params, step_inputs, conv0, ssm0 = P._inputs()
    c = 2 * P.HK * P.DK + P.HV * P.DV
    S = 6
    conv_pool = torch.zeros(S, c, P.KCONV - 1)
    ssm_pool = torch.zeros(S, P.HV, P.DV, P.DK)
    conv_pool[1] = dev.conv_state_from_device(conv0)[0].float()
    ssm_pool[1] = ssm0[0]
    ds = dev.DeviceGDNStates(device)
    L = 0
    result = {"steps": args.steps, "track_at": args.track_at, "resume": args.resume}

    def dev_step(slot, qkvz, ba):
        y = ds.decode(L, params, slot, qkvz.to(device), ba.to(device), conv_pool, ssm_pool)
        return y.to("cpu").float()

    def bad(err):
        return not err["finite"] or err["rel_l2"] > 1e-2

    # fp32 host trajectory from the same (pool) state
    conv_h, ssm_h = dev.conv_state_to_device(conv_pool[1:2]).clone(), ssm_pool[1:2].clone()
    snap_h, snap_bits, errs = None, None, {}
    for t in range(args.steps):
        qkvz, ba = step_inputs(1)
        y_h, conv_h, ssm_h = dev.decode_step_from_params(qkvz[:, 0], ba[:, 0], conv_h, ssm_h, params)
        y_d = dev_step(1, qkvz[:, 0], ba[:, 0])
        if t == 0:
            mark("compiled + first step")
        if t + 1 == args.track_at:
            assert ds.alias(L, 1, 2)  # the decode track: slot 2 shares slot 1's card state
            snap_bits = _bits(ds.entries[(L, 2)])
            snap_h = (conv_h.clone(), ssm_h.clone())
            ch, sh = _host_state(ds.entries[(L, 2)])
            errs["snapshot_vs_fp32"] = {"ssm": P._err(sh, ssm_h), "conv_exact": bool(torch.equal(ch, conv_h))}
        if t + 1 in (1, args.track_at, args.steps):
            errs[f"slot1_y_step{t + 1}"] = P._err(y_d[:1], y_h)
            if bad(errs[f"slot1_y_step{t + 1}"]):
                result.update(errs=errs, stopped=f"wrong numerics at step {t + 1}")
                print("PROBE_RESULT=" + json.dumps(result), flush=True)
                sys.exit(2)
    after = _bits(ds.entries[(L, 2)])
    result["snapshot_intact"] = all(torch.equal(a, b) for a, b in zip(snap_bits, after))
    _, sh1 = _host_state(ds.entries[(L, 1)])
    errs["slot1_state_end_vs_fp32"] = P._err(sh1, ssm_h)
    mark(f"track done intact={result['snapshot_intact']}")

    # restore on a hit: card COW (alias) vs host route (write back, host copy, upload)
    assert ds.alias(L, 2, 3)
    ds.to_host(L, [2], conv_pool, ssm_pool)
    conv_pool[4], ssm_pool[4] = conv_pool[2], ssm_pool[2]
    conv_h, ssm_h = snap_h
    same_y, same_state, worst = True, True, 0.0
    for t in range(args.resume):
        qkvz, ba = step_inputs(1)
        y_h, conv_h, ssm_h = dev.decode_step_from_params(qkvz[:, 0], ba[:, 0], conv_h, ssm_h, params)
        y3 = dev_step(3, qkvz[:, 0], ba[:, 0])
        y4 = dev_step(4, qkvz[:, 0], ba[:, 0])
        same_y &= bool(torch.equal(y3, y4))
        worst = max(worst, (y3 - y4).abs().max().item())
        e = P._err(y3[:1], y_h)
        errs[f"restored_y_step{t + 1}"] = e
        if bad(e):
            result.update(errs=errs, stopped=f"wrong numerics after restore, step {t + 1}")
            print("PROBE_RESULT=" + json.dumps(result), flush=True)
            sys.exit(2)
    same_state = all(torch.equal(a, b) for a, b in zip(_bits(ds.entries[(L, 3)]), _bits(ds.entries[(L, 4)])))
    ch3, sh3 = _host_state(ds.entries[(L, 3)])
    ch4, sh4 = _host_state(ds.entries[(L, 4)])
    errs["restored_state_end_vs_fp32"] = P._err(sh3, ssm_h)
    # the host route re-splits join(hi, lo) on upload: the card's (hi, lo) pair is not the canonical split, so the
    # bits may differ while the value agrees; compare the joined state (the DL16 round-trip rule), conv exactly
    errs["cow_vs_host_route_state"] = P._err(sh3, sh4)
    conv_same = bool(torch.equal(ch3, ch4))
    result.update(errs=errs, cow_vs_host_route_y_bitexact=same_y, cow_vs_host_route_state_bitexact=same_state,
                  cow_vs_host_route_conv_exact=conv_same, cow_vs_host_route_y_maxabs=worst, uploads=ds.uploads,
                  downloads=ds.downloads)
    ok = (result["snapshot_intact"] and same_y and conv_same and errs["cow_vs_host_route_state"]["rel_l2"] < 1e-5
          and errs["restored_state_end_vs_fp32"]["rel_l2"] < 1e-2
          and errs["snapshot_vs_fp32"]["ssm"]["rel_l2"] < 1e-2 and errs["snapshot_vs_fp32"]["conv_exact"])
    result["verdict"] = "PASS" if ok else "FAIL"
    print("PROBE_RESULT=" + json.dumps(result), flush=True)
    mark("done")


if __name__ == "__main__":
    main()
