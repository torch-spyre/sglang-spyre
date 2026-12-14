"""On-card probe of the Spyre GDN decode graph (``gdn_device.py``), ONE graph per process.

Usage (card 0 only, nothing else on the cards, kernel cache off):

    SPYRE_KERNEL_CACHE=0 timeout 900 python tests/spyre_gdn_probe.py --part full

Parts (each compiles exactly one graph):

* ``full``  -- the fused decode step (conv + gates + l2norm + delta rule + norm),
  TP4 per-rank shapes (HK=4, HV=12, Dk=Dv=128, C=2560), B=1; then ``--steps``
  steps with the states left on the card, vs the same function on the host.
* ``gates`` / ``conv`` / ``core`` / ``norm`` -- the pieces alone, for bisecting.
* ``chunk16`` / ``chunk64`` -- the WY chunk form (block inverse, in-graph fp16
  matmuls, fp32 elementwise) for a 16-token chain verify / a 64-token prefill
  chunk, vs the fp32 host loop.

Prints ``PROBE_MARK`` lines (flushed) before/after compile and each run so a
hang is attributable, and one ``PROBE_RESULT=<json>`` line. A
``FallbackWarning`` (silent CPU fallback) is an error. Outputs come back with
``.to("cpu")`` first and are cast on the host (a device-side cast before the
copy has returned permuted lanes before).
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
import warnings

os.environ.setdefault("TORCH_DEVICE_BACKEND_AUTOLOAD", "0")
os.environ["SPYRE_KERNEL_CACHE"] = "0"
for _k, _v in dict(RANK="0", WORLD_SIZE="1", LOCAL_RANK="0", LOCAL_WORLD_SIZE="1").items():
    os.environ.setdefault(_k, _v)

import torch  # noqa: E402

from sglang_spyre_backend import gdn_device as dev  # noqa: E402

HK, HV, DK, DV, KCONV = 4, 12, 128, 128, 4


def mark(msg):
    print(f"PROBE_MARK {time.strftime('%H:%M:%S')} {msg}", flush=True)


def _inputs(seed=0):
    g = torch.Generator().manual_seed(seed)
    c = 2 * HK * DK + HV * DV
    params = dev.prepare_device_params(
        conv_weight=torch.randn(c, 1, KCONV, generator=g) * 0.4,
        A_log=torch.empty(HV).uniform_(0.01, 3.0, generator=g).log(),
        dt_bias=torch.randn(HV, generator=g) * 0.5,
        norm_weight=1.0 + 0.2 * torch.randn(DV, generator=g),
        norm_eps=1e-6, num_k_heads=HK, num_v_heads=HV, head_k_dim=DK, head_v_dim=DV,
    )
    width, off = dev.ba_layout(HV)

    # Device fp16 is DLFloat16 (9 mantissa bits): inputs are made DL16-exact so
    # the upload does not round them (in serving they come out of a Spyre
    # projection, already DL16, and the host path sees the same values).
    def dl16(x):
        return dev.round_dl16(x).half()

    def step_inputs(n):
        qkvz = dl16(torch.randn(n, 1, c + HV * DV, generator=g))
        ba = torch.zeros(n, 1, width, dtype=torch.float16)
        ba[..., :HV] = dl16(torch.randn(n, 1, HV, generator=g) * 1.5)
        ba[..., off : off + HV] = dl16(torch.randn(n, 1, HV, generator=g) * 1.5)
        return qkvz, ba

    conv0 = dl16(torch.randn(1, KCONV - 1, c, generator=g))
    ssm0 = 0.2 * torch.randn(1, HV, DV, DK, generator=g)
    return params, step_inputs, conv0, ssm0


def _err(dev_out, ref):
    d = dev_out.float() - ref.float()
    r = ref.float()
    big = r.abs() > 1e-3 * r.abs().max().clamp_min(1e-30)
    return {
        "max_abs": d.abs().max().item(),
        "rel_l2": (d.norm() / r.norm().clamp_min(1e-30)).item(),
        "ref_max": r.abs().max().item(),
        "finite": bool(torch.isfinite(dev_out.float()).all()),
        # systematic (signed) relative error: rounding bias shows up here
        "mean_rel_signed": (d[big] / r[big]).mean().item() if big.any() else 0.0,
    }


def _sync():
    fn = getattr(torch.spyre, "synchronize", None)
    if fn is not None:
        fn()


def _part_fn(part, params):
    st = params.static()
    hv, dk, dv = st["hv"], st["dk"], st["dv"]
    if part == "full":
        def fn(qkvz, ba, conv, ssm_hi, ssm_lo, *tensors):
            # the production graph (gdn_device._decode_graph): row 0 of [R, W] inputs
            return dev._decode_graph(qkvz, ba, conv, ssm_hi, ssm_lo, *tensors, st["hk"],
                                     st["hv"], st["dk"], st["dv"], st["norm_eps"])
        return fn
    if part == "gates":
        def fn(ba, gate_expand, neg_a, dt_bias):
            return dev._gates(ba, gate_expand, neg_a, dt_bias, hv, dk, dv, torch.float32)
        return fn
    if part == "norm":
        def fn(core, z, norm_weight):
            return dev._gated_norm(core, z, norm_weight, st["norm_eps"], torch.float16)
        return fn
    if part == "core":
        def fn(ssm, decay, k, v, q, beta_row, eye):
            h = ssm * decay
            k_row = k.unsqueeze(2)
            kv = (h * k_row).sum(-1, keepdim=True)
            v_col = (eye * v.unsqueeze(2)).sum(-1, keepdim=True)
            beta_col = (eye * beta_row).sum(-1, keepdim=True)
            h = h + (v_col - kv) * beta_col * k_row
            o_col = (h * q.unsqueeze(2)).sum(-1, keepdim=True)
            return (o_col * eye).sum(-2), h
        return fn
    if part == "conv":
        def fn(qkvz, conv, taps):
            c = 2 * HK * DK + HV * DV
            x_raw = qkvz[:, :c]
            xf, s = x_raw.float(), conv.float()
            acc = xf * taps[KCONV - 1]
            for lag in range(1, KCONV):
                acc = acc + s[:, KCONV - 1 - lag] * taps[KCONV - 1 - lag]
            act = torch.nn.functional.silu(acc)
            new_conv = torch.cat([conv[:, 1:], x_raw.unsqueeze(1)], dim=1)
            q = dev._l2norm(act[:, : HK * DK].reshape(1, HK, DK))
            k = dev._l2norm(act[:, HK * DK : 2 * HK * DK].reshape(1, HK, DK))
            return dev._repeat_heads(q, HV // HK), dev._repeat_heads(k, HV // HK), new_conv
        return fn
    if part == "prec":
        # fp32 elementwise precision on the card: x = hi + lo/1024 in, each result
        # split back to (hi, lo); host joins and compares to fp32 torch.
        def fn(x_hi, x_lo):
            x = dev.join_hilo(x_hi, x_lo)
            ax = torch.abs(x)
            res = [x, x * x, x + 0.5 * x * x, torch.exp(-ax), torch.log(ax + 0.5),
                   torch.rsqrt(ax + 0.1), torch.sigmoid(x), torch.nn.functional.silu(x),
                   dev._softplus(x), (x * x).sum(-1, keepdim=True), dev._exp(-ax),
                   dev._exp(-0.01 * ax), dev._sigmoid(x), dev._silu(x), _chain(x)]
            out = []
            for r in res:
                out.extend(dev._split_in_graph(r))
            return tuple(out)
        return fn
    if part.startswith("chunk"):
        t = int(part[len("chunk"):])
        mask = dev.causal_mask(t)

        n_masks = len(dev.block_inverse_masks(t))

        def fn(*args):
            # fp16-only boundary: (hi, lo) pairs for q, k, v, g, beta, state; fp16 constants
            vals = [dev.join_hilo(args[i], args[i + 1]) for i in range(0, 12, 2)]
            mask, eye_t, *masks = (a.float() for a in args[12 : 14 + n_masks])
            out, final = dev.gdn_chunk_device(*vals, mask, mm=dev.fp16_mm, eye_t=eye_t,
                                              inv_masks=masks)
            return (*dev._split_in_graph(out), *dev._split_in_graph(final))
        return fn
    raise ValueError(part)


def _chunk_inputs(t, seed=11):
    """Realistic chunk: correlated keys (shared direction + noise), beta ~ 0.5-1,
    log decay ~ -softplus, state from a prior run."""
    g = torch.Generator().manual_seed(seed)
    nrm = lambda x: x / x.norm(dim=-1, keepdim=True)  # noqa: E731
    base = torch.randn(1, HV, 1, DK, generator=g)
    k = nrm(base + 0.7 * torch.randn(1, HV, t, DK, generator=g))
    q = nrm(base + 0.7 * torch.randn(1, HV, t, DK, generator=g))
    v = torch.randn(1, HV, t, DV, generator=g)
    lg = -torch.nn.functional.softplus(torch.randn(1, HV, t, 1, generator=g) - 2.0)
    beta = torch.sigmoid(torch.randn(1, HV, t, 1, generator=g) + 1.0)
    state = 0.2 * torch.randn(1, HV, DV, DK, generator=g)
    vals = []
    for x in (q, k, v, lg, beta, state):
        vals.extend(dev.split_hilo(x, dl16=True))
    consts = [dev.causal_mask(t), torch.eye(t), *dev.block_inverse_masks(t)]
    return (*vals, *(c.half() for c in consts))


def _chunk_reference(args):
    q, k, v, lg, beta, state = (dev.join_hilo(args[i], args[i + 1]) for i in range(0, 12, 2))
    tr = lambda x: x.transpose(1, 2)  # noqa: E731
    from sglang_spyre_backend import qwen3_5_gdn as gdn

    out, st = gdn.gdn_recurrence(tr(q), tr(k), tr(v), tr(lg)[..., 0], tr(beta)[..., 0], state)
    return tr(out), st


def _part_args(part, params, step_inputs, conv0, ssm0):
    qkvz, ba = step_inputs(1)
    qkvz, ba = qkvz[:, 0], ba[:, 0]
    if part == "full":
        return (qkvz, ba, conv0, *dev.split_hilo(ssm0, dl16=True), *dev.hilo_params(params, dl16=True))
    if part == "gates":
        return (ba, params.gate_expand, params.neg_a, params.dt_bias)
    g = torch.Generator().manual_seed(5)
    if part == "norm":
        return (torch.randn(1, HV, DV, generator=g), qkvz[:, -HV * DV :].reshape(1, HV, DV),
                params.norm_weight)
    if part == "core":
        nrm = lambda x: x / x.norm(dim=-1, keepdim=True)  # noqa: E731
        return (ssm0, torch.rand(1, HV, 1, DK, generator=g) * 0.5 + 0.5,
                nrm(torch.randn(1, HV, DK, generator=g)), torch.randn(1, HV, DV, generator=g),
                nrm(torch.randn(1, HV, DK, generator=g)) * DK**-0.5,
                torch.rand(1, HV, 1, DV, generator=g), params.eye_v)
    if part == "conv":
        return (qkvz, conv0, params.taps)
    if part.startswith("chunk"):
        return _chunk_inputs(int(part[len("chunk"):]))
    if part == "prec":
        g = torch.Generator().manual_seed(3)
        return dev.split_hilo(torch.randn(4, 1536, generator=g) * 2.0, dl16=True)
    raise ValueError(part)


def _chain(x, n=64):
    """``n`` decay-like multiply-adds (``h = h * 0.999 + 1e-3 x``): rounding bias
    of the card's fp32 mul/add accumulates linearly here, unbiased rounding does not."""
    h = x
    for _ in range(n):
        h = h * 0.999 + 1e-3 * x
    return h


PREC_NAMES = ["roundtrip", "x*x", "x+0.5x^2", "exp(-|x|)", "log(|x|+.5)", "rsqrt(|x|+.1)",
              "sigmoid", "silu", "softplus(newton)", "sum(x^2)", "exp_newton(-|x|)",
              "exp_newton(-.01|x|)", "sigmoid_newton", "silu_newton", "chain64(mul,add)"]


def _prec_reference(fn, host_args):
    """fp32 host values of the same functions (fn on the host, unsplit)."""
    x = dev.join_hilo(*host_args).double()
    ax = x.abs()
    res = [x, x * x, x + 0.5 * x * x, torch.exp(-ax), torch.log(ax + 0.5), torch.rsqrt(ax + 0.1),
           torch.sigmoid(x), torch.nn.functional.silu(x), torch.nn.functional.softplus(x),
           (x * x).sum(-1, keepdim=True), torch.exp(-ax), torch.exp(-0.01 * ax),
           torch.sigmoid(x), torch.nn.functional.silu(x), _chain(x)]
    return tuple(r.float() for r in res)


def _prec_outputs(outs):
    outs = [o.to("cpu") for o in outs]
    return tuple(dev.join_hilo(outs[i], outs[i + 1]) for i in range(0, len(outs), 2))


def _full_reference(host_args, params):
    qkvz, ba, conv, hi, lo = host_args[:5]
    return dev.decode_step_from_params(qkvz, ba, conv, dev.join_hilo(hi, lo), params)


def _full_outputs(outs):
    """(y, conv, hi, lo) -> (y row 0, conv, joined fp32 state) on the host; copy, then cast."""
    y, conv, hi, lo = (o.to("cpu") for o in outs)
    return y[:1], conv, dev.join_hilo(hi, lo)


ROWS = 1
VIEW = False


def _rows_to_device(t, device):
    """A [1, W] host input as the card sees it in serving: row 0 of an [ROWS, W]
    card tensor, passed whole (fixed path) or as a 1-row eager view (--view:
    the e2e bug's input)."""
    if ROWS == 1:
        return t.to(device)
    full = torch.cat([t, t.new_zeros((ROWS - 1, t.shape[1]))]).to(device)
    return full[:1] if VIEW else full


def _run_real(args, device, compiled_for):
    """Real Qwen3.8-27B layer (TP4 rank ``--rank``) on real activations
    (``gdn_numerics_study.py --stage acts``): ``--steps`` card-resident decode
    steps vs the fp32 host reference ``qwen3_5_gdn.gdn_layer_forward``."""
    import gdn_numerics_study as study
    from sglang_spyre_backend import qwen3_5_gdn as gdn

    cfg = study.text_config()
    w = study.layer_ranks(cfg, args.layer, 4)[args.rank]
    acts = torch.load(args.acts)["acts"][args.layer].float()
    p = w["params"]
    hv = w["num_v_heads"]
    c = w["conv_weight"].shape[0]
    tensors = tuple(t.to(device) for t in dev.hilo_params(p, dl16=True))

    def proj(h, wt):  # Spyre projection output: fp16 operands, DL16 result
        return dev.round_dl16(h.half().float() @ wt.half().float().t()).half()

    fn = compiled_for(lambda *a: dev.gdn_decode_step_hilo(*a, **p.static()))
    conv_h, ssm_h = torch.zeros(1, c, 3), torch.zeros(1, hv, w["dv"], w["dk"])
    conv_d = torch.zeros(1, 3, c, dtype=torch.float16).to(device)
    hi_d, lo_d = (t.to(device) for t in dev.split_hilo(ssm_h, dl16=True))
    errs, times = {}, []
    for t in range(min(args.steps, acts.shape[0])):
        qkvz = proj(acts[t : t + 1], w["in_proj_qkvz"])
        ba = proj(acts[t : t + 1], w["in_proj_ba"])
        ref = study.host_step(w, qkvz[None], ba[None], conv_h, ssm_h, cfg.rms_norm_eps)
        conv_h, ssm_h = ref.conv_state, ref.ssm_state
        _sync()
        t0 = time.perf_counter()
        y_d, conv_d, hi_d, lo_d = fn(qkvz.to(device), study.pad_ba(ba, hv).to(device), conv_d,
                                     hi_d, lo_d, *tensors)
        _sync()
        times.append((time.perf_counter() - t0) * 1e3)
        if t == 0:
            mark("real: compiled + first step")
        if t + 1 in (1, 64, 512, 2048) or t + 1 == args.steps:
            y_ref = ref.output[0]
            y_dev = y_d.to("cpu").float()
            ssm_d = dev.join_hilo(hi_d.to("cpu"), lo_d.to("cpu"))
            errs[t + 1] = {
                "y_vs_fp32": _err(y_dev, y_ref),
                "y_vs_fp32_dl16_rounded": _err(y_dev, dev.round_dl16(y_ref)),
                "out_proj_partial": _err(y_dev @ w["out_proj"].t(), y_ref @ w["out_proj"].t()),
                "ssm": _err(ssm_d, ssm_h),
                "conv_exact": bool(torch.equal(dev.conv_state_from_device(conv_d.to("cpu")).float(),
                                               conv_h)),
            }
            mark(f"real step {t + 1}")
            if not errs[t + 1]["y_vs_fp32"]["finite"] or errs[t + 1]["ssm"]["rel_l2"] > 1e-2:
                errs["stopped"] = f"wrong numerics at step {t + 1}"
                break
    steady = times[10:] or times
    return {"part": "real", "layer": args.layer, "rank": args.rank, "steps": errs,
            "latency_ms_median": statistics.median(steady), "latency_ms_min": min(steady)}


TREE16 = [-1, 0, 0, 0, 1, 1, 2, 3, 4, 4, 5, 6, 8, 9, 12, 13]  # EAGLE-like, depth 6


def _run_tree(args, device):
    """Production ``DeviceGDNStates.tree_verify`` on the card: a real Qwen3.8 layer
    (TP4 rank), start state = fp32 host state after ``--steps`` real tokens,
    16 verify rows (tree ``TREE16``) on the next real activations; every node's
    y and state vs the fp32 host recurrence along its root path."""
    import gdn_numerics_study as study

    cfg = study.text_config()
    w = study.layer_ranks(cfg, args.layer, 4)[args.rank]
    acts = torch.load(args.acts)["acts"][args.layer].float()
    hv, c = w["num_v_heads"], w["conv_weight"].shape[0]

    def proj(h, wt):
        return dev.round_dl16(h.half().float() @ wt.half().float().t()).half()

    conv_h, ssm_h = torch.zeros(1, c, 3), torch.zeros(1, hv, w["dv"], w["dk"])
    for t in range(args.steps):  # host prefix: the committed state
        ref = study.host_step(w, proj(acts[t : t + 1], w["in_proj_qkvz"])[None],
                              proj(acts[t : t + 1], w["in_proj_ba"])[None], conv_h, ssm_h,
                              cfg.rms_norm_eps)
        conv_h, ssm_h = ref.conv_state, ref.ssm_state
    rows = acts[args.steps : args.steps + 16]
    qkvz = proj(rows, w["in_proj_qkvz"])
    ba = study.pad_ba(proj(rows, w["in_proj_ba"]), hv)
    conv_pool = torch.zeros(2, c, 3, dtype=torch.float16)
    conv_pool[1] = conv_h[0].half()
    ssm_pool = torch.zeros(2, hv, w["dv"], w["dk"])
    ssm_pool[1] = ssm_h[0]
    store = dev.DeviceGDNStates(device)
    q_d, ba_d = qkvz.to(device), ba.to(device)
    mark("tree: inputs on device")
    y = store.tree_verify(0, w["params"], 1, q_d, ba_d, TREE16, conv_pool, ssm_pool)
    _sync()
    mark("tree: compiled + first verify done")
    y = y.to("cpu").float()
    errs = {"y": [], "ssm": [], "conv_exact": []}
    for node in range(16):
        path, j = [], node
        while j >= 0:
            path.append(j)
            j = TREE16[j]
        conv, ssm = conv_h, ssm_h
        for r in reversed(path):
            ref = study.host_step(w, qkvz[None, r : r + 1], torch.cat(dev.unpad_ba(
                ba[None, r : r + 1], hv), -1), conv, ssm, cfg.rms_norm_eps)
            conv, ssm = ref.conv_state, ref.ssm_state
        c_d, hi, lo = (t.to("cpu") for t in store.pending[0][1][node])
        errs["y"].append(_err(y[node : node + 1], ref.output[0]))
        errs["ssm"].append(_err(dev.join_hilo(hi, lo), ssm))
        errs["conv_exact"].append(bool(torch.equal(dev.conv_state_from_device(c_d).float(), conv)))
    worst = {k: max(e["rel_l2"] for e in errs[k]) for k in ("y", "ssm")}
    result = {"part": "tree", "layer": args.layer, "rank": args.rank, "worst_rel": worst,
              "all_conv_exact": all(errs["conv_exact"]),
              "pad_rows_zero": True, "per_node_ssm_rel": [e["rel_l2"] for e in errs["ssm"]]}
    if not all(e["finite"] for e in errs["y"]) or worst["ssm"] > 1e-2:
        result["stopped"] = "wrong numerics on first verify"
        return result
    times = []
    for _ in range(args.iters):
        _sync()
        t0 = time.perf_counter()
        store.tree_verify(0, w["params"], 1, q_d, ba_d, TREE16, conv_pool, ssm_pool)
        _sync()
        times.append((time.perf_counter() - t0) * 1e3)
    result["verify16_ms_median"] = statistics.median(times)
    result["verify16_ms_min"] = min(times)
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", default="full", choices=["full", "gates", "conv", "core", "norm", "chunk16", "chunk64", "prec", "real", "tree"])
    ap.add_argument("--steps", type=int, default=64, help="state-resident steps (full only)")
    ap.add_argument("--iters", type=int, default=50)
    ap.add_argument("--device-index", type=int, default=0)
    ap.add_argument("--cpu-dry-run", action="store_true",
                    help="validate this script card-free (device=cpu, eager backend)")
    ap.add_argument("--rows", type=int, default=1,
                    help="full: inputs as row 0 of [rows, W] card tensors (serving: 8)")
    ap.add_argument("--view", action="store_true",
                    help="full: pass a 1-row eager view of the [rows, W] card tensor "
                         "(reproduces the e2e bug's input; diagnostic only)")
    ap.add_argument("--layer", type=int, default=48, help="real: Qwen3.8 layer")
    ap.add_argument("--rank", type=int, default=0, help="real: TP4 rank")
    ap.add_argument("--acts", default="study/acts.pt", help="real: activations file")
    args = ap.parse_args()

    global _sync, ROWS, VIEW
    ROWS, VIEW = args.rows, args.view
    if args.cpu_dry_run:
        device = torch.device("cpu")
        backend = "eager"
        _sync = lambda: None  # noqa: E731
    else:
        import torch_spyre

        torch_spyre._autoload()  # registers the "spyre" device; fallbacks need it
        from torch_spyre.ops.fallbacks import FallbackWarning

        warnings.simplefilter("error", FallbackWarning)
        torch.spyre.set_device(args.device_index)
        device = torch.device("spyre")
        backend = "inductor"
    mark(f"start part={args.part} device={args.device_index}")
    if args.part == "tree":
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        result = _run_tree(args, device)
        print("PROBE_RESULT=" + json.dumps(result), flush=True)
        mark("done")
        return
    if args.part == "real":
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        result = _run_real(args, device, lambda f: torch.compile(
            f, dynamic=False, fullgraph=True, backend=backend))
        print("PROBE_RESULT=" + json.dumps(result), flush=True)
        mark("done")
        return

    params, step_inputs, conv0, ssm0 = _inputs()
    fn = _part_fn(args.part, params)
    host_args = _part_args(args.part, params, step_inputs, conv0, ssm0)
    if args.part == "prec":
        ref = _prec_reference(fn, host_args)
    elif args.part.startswith("chunk"):
        ref = _chunk_reference(host_args)
    elif args.part == "full":  # fp32 form on the host, from the same (joined) state
        ref = _full_reference(host_args, params)
    else:
        ref = fn(*host_args)
    mark("host reference done")
    dev_args = tuple(a.to(device) for a in host_args)
    if args.part == "full":
        dev_args = (_rows_to_device(host_args[0], device), _rows_to_device(host_args[1], device),
                    *dev_args[2:])
    mark("inputs on device")
    compiled = torch.compile(fn, dynamic=False, fullgraph=True, backend=backend)
    out = compiled(*dev_args)
    _sync()
    mark("compiled + first run done")
    outs = out if isinstance(out, tuple) else (out,)
    if args.part == "full":
        outs = _full_outputs(outs)
    elif args.part in ("prec",) or args.part.startswith("chunk"):
        outs = _prec_outputs(outs)
    refs = ref if isinstance(ref, tuple) else (ref,)
    result = {"part": args.part, "outputs": [_err(o.to("cpu"), r) for o, r in zip(outs, refs)]}
    if args.part == "prec":
        result["names"] = PREC_NAMES
        host_outs = _prec_outputs(fn(*host_args))  # same graph on the host (IEEE fp16 halves)
        result["host_same_graph"] = [_err(o, r) for o, r in zip(host_outs, refs)]
    mark("first-run outputs copied")
    if args.part.startswith("chunk"):  # also: the same graph on the host (fp16-mm emulation)
        result["host_emulated"] = [_err(o, r) for o, r in zip(_prec_outputs(fn(*host_args)), refs)]
    bad = any(not e["finite"] or e["rel_l2"] > 1e-2 for e in result["outputs"])
    if bad:
        # Wrong numerics: do not keep launching this form (bus-fence rule).
        result["stopped"] = "wrong numerics on first run"
        print("PROBE_RESULT=" + json.dumps(result), flush=True)
        sys.exit(2)

    times = []
    for _ in range(args.iters):
        _sync()
        t0 = time.perf_counter()
        compiled(*dev_args)
        _sync()
        times.append((time.perf_counter() - t0) * 1e3)
    result["latency_ms_median"] = statistics.median(times)
    result["latency_ms_min"] = min(times)
    mark(f"timed {args.iters} runs")

    if args.part == "full" and args.steps:
        # states stay on the card between steps; host runs the fp32 form
        conv_h, ssm_h = conv0, dev.join_hilo(*host_args[3:5])
        conv_d, hi_d, lo_d = dev_args[2], dev_args[3], dev_args[4]
        dev_tensors = dev_args[5:]
        errs = {}
        for t in range(args.steps):
            qkvz, ba = step_inputs(1)
            y_h, conv_h, ssm_h = dev.decode_step_from_params(qkvz[:, 0], ba[:, 0], conv_h, ssm_h,
                                                             params)
            y_d, conv_d, hi_d, lo_d = compiled(_rows_to_device(qkvz[:, 0], device),
                                               _rows_to_device(ba[:, 0], device), conv_d,
                                               hi_d, lo_d, *dev_tensors)
            y_d = y_d[:1] if y_d.shape[0] > 1 else y_d
            if t + 1 in (1, 8, 64, 512, 2048) or t + 1 == args.steps:
                ssm_d = dev.join_hilo(hi_d.to("cpu"), lo_d.to("cpu"))
                errs[t + 1] = {"y": _err(y_d.to("cpu"), y_h), "ssm": _err(ssm_d, ssm_h),
                               "conv_exact": bool(torch.equal(conv_d.to("cpu"), conv_h))}
                mark(f"step {t + 1}")
                if not errs[t + 1]["y"]["finite"] or errs[t + 1]["ssm"]["rel_l2"] > 1e-2:
                    result["stopped"] = f"wrong numerics at resident step {t + 1}"
                    break
        result["resident_steps"] = errs
    print("PROBE_RESULT=" + json.dumps(result), flush=True)
    mark("done")


if __name__ == "__main__":
    main()
