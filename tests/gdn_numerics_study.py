"""Numerics study: Spyre GDN device forms vs the fp32 host reference, on real
Qwen3.8-27B weights and real activations (card-free, CPU only).

Stage ``acts``: run the HF Qwen3.5 text model (first ``max(layers)+1`` decoder
layers, fp32, CPU) over ~2048 tokens of real text and save the input of each
selected GDN layer's ``linear_attn`` (the post-``input_layernorm`` hidden).

Stage ``study``: for each selected layer and each TP4 rank, project with fp16
operands (the Spyre projection output is fp16; host and device paths get the
same tensors), then over the sequence compare, at steps 1/64/512/2048:

* decode (T = 1 per step): ``gdn_device.gdn_decode_step`` variants vs
  ``qwen3_5_gdn.gdn_layer_forward`` (fp32 loop reference);
* prefill (64-token chunks, WY + nilpotent inverse) with exact / fp16 / DL16
  matmuls vs the reference loop;
* chain and tree verify (T = 16 from the state at step 512) with fp16 / DL16
  matmuls vs sequential decode.

Errors: ``max_abs`` and ``rel`` = ||d|| / ||ref|| of the per-rank gated-norm
output ``y`` (pre out_proj), of the summed out_proj partials (the layer
output, all ranks), and of the ssm state.
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import sys
import time

import torch
import torch.nn.functional as F

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from sglang_spyre_backend import gdn_device as dev  # noqa: E402
from sglang_spyre_backend import qwen3_5_gdn as gdn  # noqa: E402

SNAP = "/home/galbloch/hub/models--Qwen--Qwen3.8-27B/snapshots"
PREFIX = "model.language_model."
CHECK = (1, 64, 512, 2048)


def snapshot():
    snaps = sorted(pathlib.Path(SNAP).iterdir())
    return snaps[-1]


def load_tensors(names):
    from safetensors import safe_open

    snap = snapshot()
    index = json.load(open(snap / "model.safetensors.index.json"))["weight_map"]
    by_file = {}
    for n in names:
        by_file.setdefault(index[n], []).append(n)
    out = {}
    for f, ns in by_file.items():
        with safe_open(str(snap / f), framework="pt") as h:
            for n in ns:
                out[n] = h.get_tensor(n)
    return out


def text_config():
    from transformers import AutoConfig

    cfg = AutoConfig.from_pretrained(str(snapshot()))
    return cfg.text_config


# ---------------------------------------------------------------------------
# stage 1: activations
# ---------------------------------------------------------------------------


def real_text(tokenizer, n_tokens):
    roots = [pathlib.Path("/home/galbloch/sgl-tp/sglang/README.md"),
             pathlib.Path("/home/galbloch/sgl-tp/sglang/docs")]
    parts = []
    for r in roots:
        files = [r] if r.is_file() else sorted(r.rglob("*.md"))
        for f in files:
            try:
                parts.append(f.read_text(errors="ignore"))
            except OSError:
                pass
            if len(tokenizer("\n\n".join(parts))["input_ids"]) > n_tokens:
                ids = tokenizer("\n\n".join(parts))["input_ids"][:n_tokens]
                return torch.tensor(ids)
    raise RuntimeError("not enough text")


def stage_acts(args):
    from transformers import AutoTokenizer
    from transformers.models.qwen3_5 import modeling_qwen3_5 as hf

    cfg = text_config()
    n_layers = max(args.layers) + 1
    cfg.num_hidden_layers = n_layers
    cfg.layer_types = cfg.layer_types[:n_layers]
    cfg._attn_implementation = "sdpa"
    for li in args.layers:
        assert cfg.layer_types[li] == "linear_attention", li
    tok = AutoTokenizer.from_pretrained(str(snapshot()))
    ids = real_text(tok, args.tokens)
    with torch.device("meta"):
        model = hf.Qwen3_5TextModel(cfg)
    names = [PREFIX + k for k in model.state_dict().keys()]
    t0 = time.time()
    sd = {k[len(PREFIX):]: v.float() for k, v in load_tensors(names).items()}
    missing, unexpected = model.load_state_dict(sd, strict=False, assign=True)
    assert not unexpected, unexpected
    missing = [m for m in missing if "rotary" not in m]
    assert not missing, missing
    model.rotary_emb = hf.Qwen3_5TextRotaryEmbedding(cfg)
    model.eval()
    print(f"loaded {n_layers} layers in {time.time() - t0:.0f}s", flush=True)
    acts = {}

    def hook(li):
        def fn(mod, a, kw):
            hs = kw.get("hidden_states", a[0] if a else None)
            acts[li] = hs[0].detach().clone()
        return fn

    for li in args.layers:
        model.layers[li].linear_attn.register_forward_pre_hook(hook(li), with_kwargs=True)
    t0 = time.time()
    with torch.no_grad():
        model(input_ids=ids[None], use_cache=False)
    print(f"forward {ids.numel()} tokens in {time.time() - t0:.0f}s", flush=True)
    torch.save({"ids": ids, "acts": acts}, args.acts)


# ---------------------------------------------------------------------------
# stage 2: study
# ---------------------------------------------------------------------------


def err(d_out, ref):
    d = d_out.float() - ref.float()
    return {"max_abs": d.abs().max().item(),
            "rel": (d.norm() / ref.float().norm().clamp_min(1e-30)).item()}


def proj16(h, w):
    """fp16 operands, fp32 accumulation, fp16 output (the Spyre projection)."""
    return (h.half().float() @ w.half().float().t()).half()


def layer_ranks(cfg, li, tp):
    names = [f"{PREFIX}layers.{li}.linear_attn.{n}" for n in
             ("in_proj_qkv.weight", "in_proj_z.weight", "in_proj_b.weight", "in_proj_a.weight",
              "conv1d.weight", "A_log", "dt_bias", "out_proj.weight", "norm.weight")]
    t = {k.rsplit(".linear_attn.", 1)[1]: v.float() for k, v in load_tensors(names).items()}
    hk, hv = cfg.linear_num_key_heads, cfg.linear_num_value_heads
    dk, dv = cfg.linear_key_head_dim, cfg.linear_value_head_dim
    ranks = []
    for r in range(tp):
        w = gdn.shard_gdn_weights(
            in_proj_qkv=t["in_proj_qkv.weight"], in_proj_z=t["in_proj_z.weight"],
            in_proj_b=t["in_proj_b.weight"], in_proj_a=t["in_proj_a.weight"],
            conv_weight=t["conv1d.weight"], A_log=t["A_log"], dt_bias=t["dt_bias"],
            out_proj=t["out_proj.weight"], num_k_heads=hk, num_v_heads=hv, head_k_dim=dk,
            head_v_dim=dv, tp_size=tp, tp_rank=r,
        )
        w["norm"] = t["norm.weight"]
        w["dk"], w["dv"] = dk, dv
        w["consts"] = gdn.prepare_gdn_conv_constants(w["conv_weight"], dtype=torch.float32)
        w["params"] = dev.prepare_device_params(
            conv_weight=w["conv_weight"], A_log=w["A_log"], dt_bias=w["dt_bias"],
            norm_weight=w["norm"], norm_eps=cfg.rms_norm_eps, num_k_heads=w["num_k_heads"],
            num_v_heads=w["num_v_heads"], head_k_dim=dk, head_v_dim=dv,
        )
        ranks.append(w)
    return ranks


def host_step(w, qkvz, ba, conv, ssm, eps, **kw):
    return gdn.gdn_layer_forward(
        qkvz.float(), ba.float(), conv, ssm, conv_consts=w["consts"], A_log=w["A_log"],
        dt_bias=w["dt_bias"], norm_weight=w["norm"], norm_eps=eps,
        num_k_heads=w["num_k_heads"], num_v_heads=w["num_v_heads"], head_k_dim=w["dk"],
        head_v_dim=w["dv"], recurrence="loop", **kw,
    )


def pad_ba(ba, hv):
    width, off = dev.ba_layout(hv)
    out = ba.new_zeros((*ba.shape[:-1], width))
    out[..., :hv] = ba[..., :hv]
    out[..., off : off + hv] = ba[..., hv:]
    return out


# Decode variants: (state storage rounding, compute dtype, extra rounding hook)
def _r16(x):
    return x.half().float()


def _hilo_dl16(x):
    hi, lo = dev.split_hilo(x, dl16=True)
    return dev.join_hilo(hi, lo)


def _hilo_fp16(x):
    return dev.join_hilo(*dev.split_hilo(x))


VARIANTS = {
    "state_hilo_dl16": dict(state=_hilo_dl16, compute=torch.float32),
    "state_hilo_fp16": dict(state=_hilo_fp16, compute=torch.float32),
    "fp32": dict(state=None, compute=torch.float32),
    "state_fp16": dict(state=_r16, compute=torch.float32),
    "state_dl16": dict(state=dev.round_dl16, compute=torch.float32),
    "compute_fp16": dict(state=_r16, compute=torch.float16),
}


def study_decode(cfg, ranks, acts, steps, variants):
    eps = cfg.rms_norm_eps
    hv, dk, dv = ranks[0]["num_v_heads"], ranks[0]["dk"], ranks[0]["dv"]
    c = ranks[0]["conv_weight"].shape[0]
    res = {v: {} for v in variants}
    states_at = {}
    state = {}
    for r, w in enumerate(ranks):
        state[(r, "ref")] = (torch.zeros(1, c, 3), torch.zeros(1, hv, dv, dk))
        for v in variants:
            state[(r, v)] = (torch.zeros(1, 3, c, dtype=torch.float16), torch.zeros(1, hv, dv, dk))
    worst = {v: 0.0 for v in variants}
    for t in range(steps):
        h = acts[t : t + 1]
        outs = {"ref": 0}
        ys = {}
        for r, w in enumerate(ranks):
            qkvz = proj16(h, w["in_proj_qkvz"])
            ba = proj16(h, w["in_proj_ba"])
            conv, ssm = state[(r, "ref")]
            ref = host_step(w, qkvz[None], ba[None], conv, ssm, eps)
            state[(r, "ref")] = (ref.conv_state, ref.ssm_state)
            y_ref = ref.output[0].half()  # host op returns the activation dtype
            ys[(r, "ref")] = y_ref
            outs["ref"] = outs["ref"] + y_ref.float() @ w["out_proj"].t()
            for v in variants:
                spec = VARIANTS[v]
                conv_d, ssm_d = state[(r, v)]
                y, conv_d, ssm_d = dev.decode_step_from_params(
                    qkvz, pad_ba(ba, hv), conv_d, ssm_d, w["params"], compute_dtype=spec["compute"]
                )
                ssm_d = ssm_d.float()
                if spec["state"] is not None:
                    ssm_d = spec["state"](ssm_d)
                state[(r, v)] = (conv_d, ssm_d)
                ys[(r, v)] = y
                outs[v] = outs.get(v, 0) + y.float() @ w["out_proj"].t()
        for v in variants:
            e = err(outs[v], outs["ref"])
            worst[v] = max(worst[v], e["rel"])
            if t + 1 in CHECK or t + 1 == steps:
                y_e = err(torch.cat([ys[(r, v)] for r in range(len(ranks))], -1),
                          torch.cat([ys[(r, "ref")] for r in range(len(ranks))], -1))
                s_e = err(torch.cat([state[(r, v)][1] for r in range(len(ranks))], 1),
                          torch.cat([state[(r, "ref")][1] for r in range(len(ranks))], 1))
                res[v][t + 1] = {"y": y_e, "layer_out": e, "ssm": s_e, "worst_layer_rel": worst[v]}
        if t + 1 == 512:
            states_at[512] = {r: tuple(x.clone() for x in state[(r, "ref")]) for r in range(len(ranks))}
        if (t + 1) % 256 == 0:
            print(f"  decode step {t + 1}", flush=True)
    return res, states_at


def qkvgb(w, qkvz, ba, conv_state):
    """fp32 host conv/l2norm/gates for a T-token chunk (inputs of the WY form)."""
    hk, hv, dk, dv = w["num_k_heads"], w["num_v_heads"], w["dk"], w["dv"]
    mixed, z, b, a = gdn.gdn_split_projections(qkvz.float(), ba.float(), hk, hv, dk, dv)
    conv_out, new_conv = gdn.gdn_conv_prefill(mixed, conv_state, w["consts"])
    q, k, v = gdn.gdn_split_normalize(conv_out, hk, hv, dk, dv)
    g, beta = gdn.gdn_gates(a, b, w["A_log"], w["dt_bias"])
    return q, k, v, g, beta, new_conv


_F16, _DL16 = dev.emulated_mm("fp16"), dev.emulated_mm("dl16")
# chunk-form variants: inverse form x matmul precision (mm_inv: the (I+A)^-1 matmuls)
MMS = {
    "nil_exact": dict(inverse="nilpotent", mm=torch.matmul),
    "block_exact": dict(inverse="block", mm=torch.matmul),
    "block_fp16": dict(inverse="block", mm=_F16),
    "block_dl16": dict(inverse="block", mm=_DL16),
    "block_fp16_inv32": dict(inverse="block", mm=_F16, mm_inv=torch.matmul),
    "block_dl16_inv32": dict(inverse="block", mm=_DL16, mm_inv=torch.matmul),
}


def study_prefill(cfg, ranks, acts, total):
    res = {}
    for name, mm in MMS.items():
        res[name] = {}
    for r, w in enumerate(ranks):
        qkvz = proj16(acts[:total], w["in_proj_qkvz"])[None]
        ba = proj16(acts[:total], w["in_proj_ba"])[None]
        c = w["conv_weight"].shape[0]
        q, k, v, g, beta, _ = qkvgb(w, qkvz, ba, torch.zeros(1, c, 3))
        s0 = torch.zeros(1, w["num_v_heads"], w["dv"], w["dk"])
        out_ref, _, inter = gdn.gdn_recurrence(q, k, v, g, beta, s0, return_intermediate_states=True)
        for name, mm in MMS.items():
            for n in (512, total):
                out, st = dev.gdn_prefill_device(q[:, :n], k[:, :n], v[:, :n], g[:, :n], beta[:, :n],
                                                 s0, **mm)
                cell = res[name].setdefault(n, {"core": [], "ssm": []})
                cell["core"].append(err(out, out_ref[:, :n]))
                cell["ssm"].append(err(st, inter[:, n - 1]))
    for name in res:
        for n, cell in res[name].items():
            res[name][n] = {key: {"max_abs": max(e["max_abs"] for e in v),
                                  "rel": max(e["rel"] for e in v)} for key, v in cell.items()}
    return res


def study_verify(cfg, ranks, acts, states_at, t=16, start=512):
    parents = [-1, 0, 0, 1, 1, 2, 3, 3, 4, 5, 6, 7, 8, 9, 10, 11][:t]
    res = {}
    for r, w in enumerate(ranks):
        conv0, ssm0 = states_at[start][r]
        h = acts[start : start + t]
        qkvz = proj16(h, w["in_proj_qkvz"])[None]
        ba = proj16(h, w["in_proj_ba"])[None]
        q, k, v, g, beta, _ = qkvgb(w, qkvz, ba, conv0)
        _, _, inter = gdn.gdn_recurrence(q, k, v, g, beta, ssm0, return_intermediate_states=True)
        out_ref, _ = gdn.gdn_recurrence(q, k, v, g, beta, ssm0)
        tr = lambda x: x.transpose(1, 2)  # noqa: E731
        for name, mm in MMS.items():
            for kind, mask in (("chain", dev.causal_mask(t)), ("tree", dev.ancestor_mask(parents))):
                out, _, states = dev.gdn_chunk_device(
                    tr(q), tr(k), tr(v), tr(g.unsqueeze(-1)), tr(beta.unsqueeze(-1)), ssm0, mask,
                    return_states=True, final_row=None, **mm,
                )
                if kind == "chain":
                    o_ref, s_ref = out_ref, inter
                else:  # tree inputs reuse the chain tokens along each root path
                    o_ref, s_ref = [], []
                    for node in range(t):
                        path, j = [], node
                        while j >= 0:
                            path.append(j)
                            j = parents[j]
                        idx = torch.tensor(path[::-1])
                        o, s = gdn.gdn_recurrence(q[:, idx], k[:, idx], v[:, idx], g[:, idx],
                                                  beta[:, idx], ssm0)
                        o_ref.append(o[:, -1])
                        s_ref.append(s)
                    o_ref = torch.stack(o_ref, 1)
                    s_ref = torch.stack(s_ref, 1)
                cell = res.setdefault(name, {}).setdefault(kind, {"core": [], "ssm": []})
                cell["core"].append(err(out.transpose(1, 2), o_ref))
                cell["ssm"].append(err(states.transpose(1, 2), s_ref))
    for name in res:
        for kind, cell in res[name].items():
            res[name][kind] = {key: {"max_abs": max(e["max_abs"] for e in v),
                                     "rel": max(e["rel"] for e in v)} for key, v in cell.items()}
    return res


def stage_study(args):
    cfg = text_config()
    data = torch.load(args.acts)
    report = {}
    for li in args.layers:
        acts = data["acts"][li].float()
        steps = min(args.tokens, acts.shape[0])
        print(f"layer {li}: {steps} steps", flush=True)
        ranks = layer_ranks(cfg, li, args.tp)
        t0 = time.time()
        dec, states_at = study_decode(cfg, ranks, acts, steps, args.variants)
        print(f"  decode {time.time() - t0:.0f}s", flush=True)
        entry = {"decode": dec}
        if steps >= 512 and not args.decode_only:
            entry["prefill"] = study_prefill(cfg, ranks, acts, steps)
            entry["verify"] = study_verify(cfg, ranks, acts, states_at)
        report[li] = entry
        json.dump(report, open(args.out, "w"), indent=1)
    print(json.dumps(report, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["acts", "study"], required=True)
    ap.add_argument("--layers", type=int, nargs="+", default=[0, 16, 32, 48, 62])
    ap.add_argument("--tokens", type=int, default=2048)
    ap.add_argument("--tp", type=int, default=4)
    ap.add_argument("--acts", default="gdn_study_acts.pt")
    ap.add_argument("--out", default="gdn_study_report.json")
    ap.add_argument("--variants", nargs="*", default=list(VARIANTS))
    ap.add_argument("--threads", type=int, default=48)
    ap.add_argument("--decode-only", action="store_true")
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    if args.stage == "acts":
        stage_acts(args)
    else:
        stage_study(args)


if __name__ == "__main__":
    main()
