"""Card probe: the XPress drafter (xpress_spyre.SpyreXPressDrafter) at the Qwen3-8B-XPress-b16 shapes on ONE card
vs the same drafter on the host in fp32 (random weights unless --ckpt; the target head / table random).

Reports the block hidden rows' relative error, the base logits' relative error, the draft-token agreement (base argmax
and refined) and the median card propose time. ``PROBE_RESULT=<json>`` at the end. The card's draft only needs to
be close (the target verifies), but the graphs must compile, run without CPU fallback, and agree to fp16 noise.

Usage (card job, under the card's flock, SPYRE_DEVICES=<card>): python -u tests/xpress_card_probe.py [--ckpt DIR]
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import time
import warnings

os.environ.setdefault("TORCH_DEVICE_BACKEND_AUTOLOAD", "0")
os.environ.pop("SPYRE_KERNEL_CACHE", None)
for _k, _v in dict(RANK="0", WORLD_SIZE="1", LOCAL_RANK="0", LOCAL_WORLD_SIZE="1").items():
    os.environ.setdefault(_k, _v)

from sglang_spyre_backend import spyre_compile_guard  # noqa: E402

os.environ.setdefault("SPYRE_COMPILE_DETERMINISTIC", "1")  # this probe keeps the fixed CP-SAT plans
spyre_compile_guard.set_env_defaults()  # deterministic CP-SAT: env before torch_spyre is imported
import torch  # noqa: E402
import torch_spyre  # noqa: E402

torch_spyre._autoload()
spyre_compile_guard.install()

from sglang_spyre_backend import xpress_spyre as xs  # noqa: E402


def mark(msg):
    print(f"PROBE_MARK {time.strftime('%H:%M:%S')} {msg}", flush=True)


QWEN3_8B_XPRESS = dict(
    architectures=["Qwen3XPressModel"], model_type="qwen3", attention_bias=False, block_size=16,
    dflash_config=dict(mask_token_id=151669, target_layer_ids=[1, 9, 17, 25, 33]), head_dim=128, hidden_size=4096,
    intermediate_size=12288, layer_types=["full_attention"] * 5, num_attention_heads=32, num_hidden_layers=5,
    num_key_value_heads=8, num_target_layers=36, rms_norm_eps=1e-6, rope_theta=1_000_000, vocab_size=151936,
    xpress_rank=256, xpress_mlp_hidden=512, xpress_block_size=16, xpress_num_passes=6, sample_from_anchor=False)


def random_checkpoint(hf, seed=0):
    g = torch.Generator().manual_seed(seed)
    H, I, V = hf["hidden_size"], hf["intermediate_size"], hf["vocab_size"]
    nh, nkv, D, r, m, B = (hf["num_attention_heads"], hf["num_key_value_heads"], hf["head_dim"], hf["xpress_rank"],
                           hf["xpress_mlp_hidden"], hf["block_size"])

    def w(*shape, s=None):
        return torch.randn(*shape, generator=g) * (s if s is not None else shape[-1] ** -0.5)

    def n(k):
        return 1.0 + 0.1 * torch.randn(k, generator=g)

    sd = {"fc.weight": w(H, len(hf["dflash_config"]["target_layer_ids"]) * H), "hidden_norm.weight": n(H),
          "norm.weight": n(H)}
    for i in range(hf["num_hidden_layers"]):
        p = f"layers.{i}."
        sd.update({p + "input_layernorm.weight": n(H), p + "post_attention_layernorm.weight": n(H),
                   p + "self_attn.q_proj.weight": w(nh * D, H), p + "self_attn.k_proj.weight": w(nkv * D, H),
                   p + "self_attn.v_proj.weight": w(nkv * D, H), p + "self_attn.o_proj.weight": w(H, nh * D),
                   p + "self_attn.q_norm.weight": n(D), p + "self_attn.k_norm.weight": n(D),
                   p + "mlp.gate_proj.weight": w(I, H), p + "mlp.up_proj.weight": w(I, H),
                   p + "mlp.down_proj.weight": w(H, I)})
    head = {"w1.weight": w(V, r, s=0.5), "down_h.weight": w(r, H), "down_g.weight": w(r, H),
            "in_proj.weight": w(r, 3 * r), "mix.L": w(r, B, B, s=0.2), "mlp.gate_proj.weight": w(m, r),
            "mlp.up_proj.weight": w(m, r), "mlp.down_proj.weight": w(r, m), "w2.weight": w(V, r, s=0.5)}
    cfg = xs.backbone_config(hf)
    from sglang_spyre_backend import dflash_spyre as ds

    backbone = ds.weights_from_state_dict(sd | xs._no_selector(), cfg)
    backbone.pop("selector", None)
    return cfg, backbone, head


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--prompt", type=int, default=120)
    ap.add_argument("--rounds", type=int, default=6)
    ap.add_argument("--iters", type=int, default=10)
    a = ap.parse_args()
    print("PROBE_MARK guard", spyre_compile_guard.state, flush=True)
    warnings.simplefilter("error", getattr(__import__("torch_spyre.ops.fallbacks", fromlist=["x"]), "FallbackWarning",
                                           Warning))
    if a.ckpt:
        hf, cfg, backbone, head_sd = xs.load_checkpoint(a.ckpt)
    else:
        hf = QWEN3_8B_XPRESS
        cfg, backbone, head_sd = random_checkpoint(hf)
    info = xs.validate(hf, target_hidden=hf["hidden_size"], target_vocab=hf["vocab_size"], target_layers=36,
                       num_draft_tokens=16)
    g = torch.Generator().manual_seed(1)
    V, H = hf["vocab_size"], hf["hidden_size"]
    embed = torch.randn(V, H, generator=g) * 0.02
    lm = torch.randn(V, H, generator=g) * 0.05
    dev = torch.device("spyre")
    mark("place")
    from sglang_spyre_backend.custom_ops.utils import convert
    from sglang_spyre_backend.custom_ops.weight_placement import _head_logits

    from sglang_spyre_backend.custom_ops.linear import LM_HEAD_ROW_ALIGN

    pad = -V % LM_HEAD_ROW_ALIGN  # SpyreLMHeadMethod's row padding (the target head's padded_weight_t)
    head_t = convert(torch.nn.functional.pad(lm, (0, 0, 0, pad)).t().contiguous().to(torch.float16), device=dev)
    logits_graph = torch.compile(_head_logits, backend="inductor", fullgraph=True, dynamic=False)

    def card_logits(x):
        return convert(logits_graph(x, head_t, None, 1), device="cpu").float()[:, :V]

    import copy

    card = xs.SpyreXPressDrafter(cfg, copy.deepcopy(backbone), head=xs.XPressHead.from_checkpoint(
        hf, head_sd, topc=info["topc"], dtype=torch.float16), passes=info["passes"], logits_fn=card_logits,
        embed=embed, device=dev, dtype=torch.float16, compile=True)
    host = xs.SpyreXPressDrafter(cfg, backbone, head=xs.XPressHead.from_checkpoint(
        hf, head_sd, topc=info["topc"], dtype=torch.float32), passes=info["passes"],
        logits_fn=lambda x: x.float() @ lm.t(), embed=embed, dtype=torch.float32)
    feats = torch.randn(a.prompt + 16 * a.rounds, len(cfg.target_layer_ids) * H, generator=g) * 2.0
    seen = {}
    for name, d in (("card", card), ("host", host)):
        orig = d.forward_block

        def spy(*args, _o=orig, _n=name, **kw):
            seen[_n] = _o(*args, **kw)
            return seen[_n]

        d.forward_block = spy
        d.reset(1, 512)
    mark("append")
    card.append([feats[: a.prompt]])
    host.append([feats[: a.prompt]])
    rows, n, anchor, new = [], a.prompt, 17, None
    for r in range(a.rounds):
        mark(f"round {r} card")
        tc = card.propose([anchor], [new])
        mark(f"round {r} host")
        th = host.propose([anchor], [new])
        hc, hh = convert(seen["card"], device="cpu").float(), seen["host"].float()
        rel = ((hc - hh).norm() / hh.norm()).item()
        bc, bh = card.last["base_draft"], host.last["base_draft"]
        rows.append(dict(round=r, hidden_rel=rel, base_agree=float((bc == bh).float().mean()),
                         refined_agree=float((tc == th).float().mean())))
        print(json.dumps(rows[-1]), flush=True)
        k = 1 + (r * 5) % 16
        new = feats[n : n + k]
        n += k
        anchor = int(th[0, 0])
    mark("timing")
    times = []
    for _ in range(a.iters):
        torch.spyre.synchronize()
        t = time.perf_counter()
        card.propose([anchor], [None])
        times.append(1e3 * (time.perf_counter() - t))
    res = dict(rows=rows, propose_ms_median=statistics.median(times), propose_ms=times,
               max_hidden_rel=max(x["hidden_rel"] for x in rows), mean_base_agree=statistics.mean(
                   x["base_agree"] for x in rows), mean_refined_agree=statistics.mean(x["refined_agree"] for x in rows))
    print("PROBE_RESULT=" + json.dumps(res), flush=True)


if __name__ == "__main__":
    main()
