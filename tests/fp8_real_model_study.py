"""Card-free real-weights study of the W8A8 fp8 linears (``custom_ops/fp8_linear.py``) on Qwen3.8-27B.

HF transformers runs the real checkpoint on the host in fp32 with every target linear replaced by one of two
emulations of the card:

- ``fp16``: the card's fp16 linear (inputs and weights rounded to fp16, fp32 sums, fp16 out);
- ``fp8``: ``fp8_linear.fp8_matmul`` with TP4 semantics: column-parallel layers (GDN in_proj_qkv / in_proj_z,
  attention q / k / v, MLP gate / up, LM head) quantize the full row (per-column weight scales make the shard
  split irrelevant); row-parallel layers (GDN out_proj, attention o_proj, MLP down_proj) split K into the 4
  rank slices, each with its own per-token scale, and sum the 4 fp16-unit partials (the all-reduce).
  GDN in_proj_b / in_proj_a stay fp16, as on the card.

Reported:
1. per linear kind, at real activations of the first ``--stat-prompts`` prompts (prefill): rel error of the fp8
   output vs the fp16 output on the same input, and the raw fp8 x fp8 sum's max (headroom below 65504);
2. per prompt, greedy ``--new`` tokens under each emulation: first answer letter (MMLU accuracy), agreed
   prefix length and the first-token top-1 / logit gap.

    python tests/fp8_real_model_study.py --output /home/galbloch/sgl-tp/eat/fp8-study.json
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch  # noqa: E402

from sglang_spyre_backend.custom_ops import fp8_linear as f8  # noqa: E402

TP = 4
COLUMN = ("in_proj_qkv", "in_proj_z", "q_proj", "k_proj", "v_proj", "gate_proj", "up_proj", "lm_head")
ROW = ("out_proj", "o_proj", "down_proj")
FP16_ONLY = ("in_proj_b", "in_proj_a")
KIND = {
    "in_proj_qkv": "gdn.in_proj_qkvz", "in_proj_z": "gdn.in_proj_qkvz", "out_proj": "gdn.out_proj",
    "q_proj": "attn.qkv_proj", "k_proj": "attn.qkv_proj", "v_proj": "attn.qkv_proj", "o_proj": "attn.o_proj",
    "gate_proj": "mlp.gate_up_proj", "up_proj": "mlp.gate_up_proj", "down_proj": "mlp.down_proj",
    "lm_head": "lm_head",
}

MODE = {"mode": "fp16", "stats": False}
STATS: dict = defaultdict(lambda: {"rel": [], "raw_max": 0.0, "x_amax_over_rms": []})


def _fp16_linear(x, w16):
    return (x.half().float() @ w16.t()).half()


class EmuLinear(torch.nn.Module):
    def __init__(self, name: str, linear: torch.nn.Linear):
        super().__init__()
        self.short = name.rsplit(".", 1)[-1]
        self.kind = KIND.get(self.short)
        w = linear.weight.detach().float()
        # fp16-valued fp32 weight (the card's fp16 weight), [N, K]
        self.w16 = w.half().float()
        self.shards = []
        if self.short in COLUMN or self.short in ROW:
            k = w.shape[1]
            splits = [slice(None)] if self.short in COLUMN else [
                slice(r * k // TP, (r + 1) * k // TP) for r in range(TP)
            ]
            for sl in splits:
                codes, scale = f8.quantize_weight_kn(w[:, sl])
                self.shards.append((sl, codes.float(), scale))
        del w

    def _fp8(self, x2):
        outs = []
        for sl, codes_f, scale in self.shards:
            xs_in = x2[:, sl]
            xq, xs = f8.quantize_activation(xs_in)
            raw32 = xq.float() @ codes_f
            raw = raw32.half()
            if MODE["stats"]:
                st = STATS[self.kind]
                st["raw_max"] = max(st["raw_max"], float(raw32.abs().max()))
            outs.append(((raw * xs) * scale).float())
        y = sum(outs)
        return y.half()

    def forward(self, x):
        shape = x.shape
        x2 = x.reshape(-1, shape[-1])
        if MODE["mode"] == "fp8" and self.shards:
            y = self._fp8(x2)
            if MODE["stats"]:
                ref = _fp16_linear(x2, self.w16)
                st = STATS[self.kind]
                rel = float((y.float() - ref.float()).norm() / ref.float().norm().clamp_min(1e-12))
                st["rel"].append(rel)
                if not torch.isfinite(ref.float()).all():
                    st["ref_nonfinite"] = st.get("ref_nonfinite", 0) + 1
                xa = x2.float().abs()
                st["x_amax_over_rms"].append(float((xa.amax(-1) / x2.float().pow(2).mean(-1).sqrt().clamp_min(1e-12)).max()))
                st["x_absmax"] = max(st.get("x_absmax", 0.0), float(xa.max()))
                y = ref  # stats pass: the fp16 path feeds the next layer, so every layer sees fp16-stack inputs
        else:
            y = _fp16_linear(x2, self.w16)
        return y.float().reshape(*shape[:-1], y.shape[-1])


def convert(model):
    names = []
    for name, mod in list(model.named_modules()):
        for child_name, child in list(mod.named_children()):
            full = f"{name}.{child_name}" if name else child_name
            if isinstance(child, torch.nn.Linear) and "visual" not in full:
                short = child_name
                if short in COLUMN or short in ROW or short in FP16_ONLY:
                    emu = EmuLinear(full, child)
                    kind = KIND.get(short)
                    part = {"gdn": "gdn", "attn": "attn", "mlp": "mlp", "lm_head": "lm_head"}.get(
                        (kind or "").split(".")[0])
                    if part is not None and part not in f8.parts():
                        emu.shards = []  # this part stays fp16 (SPYRE_FP8_PARTS)
                    setattr(mod, child_name, emu)
                    names.append(full)
    return names


def first_letter(text):
    from mmlu_sglang_vs_vllm_bench import first_letter as fl

    return fl(text)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="Qwen/Qwen3.8-27B")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--new", type=int, default=12)
    p.add_argument("--stat-prompts", type=int, default=3)
    p.add_argument("--extra-index", default="1,2", help="extra test indexes per cached subject")
    p.add_argument("--stats-only", action="store_true", help="only the per-linear stats (prefill of the first prompts)")
    p.add_argument("--cases-file", type=Path, help="JSON [[subject, index], ...] (eat/quality_cases.json)")
    args = p.parse_args()

    from transformers import AutoModelForCausalLM, AutoTokenizer
    from mmlu_sglang_vs_vllm_bench import CASES, MMLU_REVISION, ANSWER_LABELS, build_prompt
    from datasets import load_dataset

    tok = AutoTokenizer.from_pretrained(args.model)
    subjects = list(dict.fromkeys([s for s, _ in CASES] + ["high_school_mathematics"]))
    items = [(s, i) for s, i in CASES]
    for s in subjects:
        for i in (int(v) for v in args.extra_index.split(",") if v):
            items.append((s, i))
    if args.cases_file:
        items = [tuple(v) for v in json.loads(args.cases_file.read_text())]
    cases = []
    for s, i in items:
        row = load_dataset("cais/mmlu", s, split="test", revision=MMLU_REVISION)[i]
        prompt = build_prompt(row["question"], row["choices"])
        cases.append(dict(subject=s, index=i, answer=ANSWER_LABELS[row["answer"]],
                          ids=tok.encode(prompt, add_special_tokens=True)))
    t0 = time.time()
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float32).eval()
    names = convert(model)
    print(f"loaded + converted {len(names)} linears in {time.time() - t0:.0f}s", flush=True)

    if args.stats_only:
        MODE["mode"], MODE["stats"] = "fp8", True
        for c in cases[: args.stat_prompts]:
            with torch.no_grad():
                model(torch.tensor([c["ids"]]))
        args.output.write_text(json.dumps(dict(stats=_stats(), act_max=f8.act_max(), w_max=f8.w_max()), indent=1))
        print(json.dumps(_stats(), indent=1))
        print("STUDY_DONE", flush=True)
        return

    results = []
    for ci, c in enumerate(cases):
        row = {k: c[k] for k in ("subject", "index", "answer")}
        ids = torch.tensor([c["ids"]])
        for mode in ("fp16", "fp8"):
            MODE["mode"], MODE["stats"] = mode, False
            t = time.time()
            with torch.no_grad():
                out = model.generate(ids, max_new_tokens=args.new, do_sample=False, output_scores=True,
                                     return_dict_in_generate=True)
                if mode == "fp8" and ci < args.stat_prompts:
                    MODE["stats"] = True
                    model(ids)
                    MODE["stats"] = False
            new = out.sequences[0, ids.shape[1]:].tolist()
            s0 = out.scores[0][0].float()
            top = torch.topk(s0, 2)
            gaps = []
            for sc in out.scores:
                tv = torch.topk(torch.log_softmax(sc[0].float(), -1), 2).values
                gaps.append(float(tv[0] - tv[1]))
            row[mode] = dict(ids=new, text=tok.decode(new), letter=first_letter(tok.decode(new)),
                             top1=int(top.indices[0]), gap=float(top.values[0] - top.values[1]),
                             gaps=gaps, seconds=time.time() - t)
        a, b = row["fp16"]["ids"], row["fp8"]["ids"]
        n = 0
        while n < min(len(a), len(b)) and a[n] == b[n]:
            n += 1
        row["agreed_prefix"] = n
        # The fp16 top-2 logprob gap where fp8 first diverges (a near-tie flip if small).
        row["fp16_gap_at_divergence"] = row["fp16"]["gaps"][n] if n < min(len(a), len(b)) else None
        results.append(row)
        print(f"[study] {c['subject']}#{c['index']} ans={c['answer']} fp16={row['fp16']['letter']} "
              f"fp8={row['fp8']['letter']} prefix={n}/{len(a)} fp16={row['fp16']['text']!r} "
              f"fp8={row['fp8']['text']!r}", flush=True)
        args.output.write_text(json.dumps(dict(results=results, stats=_stats()), indent=1))

    acc = {m: sum(r[m]["letter"] == r["answer"] for r in results) / len(results) for m in ("fp16", "fp8")}
    agree = sum(r["fp16"]["letter"] == r["fp8"]["letter"] for r in results)
    div = [r["fp16_gap_at_divergence"] for r in results if r["fp16_gap_at_divergence"] is not None]
    summary = dict(n=len(results), accuracy=acc, letter_agreement=f"{agree}/{len(results)}",
                   parts=list(f8.parts()), divergences=len(div),
                   divergence_gap_median=statistics.median(div) if div else None,
                   mean_agreed_prefix=statistics.mean(r["agreed_prefix"] for r in results),
                   act_max=f8.act_max(), w_max=f8.w_max())
    args.output.write_text(json.dumps(dict(summary=summary, results=results, stats=_stats()), indent=1))
    print(json.dumps(summary, indent=1))
    print(json.dumps(_stats(), indent=1))
    print("STUDY_DONE", flush=True)


def _stats():
    out = {}
    for kind, st in STATS.items():
        if not st["rel"]:
            continue
        fin = [r for r in st["rel"] if r == r and r != float("inf")]
        out[kind] = dict(n=len(st["rel"]), nonfinite=len(st["rel"]) - len(fin),
                         ref_nonfinite=st.get("ref_nonfinite", 0),
                         rel_mean=statistics.mean(fin) if fin else None, rel_max=max(fin) if fin else None,
                         raw_max=st["raw_max"], fp16_headroom=65504.0 / max(st["raw_max"], 1e-9),
                         x_amax_over_rms_max=max(st["x_amax_over_rms"]), x_absmax=st.get("x_absmax"))
    return out


if __name__ == "__main__":
    main()
