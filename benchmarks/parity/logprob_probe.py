#!/usr/bin/env python3
"""logprob_probe.py <base_url> <trace.jsonl> <out.json> [n=20] [max_tokens=64]

Greedy /v1/completions with logprobs=2 for the first n trace prompts (sequential), saving per request the
generated tokens and each step's top-2 (token, logprob). Works against vLLM and SGLang OpenAI servers.
compare: logprob_probe.py --compare ref.json cand.json  -> per request: first divergence step and the
reference's top-1 - top-2 logprob gap there (a near-tie when <= 0.125 nats, the campaign's 4-ULP rule).
"""
import json
import sys
import urllib.request

MODEL = "ibm-granite/granite-3.3-8b-instruct"


def run(base, trace, out, n=20, max_tokens=64):
    recs = [json.loads(l) for l in open(trace)][:n]
    res = []
    for i, r in enumerate(recs):
        body = {"model": MODEL, "prompt": r["prompt"], "max_tokens": min(max_tokens, int(r["output_tokens"])),
                "temperature": 0, "logprobs": 2, "ignore_eos": True}
        req = urllib.request.Request(base.rstrip("/") + "/v1/completions", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=3600) as f:
            d = json.load(f)
        lp = d["choices"][0]["logprobs"]
        steps = []
        for tok, top in zip(lp["tokens"], lp["top_logprobs"]):
            items = sorted((top or {}).items(), key=lambda kv: -kv[1])[:2]
            steps.append({"tok": tok, "top2": items})
        res.append({"i": i, "text": d["choices"][0]["text"], "steps": steps})
        print(f"req {i}: {len(steps)} tokens", flush=True)
    json.dump(res, open(out, "w"))


def compare(ref_path, cand_path):
    ref, cand = json.load(open(ref_path)), json.load(open(cand_path))
    exact = ties = bad = 0
    for a, b in zip(ref, cand):
        sa, sb = a["steps"], b["steps"]
        k = next((j for j in range(min(len(sa), len(sb))) if sa[j]["tok"] != sb[j]["tok"]), None)
        if k is None:
            exact += 1
            print(f"req {a['i']}: exact ({len(sa)} tokens)")
            continue
        top2 = sa[k]["top2"]
        gap = top2[0][1] - top2[1][1] if len(top2) > 1 else float("inf")
        second = len(top2) > 1 and top2[1][0] == sb[k]["tok"]
        tie = gap <= 0.125 and second
        ties += tie
        bad += not tie
        print(f"req {a['i']}: diverges at step {k}/{len(sa)}: ref {sa[k]['tok']!r} cand {sb[k]['tok']!r} "
              f"ref gap {gap:.4f} cand=ref-2nd {second} -> {'near-tie' if tie else 'NOT A TIE'}")
    print(f"exact {exact}, near-tie divergences {ties}, real divergences {bad} of {len(ref)}")


if __name__ == "__main__":
    if sys.argv[1] == "--compare":
        compare(sys.argv[2], sys.argv[3])
    else:
        a = sys.argv[1:]
        run(a[0], a[1], a[2], *(int(x) for x in a[3:5]))
