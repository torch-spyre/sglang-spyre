"""Compare two radix_mm_client.py results (e.g. radix ON vs OFF) request by request.

A request passes when the greedy token sequences are equal, or when they first diverge at an fp16
near-tie: in the baseline's top-2 at that step the other run's token is the 2nd choice and the
top-1/top-2 gap is <= --tie-nats (0.125 nats = 4 fp16 ULP at the logit scale, the rule of the
campaign's gate). Anything else is a real divergence. Also prints the hit rate and timing summaries.

usage: radix_compare.py <base.json> <test.json> [--phases e2e,seq,conc] [--tie-nats 0.125]
"""

import argparse
import json


def _seq(r, phase):
    if phase == "e2e":
        return [str(t) for t in r["ids"]], [[(str(t), lp) for t, lp in s] for s in r["top"]]
    return [t["token"] for t in r["tokens"]], [[(x, lp) for x, lp in t["top"]] for t in r["tokens"]]


def classify(base, test, phase, tie):
    a, atop = _seq(base, phase)
    b, btop = _seq(test, phase)
    n = min(len(a), len(b))
    i = next((k for k in range(n) if a[k] != b[k]), None)
    if i is None:
        return ("exact" if len(a) == len(b) else "exact-prefix"), None
    gaps = []
    for top, other in ((atop[i], b[i]), (btop[i], a[i])):
        if len(top) >= 2 and top[1][0] == other:
            gaps.append(top[0][1] - top[1][1])
    gap = min(gaps) if gaps else None
    return ("near-tie" if gap is not None and gap <= tie else "REAL"), dict(step=i, base=a[i], test=b[i], gap=gap)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("base")
    ap.add_argument("test")
    ap.add_argument("--phases", default="e2e,seq,conc")
    ap.add_argument("--tie-nats", type=float, default=0.125)
    a = ap.parse_args()
    A, B = json.load(open(a.base)), json.load(open(a.test))
    verdict = True
    for ph in a.phases.split(","):
        if ph not in A or ph not in B:
            continue
        kinds = {}
        for ra, rb in zip(A[ph], B[ph]):
            k, info = classify(ra, rb, ph, a.tie_nats)
            kinds[k] = kinds.get(k, 0) + 1
            if k != "exact":
                key = ra.get("id") or f'{ra["image"]} rep{ra["rep"]}'
                print(f"  {ph} {key}: {k} {info}")
            verdict &= k != "REAL"
        print(f"{ph}: {len(A[ph])} requests {kinds}")
        for s in ("_summary",):
            if ph + s in A and ph + s in B:
                for name, X in (("base", A), ("test", B)):
                    S = X[ph + s]
                    print(f"  {name}: TTFT p50 {S['ttft_ms_p50']:.0f} ms p99 {S['ttft_ms_p99']:.0f} ms mean {S['ttft_ms_mean']:.0f}; "
                          f"wall {S['wall_s']:.1f} s, out {S['out_tok_s']:.1f} tok/s, total {S['total_tok_s']:.0f} tok/s; "
                          f"cached {S['cached_tokens']}/{S['prompt_tokens']} = {100 * (S['hit_rate'] or 0):.1f}%")
    print("PASS" if verdict else "FAIL (real divergence)")


if __name__ == "__main__":
    main()
