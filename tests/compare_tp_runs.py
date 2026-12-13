#!/usr/bin/env python3
"""TP consistency gate: compare ``mmlu_sglang_vs_vllm_bench.py`` result JSONs of TP1/TP2/TP4 runs.

    python tests/compare_tp_runs.py sg-tp1.json sg-tp2.json sg-tp4.json

The first file is the reference. With BENCH_LOGPROBS=1 records (output_ids + top2), a token divergence passes
only as a near-tie (see NEAR_TIE_NATS); otherwise answers must match and texts are compared by character.
Exit 1 on a real divergence.
"""

import json
import sys

# The campaign's near-tie rule: a divergence is fp16 noise when the reference's top-1 - top-2 gap is
# <= 0.125 nats (4 fp16 ULP of a logit) and the candidate is one of the reference's top-2.
NEAR_TIE_NATS = 0.125


def _cases(path):
    data = json.load(open(path))
    rows = data["examples"]
    out = {}
    for r in rows:
        key = r.get("subject") or r.get("name")
        out[key] = r
    return out


def _text(r):
    return r.get("generated_text") or r.get("text") or ""


def _answer(r):
    return r.get("predicted")


def main(paths):
    ref = _cases(paths[0])
    bad = 0
    for path in paths[1:]:
        cand = _cases(path)
        for key, r in ref.items():
            c = cand.get(key)
            if c is None:
                print(f"{path}: {key} missing")
                bad += 1
                continue
            ia, ib = r.get("output_ids"), c.get("output_ids")
            if ia and ib and r.get("top2"):
                k = next((j for j in range(min(len(ia), len(ib))) if ia[j] != ib[j]), None)
                if k is None:
                    print(f"{path}: {key} identical ids ({len(ia)})")
                    continue
                top = r["top2"][k] or []
                gap = top[0][0] - top[1][0] if len(top) > 1 else float("inf")
                # The candidate must be one of the reference's top-2 (on an exact tie the reference's own pick
                # can be listed second).
                in_top2 = ib[k] in [t for _, t in top[:2]]
                tie = gap <= NEAR_TIE_NATS and in_top2
                bad += not tie
                print(f"{path}: {key} diverges at token {k}/{len(ia)}: ref gap {gap:.4f} nats, "
                      f"cand in ref top-2 {in_top2} -> {'near-tie' if tie else 'REAL'}")
                continue
            a, b = _text(r), _text(c)
            if a == b:
                print(f"{path}: {key} identical")
                continue
            k = next((i for i in range(min(len(a), len(b))) if a[i] != b[i]), min(len(a), len(b)))
            same_letter = _answer(r) == _answer(c)
            bad += not same_letter
            print(f"{path}: {key} diverges at char {k}/{len(a)}; answer {_answer(r)} vs {_answer(c)}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
