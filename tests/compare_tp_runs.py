#!/usr/bin/env python3
"""TP consistency gate: compare ``mmlu_sglang_vs_vllm_bench.py`` result JSONs of TP1/TP2/TP4 runs.

    python tests/compare_tp_runs.py sg-tp1.json sg-tp2.json sg-tp4.json

The first file is the reference. Every case must give the same answer letter; texts are compared too
and a divergence is reported with its character position (fp16 near-ties between the TP layouts'
reduction orders can flip a late token). Exit 1 when an answer letter differs.
"""

import json
import sys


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
