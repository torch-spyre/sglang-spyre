"""Build ``tests/data/realistic16_cases.json``: the realistic bench (``tests/data/realistic_cases.json``) extended to
16 prompts so batch 4 and batch 8 run full groups (B8: 2 groups, B4: 4 groups).

Rows 0-9 are the 10 realistic cases unchanged (same ids, checked by prompt_sha256). Rows 10-15 are built the same way
(eat-spyre n1_tools build_realistic_cases.py): HumanEval 5-7, then the SECOND SPEED-Bench row (sha256(question_id)
order, <= MAX_PROMPT tokens) of the categories coding, math, qa.

Usage (pod, offline): python build_realistic16_cases.py HUMANEVAL.parquet SPEED.parquet REALISTIC10.json OUT
"""

import hashlib
import json
import sys

import pyarrow.parquet as pq
from transformers import AutoTokenizer

TARGET = "/home/galbloch/hub/models--Qwen--Qwen3.8-27B/snapshots/37561816e66b5b9153b1b64c10968c18c1e6f4a0"
HEADER = "Complete the following Python function. Return the complete function implementation.\n\n```python\n"
PLACEHOLDER = "FULL BENCHMARK"
MAX_PROMPT = 1536
SPEED_SHA = "bb5ddc59"


def encode(tok, msgs):
    text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=True,
                                   reasoning_effort="xhigh")
    return text, tok.encode(text, add_special_tokens=False)


def main():
    he_path, speed_path, base_path, out = sys.argv[1:5]
    raw = open(speed_path, "rb").read()
    assert hashlib.sha256(raw).hexdigest().startswith(SPEED_SHA), "unexpected SPEED-Bench qualitative parquet"
    tok = AutoTokenizer.from_pretrained(TARGET)
    cases = json.load(open(base_path))
    assert len(cases) == 10
    he = pq.read_table(he_path).to_pylist()
    for c, r in zip(cases[:5], he[:5]):  # the builder is the same: re-derive the originals and check them
        text, ids = encode(tok, [{"role": "user", "content": HEADER + r["prompt"] + "\n```"}])
        assert ids == c["input_ids"] and hashlib.sha256(text.encode()).hexdigest() == c["prompt_sha256"], c["subject"]
    for r in he[5:8]:
        msgs = [{"role": "user", "content": HEADER + r["prompt"] + "\n```"}]
        text, ids = encode(tok, msgs)
        cases.append(dict(subject=r["task_id"], workload="humaneval", messages=msgs, input_ids=ids,
                          prompt_sha256=hashlib.sha256(text.encode()).hexdigest()))
    by = {}
    for r in pq.read_table(speed_path).to_pylist():
        first = r["turns"][0] if r["turns"] else ""
        if "cais/hle" in str(r.get("source")) or not first or first.startswith(PLACEHOLDER):
            continue
        by.setdefault(r["category"], []).append(r)
    have = {c["subject"] for c in cases}
    for cat in ("coding", "math", "qa"):
        taken = 0
        for r in sorted(by[cat], key=lambda e: hashlib.sha256(str(e["question_id"]).encode()).hexdigest()):
            msgs = [{"role": "system", "content": "You are a helpful assistant."},
                    {"role": "user", "content": r["turns"][0]}]
            text, ids = encode(tok, msgs)
            if len(ids) > MAX_PROMPT:
                continue
            taken += 1
            if taken == 2:
                subj = f"speed-{cat}-{r['question_id']}"
                assert subj not in have
                cases.append(dict(subject=subj, workload="speed", category=cat, messages=msgs, input_ids=ids,
                                  prompt_sha256=hashlib.sha256(text.encode()).hexdigest()))
                break
    assert len(cases) == 16, len(cases)
    json.dump(cases, open(out, "w"), indent=1)
    for c in cases:
        print(c["subject"], len(c["input_ids"]), "prompt tokens", flush=True)


if __name__ == "__main__":
    main()
