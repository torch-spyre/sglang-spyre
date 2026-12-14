"""Build ``tests/data/realistic_cases.json``: the realistic Spyre spec-decode bench (``--bench realistic``).

EAGLE-like workloads within the card limits (bs1, TP4, 128 new tokens, stop at EOS), prompts built exactly as the
H100 eat-flash evals build them (work/eat-flash/ccc/eval/build_prompts.py, build_speed.py):

* HumanEval 0-4 (openai/openai_humaneval test parquet): user turn = HEADER + prompt + '\\n```', chat template with
  ``add_generation_prompt=True, enable_thinking=True, reasoning_effort='xhigh'``;
* SPEED-Bench qualitative (nvidia/SPEED-Bench @fa4e669, sha256 bb5ddc59...) first turns, system "You are a helpful
  assistant.", same template flags. Gated HLE rows and rows whose first turn is a placeholder (needs an external
  fetch) are skipped. One row per category for coding / math / qa / reasoning / writing; within a category, rows
  sorted by sha256(question_id) (build_speed.py's order) and the first one under MAX_PROMPT tokens taken.

Usage (pod, offline; the parquets are copied in): python build_realistic_cases.py HUMANEVAL.parquet SPEED.parquet OUT
"""

import hashlib
import json
import sys

import pyarrow.parquet as pq
from transformers import AutoTokenizer

TARGET = "/home/galbloch/hub/models--Qwen--Qwen3.8-27B/snapshots/37561816e66b5b9153b1b64c10968c18c1e6f4a0"
HEADER = "Complete the following Python function. Return the complete function implementation.\n\n```python\n"
PLACEHOLDER = "FULL BENCHMARK"  # SPEED-Bench's unresolved-turn marker (494/880 rows need an external fetch)
CATEGORIES = ("coding", "math", "qa", "reasoning", "writing")  # mixed coding / math / QA, short first turns
MAX_PROMPT = 1536  # the bench runs --context-length 2048 with 128 new tokens
SPEED_SHA = "bb5ddc59"


def encode(tok, msgs):
    text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=True,
                                   reasoning_effort="xhigh")
    return text, tok.encode(text, add_special_tokens=False)


def main():
    he_path, speed_path, out = sys.argv[1:4]
    raw = open(speed_path, "rb").read()
    assert hashlib.sha256(raw).hexdigest().startswith(SPEED_SHA), "unexpected SPEED-Bench qualitative parquet"
    tok = AutoTokenizer.from_pretrained(TARGET)
    cases = []
    for r in pq.read_table(he_path).to_pylist()[:5]:
        msgs = [{"role": "user", "content": HEADER + r["prompt"] + "\n```"}]
        text, ids = encode(tok, msgs)
        cases.append(dict(subject=r["task_id"], workload="humaneval", messages=msgs, input_ids=ids,
                          prompt_sha256=hashlib.sha256(text.encode()).hexdigest()))
    rows = pq.read_table(speed_path).to_pylist()
    by = {}
    for r in rows:
        first = r["turns"][0] if r["turns"] else ""
        if "cais/hle" in str(r.get("source")) or not first or first.startswith(PLACEHOLDER):
            continue
        by.setdefault(r["category"], []).append(r)
    for cat in CATEGORIES:
        for r in sorted(by[cat], key=lambda e: hashlib.sha256(str(e["question_id"]).encode()).hexdigest()):
            msgs = [{"role": "system", "content": "You are a helpful assistant."},
                    {"role": "user", "content": r["turns"][0]}]
            text, ids = encode(tok, msgs)
            if len(ids) <= MAX_PROMPT:
                break
        cases.append(dict(subject=f"speed-{cat}-{r['question_id']}", workload="speed", category=cat,
                          messages=msgs, input_ids=ids, prompt_sha256=hashlib.sha256(text.encode()).hexdigest()))
    json.dump(cases, open(out, "w"), indent=1)
    print("categories", sorted(by), flush=True)
    for c in cases:
        print(c["subject"], len(c["input_ids"]), "prompt tokens", flush=True)


if __name__ == "__main__":
    main()
