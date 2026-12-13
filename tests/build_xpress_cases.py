"""Build the spec-decode bench cases for Qwen3-8B (recipe max_model_len 512): token ids shared by both stacks.

Cases: spyre-inference tests/e2e/test_xpress_v2.py QWEN3_PROMPTS (raw text, as upstream's quality gate), then the
realistic set (sglang-spyre tests/data/realistic_cases.json: HumanEval 0-4 + SPEED-Bench first turns) re-encoded with
the Qwen3-8B chat template (add_generation_prompt, thinking on = Qwen3 default), kept when prompt + NEW + 16 fits 512.
Usage: python build_cases.py TOKENIZER_DIR REALISTIC_JSON OUT_JSON
"""
import json
import sys

from transformers import AutoTokenizer

NEW, CTX, SLOTS = 128, 512, 16
UPSTREAM = [
    "Continue counting by ones, separated by commas:\n1, 2, 3, 4, 5,",
    "What are the main businesses of IBM? Answer in one sentence.",
    "Read the following context. " + "IBM develops computers, software, and consulting services. " * 16
    + "\nName the company described above:",
    "2, 4, 6, 8,",
]

tok_dir, realistic, out = sys.argv[1:4]
tok = AutoTokenizer.from_pretrained(tok_dir)
cases = [dict(subject=f"upstream/{i}", workload="upstream", input_ids=tok.encode(p)) for i, p in enumerate(UPSTREAM)]
for c in json.load(open(realistic)):
    text = tok.apply_chat_template(c["messages"], tokenize=False, add_generation_prompt=True)
    ids = tok.encode(text, add_special_tokens=False)
    if len(ids) + NEW + SLOTS <= CTX:
        cases.append(dict(subject=c["subject"], workload=c["workload"], input_ids=ids))
    else:
        print("skip (too long for 512):", c["subject"], len(ids))
json.dump(cases, open(out, "w"))
print(len(cases), "cases:", [(c["subject"], len(c["input_ids"])) for c in cases])
