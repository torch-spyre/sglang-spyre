"""Build tests/data/radix_spec_cases.json: a prefix-sharing workload for radix ON vs OFF with speculative decoding
(Qwen3-8B chat template). One shared system prompt (reference material = the decoded texts of HumanEval/0-3 and the
SPEED-Bench coding item of tests/data/xpress_cases.json, ~850 tokens) + 7 different user questions (the other
xpress cases), then 3 repeated requests (same system + question again). Every prompt shares the system prefix;
the repeats share the whole prompt but the last token.
Usage: python tests/build_radix_spec_cases.py <Qwen3-8B snapshot dir>
"""
import json
import os
import sys

from transformers import AutoTokenizer

HERE = os.path.dirname(os.path.abspath(__file__))
REF = ["HumanEval/0", "HumanEval/1", "HumanEval/2", "HumanEval/3", "speed-coding-cd4f5c325d534a3cb5e243c016f8f3b9"]
QUESTIONS = ["upstream/0", "upstream/1", "upstream/3", "speed-qa-7f463a3e532b49b88b5cffccdc680e05",
             "speed-reasoning-7a9f9338da464e73ad62de6f34688ca4", "speed-math-1e0e4ffd12524f2f8c5c4886db4c9768",
             "HumanEval/4"]
REPEATS = ["upstream/1", "speed-math-1e0e4ffd12524f2f8c5c4886db4c9768", "HumanEval/4"]


def main():
    tok = AutoTokenizer.from_pretrained(sys.argv[1])
    cases = {c["subject"]: c for c in json.load(open(os.path.join(HERE, "data", "xpress_cases.json")))}
    text = lambda s: tok.decode(cases[s]["input_ids"])  # noqa: E731
    system = ("You are a careful assistant for a Python team. Answer the user's question directly. The team's "
              "reference material follows.\n\n" + "\n\n---\n\n".join(text(s) for s in REF))
    out = []
    for i, s in enumerate(QUESTIONS + REPEATS):
        msgs = [{"role": "system", "content": system}, {"role": "user", "content": text(s)}]
        ids = tok.apply_chat_template(msgs, add_generation_prompt=True, enable_thinking=False)
        if not isinstance(ids, list):
            ids = list(ids["input_ids"])
        out.append(dict(subject=f"{i:02d}-{s}", question=s, repeat=i >= len(QUESTIONS), input_ids=[int(x) for x in ids]))
    sys_ids = tok.apply_chat_template([{"role": "system", "content": system}], add_generation_prompt=False)
    if not isinstance(sys_ids, list):
        sys_ids = list(sys_ids["input_ids"])
    print("system prefix tokens", len(sys_ids), "prompts", [len(c["input_ids"]) for c in out])
    json.dump(out, open(os.path.join(HERE, "data", "radix_spec_cases.json"), "w"))


if __name__ == "__main__":
    main()
