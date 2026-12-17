"""Score exactly the continuations served by SGLang in a clean CPU process."""

import json
import sys
from pathlib import Path


def compare(logits, prompt_length, generated):
    import torch

    # Position i predicts token i+1. Teacher forcing keeps the prefixes identical
    # even after a disagreement; a single wrong choice need not spoil the suffix.
    scores = logits[0, prompt_length - 1 : prompt_length + len(generated) - 1]
    if scores.shape[0] != len(generated) or not torch.isfinite(scores).all():
        raise ValueError("Missing or non-finite reference logits")
    ids = torch.tensor(generated)
    best, expected = scores.max(dim=-1)
    gaps = best - scores[torch.arange(len(ids)), ids]
    return {
        "expected": expected.tolist(),
        "served": generated,
        "matched": (expected == ids).sum().item(),
        "max_logit_gap": gaps.max().item(),
    }


def main(report_path, output_path):
    import torch
    from transformers import AutoModelForCausalLM

    report = json.loads(report_path.read_text())
    model = AutoModelForCausalLM.from_pretrained(
        report["model"],
        dtype=torch.float32,
        attn_implementation="eager",
        local_files_only=True,
    ).eval()
    comparisons = []
    with torch.inference_mode():
        for prompt, response in zip(report["input_ids"], report["cold"], strict=True):
            tokens = [
                item[1] for item in response["meta_info"]["output_token_logprobs"]
            ]
            ids = torch.tensor([prompt + tokens])
            logits = model(ids, use_cache=False).logits
            comparisons.append(compare(logits, len(prompt), tokens))
    output_path.write_text(json.dumps(comparisons, indent=2))


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
