"""Score exactly the continuations served by SGLang in a clean CPU process."""

import json
import sys
from pathlib import Path

from run_hf_adapters_generation_e2e_spyre import serving_sequences


def compare(logits, prompt_length, generated):
    import torch

    # Position i predicts token i+1. Teacher forcing keeps the prefixes identical
    # even after a disagreement; a single wrong choice need not spoil the suffix.
    scores = logits[0, prompt_length - 1 : prompt_length + len(generated) - 1]
    if scores.shape[0] != len(generated) or not torch.isfinite(scores).all():
        raise ValueError("Missing or non-finite reference logits")
    ids = torch.tensor(generated)
    best, expected = scores.max(dim=-1)
    selected = scores[torch.arange(len(ids)), ids]
    gaps = best - selected
    return {
        "expected": expected.tolist(),
        "served": generated,
        "cpu_ranks": (1 + (scores > selected[:, None]).sum(dim=1)).tolist(),
        "logit_gaps": gaps.tolist(),
    }


def main(report_path, output_path):
    import torch
    from transformers import (
        AutoConfig,
        AutoModelForCausalLM,
        AutoModelForImageTextToText,
    )

    report = json.loads(report_path.read_text())
    phases = serving_sequences(report)
    if len(report["input_ids"]) != 2:
        raise ValueError("Expected two input prompts")
    config = AutoConfig.from_pretrained(report["model"], local_files_only=True)
    loader = (
        AutoModelForImageTextToText
        if getattr(config, "vision_config", None) is not None
        else AutoModelForCausalLM
    )
    model = loader.from_pretrained(
        report["model"],
        config=config,
        dtype=torch.float32,
        attn_implementation="eager",
        local_files_only=True,
    ).eval()
    # Reuse a forward only for identical continuations of the same prompt.
    # After a difference, each output must be scored on its own served prefix.
    comparisons = {name: [] for name in phases}
    with torch.inference_mode():
        for request, prompt in enumerate(report["input_ids"]):
            cache = {}
            for name, outputs in phases.items():
                tokens = outputs[request]
                key = tuple(tokens)
                if key not in cache:
                    ids = torch.tensor([prompt + tokens])
                    logits = model(input_ids=ids, use_cache=False).logits
                    cache[key] = compare(logits, len(prompt), tokens)
                    del logits
                comparisons[name].append(cache[key])
    output_path.write_text(json.dumps(comparisons, indent=2))


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
