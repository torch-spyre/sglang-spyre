"""Compiled adapter serving probe. Run serially on an otherwise idle Spyre pod."""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import math
import os
import time
import warnings
from pathlib import Path

CONTEXT_LENGTH = 256


def configure_process():
    for key, value in {
        "TORCH_DEVICE_BACKEND_AUTOLOAD": "0",
        "RANK": "0",
        "WORLD_SIZE": "1",
        "LOCAL_RANK": "0",
        "LOCAL_WORLD_SIZE": "1",
    }.items():
        os.environ.setdefault(key, value)
    # Run in the launcher and spawned workers. Python parses -W before the
    # environment's site-packages are available, so PYTHONWARNINGS cannot import
    # this warning class reliably. Register kernels without opening the card.
    import torch_spyre

    torch_spyre._autoload()
    from torch_spyre.ops.fallbacks import FallbackWarning

    warnings.simplefilter("error", FallbackWarning)


def check_adapter_forward(scheduler, *, start):
    """Observe only the first request batch, after engine warmup."""
    from unittest.mock import Mock

    from sglang_spyre_backend.hf_adapters import AdapterBody

    model = scheduler.tp_worker.model_runner.model
    if start:
        body = model._adapter_body
        if not isinstance(body, AdapterBody) or body.device.type != "spyre":
            raise RuntimeError("Expected a Spyre HF-adapter body")
        scheduler._original_adapter_body = body
        model._adapter_body = Mock(wraps=body)
    else:
        observed = model._adapter_body
        model._adapter_body = scheduler._original_adapter_body
        del scheduler._original_adapter_body
        observed.assert_called()


def token_ids(output):
    probabilities = output["meta_info"]["output_token_logprobs"]
    if len(probabilities) != 16 or not all(
        math.isfinite(item[0]) for item in probabilities
    ):
        raise ValueError("Expected 16 generated tokens with finite log probabilities")
    return [item[1] for item in probabilities]


def serving_sequences(report):
    """Return every phase in the original prompt order."""
    phases = {
        "batched": report["cold"],
        "repeat": report["repeated"],
        "order": report["reordered"][::-1],
        "flush": report["flushed"],
        "individual": report["individual"],
    }
    if any(len(batch) != 2 for batch in phases.values()):
        raise ValueError("Expected two responses in every serving phase")
    return {name: [token_ids(o) for o in batch] for name, batch in phases.items()}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="Qwen/Qwen3-0.6B")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-running-requests", type=int, default=2)
    parser.add_argument(
        "--report-only",
        action="store_true",
        help="Return complete but inconsistent generations for weekly CPU scoring",
    )
    args = parser.parse_args()
    import sglang as sgl
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    shared = tokenizer.encode(
        "Read this background carefully. IBM develops computing systems and software. "
        * 32,
        add_special_tokens=True,
    )[:256]
    prompts = [
        shared[: length - len(tail)] + tail
        for length, suffix in zip(
            (120, 200),
            (
                "\nQuestion: What does IBM develop?\nAnswer:",
                "\nQuestion: Name one kind of IBM product.\nAnswer:",
            ),
        )
        for tail in [tokenizer.encode(suffix, add_special_tokens=False)]
    ]
    # Unequal lengths exercise chunking; the short request crosses a KV page in decode.
    assert [len(p) for p in prompts] == [120, 200]
    started = time.perf_counter()
    settings = {
        "model_path": args.model,
        "model_impl": "transformers",
        "json_model_override_args": json.dumps(
            {"spyre_model_preparation": "hf_adapters"}
        ),
        "device": "cpu",
        "attention_backend": "spyre_paged",
        "dtype": "float16",
        "page_size": 128,
        "context_length": CONTEXT_LENGTH,
        "chunked_prefill_size": 128,
        "max_total_tokens": 1536,
        "max_running_requests": args.max_running_requests,
        "disable_cuda_graph": True,
        "disable_overlap_schedule": True,
    }
    engine = sgl.Engine(**settings)
    report = {
        "model": args.model,
        "settings": settings,
        "startup_seconds": time.perf_counter() - started,
        "input_ids": prompts,
    }
    report["packages"] = {
        name: importlib.metadata.version(name)
        for name in ("sglang", "torch", "torch-spyre", "transformers")
    }
    try:

        def generate(batch):
            return engine.generate(
                input_ids=batch,
                sampling_params={
                    "temperature": 0.0,
                    "max_new_tokens": 16,
                    "ignore_eos": True,
                },
                return_logprob=True,
            )

        report["stage"] = "backend"
        engine.collective_rpc("check_adapter_forward", start=True)
        report["stage"] = "generation"
        cold = generate(prompts)
        report["stage"] = "backend"
        engine.collective_rpc("check_adapter_forward", start=False)
        report["spyre_adapter_forward"] = True
        report["stage"] = "generation"
        repeated = generate(prompts)
        reordered = generate(list(reversed(prompts)))
        engine.flush_cache()
        flushed = generate(prompts)
        individual = []
        for prompt in prompts:
            engine.flush_cache()
            individual.append(generate([prompt])[0])
        report["stage"] = "consistency"
        report.update(
            cold=cold,
            repeated=repeated,
            reordered=reordered,
            flushed=flushed,
            individual=individual,
            prefix_cache_reused=any(
                o["meta_info"].get("cached_tokens", 0) >= 128 for o in repeated
            ),
        )
        try:
            phases = serving_sequences(report)
        except ValueError as exc:
            if not args.report_only:
                raise
            # Short or non-finite generations are validation failures but
            # cannot be used as complete teacher-forced continuations.
            report.update(stage="invalid_output", passed=False, error=str(exc))
            return
        batched = phases.pop("batched")
        report["consistency"] = {
            name: outputs == batched for name, outputs in phases.items()
        }
        report["passed"] = (
            all(report["consistency"].values()) and report["prefix_cache_reused"]
        )
        if not report["passed"] and not args.report_only:
            raise RuntimeError("Serving checks failed; see the JSON report")
        report["stage"] = "complete"
    finally:
        engine.shutdown()
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2))


if __name__ in ("__main__", "__mp_main__"):
    configure_process()

if __name__ == "__mp_main__":
    from sglang_spyre_backend.scheduler_rpc import register_scheduler_rpc

    register_scheduler_rpc("check_adapter_forward", check_adapter_forward)

if __name__ == "__main__":
    main()
