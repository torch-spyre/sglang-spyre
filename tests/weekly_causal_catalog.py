"""Plan SGLang serving batches using HF adapters' weekly runner tiers."""

import argparse
import csv
import json
import os
import re
import subprocess
import sys
import tempfile
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

from run_hf_adapters_generation_e2e_spyre import CONTEXT_LENGTH
from weekly_causal import MANIFEST, write_json

TIERS = ("x1", "x2", "x4")


def unsupported_reason(config, adapter):
    """Config-only gates from prepare_adapter_execution, before loading weights."""
    if not getattr(adapter, "_supports_external_execution", False):
        return "no_external_execution"
    if getattr(config, "is_encoder_decoder", False):
        return "encoder_decoder"
    if (
        getattr(adapter, "_is_encoder_only", False)
        or not getattr(config, "is_causal", True)
        or getattr(config, "use_bidirectional_attention", False)
    ):
        return "not_causal"
    if getattr(config, "attn_logit_softcapping", None) is not None:
        return "attention_softcapping"
    rope = getattr(config, "rope_parameters", None) or {}
    layers = (
        rope.values() if all(isinstance(v, dict) for v in rope.values()) else [rope]
    )
    for layer in layers:
        kind = layer.get("rope_type", "default")
        if kind == "longrope":
            limit = getattr(config, "original_max_position_embeddings", None)
            if limit is None or CONTEXT_LENGTH > limit:
                return "unsupported_rope"
        elif kind != "default":
            return "unsupported_rope"
    window = getattr(config, "sliding_window", None)
    allowed = {"attention", "full_attention"}
    if getattr(adapter, "_supports_external_sliding_attention", False) or (
        window and window >= CONTEXT_LENGTH
    ):
        allowed.add("sliding_attention")
    elif window and window > 0:
        return "unsupported_window"
    if set(getattr(config, "layer_types", None) or []) - allowed:
        return "unsupported_attention"
    return None


def resolve(row, api):
    """Resolve one Hub commit on CPU. Never download weights during planning."""
    from hf_adapters._adapter_registry import resolve_adapter_for_config
    from hf_adapters.hf_common import SpyreNoAdapterError, text_config
    from huggingface_hub.errors import GatedRepoError, RepositoryNotFoundError
    from transformers import AutoConfig
    from utils.hf_model_catalog import has_loadable_weights, retry_hub_call

    model = row["model_id"]
    if not row.get("config_class"):
        return None, "unresolved_config"
    try:
        info = retry_hub_call(
            lambda: api.model_info(model, expand=["sha", "gated", "siblings"]),
            description=f"revision[{model}]",
        )
        if info.gated:
            return None, "gated"
        if not has_loadable_weights(info):
            return None, "missing_weights"
        if not re.fullmatch("[0-9a-f]{40}", info.sha or ""):
            raise ValueError(f"Missing Hub commit for {model}")
        try:
            config = retry_hub_call(
                lambda: AutoConfig.from_pretrained(
                    model, revision=info.sha, trust_remote_code=False, token=api.token
                ),
                description=f"config[{model}]",
            )
        except (ValueError, KeyError, TypeError):
            return None, "unsupported_config"
        except OSError as exc:
            # Hub outages exhaust retry_hub_call as HubRetryExhaustedError.
            # Keep local filesystem errors fatal, unlike a bad config.json.
            if exc.errno is not None:
                raise
            return None, "unresolved_config"
    except GatedRepoError:
        return None, "gated"
    except RepositoryNotFoundError:
        return None, "unavailable"

    case = {
        "model": model,
        "family": config.model_type,
        "revision": info.sha,
        "multimodal": getattr(config, "vision_config", None) is not None,
    }
    if getattr(config, "quantization_config", None):
        return case, "quantized"
    if config.is_encoder_decoder:
        return case, "encoder_decoder"
    # The outer adapter must opt in to serving the full checkpoint. Only
    # decoder constraints (RoPE, attention, etc.) belong to the text config.
    try:
        adapter = resolve_adapter_for_config(config, checkpoint=model)
    except SpyreNoAdapterError:
        return case, "no_adapter"
    if reason := unsupported_reason(text_config(config), adapter):
        return case, reason
    return case | {
        "adapter": adapter.__name__,
        "parameters": row["parameters"],
        "curated": row["curated"],
        "downloads": row.get("downloads"),
    }, None


def weekly_rows(output, snapshot, downloads, trending):
    """Use the checked-out HF generator's size ceiling and host-memory routing."""
    import hf_adapters

    root = Path(hf_adapters.__file__).resolve().parents[1]
    # HF's raw shards and matrices are inputs, not the final serving batches.
    with tempfile.TemporaryDirectory(dir=output) as directory:
        raw = Path(directory)
        matrix = raw / "matrix"
        subprocess.run(
            [
                sys.executable,
                root / ".github/scripts/generate_weekly_shards.py",
                "--model-type",
                "generative",
                "--snapshot-date",
                snapshot.isoformat(),
                "--top-k-downloads",
                str(downloads),
                "--top-k-trending",
                str(trending),
                "--output-dir",
                raw,
                "--write-to-csv",
                raw / "prefilter.csv",
            ],
            env=os.environ | {"GITHUB_OUTPUT": str(matrix)},
            check=True,
        )
        (raw / "prefilter-generative.csv").rename(output / "prefilter.csv")
        outputs = dict(line.split("=", 1) for line in matrix.read_text().splitlines())
        for tier in TIERS:
            for shard in json.loads(outputs[f"matrix_{tier}"]):
                for row in json.loads((raw / shard["shard_file"]).read_text()):
                    yield tier, row


def discover(output, snapshot, downloads, trending):
    from huggingface_hub import HfApi

    api = HfApi(token=os.environ.get("HF_TOKEN") or False)
    cases, skipped = [], []
    for tier, row in weekly_rows(output, snapshot, downloads, trending):
        case, reason = resolve(row, api)
        if reason:
            skipped.append(
                {
                    "model": row["model_id"],
                    "family": row.get("model_type"),
                    **(case or {}),
                    "status": "skip",
                    "stage": reason,
                }
            )
        else:
            cases.append(case | {"runner": tier})
    with (output / "prefilter.csv").open(newline="") as stream:
        skipped.extend(
            {
                "model": row["model_name"],
                "family": row["family"],
                "status": "skip",
                "stage": row["failure_category"],
            }
            for row in csv.DictReader(stream)
        )
    return cases, skipped


def serving_batches(cases):
    from tests.spyre.weekly_generation.weekly_test import (
        GENERATIVE_NUMBER_OF_MODEL_PER_PROCESS,
        _chunk_into_batches,
    )

    return _chunk_into_batches(cases, GENERATIVE_NUMBER_OF_MODEL_PER_PROCESS)


def plan(output, selection, downloads, trending):
    snapshot = datetime.now(UTC).date()
    output.mkdir(parents=True, exist_ok=True)
    if selection == "weekly":
        cases, skipped = discover(output, snapshot, downloads, trending)
    else:
        cases = [
            case | {"runner": "x1"}
            for case in json.loads(MANIFEST.read_text())
            if selection in ("all", case["family"])
        ]
        skipped = []

    # One HF generative batch per matrix job. SGLang owns a separate process
    # group per checkpoint so an engine crash cannot poison its neighbours.
    matrices = {tier: [] for tier in TIERS}
    for tier, names in matrices.items():
        group = [case for case in cases if case["runner"] == tier]
        batches = serving_batches(group)
        if len(batches) > 256:
            raise ValueError(f"More than 256 {tier} jobs; lower the ranking limits")
        for i, batch in enumerate(batches):
            name = f"generative-{tier}-shard-{i:03d}"
            write_json(output / f"{name}.json", batch)
            names.append(name)
        print(f"{tier}: {len(group)} eligible in {len(names)} serving batches")
    names = [name for matrix in matrices.values() for name in matrix]
    write_json(
        output / "catalog.json",
        {
            "snapshot_date": snapshot.isoformat(),
            "selection": selection,
            "scanner_revision": os.getenv("HF_SCANNER_REVISION"),
            "top_k_downloads": downloads,
            "top_k_trending": trending,
            "batches": names,
            "cases": cases,
            "skipped": skipped,
        },
    )
    print(
        f"{len(cases)} eligible in {len(names)} batches, {len(skipped)} skipped",
        Counter(row["stage"] for row in skipped),
    )
    if not cases and not skipped:
        raise ValueError("Empty HF catalog")
    if path := os.environ.get("GITHUB_OUTPUT"):
        with open(path, "a") as stream:
            for tier, matrix in matrices.items():
                print(f"matrix_{tier}={json.dumps(matrix)}", file=stream)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--selection", default="weekly")
    parser.add_argument("--top-k-downloads", type=int, default=1000)
    parser.add_argument("--top-k-trending", type=int, default=1000)
    args = parser.parse_args()
    if min(args.top_k_downloads, args.top_k_trending) < 0:
        parser.error("Rank limits must be nonnegative")
    plan(args.output, args.selection, args.top_k_downloads, args.top_k_trending)


if __name__ == "__main__":
    main()
