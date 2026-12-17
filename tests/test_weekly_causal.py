"""CPU regression tests for the weekly harness, independent of Spyre hardware."""

import json
import os
import subprocess
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
import weekly_causal as scan
from run_hf_adapters_generation_e2e_spyre import token_ids
from weekly_causal_catalog import unsupported_reason
from weekly_causal_report import collect


def test_reference_uses_the_served_prefix(tmp_path):
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    from weekly_causal_reference import main

    model = transformers.OPTForCausalLM(
        transformers.OPTConfig(
            vocab_size=32,
            hidden_size=16,
            word_embed_proj_dim=16,
            num_attention_heads=2,
            num_hidden_layers=1,
            ffn_dim=32,
        )
    ).eval()
    model.save_pretrained(tmp_path)
    prompt = [2, 6, 7]
    seq = prompt.copy()
    with torch.inference_mode():
        for step in range(16):
            best = model(torch.tensor([seq])).logits[0, -1].argmax().item()
            seq.append((best + int(step == 3)) % 32)
    response = {
        "meta_info": {"output_token_logprobs": [[-0.1, t] for t in seq[len(prompt) :]]}
    }
    report = tmp_path / "serving.json"
    report.write_text(
        json.dumps(
            {
                "model": str(tmp_path),
                "input_ids": [prompt, prompt],
                "cold": [response, response],
            }
        )
    )
    reference = tmp_path / "reference.json"
    main(report, reference)
    result = scan.score(json.loads(reference.read_text()))
    assert result["matched"] == 30
    assert result["first_mismatch"]["step"] == 3


@pytest.mark.parametrize("values", [[0.0] * 15, [0.0] * 15 + [float("nan")]])
def test_rejects_short_or_nonfinite_responses(values):
    with pytest.raises(ValueError):
        token_ids({"meta_info": {"output_token_logprobs": [[p, 1] for p in values]}})


def test_sweep_keeps_later_results_and_stops_on_device_loss(tmp_path, monkeypatch):
    def stage(command, log, deadline, env):
        directory = log.parent
        checkpoint = json.loads((directory / "case.json").read_text())["model"]
        if log.stem == "download":
            (directory / "snapshot.txt").write_text("snapshot")
        elif log.stem == "startup":
            if checkpoint == "lost":
                raise scan.DeviceUnavailable("card lost")
            Path(command[-1]).write_text(
                json.dumps({"spyre_adapter_forward": True, "passed": True})
            )
        else:
            served = [0] * 16
            if checkpoint == "wrong":
                served[3] = 1
            Path(command[-1]).write_text(
                json.dumps(
                    [{"served": served, "expected": [0] * 16, "max_logit_gap": 0.5}] * 2
                )
            )

    monkeypatch.setattr(scan, "run_stage", stage)
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(tmp_path / "summary.md"))
    cases = [
        {"family": "llama", "model": key} for key in ("wrong", "ok", "lost", "skipped")
    ]
    assert scan.sweep(cases, tmp_path, 30) == 1
    rows = json.loads((tmp_path / "summary.json").read_text())
    assert [r["status"] for r in rows] == ["fail", "pass", "fail", "unattempted"]
    assert rows[0]["stage"] == "mismatch"
    assert rows[0]["serving"] == "pass"
    assert rows[2]["stage"] == "infrastructure"
    assert "30/32" in (tmp_path / "summary.md").read_text()


def test_timeout_stops_worker_group(tmp_path):
    log = tmp_path / "timeout.log"
    launcher = """
import os, subprocess, sys, time
child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
print(os.getpid(), flush=True)
time.sleep(60)
"""
    with pytest.raises(subprocess.TimeoutExpired):
        scan.run_stage(["-c", launcher], log, time.monotonic() + 1, os.environ.copy())
    assert not scan.group_alive(int(log.read_text()))


def test_serving_support_depends_on_checkpoint_config():
    adapter = SimpleNamespace(_supports_external_execution=True)
    # A supported family can have an incompatible fine-tune. Short-context
    # LongRoPE checkpoints are valid for this probe, unlike linear scaling.
    config = SimpleNamespace(rope_parameters={"rope_type": "linear"})
    assert unsupported_reason(config, adapter) == "unsupported_rope"
    config.rope_parameters = {"rope_type": "longrope"}
    config.original_max_position_embeddings = 4096
    assert unsupported_reason(config, adapter) is None
    config.use_bidirectional_attention = True
    assert unsupported_reason(config, adapter) == "not_causal"


def test_report_reconciles_partial_batches_and_skips(tmp_path):
    plan = tmp_path / "causal-catalog"
    plan.mkdir()
    cases = [{"model": f"org/model-{n}", "revision": str(n) * 40} for n in range(4)]
    skipped = {"model": "org/moe", "status": "skip", "stage": "moe"}
    scan.write_json(
        plan / "catalog.json",
        {
            "snapshot_date": "2026-12-17",
            "scanner_revision": "scanner",
            "batches": ["first", "lost"],
            "cases": cases,
            "skipped": [skipped],
        },
    )
    scan.write_json(plan / "first.json", cases[:3])
    scan.write_json(plan / "lost.json", cases[3:])
    returned = tmp_path / "causal-serving-first"
    returned.mkdir()
    scan.write_json(
        returned / "summary.json",
        [
            cases[2] | {"status": "pass", "revision": "f" * 40},
            cases[0] | {"status": "pass"},
            cases[1] | {"status": "fail", "stage": "mismatch"},
        ],
    )
    report = collect(tmp_path)
    assert report["counts"] == {"pass": 1, "fail": 1, "skip": 1, "unattempted": 2}
    assert report["stages"] == {"moe": 1, "missing_result": 2, "mismatch": 1}
    assert report["rows"][-1]["batch"] == "lost"

    # An equally sized shard with a duplicated checkpoint must not hide a gap.
    scan.write_json(plan / "lost.json", cases[:1])
    with pytest.raises(ValueError, match="Unexpected checkpoint"):
        collect(tmp_path)


def test_all_skipped_catalog_needs_no_hardware(tmp_path):
    plan = tmp_path / "causal-catalog"
    plan.mkdir()
    scan.write_json(
        plan / "catalog.json",
        {
            "snapshot_date": "2026-12-17",
            "scanner_revision": "scanner",
            "batches": [],
            "cases": [],
            "skipped": [
                {"model": "org/large", "status": "skip", "stage": "model_too_large"}
            ],
        },
    )
    assert collect(tmp_path)["counts"] == {"skip": 1}
