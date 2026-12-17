"""CPU regression tests for the weekly harness, independent of Spyre hardware."""

import json
import os
import subprocess
import time
from pathlib import Path

import pytest
import weekly_causal as scan
from run_hf_adapters_generation_e2e_spyre import token_ids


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
        if log.stem == "download":
            (directory / "snapshot.txt").write_text("snapshot")
        elif log.stem == "startup":
            if directory.name == "lost":
                raise scan.DeviceUnavailable("card lost")
            Path(command[-1]).write_text(
                json.dumps({"spyre_adapter_forward": True, "passed": True})
            )
        else:
            served = [0] * 16
            if directory.name == "wrong":
                served[3] = 1
            Path(command[-1]).write_text(
                json.dumps(
                    [{"served": served, "expected": [0] * 16, "max_logit_gap": 0.5}] * 2
                )
            )

    monkeypatch.setattr(scan, "run_stage", stage)
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(tmp_path / "summary.md"))
    cases = [
        {"family": key, "model": key} for key in ("wrong", "ok", "lost", "skipped")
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
