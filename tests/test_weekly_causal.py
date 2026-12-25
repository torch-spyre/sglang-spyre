"""CPU regression tests for the weekly harness, independent of Spyre hardware."""

import json
import os
import subprocess
import time
from types import SimpleNamespace

import pytest
import weekly_causal as scan
import weekly_causal_catalog as catalog
from run_hf_adapters_generation_e2e_spyre import token_ids
from weekly_causal_catalog import unsupported_reason
from weekly_causal_report import collect
from weekly_causal_report import main as report_main


@pytest.mark.parametrize("tokenizer", ["tokenizer.json", "tekken.json"])
def test_reuse_only_complete_pinned_snapshots(tmp_path, monkeypatch, tokenizer):
    hub = pytest.importorskip("huggingface_hub")
    case = {"model": "org/model", "family": "opt", "revision": "a" * 40}
    shared = tmp_path / "hub"
    snapshot = shared / "models--org--model" / "snapshots" / case["revision"]
    snapshot.mkdir(parents=True)
    monkeypatch.setenv("HF_ADAPTERS_HUB_CACHE", str(shared))
    scan.write_json(snapshot / "config.json", {"model_type": "opt"})
    scan.write_json(
        snapshot / "model.safetensors.index.json",
        {"weight_map": {"a": "part1.safetensors", "b": "part2.safetensors"}},
    )
    (snapshot / "part1.safetensors").touch()
    (snapshot / tokenizer).touch()
    offline_lookup = hub.snapshot_download
    downloads = []

    def fetch(model, *, revision, cache_dir, local_files_only, **kwargs):
        if local_files_only:
            return offline_lookup(
                model,
                revision=revision,
                cache_dir=cache_dir,
                local_files_only=True,
                **kwargs,
            )
        downloads.append((model, revision, cache_dir))
        (snapshot / "part2.safetensors").touch()
        return str(snapshot)

    monkeypatch.setattr(hub, "snapshot_download", fetch)
    assert scan.resolve_snapshot(case) == (snapshot, "shared_fill")
    assert scan.resolve_snapshot(case) == (snapshot, "shared_hit")
    assert downloads == [(case["model"], case["revision"], str(shared))]
    # A different revision must never silently reuse the first snapshot.
    with pytest.raises(ValueError, match="Unexpected snapshot"):
        scan.resolve_snapshot(case | {"revision": "b" * 40})


def test_read_only_cache_miss_uses_temporary_storage(tmp_path, monkeypatch):
    import errno

    monkeypatch.setenv("HF_ADAPTERS_HUB_CACHE", str(tmp_path))

    def fetch(case, *, cache_dir=None, local_only=False):
        if local_only:
            raise FileNotFoundError
        if cache_dir:
            raise OSError(errno.EROFS, "read-only mount")
        return "fallback"

    monkeypatch.setattr(scan, "snapshot_for", fetch)
    assert scan.resolve_snapshot({}) == ("fallback", "temporary")


def run_one_batch(root, cases, exit_code):
    plan = root / "causal-catalog"
    plan.mkdir()
    scan.write_json(
        plan / "catalog.json",
        {
            "snapshot_date": "2026-12-17",
            "scanner_revision": "scanner",
            "batches": ["one"],
            "cases": cases,
            "skipped": [],
        },
    )
    scan.write_json(plan / "one.json", cases)
    assert scan.sweep(cases, root / "causal-serving-one", 30) == exit_code
    assert report_main(root) == exit_code
    return json.loads((root / "summary.json").read_text())


@pytest.mark.parametrize("family", ["opt", "granite4_vision"])
def test_report_scores_inconsistent_outputs_on_their_own_prefixes(
    tmp_path, monkeypatch, family
):
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")
    from test_hf_adapters_generation_execution import make_model
    from weekly_causal_reference import main

    model = make_model(family)
    model.save_pretrained(tmp_path)
    prompt = [2, 6, 7]

    @torch.inference_mode()
    def generate(inject_error):
        seq = prompt.copy()
        for step in range(16):
            scores = model(torch.tensor([seq])).logits[0, -1]
            best, second = scores.topk(2).indices.tolist()
            seq.append(second if inject_error and step == 3 else best)
        return {
            "meta_info": {
                "output_token_logprobs": [[-0.1, t] for t in seq[len(prompt) :]]
            }
        }

    correct, wrong = generate(False), generate(True)
    batch = [correct, wrong]

    def stage(command, log, deadline, env):
        if log.stem == "resolve_checkpoint":
            scan.write_json(
                log.parent / "snapshot.json",
                {"path": str(tmp_path), "source": "shared_hit"},
            )
        elif log.stem == "startup":
            assert "--report-only" in command
            scan.write_json(
                command[-1],
                {
                    "model": str(tmp_path),
                    "input_ids": [prompt, prompt],
                    "stage": "complete",
                    "spyre_adapter_forward": True,
                    "passed": False,
                    "prefix_cache_reused": True,
                    "consistency": {
                        "repeat": True,
                        "order": True,
                        "flush": True,
                        "individual": False,
                    },
                    "cold": batch,
                    "repeated": batch,
                    "reordered": batch[::-1],
                    "flushed": batch,
                    "individual": [correct, correct],
                },
            )
        else:
            main(*command[1:])

    monkeypatch.setattr(scan, "run_stage", stage)
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(tmp_path / "summary.md"))
    case = {"model": f"tiny-{family}", "revision": "a" * 40}
    report = run_one_batch(tmp_path, [case], exit_code=0)
    assert report["counts"] == {"fail": 1}
    assert report["cache"] == {"shared_hit": 1}
    assert report["stages"] == {"consistency": 1, "mismatch": 1}
    scores = report["rows"][0]["scores"]
    assert scores["batched"]["matched"] == 31
    assert scores["order"] == scores["batched"]
    mismatch = scores["batched"]["first_mismatch"]
    assert (mismatch["request"], mismatch["step"], mismatch["cpu_rank"]) == (1, 3, 2)
    assert mismatch["logit_gap"] > 0
    assert scores["individual"]["matched"] == 32
    (divergence,) = scores["individual"]["divergences"]
    assert divergence["batched"] == mismatch["served"]
    assert divergence["cpu_rank"] == 1
    assert divergence["logit_gap"] == 0
    markdown = (tmp_path / "summary.md").read_text()
    assert f"tiny-{family} | individual | 2 | 4" in markdown
    assert f"tiny-{family} | batched | 31/32 | 2 | 4" in markdown


@pytest.mark.parametrize("values", [[0.0] * 15, [0.0] * 15 + [float("nan")]])
def test_rejects_short_or_nonfinite_responses(values):
    with pytest.raises(ValueError):
        token_ids({"meta_info": {"output_token_logprobs": [[p, 1] for p in values]}})


@pytest.mark.parametrize(
    "stage,status,exit_code",
    [
        ("invalid_output", "fail", 0),
        ("startup", "error", 0),
        ("startup timeout", "error", 0),
        ("infrastructure", "error", 1),
    ],
)
def test_shard_and_report_exit_on_last_checkpoint(
    tmp_path, monkeypatch, stage, status, exit_code
):
    def run(command, log, deadline, env):
        if log.stem == "resolve_checkpoint":
            scan.write_json(
                log.parent / "snapshot.json", {"path": "snapshot", "source": "local"}
            )
            return
        assert log.stem == "startup"
        if stage == "infrastructure":
            raise scan.DeviceUnavailable("card lost")
        if stage == "startup":
            raise RuntimeError("Exit -9; see startup.log")
        if stage == "startup timeout":
            raise subprocess.TimeoutExpired(command, 30)
        scan.write_json(
            command[-1],
            {
                "spyre_adapter_forward": True,
                "stage": stage,
                "error": "short response",
            },
        )

    monkeypatch.setattr(scan, "run_stage", run)
    cases = [{"model": "last", "revision": "a" * 40}]
    (result,) = run_one_batch(tmp_path, cases, exit_code)["rows"]
    assert (result["status"], result["stage"]) == (status, stage)


def test_missing_worker_report_fails_shard(tmp_path, monkeypatch):
    monkeypatch.setattr(scan, "run_stage", lambda *args: None)
    with pytest.raises(FileNotFoundError, match="snapshot.json"):
        scan.sweep([{"model": "missing"}], tmp_path, 30)


def test_sweep_keeps_later_results_and_stops_on_device_loss(tmp_path, monkeypatch):
    def stage(command, log, deadline, env):
        directory = log.parent
        checkpoint = json.loads((directory / "case.json").read_text())["model"]
        if log.stem == "resolve_checkpoint":
            if checkpoint == "unavailable":
                raise RuntimeError("Exit 1; see resolve_checkpoint.log")
            scan.write_json(
                directory / "snapshot.json", {"path": "snapshot", "source": "local"}
            )
        elif log.stem == "startup":
            if checkpoint == "lost":
                raise scan.DeviceUnavailable("card lost")
            scan.write_json(
                command[-1],
                {
                    "spyre_adapter_forward": True,
                    "stage": "complete",
                    "passed": True,
                    "prefix_cache_reused": True,
                    "consistency": {
                        "repeat": True,
                        "order": True,
                        "flush": True,
                        "individual": True,
                    },
                },
            )
        else:
            served = [0] * 16
            if checkpoint == "wrong":
                served[3] = 1
            batch = [
                {
                    "served": served,
                    "expected": [0] * 16,
                    "cpu_ranks": [1 + x for x in served],
                    "logit_gaps": [0.5 * x for x in served],
                }
            ] * 2
            scan.write_json(
                command[-1],
                {
                    k: batch
                    for k in ("batched", "repeat", "order", "flush", "individual")
                },
            )

    monkeypatch.setattr(scan, "run_stage", stage)
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(tmp_path / "summary.md"))
    cases = [
        {"family": "llama", "model": key}
        for key in ("wrong", "unavailable", "ok", "lost", "skipped")
    ]
    assert scan.sweep(cases, tmp_path, 30) == 1
    rows = json.loads((tmp_path / "summary.json").read_text())
    assert [r["status"] for r in rows] == [
        "fail",
        "error",
        "pass",
        "error",
        "unattempted",
    ]
    assert rows[0]["stage"] == "mismatch"
    assert rows[0]["serving"] == "pass"
    assert rows[1]["stage"] == "resolve_checkpoint"
    assert rows[3]["stage"] == "infrastructure"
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


def test_catalog_checks_outer_adapter_and_nested_decoder(monkeypatch):
    transformers = pytest.importorskip("transformers")
    pytest.importorskip("hf_adapters")
    pytest.importorskip("utils.hf_model_catalog")
    from hf_adapters import hf_mistral3

    config = transformers.Mistral3Config()
    monkeypatch.setattr(
        transformers.AutoConfig, "from_pretrained", lambda *a, **kw: config
    )
    info = SimpleNamespace(
        gated=False,
        sha="a" * 40,
        siblings=[SimpleNamespace(rfilename="model.safetensors")],
    )
    api = SimpleNamespace(token=False, model_info=lambda *a, **kw: info)
    row = {
        "model_id": "org/model",
        "config_class": "Mistral3Config",
        "parameters": 1,
        "curated": False,
    }

    monkeypatch.setattr(
        hf_mistral3, "_supports_external_execution", False, raising=False
    )
    assert catalog.resolve(row, api)[1] == "no_external_execution"
    monkeypatch.setattr(hf_mistral3, "_supports_external_execution", True)
    case, reason = catalog.resolve(row, api)
    assert reason is None
    assert case["multimodal"] and case["adapter"] == hf_mistral3.__name__
    config.text_config.rope_parameters = {"rope_type": "yarn"}
    assert catalog.resolve(row, api)[1] == "unsupported_rope"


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


def test_plan_keeps_runner_tiers_separate_and_reports_missing_tier(
    tmp_path, monkeypatch
):
    cases = [
        {"model": f"org/{i}", "revision": str(i) * 40, "runner": tier}
        for i, tier in enumerate(["x4", "x1", "x4"])
    ]
    monkeypatch.setattr(catalog, "discover", lambda *args: (cases, []))
    monkeypatch.setattr(catalog, "serving_batches", lambda rows: [rows] if rows else [])
    outputs = tmp_path / "outputs"
    monkeypatch.setenv("GITHUB_OUTPUT", str(outputs))
    plan = tmp_path / "causal-catalog"
    catalog.plan(plan, "weekly", 4, 4)

    matrices = dict(line.split("=", 1) for line in outputs.read_text().splitlines())
    assert json.loads(matrices["matrix_x2"]) == []
    for tier in ("x1", "x4"):
        (name,) = json.loads(matrices[f"matrix_{tier}"])
        batch = json.loads((plan / f"{name}.json").read_text())
        assert batch == [case for case in cases if case["runner"] == tier]
        if tier == "x1":
            returned = tmp_path / f"causal-serving-{name}"
            returned.mkdir()
            scan.write_json(returned / "summary.json", [batch[0] | {"status": "pass"}])

    report = collect(tmp_path)
    assert report["counts"] == {"pass": 1, "unattempted": 2}
    assert {r["runner"] for r in report["rows"] if r["status"] == "unattempted"} == {
        "x4"
    }


def test_report_reconciles_partial_batches_and_skips(tmp_path):
    plan = tmp_path / "causal-catalog"
    plan.mkdir()
    cases = [{"model": f"org/model-{n}", "revision": str(n) * 40} for n in range(4)]
    skipped = {"model": "org/vision", "status": "skip", "stage": "multimodal"}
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
    assert report["stages"] == {"multimodal": 1, "missing_result": 2, "mismatch": 1}
    assert report["rows"][-1]["batch"] == "lost"
    assert report_main(tmp_path) == 1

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
