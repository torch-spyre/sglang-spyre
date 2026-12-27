"""Serial, single-PF SGLang serving coverage. The supervisor never imports Torch."""

import argparse
import errno
import json
import os
import signal
import subprocess
import sys
import tempfile
import time
import traceback
from pathlib import Path

from weekly_causal_report import coverage_exit_code, validation_details

HERE = Path(__file__).resolve().parent
MANIFEST = HERE / "weekly_causal.json"


class DeviceUnavailable(RuntimeError):
    """Do not start another model on this runner."""


def write_json(path, data):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, indent=2) + "\n")
    temporary.replace(path)


def snapshot_for(case, *, cache_dir=None, local_only=False):
    from huggingface_hub import snapshot_download

    # HF adapters prewarms safetensors but excludes .bin files. Don't require
    # both formats on a hit; validate the actual weights below.
    ignore = ["*/*"]
    if local_only:
        ignore.append("pytorch_model*.bin*")
    snapshot = Path(
        snapshot_download(
            case["model"],
            revision=case["revision"],
            cache_dir=cache_dir,
            local_files_only=local_only,
            allow_patterns=[
                "*.json",
                "merges.txt",
                "*.model",
                "*.tiktoken",
                "vocab.txt",
                "*.safetensors",
                "pytorch_model*.bin",
            ],
            ignore_patterns=ignore,
        )
    )
    if snapshot.name != case["revision"]:
        raise ValueError(f"Unexpected snapshot: {snapshot}")
    if (
        json.loads((snapshot / "config.json").read_text())["model_type"]
        != case["family"]
    ):
        raise ValueError("Checkpoint family does not match manifest")
    for filename in ("model.safetensors", "pytorch_model.bin"):
        if (snapshot / filename).is_file():
            break
        index = snapshot / f"{filename}.index.json"
        if index.is_file():
            shards = set(json.loads(index.read_text())["weight_map"].values())
            if shards and all((snapshot / name).is_file() for name in shards):
                break
            raise FileNotFoundError(f"Incomplete checkpoint shards for {index.name}")
    else:
        raise FileNotFoundError("Incomplete checkpoint weights")
    # Older snapshots can lack the Hub's file listing and contain only a
    # config and weights. Check for tokenizer data, not just tokenizer_config.
    tokenizer = any(
        path.is_file()
        for pattern in (
            "tokenizer.json",
            "tekken.json",
            "*.model",
            "vocab.txt",
            "*.tiktoken",
        )
        for path in snapshot.glob(pattern)
    )
    if not tokenizer and not all(
        (snapshot / name).is_file() for name in ("vocab.json", "merges.txt")
    ):
        raise FileNotFoundError("Incomplete checkpoint tokenizer")
    return snapshot


def resolve_snapshot(case):
    shared = os.getenv("HF_ADAPTERS_HUB_CACHE")
    if not shared:
        return snapshot_for(case), "local"
    if Path(shared).is_dir():
        try:
            try:
                return snapshot_for(
                    case, cache_dir=shared, local_only=True
                ), "shared_hit"
            except FileNotFoundError:
                # Missing or partial revision: the Hub fills only missing files.
                return snapshot_for(case, cache_dir=shared), "shared_fill"
        except OSError as exc:
            if exc.errno not in (
                errno.EACCES,
                errno.EPERM,
                errno.EROFS,
                errno.ENOSPC,
                errno.EDQUOT,
            ):
                raise
            print(f"Cannot use shared cache: {exc}", flush=True)
    return snapshot_for(case), "temporary"


def resolve_checkpoint(case, directory):
    snapshot, source = resolve_snapshot(case)
    write_json(directory / "snapshot.json", {"path": str(snapshot), "source": source})


def group_alive(pid):
    try:
        os.killpg(pid, 0)
    except ProcessLookupError:
        return False
    return True


def cleanup(process):
    # The launcher may exit before its scheduler or tokenizer workers.
    for sig, grace in ((signal.SIGTERM, 10), (signal.SIGKILL, 5)):
        if not group_alive(process.pid):
            return
        try:
            os.killpg(process.pid, sig)
        except ProcessLookupError:
            return
        end = time.monotonic() + grace
        while time.monotonic() < end:
            process.poll()
            if not group_alive(process.pid):
                return
            time.sleep(0.1)
    raise DeviceUnavailable("Worker group did not exit")


def run_stage(command, log, deadline, env):
    with log.open("w") as stream:
        process = subprocess.Popen(
            [sys.executable, *command],
            stdout=stream,
            stderr=subprocess.STDOUT,
            env=env,
            start_new_session=True,
        )
        try:
            code = process.wait(timeout=max(0, deadline - time.monotonic()))
        finally:
            try:
                cleanup(process)
            except OSError as exc:
                raise DeviceUnavailable("Cannot verify worker group cleanup") from exc
    if code:
        tail = log.read_text(errors="replace")[-12000:]
        if any(
            key in tail
            for key in (
                "MapDMAFailed",
                "HardwareException",
                "Device lost",
                "Failed to open the IBM Spyre VFIO device",
                "Replace card",
            )
        ):
            raise DeviceUnavailable(f"Device error in {log.name}")
        raise RuntimeError(f"Exit {code}; see {log.name}")


def score(comparisons, batched):
    """Summarize a phase against CPU and the first batch, using zero-based indices."""
    mismatches = []
    divergences = []
    for request, row in enumerate(comparisons):
        if any(
            len(row[k]) != 16 for k in ("served", "expected", "cpu_ranks", "logit_gaps")
        ):
            raise ValueError("Incomplete CPU reference")
        baseline = batched[request]
        diverged = False
        for step, token in enumerate(row["served"]):
            mismatch = token != row["expected"][step]
            diverges = not diverged and token != baseline["served"][step]
            if not mismatch and not diverges:
                continue
            detail = {
                "request": request,
                "step": step,
                "served": token,
                "expected": row["expected"][step],
                "cpu_rank": row["cpu_ranks"][step],
                "logit_gap": row["logit_gaps"][step],
            }
            if mismatch:
                mismatches.append(detail)
            if diverges:
                diverged = True
                divergences.append(
                    detail
                    | {
                        "batched": baseline["served"][step],
                        "batched_cpu_rank": baseline["cpu_ranks"][step],
                        "batched_logit_gap": baseline["logit_gaps"][step],
                    }
                )
    return {
        "matched": 32 - len(mismatches),
        "total": 32,
        "first_mismatch": mismatches[0] if mismatches else None,
        "max_logit_gap": max(max(row["logit_gaps"]) for row in comparisons),
        "divergences": divergences,
    }


def record_validation(row, comparisons):
    phases = {"batched", *row["consistency"]}
    if set(comparisons) != phases or any(
        len(batch) != 2 for batch in comparisons.values()
    ):
        raise ValueError("Incomplete CPU reference")
    scores = {
        name: score(batch, comparisons["batched"])
        for name, batch in comparisons.items()
    }
    row["scores"] = scores
    row["reference"] = (
        "fail" if any(s["first_mismatch"] for s in scores.values()) else "pass"
    )
    if row["reference"] == "fail":
        row["failures"].append("mismatch")
    row["status"] = "fail" if row["failures"] else "pass"
    row["stage"] = row["failures"][0] if row["failures"] else "complete"


def evaluate(row, directory, timeout, cache=None):
    started = time.monotonic()
    deadline = started + timeout
    report = directory / "serving.json"
    reference = directory / "reference.json"
    env = os.environ | {
        "TORCH_DEVICE_BACKEND_AUTOLOAD": "0",
        "SGLANG_SPYRE_COMPILE_BLOCKS": "1",
        "RANK": "0",
        "LOCAL_RANK": "0",
        "WORLD_SIZE": "1",
        "LOCAL_WORLD_SIZE": "1",
    }
    if cache:
        env["HF_HUB_CACHE"] = cache

    def run(stage, command):
        row.update(stage=stage, log=f"{directory.name}/{stage}.log")
        print(f"{row['model']}: {stage}", flush=True)
        run_stage(command, directory / f"{stage}.log", deadline, env)

    try:
        run("resolve_checkpoint", [__file__, "--fetch", "--output", directory])
        info = json.loads((directory / "snapshot.json").read_text())
        snapshot = info["path"]
        row["cache"] = info["source"]
        print(f"{row['model']}: {row['cache']} ({snapshot})", flush=True)
        env["HF_HUB_OFFLINE"] = "1"
        run(
            "startup",
            [
                HERE / "run_hf_adapters_generation_e2e_spyre.py",
                "--report-only",
                "--model",
                snapshot,
                "--output",
                report,
            ],
        )
        result = json.loads(report.read_text())
        if not result.get("spyre_adapter_forward"):
            raise ValueError("Missing Spyre adapter forward")
        if result["stage"] == "invalid_output":
            row.update(
                status="fail",
                stage="invalid_output",
                serving="fail",
                error=result["error"],
            )
            return
        if result["stage"] != "complete":
            raise ValueError("Incomplete Spyre adapter report")
        row["consistency"] = result["consistency"]
        row["prefix_cache_reused"] = result["prefix_cache_reused"]
        row["failures"] = []
        if not all(row["consistency"].values()):
            row["failures"].append("consistency")
        if not row["prefix_cache_reused"]:
            row["failures"].append("prefix_cache")
        row["serving"] = "fail" if row["failures"] else "pass"
        run("reference", [HERE / "weekly_causal_reference.py", report, reference])
        record_validation(row, json.loads(reference.read_text()))
    except (RuntimeError, subprocess.TimeoutExpired) as exc:
        # A worker exit or timeout is a checkpoint outcome. Let supervisor
        # failures (e.g. cannot spawn the worker or read its report) propagate.
        stage = row["stage"]
        if stage == "startup":
            row["serving"] = "fail"
            if report.exists():
                try:
                    reported = json.loads(report.read_text()).get("stage")
                    stage = "shutdown" if reported == "complete" else reported or stage
                except ValueError:
                    pass
        if stage == "reference":
            row["reference"] = "error"
        if isinstance(exc, subprocess.TimeoutExpired):
            stage = f"{stage} timeout"
        if isinstance(exc, DeviceUnavailable):
            stage = "infrastructure"
        row.setdefault("failures", []).append(stage)
        row.update(status="error", stage=stage, error=str(exc))
        traceback.print_exc()
    finally:
        row["elapsed_seconds"] = round(time.monotonic() - started, 2)
        write_json(directory / "result.json", row)


def summary(rows):
    counts = {
        status: sum(r["status"] == status for r in rows)
        for status in ("pass", "fail", "error", "unattempted")
    }
    lines = [
        "## Weekly causal serving",
        "",
        " · ".join(f"{count} {key}" for key, count in counts.items()),
        "",
        "| Model | Cache | Serving | CPU FP32 | Batched | Individual | Result | Reason | Seconds |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        scores = r.get("scores", {})
        matches = " | ".join(
            f"{scores[name]['matched']}/{scores[name]['total']}"
            if name in scores
            else "—"
            for name in ("batched", "individual")
        )
        reasons = ", ".join(r.get("failures", [])) or r["stage"]
        lines.append(
            f"| {r['model']} | {r.get('cache', '—')} | {r['serving']} | {r['reference']} | {matches} "
            f"| {r['status']} | {reasons} | {r.get('elapsed_seconds', '—')} |"
        )
    lines.extend(validation_details(rows))
    return "\n".join(lines) + "\n"


def sweep(cases, output, timeout):
    if not cases:
        raise ValueError("No checkpoints selected")
    rows = [
        case
        | {
            "status": "unattempted",
            "serving": "—",
            "reference": "—",
            "stage": "pending",
        }
        for case in cases
    ]
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / "manifest.json", cases)
    write_json(output / "summary.json", rows)
    for index, row in enumerate(rows):
        # A batch can contain several repositories of the same family.
        directory = output / f"case-{index:03d}"
        directory.mkdir()
        write_json(directory / "case.json", row)
        if os.getenv("GITHUB_ACTIONS"):
            # Only used for downloads when the shared cache is unavailable.
            with tempfile.TemporaryDirectory(dir=os.getenv("RUNNER_TEMP")) as cache:
                evaluate(row, directory, timeout, cache)
        else:
            evaluate(row, directory, timeout)
        write_json(output / "summary.json", rows)
        if row["stage"] == "infrastructure":
            break
    markdown = summary(rows)
    print(markdown)
    if summary_path := os.getenv("GITHUB_STEP_SUMMARY"):
        with open(summary_path, "a") as stream:
            stream.write(markdown)
    return coverage_exit_code(rows)


def main():
    cases = json.loads(MANIFEST.read_text())
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument(
        "--family", choices=["all", *(c["family"] for c in cases)], default="all"
    )
    source.add_argument(
        "--model-list-file",
        type=Path,
        help="Single batch from weekly_causal_catalog.py",
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--timeout", type=int, default=1200, help="Seconds per model")
    source.add_argument("--fetch", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.fetch:
        resolve_checkpoint(
            json.loads((args.output / "case.json").read_text()), args.output
        )
        return 0
    if args.model_list_file:
        cases = json.loads(args.model_list_file.read_text())
    elif args.family != "all":
        cases = [case for case in cases if case["family"] == args.family]
    return sweep(cases, args.output.resolve(), args.timeout)


if __name__ == "__main__":
    raise SystemExit(main())
