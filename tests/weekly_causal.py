"""Serial, single-PF SGLang serving coverage. The supervisor never imports Torch."""

import argparse
import json
import os
import signal
import subprocess
import sys
import tempfile
import time
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
MANIFEST = HERE / "weekly_causal.json"


class DeviceUnavailable(RuntimeError):
    """Do not start another model on this runner."""


def write_json(path, data):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, indent=2) + "\n")
    temporary.replace(path)


def download(case, directory):
    from huggingface_hub import snapshot_download

    snapshot = Path(
        snapshot_download(
            case["model"],
            revision=case["revision"],
            allow_patterns=[
                "*.json",
                "merges.txt",
                "*.model",
                "*.tiktoken",
                "vocab.txt",
                "*.safetensors",
                "pytorch_model*.bin",
            ],
            ignore_patterns=["*/*"],
        )
    )
    if snapshot.name != case["revision"]:
        raise ValueError(f"Unexpected snapshot: {snapshot}")
    if (
        json.loads((snapshot / "config.json").read_text())["model_type"]
        != case["family"]
    ):
        raise ValueError("Checkpoint family does not match manifest")
    indices = list(snapshot.glob("*.index.json"))
    if indices:
        weights = {
            name
            for index in indices
            for name in json.loads(index.read_text()).get("weight_map", {}).values()
        }
    else:
        weights = {p.name for p in snapshot.glob("*.safetensors")} | {
            p.name for p in snapshot.glob("pytorch_model*.bin")
        }
    if not weights or not all((snapshot / name).is_file() for name in weights):
        raise FileNotFoundError("Incomplete checkpoint weights")
    (directory / "snapshot.txt").write_text(str(snapshot))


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


def score(comparisons):
    if len(comparisons) != 2 or any(
        len(row["served"]) != 16 or len(row["expected"]) != 16 for row in comparisons
    ):
        raise ValueError("Incomplete CPU reference")
    mismatches = [
        {"request": request, "step": step, "served": actual, "expected": expected}
        for request, row in enumerate(comparisons)
        for step, (actual, expected) in enumerate(
            zip(row["served"], row["expected"], strict=True)
        )
        if actual != expected
    ]
    return {
        "matched": 32 - len(mismatches),
        "total": 32,
        "first_mismatch": mismatches[0] if mismatches else None,
        "max_logit_gap": max(row["max_logit_gap"] for row in comparisons),
    }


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
        run("download", [__file__, "--fetch", "--output", directory])
        snapshot = (directory / "snapshot.txt").read_text()
        env["HF_HUB_OFFLINE"] = "1"
        run(
            "startup",
            [
                HERE / "run_hf_adapters_generation_e2e_spyre.py",
                "--model",
                snapshot,
                "--output",
                report,
            ],
        )
        result = json.loads(report.read_text())
        if not result.get("spyre_adapter_forward") or not result.get("passed"):
            raise ValueError("Missing successful Spyre adapter report")
        row["serving"] = "pass"
        run("reference", [HERE / "weekly_causal_reference.py", report, reference])
        row.update(score(json.loads(reference.read_text())))
        row["reference"] = "pass" if row["matched"] == row["total"] else "fail"
        row.update(
            status=row["reference"],
            stage="complete" if row["reference"] == "pass" else "mismatch",
        )
    except (
        OSError,
        ValueError,
        RuntimeError,
        KeyError,
        TypeError,
        subprocess.TimeoutExpired,
    ) as exc:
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
        row.update(status="fail", stage=stage, error=str(exc))
        traceback.print_exc()
    finally:
        row["elapsed_seconds"] = round(time.monotonic() - started, 2)
        write_json(directory / "result.json", row)


def summary(rows):
    counts = {
        status: sum(r["status"] == status for r in rows)
        for status in ("pass", "fail", "unattempted")
    }
    lines = [
        "## Weekly causal serving",
        "",
        " · ".join(f"{count} {key}" for key, count in counts.items()),
        "",
        "| Model | Serving | CPU FP32 | Top-1 | Result | Stage | Seconds |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        matches = f"{r['matched']}/{r['total']}" if "matched" in r else "—"
        lines.append(
            f"| {r['model']} | {r['serving']} | {r['reference']} | {matches} "
            f"| {r['status']} | {r['stage']} | {r.get('elapsed_seconds', '—')} |"
        )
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
            # Don't retain ten checkpoints worth of weights on a shared node.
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
    return 0 if all(row["status"] == "pass" for row in rows) else 1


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
        download(json.loads((args.output / "case.json").read_text()), args.output)
        return 0
    if args.model_list_file:
        cases = json.loads(args.model_list_file.read_text())
    elif args.family != "all":
        cases = [case for case in cases if case["family"] == args.family]
    return sweep(cases, args.output.resolve(), args.timeout)


if __name__ == "__main__":
    raise SystemExit(main())
