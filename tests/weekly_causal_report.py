"""Reconcile HF discovery with the results returned by the Spyre matrix."""

import json
import os
import sys
from collections import Counter
from pathlib import Path


def coverage_exit_code(rows):
    """Checkpoint errors are results. Fail only if coverage was interrupted."""
    return int(
        any(
            row["status"] == "unattempted" or row.get("stage") == "infrastructure"
            for row in rows
        )
    )


def validation_details(rows):
    """Show the first differing token per request and the first CPU miss per phase."""
    consistency = []
    numerical = []
    for row in rows:
        for phase, score in row.get("scores", {}).items():
            # Identical continuations have identical CPU comparisons.
            if phase != "batched" and not score["divergences"]:
                continue
            for d in score["divergences"]:
                consistency.append(
                    f"| {row['model']} | {phase} | {d['request'] + 1} | {d['step'] + 1} "
                    f"| {d['batched']} ({d['batched_cpu_rank']}, {d['batched_logit_gap']:.4f}) "
                    f"| {d['served']} ({d['cpu_rank']}, {d['logit_gap']:.4f}) | {d['expected']} |"
                )
            if d := score["first_mismatch"]:
                numerical.append(
                    f"| {row['model']} | {phase} | {score['matched']}/{score['total']} "
                    f"| {d['request'] + 1} | {d['step'] + 1} | {d['served']} | {d['expected']} "
                    f"| {d['cpu_rank']} | {d['logit_gap']:.4f} | {score['max_logit_gap']:.4f} |"
                )
    lines = []
    if consistency:
        lines += [
            "",
            "### Serving consistency — first divergence",
            "",
            "| Model | Phase | Request | Token | Batched (rank, gap) | Phase (rank, gap) | CPU top-1 |",
            "|---|---|---|---|---|---|---|",
            *consistency,
        ]
    if numerical:
        lines += [
            "",
            "### CPU FP32 — first mismatch per distinct output",
            "",
            "| Model | Phase | Matched | Request | Token | Served | CPU top-1 | CPU rank | Gap | Max gap |",
            "|---|---|---|---|---|---|---|---|---|---|",
            *numerical,
        ]
    return lines


def collect(root):
    plan = root / "causal-catalog"
    catalog = json.loads((plan / "catalog.json").read_text())
    rows = list(catalog["skipped"])
    planned = {case["model"]: case["revision"] for case in catalog["cases"]}
    if len(planned) != len(catalog["cases"]):
        raise ValueError("Duplicate checkpoints in catalog")
    for batch in catalog["batches"]:
        expected = json.loads((plan / f"{batch}.json").read_text())
        summary = root / f"causal-serving-{batch}" / "summary.json"
        results = json.loads(summary.read_text()) if summary.exists() else []
        by_model = {row["model"]: row for row in results}
        if len(by_model) != len(results):
            raise ValueError(f"Duplicate results in {batch}")
        for case in expected:
            if planned.pop(case["model"], None) != case["revision"]:
                raise ValueError(f"Unexpected checkpoint in {batch}: {case['model']}")
            result = by_model.pop(case["model"], None)
            if result is None or result["revision"] != case["revision"]:
                result = case | {"status": "unattempted", "stage": "missing_result"}
            if result["status"] not in {"pass", "fail", "error", "unattempted"}:
                raise ValueError(f"Invalid result in {batch}: {result['status']}")
            rows.append(result | {"batch": batch})
        if by_model:
            raise ValueError(f"Unexpected results in {batch}: {list(by_model)}")
    if planned:
        raise ValueError(f"Checkpoints missing from batches: {list(planned)}")
    counts = Counter(row["status"] for row in rows)
    stages = Counter(
        reason
        for row in rows
        if row["status"] != "pass"
        for reason in (row.get("failures") or [row["stage"]])
    )
    return {
        "snapshot_date": catalog["snapshot_date"],
        "scanner_revision": catalog["scanner_revision"],
        "counts": counts,
        "cache": Counter(row["cache"] for row in rows if "cache" in row),
        "stages": stages,
        "rows": rows,
    }


def main(root):
    report = collect(root)
    (root / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    counts = report["counts"]
    lines = [
        f"## Weekly causal coverage · {report['snapshot_date']}",
        "",
        (
            f"{len(report['rows'])} checkpoints · {counts['pass']} passed · "
            f"{counts['fail']} failed validation · {counts['skip']} skipped · "
            f"{counts['error']} errors · "
            f"{counts['unattempted']} unattempted"
        ),
    ]
    if report["cache"]:
        lines += [
            "",
            "Checkpoint cache: "
            + " · ".join(f"{n} {source}" for source, n in report["cache"].items()),
        ]
    if report["stages"]:
        lines += ["", "| Reason (can overlap) | Checkpoints |", "|---|---:|"]
        lines.extend(f"| {k} | {n} |" for k, n in report["stages"].most_common())
    lines.extend(validation_details(report["rows"]))
    text = "\n".join(lines) + "\n"
    print(text)
    if path := os.getenv("GITHUB_STEP_SUMMARY"):
        with open(path, "a") as stream:
            stream.write(text)
    return coverage_exit_code(report["rows"])


if __name__ == "__main__":
    raise SystemExit(main(Path(sys.argv[1])))
