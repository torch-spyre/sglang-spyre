"""Reconcile HF discovery with the results returned by the Spyre matrix."""

import json
import os
import sys
from collections import Counter
from pathlib import Path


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
            if result["status"] not in {"pass", "fail", "unattempted"}:
                raise ValueError(f"Invalid result in {batch}: {result['status']}")
            rows.append(result | {"batch": batch})
        if by_model:
            raise ValueError(f"Unexpected results in {batch}: {list(by_model)}")
    if planned:
        raise ValueError(f"Checkpoints missing from batches: {list(planned)}")
    counts = Counter(row["status"] for row in rows)
    stages = Counter(row["stage"] for row in rows if row["status"] != "pass")
    return {
        "snapshot_date": catalog["snapshot_date"],
        "scanner_revision": catalog["scanner_revision"],
        "counts": counts,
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
            f"{counts['fail']} failed · {counts['skip']} skipped · "
            f"{counts['unattempted']} unattempted"
        ),
    ]
    if report["stages"]:
        lines += ["", "| Reason | Checkpoints |", "|---|---:|"]
        lines.extend(f"| {k} | {n} |" for k, n in report["stages"].most_common())
    text = "\n".join(lines) + "\n"
    print(text)
    if path := os.getenv("GITHUB_STEP_SUMMARY"):
        with open(path, "a") as stream:
            stream.write(text)
    return int(bool(counts["fail"] or counts["unattempted"]))


if __name__ == "__main__":
    raise SystemExit(main(Path(sys.argv[1])))
