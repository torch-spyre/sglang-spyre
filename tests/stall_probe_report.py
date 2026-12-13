"""Summarize a serve run's stall probe files (``SPYRE_STALL_PROBE=<prefix>``; stall_probe.py).

    python tests/stall_probe_report.py <prefix> [--slow-ms 400]

Requests are split at each target prefill (``fwd`` EXTEND). The EAGLE-4 bench runs every prompt twice (warmup,
then the measured run), so requests 1, 3, 5, 7, 9 are the measured prompts and 3, 5, 7, 9 are the scored p2-5.
For each rank and scored request it prints every compile, gen-2 GC, GIL hold and stall sample, and every slow round
(TARGET_VERIFY to TARGET_VERIFY over the run median + ``--slow-ms``) with the events inside it.
"""

from __future__ import annotations

import argparse
import glob
import json
import statistics
from collections import Counter


def load(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def requests(events):
    """[(start t, end t)] per request: from one target prefill to the next."""
    starts = [e["t"] for e in events if e["ev"] == "fwd" and e["kind"] == "target" and e["mode"] == "EXTEND"]
    ends = starts[1:] + [float("inf")]
    return list(zip(starts, ends))


def describe(e):
    ev = e["ev"]
    if ev == "compile":
        return f"compile {'FIRST ' if e['first'] else ''}{e['fn']} [{e['id']}] {e['ms']:.0f} ms"
    if ev == "gc":
        return f"gc gen{e['gen']} {e['ms']:.1f} ms collected={e['collected']}"
    if ev == "gil":
        return f"GIL held {e['late_ms']:.0f} ms (in_gc={e['in_gc']} in_compile={e['in_compile']})"
    if ev == "stall":
        top = " <- ".join(reversed(e["stack"][-4:]))
        return f"stall sample {e['sample']} at {e['held_ms']:.0f} ms: {top}"
    if ev == "freeze":
        return f"gc.freeze {e['ms']} ms"
    return ev


def report(prefix, slow_ms):
    files = sorted(glob.glob(f"{prefix}.rank*.jsonl"))
    if not files:
        raise SystemExit(f"no {prefix}.rank*.jsonl")
    for path in files:
        events = load(path)
        reqs = requests(events)
        verifies = [e for e in events if e["ev"] == "fwd" and e["kind"] == "target" and e["mode"] == "TARGET_VERIFY"]
        gaps = [(a["t"], b["t"], b["t"] - a["t"]) for a, b in zip(verifies, verifies[1:])]
        # A round never spans a request boundary (that gap is the next prompt's prefill).
        gaps = [g for g in gaps if not any(g[0] < s < g[1] for s, _ in reqs)]
        med = statistics.median(g for _, _, g in gaps) if gaps else 0.0
        print(f"== {path}: {len(reqs)} requests, {len(verifies)} verify forwards, median round {med * 1e3:.0f} ms")
        end = [e for e in events if e["ev"] == "end"]
        if end:
            print("   totals:", end[-1]["totals"])
        for k, (t0, t1) in enumerate(reqs):
            if k not in (3, 5, 7, 9):
                continue
            inside = [e for e in events if t0 <= e["t"] < t1 and e["ev"] in ("compile", "gc", "gil", "stall", "freeze")]
            gen2 = [e for e in inside if e["ev"] == "gc" and e["gen"] >= 2]
            comps = [e for e in inside if e["ev"] == "compile"]
            print(f"-- request {k} (scored): {len(comps)} compiles ({sum(e['ms'] for e in comps):.0f} ms), "
                  f"{len(gen2)} gen-2 GCs ({sum(e['ms'] for e in gen2):.0f} ms), "
                  f"{Counter(e['ev'] for e in inside)}")
            for e in inside:
                if e["ev"] != "stall" or e["sample"] == 1:
                    print(f"   {e['t'] - t0:8.3f}s  {describe(e)}")
            for _, t, gap in gaps:
                if t0 <= t < t1 and gap * 1e3 > med * 1e3 + slow_ms:
                    window = [e for e in events if t - gap <= e["t"] < t and e["ev"] != "fwd"]
                    what = "; ".join(describe(e) for e in window if e["ev"] != "stall" or e["sample"] == 1) or "nothing logged"
                    print(f"   SLOW round ending {t - t0:8.3f}s: {gap * 1e3:.0f} ms (+{(gap - med) * 1e3:.0f}) :: {what}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("prefix")
    p.add_argument("--slow-ms", type=float, default=400.0)
    a = p.parse_args()
    report(a.prefix, a.slow_ms)


if __name__ == "__main__":
    main()
