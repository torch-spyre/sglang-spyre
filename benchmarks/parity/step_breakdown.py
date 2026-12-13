#!/usr/bin/env python3
"""step_breakdown.py <trace.json>: host time inside spyre_forward_* spans, by direct-child op name (main thread)."""
import collections, json, sys
ev = json.load(open(sys.argv[1])); ev = ev["traceEvents"] if isinstance(ev, dict) else ev
X = [e for e in ev if e.get("ph") == "X"]
fw = sorted([e for e in X if e["name"].startswith("spyre_forward_")], key=lambda e: e["ts"])
tid = fw[0]["tid"]; pid = fw[0]["pid"]
main = sorted([e for e in X if e["tid"] == tid and e["pid"] == pid], key=lambda e: (e["ts"], -e["dur"]))
agg = collections.defaultdict(lambda: [0.0, 0]); total = 0.0
for f in fw:
    t0, t1 = f["ts"], f["ts"] + f["dur"]; total += f["dur"]
    inside = [e for e in main if t0 < e["ts"] < t1 and e is not f and not e["name"].startswith("step[")]
    # direct children = not contained in another inside event
    end = -1
    for e in inside:
        if e["ts"] >= end:
            agg[e["name"][:90]][0] += e["dur"]; agg[e["name"][:90]][1] += 1
            end = e["ts"] + e["dur"]
n = len(fw)
print(f"{n} forwards, mean {total/n/1e3:.2f} ms")
for k, (d, c) in sorted(agg.items(), key=lambda kv: -kv[1][0])[:25]:
    print(f"  {d/n/1e3:7.2f} ms/fwd  {c/n:6.1f}/fwd  {k}")
