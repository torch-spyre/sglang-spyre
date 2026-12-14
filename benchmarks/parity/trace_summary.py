#!/usr/bin/env python3
"""trace_summary.py <chrome trace.json> [steps]: top device kernels and host hot spots of a torch-profiler trace.

Prints total / per-step time and call counts for spyre_kernel_* device events (by name with the hash suffix
stripped) and for a few host spans (dynamo cache lookups, allreduce_run, synchronize)."""
import collections
import json
import re
import sys

path = sys.argv[1]
steps = int(sys.argv[2]) if len(sys.argv) > 2 else 20
ev = json.load(open(path))
ev = ev["traceEvents"] if isinstance(ev, dict) else ev
dev = collections.defaultdict(lambda: [0.0, 0])
host = collections.defaultdict(lambda: [0.0, 0])
HOST = ("TorchDynamo Cache Lookup", "spyre::allreduce_run", "host::synchronize", "aten::copy_", "spyre::wait_work")
for e in ev:
    if e.get("ph") != "X":
        continue
    name = e.get("name", "")
    if name.startswith("spyre_kernel"):
        key = re.sub(r"_[a-z0-9]{16,}(#\d+)?$", "", name)[:110]
        dev[key][0] += e.get("dur", 0)
        dev[key][1] += 1
    elif name in HOST:
        host[name][0] += e.get("dur", 0)
        host[name][1] += 1
tot = sum(v[0] for v in dev.values())
print(f"device kernels total {tot/1e3:.1f} ms = {tot/1e3/steps:.2f} ms/step over {steps} steps")
for k, (d, n) in sorted(dev.items(), key=lambda kv: -kv[1][0])[:15]:
    print(f"  {d/1e3/steps:8.2f} ms/step  {n/steps:6.1f} calls/step  {d/max(n,1):8.1f} us/call  {k}")
for k, (d, n) in host.items():
    print(f"host {k}: {d/1e3/steps:.2f} ms/step, {n/steps:.1f} calls/step, {d/max(n,1):.1f} us/call")
