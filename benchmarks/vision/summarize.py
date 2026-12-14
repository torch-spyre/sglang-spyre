"""Print the upstream serve metrics (ttft/tpot/itl/e2el p99/p100, throughput) from vllm bench result JSONs."""
import json
import sys

keys = ["completed", "request_throughput", "output_throughput", "total_token_throughput"]
for p in sys.argv[1:]:
    r = json.load(open(p))
    row = {k: r.get(k) for k in keys}
    for m in ("ttft", "tpot", "itl", "e2el"):
        for q in ("mean", "median", "p99", "p100"):
            k = f"{q}_{m}_ms"
            if k in r:
                row[k] = round(r[k], 1)
    print(p, json.dumps(row))
