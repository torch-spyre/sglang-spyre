"""compare.py A.json B.json: token-exact comparison of output_ids per subject (losslessness evidence)."""
import json
import sys

a, b = (json.load(open(p)) for p in sys.argv[1:3])
rb = {r["subject"]: r for r in b["rows"]}
same = 0
for r in a["rows"]:
    o = rb.get(r["subject"])
    if o is None:
        print("missing", r["subject"]); continue
    x, y = r["output_ids"], o["output_ids"]
    first = next((i for i, (p, q) in enumerate(zip(x, y)) if p != q), None if len(x) == len(y) else min(len(x), len(y)))
    same += first is None
    print(f"{r['subject']:50s} {'EXACT' if first is None else f'DIFF at {first}/{len(x)}'}")
print(f"{same}/{len(a['rows'])} token-exact")
