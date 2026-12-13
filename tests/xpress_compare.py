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

# With a --logprobs reference (A): the reference's top-2 logprob gap at each first divergence (a near-tie when small).
if any("top2" in r for r in a["rows"]):
    print("near-tie check at the first divergence (reference top-2 logprob gap, nats):")
    for r in a["rows"]:
        o = rb.get(r["subject"])
        x, y = r["output_ids"], o["output_ids"] if o else []
        first = next((i for i, (p, q) in enumerate(zip(x, y)) if p != q), None)
        if first is None or not r.get("top2") or r["top2"][first] is None:
            continue
        (l1, t1), (l2, t2) = r["top2"][first][:2]
        print(f"  {r['subject'][:44]:44s} pos {first}: ref {t1} ({l1:.4f}) vs spec {y[first]} | 2nd {t2} ({l2:.4f}) gap {l1 - l2:.4f}"
              f"{'  spec = ref 2nd choice' if y[first] == t2 else ''}")
