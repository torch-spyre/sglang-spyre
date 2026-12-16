"""Lossless gate for the batched benches (dflash_forest_bench.py / eagle4_batched_bench.py records):
``python tests/batch_gate.py REF.json CAND.json B [--gap 0.1]``.

REF is a spec-free record run with ``--logprobs`` (top-2 per output token): either a batched record
(``batch_sizes[].waves[].requests[]`` with ``meta_info_logprobs``) at any batch size, or a bs1 record
(``examples[]`` with ``output_ids`` and ``top2``). Every request of CAND's timed waves at batch ``B`` is compared
with the reference's output for the same subject: equal over the reference length (128 tokens), or the first
divergence is an fp16 near-tie: the reference's top-2 gap <= ``--gap`` (logits = nats for the top-2) and the
candidate token is the reference's 2nd choice (or one of an exact tie). Last line ``batch_gate PASS`` / ``FAIL``."""

import argparse
import json


def _ref_rows(rec, b_ref=None, key="waves"):
    out = {}
    if "examples" in rec:
        for e in rec["examples"]:
            out[e["subject"]] = (e["output_ids"], e.get("top2"))
        return out
    for v in rec["batch_sizes"]:
        if b_ref is not None and v["batch_size"] != b_ref:
            continue
        for w in v.get(key) or []:
            for r in w["requests"]:
                lp = r.get("meta_info_logprobs")
                top2 = None
                if lp:
                    top2 = [[(float(c[0]), int(c[1])) for c in pos[:2]] for pos in lp]
                out.setdefault(r["subject"], (r["output_ids"], top2))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ref")
    ap.add_argument("cand")
    ap.add_argument("B", type=int)
    ap.add_argument("--ref-b", type=int, default=None, help="reference batch size (default: any, first seen)")
    ap.add_argument("--gap", type=float, default=0.1)
    ap.add_argument("--ref-key", default="waves", help="waves | logprob_waves (dflash_forest_bench --logprobs-pass)")
    a = ap.parse_args()
    ref = _ref_rows(json.load(open(a.ref)), a.ref_b, a.ref_key)
    cand = {v["batch_size"]: v for v in json.load(open(a.cand))["batch_sizes"]}[a.B]
    n_eq = n_tie = n_bad = 0
    gaps = []
    for wi, w in enumerate(cand["waves"]):
        for r in w["requests"]:
            if r["subject"] not in ref:
                print(f"w{wi} {r['subject']}: no reference -> FAIL")
                n_bad += 1
                continue
            ra, top2 = ref[r["subject"]]
            b = r["output_ids"]
            n = next((k for k, (p, q) in enumerate(zip(ra, b)) if p != q), None)
            if n is None:
                if len(b) >= len(ra):
                    n_eq += 1
                else:
                    print(f"w{wi} {r['subject']}: SHORT {len(b)} < {len(ra)} -> FAIL")
                    n_bad += 1
                continue
            t2 = top2[n] if top2 and n < len(top2) else None
            gap = (t2[0][0] - t2[1][0]) if t2 and len(t2) > 1 else None
            ok = gap is not None and gap <= a.gap + 1e-6 and (
                b[n] == t2[1][1] or (gap <= 1e-6 and b[n] in (t2[0][1], t2[1][1])))
            gaps.append(gap)
            n_tie += ok
            n_bad += not ok
            print(f"w{wi} {r['subject']}: first_div {n} gap {gap} cand {b[n]} ref {ra[n]} "
                  f"ref2nd {t2[1][1] if t2 and len(t2) > 1 else None} -> {'near-tie' if ok else 'FAIL'}")
    print(f"B={a.B}: equal {n_eq}, near-tie {n_tie} (max gap {max([g for g in gaps if g is not None], default=None)}), "
          f"real divergences {n_bad}")
    print("batch_gate", "PASS" if n_bad == 0 else "FAIL")


if __name__ == "__main__":
    main()
