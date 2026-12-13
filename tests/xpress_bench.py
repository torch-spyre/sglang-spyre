"""sglang-spyre: Qwen3-8B (+ --speculative-algorithm DFLASH with UIUC-SSAIL/Qwen3-8B-XPress-b16) on Spyre, the
same cases and timing as si_xpress_bench.py: greedy, ignore_eos, bs1; t1 = generate(max_new_tokens=1),
tN = generate(max_new_tokens=NEW), decode tok/s = (NEW - 1) / (tN - t1); every case warmed once first.
Accept length = mean committed tokens per verify round (accepted drafts + bonus) from the worker's round log.
Usage: python sgl_xpress_bench.py CASES_JSON OUT_JSON [--no-spec] [--tp 1] [--new 128]
"""
import argparse
import json
import os
import time
from pathlib import Path

TARGET = "/home/galbloch/hub/models--Qwen--Qwen3-8B/snapshots/b968826d9c46dd6066d109eabc6255188de91218"
DRAFT = "/home/galbloch/hub/models--UIUC-SSAIL--Qwen3-8B-XPress-b16/snapshots/f098ab5bbe4fce37c4a1093266bcd8ad15df5cb5"


def rounds(path):
    return [json.loads(x) for x in open(path)] if os.path.exists(path) else []


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cases")
    ap.add_argument("out")
    ap.add_argument("--no-spec", action="store_true")
    ap.add_argument("--tp", type=int, default=1)
    ap.add_argument("--new", type=int, default=128)
    ap.add_argument("--target", default=TARGET)
    ap.add_argument("--draft", default=DRAFT)
    ap.add_argument("--context-length", type=int, default=512)
    ap.add_argument("--logprobs", action="store_true", help="top-2 logprobs per output token (near-tie evidence)")
    a = ap.parse_args()
    for k, v in dict(TORCH_DEVICE_BACKEND_AUTOLOAD="0", RANK="0", WORLD_SIZE="1", LOCAL_RANK="0",
                     LOCAL_WORLD_SIZE="1", SGLANG_FORCE_DEVICE_SPYRE="1").items():
        os.environ.setdefault(k, v)
    log = Path(a.out).with_suffix(".rounds.jsonl").resolve()
    if log.exists():
        log.unlink()
    os.environ["SPYRE_EAGLE_ROUND_LOG"] = str(log)
    import sglang as sgl

    args = dict(model_path=a.target, device="cpu", attention_backend="spyre_paged", dtype="float16", page_size=128,
                context_length=a.context_length, max_total_tokens=4 * a.context_length, max_running_requests=1,
                chunked_prefill_size=512, disable_radix_cache=True, disable_cuda_graph=True, tp_size=a.tp,
                log_level="warning")
    if not a.no_spec:
        args.update(speculative_algorithm="DFLASH", speculative_draft_model_path=a.draft,
                    speculative_draft_attention_backend="spyre_paged", speculative_num_draft_tokens=16,
                    disable_overlap_schedule=True)
    t0 = time.perf_counter()
    engine = sgl.Engine(**args)
    startup = time.perf_counter() - t0
    cases = json.load(open(a.cases))

    def gen(ids, n):
        t = time.perf_counter()
        extra = dict(return_logprob=True, top_logprobs_num=2) if a.logprobs and n > 1 else {}
        out = engine.generate(input_ids=ids, sampling_params=dict(temperature=0.0, ignore_eos=True,
                                                                   max_new_tokens=n), **extra)
        if extra:
            top = (out.get("meta_info") or {}).get("output_top_logprobs") or []
            gen.top2 = [[[float(lp), int(tok)] for lp, tok, *_ in step] if step else None for step in top]
        return time.perf_counter() - t, list(out.get("output_ids") or [])

    rows = []
    try:
        for c in cases:
            gen(c["input_ids"], a.new)
            gen(c["input_ids"], 1)
        for c in cases:
            t1, _ = gen(c["input_ids"], 1)
            mark = len(rounds(log))
            tn, out = gen(c["input_ids"], a.new)
            rr = [r for r in rounds(log)[mark:] if r.get("accept")]
            acc = [x for r in rr for x in r["accept"]]
            row = dict(subject=c["subject"], prompt_len=len(c["input_ids"]), t1=t1, tn=tn,
                       decode_tps=(len(out) - 1) / (tn - t1), e2e_tps=len(out) / tn, output_ids=out,
                       rounds=len(acc), accept_len=(sum(acc) / len(acc)) if acc else None,
                       mean_round_ms=(sum(r["ms"] for r in rr) / len(rr)) if rr else None,
                       mean_draft_ms=(sum(r.get("draft_ms", 0) for r in rr) / len(rr)) if rr else None)
            if a.logprobs:
                row["top2"] = getattr(gen, "top2", None)
            rows.append(row)
            print(json.dumps({k: v for k, v in row.items() if k != "output_ids"}), flush=True)
    finally:
        engine.shutdown()
    tps = [r["decode_tps"] for r in rows]
    summary = dict(stack="sglang-spyre", spec=not a.no_spec, tp=a.tp, new=a.new, cases=len(rows), startup_s=startup,
                   mean_decode_tps=sum(tps) / len(tps),
                   total_decode_tps=sum(len(r["output_ids"]) - 1 for r in rows) / sum(r["tn"] - r["t1"] for r in rows))
    acc = [r for r in rows if r.get("rounds")]
    if acc:
        summary["accept_len"] = sum(r["accept_len"] * r["rounds"] for r in acc) / sum(r["rounds"] for r in acc)
    env = {k: v for k, v in sorted(os.environ.items()) if k.startswith("SPYRE_")}
    json.dump(dict(summary=summary, engine_args=args, env=env, rows=rows), open(a.out, "w"))
    print("SUMMARY", json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
