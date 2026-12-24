"""Radix (prefix cache) ON vs OFF with speculative decoding: Qwen3-8B (+ --speculative-algorithm DFLASH with
UIUC-SSAIL/Qwen3-8B-XPress-b16) on Spyre over a prefix-sharing workload (tests/data/radix_spec_cases.json: one shared
~850-token system prompt + 7 questions + 3 repeats), greedy, ignore_eos, bs 1, requests in order.

Per request (streamed): TTFT = time to the first streamed chunk, decode tok/s = (n - 1) / (t_last - t_first),
cached tokens (meta_info.cached_tokens = the server's #cached-token), accept length (the worker's round log).
Passes: --warm-passes full passes (every prefill / verify / draft shape compiled), then the cache is flushed and one
timed pass runs from a cold radix tree (request 0 misses, the rest hit). --logprobs adds a pass (cache flushed again)
with top-2 logprobs per token for gate.py (the near-tie rule); its ids must equal the timed pass's.
Output JSON: {"summary", "examples": [{subject, output_ids, output_tokens_per_second, ttft_s, cached_tokens, ...}]}
(gate.py's format). Usage:
  python radix_spec_bench.py CASES OUT [--radix] [--no-spec] [--logprobs] [--context-length 2048] [--new 128]
"""
import argparse
import json
import os
import statistics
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
    ap.add_argument("--radix", action="store_true", help="prefix cache ON (default OFF = --disable-radix-cache)")
    ap.add_argument("--no-spec", action="store_true")
    ap.add_argument("--logprobs", action="store_true")
    ap.add_argument("--tp", type=int, default=1)
    ap.add_argument("--new", type=int, default=128)
    ap.add_argument("--warm-passes", type=int, default=1)
    ap.add_argument("--context-length", type=int, default=2048)
    ap.add_argument("--target", default=TARGET)
    ap.add_argument("--draft", default=DRAFT)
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
                chunked_prefill_size=512, disable_radix_cache=not a.radix, disable_cuda_graph=True, tp_size=a.tp,
                log_level="info")
    if not a.no_spec:
        args.update(speculative_algorithm="DFLASH", speculative_draft_model_path=a.draft,
                    speculative_draft_attention_backend="spyre_paged", speculative_num_draft_tokens=16,
                    disable_overlap_schedule=True)
    t0 = time.perf_counter()
    engine = sgl.Engine(**args)
    startup = time.perf_counter() - t0
    cases = json.load(open(a.cases))
    sp = dict(temperature=0.0, ignore_eos=True, max_new_tokens=a.new)

    def run(c):
        mark = len(rounds(log))
        t = time.perf_counter()
        first = last = None
        for chunk in engine.generate(input_ids=c["input_ids"], sampling_params=sp, stream=True):
            now = time.perf_counter()
            first = now if first is None else first
            last, final = now, chunk
        out = list(final.get("output_ids") or [])
        meta = final.get("meta_info") or {}
        rr = [r for r in rounds(log)[mark:] if r.get("accept")]
        acc = [x for r in rr for x in r["accept"]]
        return dict(subject=c["subject"], question=c.get("question"), repeat=c.get("repeat"),
                    prompt_len=len(c["input_ids"]), cached_tokens=int(meta.get("cached_tokens") or 0),
                    ttft_s=first - t, e2e_s=last - t,
                    output_tokens_per_second=(len(out) - 1) / (last - first) if last > first else None,
                    rounds=len(acc), accept_len=(sum(acc) / len(acc)) if acc else None,
                    mean_round_ms=(sum(r["ms"] for r in rr) / len(rr)) if rr else None,
                    mean_draft_ms=(sum(r.get("draft_ms", 0) for r in rr) / len(rr)) if rr else None,
                    output_ids=out)

    rows = []
    try:
        for p in range(a.warm_passes):
            engine.flush_cache()
            for c in cases:
                r = run(c)
                print("WARM", p, json.dumps({k: v for k, v in r.items() if k != "output_ids"}), flush=True)
        engine.flush_cache()
        for c in cases:
            r = run(c)
            rows.append(r)
            print("TIMED", json.dumps({k: v for k, v in r.items() if k != "output_ids"}), flush=True)
        if a.logprobs:
            engine.flush_cache()
            for c, r in zip(cases, rows):
                o = engine.generate(input_ids=c["input_ids"], sampling_params=sp, return_logprob=True,
                                    top_logprobs_num=2)
                top = (o.get("meta_info") or {}).get("output_top_logprobs") or []
                r["top2"] = [[[float(lp), int(tok)] for lp, tok, *_ in step] if step else None for step in top]
                r["logprob_pass_equal"] = list(o.get("output_ids") or []) == r["output_ids"]
                print("LOGPROBS", r["subject"], "equal to timed pass:", r["logprob_pass_equal"], flush=True)
    finally:
        engine.shutdown()
    hits = [r for r in rows if r["cached_tokens"] > 0]
    miss = [r for r in rows if r["cached_tokens"] == 0]
    tps = [r["output_tokens_per_second"] for r in rows]
    summary = dict(stack="sglang-spyre", spec=not a.no_spec, radix=a.radix, tp=a.tp, new=a.new, cases=len(rows),
                   startup_s=startup, mean_decode_tps=statistics.mean(tps),
                   total_decode_tps=sum(len(r["output_ids"]) - 1 for r in rows) / sum(r["e2e_s"] - r["ttft_s"] for r in rows),
                   ttft_mean_s=statistics.mean(r["ttft_s"] for r in rows),
                   ttft_p50_s=statistics.median(r["ttft_s"] for r in rows),
                   ttft_hit_mean_s=statistics.mean(r["ttft_s"] for r in hits) if hits else None,
                   ttft_miss_mean_s=statistics.mean(r["ttft_s"] for r in miss) if miss else None,
                   e2e_total_s=sum(r["e2e_s"] for r in rows),
                   cached_tokens=sum(r["cached_tokens"] for r in rows),
                   prompt_tokens=sum(r["prompt_len"] for r in rows),
                   hit_rate=sum(r["cached_tokens"] for r in rows) / sum(r["prompt_len"] for r in rows))
    acc = [r for r in rows if r.get("rounds")]
    if acc:
        summary["accept_len"] = sum(r["accept_len"] * r["rounds"] for r in acc) / sum(r["rounds"] for r in acc)
        for name, sub in (("hit", [r for r in acc if r["cached_tokens"]]), ("miss", [r for r in acc if not r["cached_tokens"]])):
            if sub:
                summary[f"accept_len_{name}"] = sum(r["accept_len"] * r["rounds"] for r in sub) / sum(r["rounds"] for r in sub)
    env = {k: v for k, v in sorted(os.environ.items()) if k.startswith("SPYRE_")}
    json.dump(dict(summary=summary, engine_args=args, env=env, examples=rows), open(a.out, "w"))
    print("SUMMARY", json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
