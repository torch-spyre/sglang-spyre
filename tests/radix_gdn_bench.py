"""Radix ON vs OFF on the card: hybrid Qwen3.8-27B (GDN + attention) through ``sgl.Engine``, TTFT and outputs.

One engine per run (``--radix`` on or off, the same engine args otherwise). Workloads (built from
tests/data/realistic_cases.json, chat template, greedy, stop at EOS):

- ``realistic``: the 10 recorded prompts as they are (only the chat template's few tokens are shared: no
  page-sized hit; checks that radix ON changes nothing on the default workload).
- ``shared``: every case behind the same long system prompt (``--system-tokens`` of the repo's LICENSE text,
  a stand-in for an agent / RAG preamble), so with radix ON every request after the first restores the GDN
  state snapshot and the attention KV of the shared prefix.

Before the measured pass: ``--warm-passes`` full passes over the same requests behind a DIFFERENT system prompt
(every prefill / decode / verify shape compiles; nothing of it can hit the measured prefix), then
``flush_cache``. Per request: TTFT (first streamed chunk), e2e latency, decode tok/s, ``cached_tokens``
(``meta_info``, = the server log's ``#cached-token``), output ids and, with ``--logprobs``, the top-2 logprobs
(tests use agent-delta/gate.py on the records). Spec decoding: ``--algorithm DFLASH`` (SPYRE_DFLASH worker;
tree / delta flags come from the environment like tests/run_dflash_tp4.sh).
"""

import argparse
import json
import os
import statistics
import time
from pathlib import Path

TARGET = "/home/galbloch/hub/models--Qwen--Qwen3.8-27B/snapshots"


def _snapshot(path: str) -> str:
    p = Path(path)
    if p.name == "snapshots":
        return str(sorted(p.iterdir())[0])
    return path


def build_cases(tokenizer, bench: str, n: int, system_tokens: int, system_offset: int):
    """realistic: the recorded input_ids (the spec-free / STF references' prompts). shared: the recorded messages
    behind a system turn, encoded with tests/build_realistic_cases.py's template flags."""
    raw = json.loads((Path(__file__).parent / "data" / "realistic_cases.json").read_text())[:n]
    if bench == "realistic":
        return [{"subject": c["subject"], "input_ids": list(c["input_ids"])} for c in raw]
    lic = (Path(__file__).parent.parent / "LICENSE").read_text()
    ids = tokenizer(lic, add_special_tokens=False).input_ids
    system = tokenizer.decode(ids[system_offset: system_offset + system_tokens])
    cases = []
    for c in raw:
        msgs = [dict(m) for m in c["messages"]]
        if msgs and msgs[0]["role"] == "system":
            # the template takes one leading system turn: the shared text leads it, the case's own system text follows
            msgs[0]["content"] = system + "\n\n" + msgs[0]["content"]
        else:
            msgs = [{"role": "system", "content": system}] + msgs
        text = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=True,
                                             reasoning_effort="xhigh")
        cases.append({"subject": c["subject"], "input_ids": tokenizer(text, add_special_tokens=False).input_ids})
    return cases


def run_one(engine, ids, sampling, logprobs: bool):
    extra = dict(return_logprob=True, top_logprobs_num=2) if logprobs else {}
    t0 = time.perf_counter()
    ttft, last, chunks = None, None, []
    for chunk in engine.generate(input_ids=ids, sampling_params=sampling, stream=True, **extra):
        if ttft is None:
            ttft = time.perf_counter() - t0
        last = chunk
        chunks.append(chunk)
    e2e = time.perf_counter() - t0
    meta = last.get("meta_info") or {}
    n = int(meta.get("completion_tokens") or len(last.get("output_ids") or []))
    out_ids = list(last.get("output_ids") or [])
    top = meta.get("output_top_logprobs") or []
    if len(out_ids) < n:  # incremental stream chunks: concatenate
        out_ids = [t for c in chunks for t in (c.get("output_ids") or [])]
        top = [s for c in chunks for s in ((c.get("meta_info") or {}).get("output_top_logprobs") or [])]
        text = "".join(c.get("text") or "" for c in chunks)
    else:
        text = last.get("text")
    row = {
        "ttft_s": ttft,
        "e2e_s": e2e,
        "output_tokens": n,
        "decode_tokens_per_second": (n - 1) / (e2e - ttft) if n > 1 and e2e > ttft else None,
        "output_tokens_per_second": n / e2e,
        "cached_tokens": int(meta.get("cached_tokens") or 0),
        "prompt_tokens": int(meta.get("prompt_tokens") or len(ids)),
        "output_ids": out_ids,
        "generated_text": text,
    }
    if logprobs:
        row["top2"] = [[[float(lp), int(t)] for lp, t, *_ in step] if step else None for step in top]
    return row


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", default=TARGET)
    p.add_argument("--draft", default=None)
    p.add_argument("--tp-size", type=int, default=4)
    p.add_argument("--radix", choices=["on", "off"], required=True)
    p.add_argument("--bench", choices=["realistic", "shared"], default="shared")
    p.add_argument("--cases", type=int, default=10)
    p.add_argument("--system-tokens", type=int, default=1024)
    p.add_argument("--max-new-tokens", type=int, default=128)
    p.add_argument("--warm-passes", type=int, default=2)
    p.add_argument("--context-length", type=int, default=4096)
    p.add_argument("--max-total-tokens", type=int, default=16384)
    p.add_argument("--max-mamba-cache-size", type=int, default=None)
    p.add_argument("--algorithm", choices=["none", "DFLASH"], default="none")
    p.add_argument("--draft-tokens", type=int, default=8)
    p.add_argument("--logprobs", action="store_true")
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    for k, v in dict(TORCH_DEVICE_BACKEND_AUTOLOAD="0", RANK="0", WORLD_SIZE="1", LOCAL_RANK="0",
                     LOCAL_WORLD_SIZE="1", SGLANG_FORCE_DEVICE_SPYRE="1").items():
        os.environ.setdefault(k, v)
    round_log = args.output.with_suffix(".rounds.jsonl")
    if round_log.exists():
        round_log.unlink()
    os.environ["SPYRE_EAGLE_ROUND_LOG"] = str(round_log.resolve())

    from transformers import AutoTokenizer

    import sglang as sgl

    model = _snapshot(args.model)
    tok = AutoTokenizer.from_pretrained(model)
    cases = build_cases(tok, args.bench, args.cases, args.system_tokens, 0)
    warm = build_cases(tok, args.bench, args.cases, args.system_tokens, args.system_tokens) \
        if args.bench == "shared" else cases
    engine_args = dict(
        model_path=model, device="cpu", attention_backend="spyre_paged", dtype="float16", page_size=128,
        context_length=args.context_length, max_total_tokens=args.max_total_tokens, max_running_requests=1,
        chunked_prefill_size=512, disable_radix_cache=args.radix == "off", disable_cuda_graph=True,
        tp_size=args.tp_size, log_level="info",
    )
    if args.max_mamba_cache_size:
        engine_args["max_mamba_cache_size"] = args.max_mamba_cache_size
    if args.algorithm == "DFLASH":
        os.environ["SPYRE_DFLASH"] = "1"
        engine_args.update(speculative_algorithm="DFLASH", speculative_draft_model_path=args.draft,
                           speculative_draft_attention_backend="spyre_paged",
                           speculative_num_draft_tokens=args.draft_tokens, disable_overlap_schedule=True)
    sampling = dict(temperature=0.0, max_new_tokens=args.max_new_tokens)
    t0 = time.perf_counter()
    engine = sgl.Engine(**engine_args)
    startup = time.perf_counter() - t0
    rows, warm_s = [], []
    try:
        for wp in range(args.warm_passes):
            t1 = time.perf_counter()
            for c in warm:
                run_one(engine, c["input_ids"], sampling, args.logprobs)
            warm_s.append(time.perf_counter() - t1)
            print(f"[radix-gdn] warm pass {wp + 1}: {warm_s[-1]:.1f} s", flush=True)
        engine.flush_cache()
        mark = len(_rounds(round_log))
        for c in cases:
            m0 = len(_rounds(round_log))
            row = {"subject": c["subject"]} | run_one(engine, c["input_ids"], sampling, args.logprobs)
            rr = _rounds(round_log)[m0:]
            acc = [a for r in rr for a in (r.get("accept") or [])]
            row["rounds"], row["mean_accept"] = len(rr), (statistics.mean(acc) if acc else None)
            rows.append(row)
            print(f"[radix-gdn] {c['subject']}: prompt {row['prompt_tokens']} cached {row['cached_tokens']} "
                  f"ttft {1e3 * row['ttft_s']:.0f} ms out {row['output_tokens']} "
                  f"decode {row['decode_tokens_per_second']} tok/s accept {row['mean_accept']}", flush=True)
    finally:
        engine.shutdown()
    rounds = _rounds(round_log)[mark:] if rows else []
    acc = [a for r in rounds for a in (r.get("accept") or [])]

    def med(key, xs):
        v = [r[key] for r in xs if r.get(key) is not None]
        return statistics.median(v) if v else None

    agg = {
        "requests": len(rows),
        "hit_requests": sum(1 for r in rows if r["cached_tokens"] > 0),
        "cached_tokens": sum(r["cached_tokens"] for r in rows),
        "prompt_tokens": sum(r["prompt_tokens"] for r in rows),
        "hit_rate": sum(r["cached_tokens"] for r in rows) / max(1, sum(r["prompt_tokens"] for r in rows)),
        "ttft_ms_median": 1e3 * med("ttft_s", rows),
        "ttft_ms_median_excl_first": 1e3 * med("ttft_s", rows[1:]) if len(rows) > 1 else None,
        "ttft_ms_mean": 1e3 * statistics.mean(r["ttft_s"] for r in rows),
        "decode_tokens_per_second_mean": statistics.mean(
            r["decode_tokens_per_second"] for r in rows if r["decode_tokens_per_second"]),
        "output_tokens_per_second_mean": statistics.mean(r["output_tokens_per_second"] for r in rows),
        "mean_accept": statistics.mean(acc) if acc else None,
    }
    rec = {"args": {k: str(v) for k, v in vars(args).items()}, "engine_args": engine_args, "startup_s": startup,
           "warm_pass_s": warm_s, "examples": rows, "aggregate": agg,
           "spyre_env": {k: v for k, v in sorted(os.environ.items()) if k.startswith("SPYRE_")}}
    args.output.write_text(json.dumps(rec, indent=1))
    print("RADIX_GDN_AGG " + json.dumps(agg), flush=True)


def _rounds(path: Path) -> list:
    if not path.exists():
        return []
    return [json.loads(x) for x in path.read_text().splitlines() if x.strip()]


if __name__ == "__main__":
    main()
