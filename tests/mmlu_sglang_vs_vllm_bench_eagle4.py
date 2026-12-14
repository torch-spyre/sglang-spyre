"""EAGLE-4 harness (``--speculative-algorithm EAGLE_HARNESS``) on Spyre: Qwen3.8-27B + its EAGLE-4 draft.

The MMLU items and prompts of ``mmlu_sglang_vs_vllm_bench.py`` (pinned revision, same token ids), greedy, batch 1,
served by ``sgl.Engine`` with the eagle-harness plugin (its worker, DynamicDrafter, cost model and dynamic tree; the
Spyre forms of its CUDA pieces come from ``sglang_spyre_backend.eagle_harness_port``). Per item: one warmup, then
``--iterations`` timed requests of ``--max-new-tokens``. The record has the generated texts (compared with a
spec-free record, ``--reference``), the per-round verify widths and accept lengths the worker logged
(``SPYRE_EAGLE_ROUND_LOG``) and the output throughput.

    python tests/mmlu_sglang_vs_vllm_bench_eagle4.py --tp-size 4 --output results/eagle-tp4.json \\
        --reference results/qwen-tp4.json
"""

from __future__ import annotations

import argparse
import collections
import json
import os
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

DRAFT = "EAGLE-Corp/Qwen3.8-27B-EAGLE4"
TARGET = "Qwen/Qwen3.8-27B"


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", default=TARGET)
    p.add_argument("--draft", default=DRAFT)
    p.add_argument("--tp-size", type=int, default=4)
    p.add_argument("--max-new-tokens", type=int, default=16)
    p.add_argument("--warmups", type=int, default=1)
    p.add_argument("--warm-passes", type=int, default=0,
                   help="before timing ANY item, run every item this many times (the serve policy's cost cache settles and "
                        "every (width, depth, KV length) shape the timed pass meets is compiled first)")
    p.add_argument("--max-timed-round-ms", type=float, default=0,
                   help="fail (rc 3) if any TIMED round takes longer (a compile inside the timed pass); 0 = off")
    p.add_argument("--iterations", type=int, default=1)
    p.add_argument("--context-length", type=int, default=2048)
    p.add_argument("--cases", type=int, default=5, help="first N of the pinned MMLU items")
    p.add_argument("--steps", type=int, default=12)
    p.add_argument("--topk", type=int, default=4)
    p.add_argument("--draft-tokens", type=int, default=16)
    p.add_argument("--harness-config", default='{"mode": "static"}', help="--speculative-algorithm-config JSON")
    p.add_argument("--no-spec", action="store_true", help="spec-free reference with the same engine args")
    p.add_argument("--algorithm", default="EAGLE_HARNESS", choices=["EAGLE_HARNESS", "DFLASH"],
                   help="DFLASH: sglang's DFlashWorkerV2 with the Spyre DFlash2 drafter (sets SPYRE_DFLASH=1; "
                        "--draft is the DFlash2 checkpoint, --draft-tokens its block)")
    p.add_argument("--reference", type=Path, help="spec-free record to compare the texts with")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--logprobs", action="store_true", help="record the top-2 logprobs of every output token")
    p.add_argument("--bench", default="mmlu", choices=["mmlu", "realistic"],
                   help="mmlu (default): the legacy 5 raw MMLU prompts, ignore_eos (the EAGLE-4 10.65 tok/s format); "
                        "realistic: tests/data/realistic_cases.json (HumanEval 0-4 + 5 SPEED-Bench qualitative first "
                        "turns, chat template with thinking as served), stop at EOS")
    p.add_argument("--chat-template", action="store_true",
                   help="wrap each prompt in the tokenizer's chat template (thinking default) as sglang serves a chat "
                        "request; default: the raw prompt (the EAGLE-4 10.65 tok/s baseline's format)")
    p.add_argument("--prewarm-prefill", action="store_true",
                   help="before the cases, one short generate per prefill token bucket (SPYRE_PREFILL_BUCKETS plus "
                        "the 512 chunk bucket), so no timed prompt compiles a prefill bucket; on by default when "
                        "SPYRE_PREFILL_BUCKETS is set")
    p.add_argument("--cases-file", type=Path,
                   help="JSON list of [subject, test_index] MMLU items (eat/quality.py) instead of the 5 pinned ones")
    args = p.parse_args()

    for k, v in dict(
        TORCH_DEVICE_BACKEND_AUTOLOAD="0",
        RANK="0",
        WORLD_SIZE="1",
        LOCAL_RANK="0",
        LOCAL_WORLD_SIZE="1",
        SGLANG_FORCE_DEVICE_SPYRE="1",
    ).items():
        os.environ.setdefault(k, v)
    round_log = args.output.with_suffix(".rounds.jsonl")
    if round_log.exists():
        round_log.unlink()
    os.environ["SPYRE_EAGLE_ROUND_LOG"] = str(round_log.resolve())

    from mmlu_sglang_vs_vllm_bench import load_cases
    from transformers import AutoTokenizer

    import sglang as sgl

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    if args.bench == "realistic":  # built by tests/build_realistic_cases.py
        cases = json.loads((Path(__file__).parent / "data" / "realistic_cases.json").read_text())[: args.cases]
    else:
        cases = (load_case_list(tokenizer, json.loads(args.cases_file.read_text())) if args.cases_file
                 else load_cases(tokenizer))[: args.cases]
    if args.chat_template:
        for c in cases:
            text = tokenizer.apply_chat_template(
                [{"role": "user", "content": tokenizer.decode(c["input_ids"], skip_special_tokens=True)}],
                tokenize=False, add_generation_prompt=True)
            c["input_ids"] = tokenizer(text, add_special_tokens=False).input_ids
    engine_args = dict(
        model_path=args.model,
        device="cpu",
        attention_backend="spyre_paged",
        dtype="float16",
        page_size=128,
        context_length=args.context_length,
        max_total_tokens=2 * args.context_length,
        max_running_requests=1,
        chunked_prefill_size=512,
        disable_radix_cache=True,
        disable_cuda_graph=True,
        tp_size=args.tp_size,
        log_level="warning",
    )
    if not args.no_spec and args.algorithm == "DFLASH":
        os.environ["SPYRE_DFLASH"] = "1"
        engine_args.update(
            speculative_algorithm="DFLASH",
            speculative_draft_model_path=args.draft,
            speculative_draft_attention_backend="spyre_paged",
            speculative_num_draft_tokens=args.draft_tokens,
            disable_overlap_schedule=True,
        )
    elif not args.no_spec:
        engine_args.update(
            speculative_algorithm="EAGLE_HARNESS",
            speculative_draft_model_path=args.draft,
            speculative_draft_attention_backend="spyre_paged",
            speculative_num_steps=args.steps,
            speculative_eagle_topk=args.topk,
            speculative_num_draft_tokens=args.draft_tokens,
            speculative_algorithm_config=args.harness_config,
        )
    t_start = time.perf_counter()
    engine = sgl.Engine(**engine_args)
    startup = time.perf_counter() - t_start
    sampling = dict(temperature=0.0, ignore_eos=args.bench == "mmlu")  # realistic: stop at EOS
    results = []
    prewarm = []
    try:
        if args.prewarm_prefill or os.environ.get("SPYRE_PREFILL_BUCKETS", "0") not in ("", "0"):
            from sglang_spyre_backend.prefill_buckets import prefill_buckets

            chunk = 512
            seed_ids = [t for c in cases for t in c["input_ids"]]
            for b in prefill_buckets(chunk) + [chunk]:
                n = min(b - 3, args.context_length - 64)
                ids = (seed_ids * (n // max(len(seed_ids), 1) + 1))[:n]
                t0 = time.perf_counter()
                engine.generate(input_ids=ids, sampling_params=dict(sampling, max_new_tokens=8))
                prewarm.append({"bucket": b, "prompt_tokens": n, "seconds": time.perf_counter() - t0})
                print(f"[prewarm] prefill bucket {b}: {n} tokens, {prewarm[-1]['seconds']:.1f} s", flush=True)
        for wp in range(args.warm_passes):
            t0 = time.perf_counter()
            for case in cases:
                engine.generate(input_ids=case["input_ids"],
                                sampling_params=dict(sampling, max_new_tokens=args.max_new_tokens))
            print(f"[prewarm] full pass {wp + 1}/{args.warm_passes}: {time.perf_counter() - t0:.1f} s", flush=True)
        slow_timed = []
        for case in cases:
            ids = case["input_ids"]
            for _ in range(args.warmups):
                engine.generate(input_ids=ids, sampling_params=dict(sampling, max_new_tokens=args.max_new_tokens))
            mark = _rounds(round_log)
            latency, walls, out = [], [], None
            extra = dict(return_logprob=True, top_logprobs_num=2) if args.logprobs else {}
            for _ in range(args.iterations):
                w0 = time.time()
                t0 = time.perf_counter()
                out = engine.generate(
                    input_ids=ids, sampling_params=dict(sampling, max_new_tokens=args.max_new_tokens), **extra
                )
                latency.append(time.perf_counter() - t0)
                walls.append([w0, time.time()])  # SPYRE_OOR_TIMERS joins the scheduler batches on these
            rounds = _rounds(round_log)[len(mark):]
            if args.max_timed_round_ms:
                slow_timed += [(case.get("subject"), round(r["ms"])) for r in rounds if r.get("ms", 0) > args.max_timed_round_ms]
            accepts = [a for r in rounds for a in (r.get("accept") or [])]
            row = {k: v for k, v in case.items() if k != "input_ids"} | {
                "input_tokens": len(ids),
                "latency_seconds": latency,
                "wall": walls,
                "output_tokens": _out_tokens(out, args.max_new_tokens),
                "output_tokens_per_second": _out_tokens(out, args.max_new_tokens) / statistics.mean(latency),
                "accepts": accepts,
                "generated_text": out["text"],
                "output_ids": out.get("output_ids"),
                "rounds": len(rounds),
                "mean_accept": statistics.mean(accepts) if accepts else None,
                "mean_spec_accept": _mean([a for r in rounds if not r.get("native") for a in (r.get("accept") or [])]),
                "widths": dict(collections.Counter(r["width"] for r in rounds)),
                "depths": dict(collections.Counter(r.get("depth") for r in rounds)),
                "native_rounds": sum(1 for r in rounds if r.get("native")),
                "mean_round_ms": statistics.mean(r["ms"] for r in rounds) if rounds else None,
                "policy": [r["policy"] for r in rounds if "policy" in r],
            }
            if args.logprobs:
                top = (out.get("meta_info") or {}).get("output_top_logprobs") or []
                row["top2"] = [[[float(lp), int(t)] for lp, t, *_ in step] if step else None for step in top]
            results.append(row)
            print(
                f"[eagle] {case['subject']}: {row['output_tokens_per_second']:.2f} tok/s rounds={row['rounds']} "
                f"accept={row['mean_accept']} widths={row['widths']} native={row['native_rounds']} "
                f"policy={row['policy'][-1:] or None} text={out['text']!r}",
                flush=True,
            )
    finally:
        engine.shutdown()
    rounds = _rounds(round_log)
    accepts = [a for r in rounds for a in (r.get("accept") or [])]
    record = {
        "model": args.model,
        "draft": None if args.no_spec else args.draft,
        "tp_size": args.tp_size,
        "max_new_tokens": args.max_new_tokens,
        "engine_args": {k: v for k, v in engine_args.items()},
        "startup_seconds": startup,
        "prewarm": prewarm,
        "prefill_buckets": os.environ.get("SPYRE_PREFILL_BUCKETS", ""),
        # The port's policy flags (eagle_harness_port: P1-P4, KV-move width) this run served with.
        "spyre_env": {k: v for k, v in sorted(os.environ.items())
                      if k.startswith(("SPYRE_EAGLE_", "SPYRE_KV_", "SPYRE_FP8")) and k != "SPYRE_EAGLE_ROUND_LOG"},
        "examples": results,
        "aggregate": {
            "mean_output_tokens_per_second": statistics.mean(r["output_tokens_per_second"] for r in results),
            "rounds": len(rounds),
            "mean_accept": statistics.mean(accepts) if accepts else None,
            "widths": dict(collections.Counter(r["width"] for r in rounds)),
            "native_rounds": sum(1 for r in rounds if r.get("native")),
            # The score: prompt 1 compiles the graphs, so it is left out.
            "mean_output_tokens_per_second_excl_first": _mean([r["output_tokens_per_second"] for r in results[1:]]),
            "mean_accept_excl_first": _mean([a for r in results[1:] for a in r["accepts"]]),
        },
    }
    if args.reference is not None and args.reference.exists():
        ref = {e["prompt_sha256"]: e for e in json.loads(args.reference.read_text())["examples"]}
        same = [r["generated_text"] == ref[r["prompt_sha256"]]["generated_text"] for r in results
                if r["prompt_sha256"] in ref]
        record["aggregate"]["matching_texts_vs_reference"] = f"{sum(same)}/{len(same)}"
        record["reference"] = str(args.reference)
    if args.max_timed_round_ms:
        record["aggregate"]["timed_rounds_over_limit"] = slow_timed
    args.output.write_text(json.dumps(record, indent=1))
    print(json.dumps(record["aggregate"], indent=1), flush=True)
    if args.max_timed_round_ms and slow_timed:
        print(f"TIMED_COMPILE_FAIL: {len(slow_timed)} timed rounds over {args.max_timed_round_ms} ms: {slow_timed}", flush=True)
        raise SystemExit(3)


def _out_tokens(out, cap):
    """Generated token count (the realistic bench stops at EOS; the legacy one always makes ``cap``)."""
    meta = out.get("meta_info") or {}
    n = meta.get("completion_tokens") or len(out.get("output_ids") or [])
    return int(n) if n else cap


def load_case_list(tokenizer, pairs):
    """``load_cases`` for an explicit ``[(subject, test_index)]`` list: same revision, prompt and token ids."""
    import hashlib

    from datasets import load_dataset
    from mmlu_sglang_vs_vllm_bench import ANSWER_LABELS, MMLU_REVISION, build_prompt

    cases = []
    for subject, index in pairs:
        row = load_dataset("cais/mmlu", subject, split="test", revision=MMLU_REVISION)[int(index)]
        prompt = build_prompt(row["question"], row["choices"])
        cases.append({
            "subject": subject,
            "test_index": int(index),
            "answer": ANSWER_LABELS[row["answer"]],
            "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
            "input_ids": tokenizer.encode(prompt, add_special_tokens=True),
        })
    return cases


def _mean(values):
    return statistics.mean(values) if values else None


def _rounds(path: Path) -> list:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


if __name__ == "__main__":
    main()
