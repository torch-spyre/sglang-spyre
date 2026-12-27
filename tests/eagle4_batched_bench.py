"""Batched EAGLE-4 serve bench on Spyre: B concurrent requests through ``sgl.Engine`` (EAGLE_HARNESS on the
sglang-spyre plugin), Qwen3.8-27B TP4 + EAGLE-Corp/Qwen3.8-27B-EAGLE4 (iter 03, throughput_architect).

The pinned MMLU items of ``mmlu_sglang_vs_vllm_bench.py`` (request ``i`` takes item ``i % cases``), greedy,
``ignore_eos``, ``--max-new-tokens`` each. Per batch size ``B`` in ``--batch-sizes``:

1. one warmup wave of B concurrent requests (the B-row verify / draft / decode shapes compile here);
2. ``--waves`` timed waves: B requests submitted together through ``Engine.async_generate`` (one asyncio task per
   request, so each request has its own latency), the scheduler holding all B in its running batch
   (``max_running_requests`` = the largest B).

Reported per B: aggregate tok/s (``B * new / wave wall``), per-user tok/s (mean of ``new / latency_i``), the rounds
the worker logged for the timed waves (``SPYRE_EAGLE_ROUND_LOG``: batch size of each round = ``len(seq_len)``,
round ms, phases, accept per request), and per request whether its text equals the ``--reference`` record's text
for the same item (a B = 1 run of the same stack, e.g. ``NOSPEC=1`` of ``run_eagle4_tp4.sh`` with the same
``--max-new-tokens``). ``--no-spec`` runs the same waves spec-free (the batched decode baseline).

    python tests/eagle4_batched_bench.py --tp-size 4 --batch-sizes 1,4,8 --output results/eagle-tp4-b.json \\
        --reference results/eagle-tp4-eat03-nospec.json
"""

from __future__ import annotations

import argparse
import asyncio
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


def _rounds(path: Path) -> list:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def _compare(out, ref_row) -> dict:
    """Request vs the B=1 reference row: token ids when both records have them (the reference may be longer:
    prefix match), else the text. ``first_divergence``: the first differing token position (None: none)."""
    ids, ref_ids = out.get("output_ids"), ref_row.get("output_ids")
    if ids and ref_ids:
        n = min(len(ids), len(ref_ids))
        div = next((i for i in range(n) if ids[i] != ref_ids[i]), None)
        return dict(matches_reference=div is None, first_divergence=div)
    text, ref_text = out["text"], ref_row["generated_text"]
    return dict(matches_reference=ref_text.startswith(text), first_divergence=None)


def _median(values):
    return statistics.median(values) if values else None


async def _wave(engine, cases, b, new_tokens, logprobs):
    sampling = dict(temperature=0.0, ignore_eos=True, max_new_tokens=new_tokens)
    extra = dict(return_logprob=True, top_logprobs_num=2) if logprobs else {}

    async def one(i):
        case = cases[i % len(cases)]
        t0 = time.perf_counter()
        out = await engine.async_generate(input_ids=case["input_ids"], sampling_params=sampling, **extra)
        return i, case, out, time.perf_counter() - t0

    t0 = time.perf_counter()
    done = await asyncio.gather(*(one(i) for i in range(b)))
    return time.perf_counter() - t0, done


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", default=TARGET)
    p.add_argument("--draft", default=DRAFT)
    p.add_argument("--tp-size", type=int, default=4)
    p.add_argument("--batch-sizes", default="1,4,8", help="comma list; the engine admits max(B) requests")
    p.add_argument("--max-new-tokens", type=int, default=128)
    p.add_argument("--waves", type=int, default=2, help="timed waves per batch size (after one warmup wave)")
    p.add_argument("--context-length", type=int, default=2048)
    p.add_argument("--cases", type=int, default=5)
    p.add_argument("--steps", type=int, default=12)
    p.add_argument("--topk", type=int, default=4)
    p.add_argument("--draft-tokens", type=int, default=16)
    p.add_argument("--harness-config", default='{"mode": "serve"}')
    p.add_argument("--no-spec", action="store_true")
    p.add_argument("--logprobs", action="store_true")
    p.add_argument("--bench", default="mmlu", choices=["mmlu", "realistic", "realistic16"],
                   help="realistic / realistic16: tests/data/realistic_cases.json / realistic16_cases.json (HumanEval + "
                        "SPEED-Bench, chat-templated); waves rotate through every item, every rotation warmed first")
    p.add_argument("--reference", type=Path, help="B=1 record (same stack, same --max-new-tokens) to compare texts")
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    sizes = [int(x) for x in args.batch_sizes.split(",") if x.strip()]
    max_b = max(sizes)

    for k, v in dict(TORCH_DEVICE_BACKEND_AUTOLOAD="0", RANK="0", WORLD_SIZE="1", LOCAL_RANK="0",
                     LOCAL_WORLD_SIZE="1", SGLANG_FORCE_DEVICE_SPYRE="1").items():
        os.environ.setdefault(k, v)
    round_log = args.output.with_suffix(".rounds.jsonl")
    if round_log.exists():
        round_log.unlink()
    os.environ["SPYRE_EAGLE_ROUND_LOG"] = str(round_log.resolve())

    from mmlu_sglang_vs_vllm_bench import load_cases
    from transformers import AutoTokenizer

    import sglang as sgl

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    if args.bench in ("realistic", "realistic16"):
        name = "realistic16_cases.json" if args.bench == "realistic16" else "realistic_cases.json"
        cases = json.loads((Path(__file__).parent / "data" / name).read_text())[: args.cases]
    else:
        cases = load_cases(tokenizer)[: args.cases]
    # KV for max_b requests at the full context, plus the verify/draft span of each.
    engine_args = dict(
        model_path=args.model, device="cpu", attention_backend="spyre_paged", dtype="float16", page_size=128,
        context_length=args.context_length, max_total_tokens=(max_b + 1) * args.context_length,
        max_running_requests=max_b, chunked_prefill_size=512, disable_radix_cache=True, disable_cuda_graph=True,
        tp_size=args.tp_size, log_level="warning",
    )
    if not args.no_spec:
        engine_args.update(
            speculative_algorithm="EAGLE_HARNESS", speculative_draft_model_path=args.draft,
            speculative_draft_attention_backend="spyre_paged", speculative_num_steps=args.steps,
            speculative_eagle_topk=args.topk, speculative_num_draft_tokens=args.draft_tokens,
            speculative_algorithm_config=args.harness_config,
        )
    ref = None
    if args.reference is not None and args.reference.exists():
        ref = {e["prompt_sha256"]: e for e in json.loads(args.reference.read_text())["examples"]}
    t_start = time.perf_counter()
    engine = sgl.Engine(**engine_args)
    startup = time.perf_counter() - t_start
    loop = asyncio.new_event_loop()
    per_b = []
    try:
        for b in sizes:
            # realistic benches: wave w starts at item w*b (dflash_forest_bench's rotation), so the waves cover every
            # item; every distinct rotation is warmed first (its prompts sit at other batch indices: other shapes)
            rotate = args.bench != "mmlu" and b < len(cases)
            n_waves = max(args.waves, -(-len(cases) // b)) if rotate else args.waves
            offsets = [(w * b) % len(cases) if rotate else 0 for w in range(n_waves)]
            warm_wall = 0.0
            for k in (sorted(set(offsets)) if rotate else [0]):
                ww, _ = loop.run_until_complete(_wave(engine, cases[k:] + cases[:k], b, args.max_new_tokens,
                                                      args.logprobs))
                warm_wall += ww
            mark = len(_rounds(round_log))
            waves = []
            for w in range(n_waves):
                k = offsets[w]
                from _loadmax import LoadMax

                _lm = LoadMax().start()
                wall, done = loop.run_until_complete(_wave(engine, cases[k:] + cases[:k], b, args.max_new_tokens,
                                                           args.logprobs))
                _wave_load_max = _lm.stop()
                reqs = []
                for i, case, out, lat in done:
                    text = out["text"]
                    row = dict(req=i, subject=case["subject"], latency_s=lat, tok_s=args.max_new_tokens / lat,
                               text=text, output_ids=out.get("output_ids"))
                    if args.logprobs:
                        row["meta_info_logprobs"] = out.get("meta_info", {}).get("output_top_logprobs")
                    if ref is not None and case["prompt_sha256"] in ref:
                        row.update(_compare(out, ref[case["prompt_sha256"]]))
                    reqs.append(row)
                waves.append(dict(wall_s=wall, aggregate_tok_s=b * args.max_new_tokens / wall,
                                  per_user_tok_s=statistics.mean(r["tok_s"] for r in reqs), requests=reqs, load_max=_wave_load_max))
            rounds = _rounds(round_log)[mark:]
            spec = [r for r in rounds if not r.get("native")]
            bs_hist = collections.Counter(len(r.get("seq_len") or []) for r in rounds)
            full = [r for r in spec if len(r.get("seq_len") or []) == b]
            entry = dict(
                batch_size=b, warmup_wall_s=warm_wall,
                aggregate_tok_s=statistics.mean(w["aggregate_tok_s"] for w in waves),
                per_user_tok_s=statistics.mean(w["per_user_tok_s"] for w in waves),
                waves=waves, rounds=len(rounds), native_rounds=len(rounds) - len(spec),
                round_batch_sizes=dict(bs_hist),
                # rounds that held all B requests: the steady batched round
                full_rounds=len(full),
                full_round_ms_median=_median([r["ms"] for r in full]),
                full_round_phases_median={k: _median([r["phases"][k] for r in full if "phases" in r and k in r["phases"]])
                                          for k in ("draft", "verify", "extend")},
                full_round_tokens_mean=statistics.mean(sum(r["accept"]) for r in full) if full else None,
                widths=dict(collections.Counter(r["width"] for r in rounds)),
                matching_texts=(f"{sum(bool(r.get('matches_reference')) for w in waves for r in w['requests'])}/"
                                f"{sum(1 for w in waves for r in w['requests'] if 'matches_reference' in r)}"
                                if ref is not None else None),
            )
            per_b.append(entry)
            print(f"[batched] B={b}: aggregate {entry['aggregate_tok_s']:.2f} tok/s, per-user "
                  f"{entry['per_user_tok_s']:.2f} tok/s, full rounds {entry['full_rounds']} median "
                  f"{entry['full_round_ms_median']} ms {entry['full_round_phases_median']} tokens/round "
                  f"{entry['full_round_tokens_mean']} widths {entry['widths']} native {entry['native_rounds']} "
                  f"bs {entry['round_batch_sizes']} match {entry['matching_texts']}", flush=True)
    finally:
        engine.shutdown()
        loop.close()
    record = dict(
        model=args.model, draft=None if args.no_spec else args.draft, tp_size=args.tp_size,
        max_new_tokens=args.max_new_tokens, engine_args=engine_args, startup_seconds=startup,
        spyre_env={k: v for k, v in sorted(os.environ.items())
                   if k.startswith(("SPYRE_", "EAGLE_")) and k != "SPYRE_EAGLE_ROUND_LOG"},
        reference=str(args.reference) if args.reference else None, batch_sizes=per_b,
    )
    args.output.write_text(json.dumps(record, indent=1))
    print(json.dumps([{k: e[k] for k in ("batch_size", "aggregate_tok_s", "per_user_tok_s", "full_round_ms_median",
                                          "matching_texts")} for e in per_b], indent=1), flush=True)


if __name__ == "__main__":
    main()
