"""E4 bench: the STF bs16 forest (``SPYRE_DFLASH=1 SPYRE_DFLASH_FOREST=1``, sglang_spyre_backend.dflash_forest) on
Spyre. Qwen3.8-27B TP4 + z-lab/Qwen3.8-27B-DFlash2, B concurrent greedy requests through ``sgl.Engine``.

This is eagle4_batched_bench.py's protocol with the DFLASH engine arguments. The pinned MMLU items are used
(request ``i`` takes item ``i % cases``), with ``ignore_eos``. Per batch size B: one warmup wave (every B-row
shape compiles there), then ``--waves`` timed waves. Reported per B:
- aggregate tok/s (``B * new / wave wall``) and per-user tok/s;
- from the round log (``SPYRE_EAGLE_ROUND_LOG``), for the rounds that held all B requests: the median round /
  draft / verify ms, the forest's split-draft parts (body / head / tree ms) and committed tokens per request-round;
- per request, whether its output ids equal the ``--reference`` record (a B = 1 spec-free run of the same stack
  with ``--max-new-tokens`` at least as long) and where it first diverges.

``--no-spec`` runs the same waves spec-free (the batched decode baseline of the same stack).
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

from eagle4_batched_bench import _compare, _median, _rounds, _wave  # noqa: E402

TARGET = "Qwen/Qwen3.8-27B"
DRAFT = "z-lab/Qwen3.8-27B-DFlash2"


def _load1():
    try:
        return float(open("/proc/loadavg").read().split()[0])
    except OSError:
        return None


async def _refill(engine, cases, b, n, new_tokens):
    """``n`` requests (item ``i % cases``), at most ``b`` in flight: each finished request is replaced at once."""
    sampling = dict(temperature=0.0, ignore_eos=True, max_new_tokens=new_tokens)
    sem = asyncio.Semaphore(b)

    async def one(i):
        async with sem:
            case = cases[i % len(cases)]
            t0 = time.perf_counter()
            out = await engine.async_generate(input_ids=case["input_ids"], sampling_params=sampling)
            return i, case, out, time.perf_counter() - t0

    t0 = time.perf_counter()
    done = await asyncio.gather(*(one(i) for i in range(n)))
    return time.perf_counter() - t0, done


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", default=TARGET)
    p.add_argument("--draft", default=DRAFT)
    p.add_argument("--tp-size", type=int, default=4)
    p.add_argument("--batch-sizes", default="1,16")
    p.add_argument("--max-new-tokens", type=int, default=128)
    p.add_argument("--waves", type=int, default=2)
    p.add_argument("--context-length", type=int, default=2048)
    p.add_argument("--cases", type=int, default=5)
    p.add_argument("--draft-tokens", type=int, default=8, help="the block = the tree's nodes (8)")
    p.add_argument("--no-spec", action="store_true")
    p.add_argument("--all-cases", type=int, default=1, help="1: timed waves rotate through every item (default)")
    p.add_argument("--slow-round-ms", type=float, default=5000.0, help="rounds above this: compile / re-check rounds")
    p.add_argument("--warmup-waves", type=int, default=2, help="warm-up waves at B >= cases (default 2)")
    p.add_argument("--kv-mult", type=float, default=1.0,
                   help="max_total_tokens = (max B + 1) x context x this (default 1; KV_MULT=2 faulted forest NOSPEC on the card)")
    p.add_argument("--refill", type=int, default=0,
                   help="after the waves: N requests kept B in flight (a finished request is replaced at once), "
                        "aggregate tok/s = N x new / wall: serving throughput without the per-wave drain tail")
    p.add_argument("--logprobs", action="store_true")
    p.add_argument("--logprobs-pass", action="store_true",
                   help="after the timed waves of each B, the same waves once more with top-2 logprobs (untimed): the "
                        "batch_gate reference of a spec-free run (--ref-key logprob_waves), timing stays logprob-free")
    p.add_argument("--bench", default="mmlu", choices=["mmlu", "realistic", "realistic16"],
                   help="realistic: tests/data/realistic_cases.json (HumanEval 0-4 + 5 SPEED-Bench first turns, chat-templated; batch_scaler SPAB K1). Sampling stays ignore_eos: the realistic spec-free reference makes 128 tokens on all 10")
    p.add_argument("--reference", type=Path)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    sizes = [int(x) for x in args.batch_sizes.split(",") if x.strip()]
    max_b = max(sizes)

    for k, v in dict(TORCH_DEVICE_BACKEND_AUTOLOAD="0", RANK="0", WORLD_SIZE="1", LOCAL_RANK="0",
                     LOCAL_WORLD_SIZE="1", SGLANG_FORCE_DEVICE_SPYRE="1").items():
        os.environ.setdefault(k, v)
    if not args.no_spec:
        os.environ["SPYRE_DFLASH"] = "1"
        os.environ["SPYRE_DFLASH_FOREST"] = "1"
    # Self-test re-checks never run inside a timed wave: the workers read this flag file at every round start and
    # freeze spyre_selftest's re-checks on every rank together while it exists (dflash_forest._sync_selftest_freeze).
    freeze_file = args.output.with_suffix(".selftest_freeze").resolve()
    os.environ["SPYRE_GRAPH_SELFTEST_FREEZE_FILE"] = str(freeze_file)
    if freeze_file.exists():
        freeze_file.unlink()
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
    engine_args = dict(
        model_path=args.model, device="cpu", attention_backend="spyre_paged", dtype="float16", page_size=128,
        # KV budget: sglang charges every running request a shared-pool Mamba (GDN) state slot in token equivalents,
        # and the DFLASH verify's per-step GDN scratch makes it larger than spec-free's. At (B+1) x context only 14 of
        # 16 forest requests were admitted (e4d_b16_r48: the last two joined ~26 rounds late, when others finished).
        context_length=args.context_length,
        max_total_tokens=int((max_b + 1) * args.context_length * args.kv_mult),
        max_running_requests=max_b, chunked_prefill_size=512, disable_radix_cache=True, disable_cuda_graph=True,
        disable_overlap_schedule=True, tp_size=args.tp_size, log_level="warning",
    )
    if not args.no_spec:
        engine_args.update(speculative_algorithm="DFLASH", speculative_draft_model_path=args.draft,
                           speculative_draft_attention_backend="spyre_paged",
                           speculative_num_draft_tokens=args.draft_tokens)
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
            # Every timed wave starts at a new item (wave w: items w*b, w*b+1, ...) when B < cases, so the waves cover
            # every item at least once: otherwise B=1 measures item 0 only (abstract_algebra, the hardest item for the
            # drafter), not the 5-item mean that the bs1 bench (E1/E2) reports. At B >= cases every wave already holds
            # every item: no rotation (the request order, hence the shapes, then equal the warm-up's and the
            # spec-free bench's). Each distinct rotation is warmed up first: a rotation changes which prompt (and so
            # which prefix lengths / attention shapes) sits at each batch index, and an un-warmed rotation compiled
            # for 390 s inside e4d_b16_r48's second timed wave.
            rotate = bool(args.all_cases) and b < len(cases)
            n_waves = max(args.waves, -(-len(cases) // b)) if rotate else args.waves
            offsets = [(w * b) % len(cases) if rotate else 0 for w in range(n_waves)]
            warm_wall = 0.0
            # B >= cases: two warm-up waves. The first wave's admission differs (e4d_b16_fix: 14 of 16 first, the
            # rest later; the next wave admitted all 16), so its batch-size sequence, and the shapes it compiles,
            # differ from the timed waves'.
            warm_offsets = sorted(set(offsets)) if rotate else [0] * args.warmup_waves
            for k in warm_offsets:
                ww, _ = loop.run_until_complete(_wave(engine, cases[k:] + cases[:k], b, args.max_new_tokens,
                                                      args.logprobs))
                warm_wall += ww
            mark = len(_rounds(round_log))
            freeze_file.touch()  # timed waves: no re-checks (warm-up and first-call checks already ran)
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
                    ids = out.get("output_ids")
                    row = dict(req=i, subject=case["subject"], latency_s=lat, tok_s=args.max_new_tokens / lat,
                               text=out["text"], output_ids=ids)
                    if args.logprobs:
                        row["meta_info_logprobs"] = out.get("meta_info", {}).get("output_top_logprobs")
                    if ref is not None and case["prompt_sha256"] in ref:
                        row.update(_compare(out, ref[case["prompt_sha256"]]))
                    reqs.append(row)
                waves.append(dict(wall_s=wall, aggregate_tok_s=b * args.max_new_tokens / wall,
                                  per_user_tok_s=statistics.mean(r["tok_s"] for r in reqs), requests=reqs, load_max=_wave_load_max,
                                  load_end=_load1()))
            rows = _rounds(round_log)[mark:]  # the timed waves' rounds only (before any refill rounds)
            refill = None
            if args.refill and b > 1:
                # a refill warm-up first: single-request prefills and joins mid-decode give shapes the waves never
                # make (e4d_b16_fix's refill compiled for 470-970 s inside the timed run)
                if freeze_file.exists():
                    freeze_file.unlink()
                loop.run_until_complete(_refill(engine, cases, b, max(2 * b, args.refill // 2), args.max_new_tokens))
                freeze_file.touch()
                rmark = len(_rounds(round_log))
                rwall, rdone = loop.run_until_complete(_refill(engine, cases, b, args.refill, args.max_new_tokens))
                rrows = [r for r in _rounds(round_log)[rmark:] if r.get("algorithm") == "DFLASH"]
                rnear = [r for r in rrows if len(r.get("accept") or []) >= max(1, b - 2) and r["ms"] <= args.slow_round_ms]
                refill = dict(requests=args.refill, wall_s=round(rwall, 1),
                              aggregate_tok_s=round(args.refill * args.max_new_tokens / rwall, 2),
                              slow_rounds=sum(1 for r in rrows if r["ms"] > args.slow_round_ms),
                              near_full_rounds=len(rnear),
                              near_full_tok_s=(round(1e3 * sum(sum(r["accept"]) for r in rnear)
                                                     / sum(r["ms"] for r in rnear), 2) if rnear else None),
                              matching_ids=f"{sum(bool(_compare(o, ref[c['prompt_sha256']]).get('matches_reference')) for _, c, o, _ in rdone if ref and c['prompt_sha256'] in ref)}/{len(rdone)}",
                              outputs=[dict(subject=c.get("subject"), output_ids=o.get("output_ids"),
                                            tok_s=round(args.max_new_tokens / dt, 3)) for _, c, o, dt in rdone])
            if freeze_file.exists():
                freeze_file.unlink()  # the next batch size's warm-up re-checks again
            rounds = [r for r in rows if r.get("algorithm") == "DFLASH"]
            parts = [r for r in rows if r.get("forest")]
            full = [r for r in rounds if len(r.get("accept") or []) == b]
            near = [r for r in rounds if len(r.get("accept") or []) >= max(1, b - 2) and r["ms"] <= args.slow_round_ms]
            slow = [r for r in rounds if r["ms"] > args.slow_round_ms]
            tail = [r for r in rounds if len(r.get("accept") or []) <= max(1, b // 2) and r["ms"] <= args.slow_round_ms]
            wall_total = sum(w["wall_s"] for w in waves)
            breakdown = dict(
                wall_s=round(wall_total, 1),
                decode_rounds_s=round(sum(r["ms"] for r in rounds) / 1e3, 1),
                slow_rounds=len(slow), slow_rounds_s=round(sum(r["ms"] for r in slow) / 1e3, 1),
                tail_rounds=len(tail), tail_rounds_s=round(sum(r["ms"] for r in tail) / 1e3, 1),
                near_full_rounds=len(near), near_full_s=round(sum(r["ms"] for r in near) / 1e3, 1),
                near_full_tok_s=(round(1e3 * sum(sum(r["accept"]) for r in near) / sum(r["ms"] for r in near), 2)
                                 if near else None),
            )
            breakdown["outside_decode_s"] = round(breakdown["wall_s"] - breakdown["decode_rounds_s"], 1)
            fparts = [r for r in parts if r.get("bs") == b]
            entry = dict(
                batch_size=b, warmup_wall_s=warm_wall, wall_breakdown=breakdown, refill=refill,
                aggregate_tok_s=statistics.mean(w["aggregate_tok_s"] for w in waves),
                per_user_tok_s=statistics.mean(w["per_user_tok_s"] for w in waves),
                waves=waves, rounds=len(rounds),
                round_batch_sizes=dict(collections.Counter(len(r.get("accept") or []) for r in rounds)),
                full_rounds=len(full),
                full_round_ms_median=_median([r["ms"] for r in full]),
                full_draft_ms_median=_median([r["draft_ms"] for r in full if "draft_ms" in r]),
                full_verify_commit_ms_median=_median([r["verify_commit_ms"] for r in full if "verify_commit_ms" in r]),
                split_draft_ms_median={k: _median([r[k] for r in fparts if k in r])
                                       for k in ("body_ms", "head_ms", "tree_ms")},
                committed_per_request_round=(statistics.mean(x for r in full for x in r["accept"]) if full else None),
                matching_ids=(f"{sum(bool(r.get('matches_reference')) for w in waves for r in w['requests'])}/"
                              f"{sum(1 for w in waves for r in w['requests'] if 'matches_reference' in r)}"
                              if ref is not None else None),
                first_divergences=sorted({r.get("first_divergence") for w in waves for r in w["requests"]
                                          if r.get("first_divergence") is not None}),
            )
            if args.logprobs_pass:
                lp_waves = []
                for w in range(n_waves):
                    k = offsets[w]
                    _, done = loop.run_until_complete(_wave(engine, cases[k:] + cases[:k], b, args.max_new_tokens, True))
                    lp_waves.append(dict(requests=[dict(req=i, subject=case["subject"], output_ids=out.get("output_ids"),
                                                        meta_info_logprobs=out.get("meta_info", {}).get("output_top_logprobs"))
                                                   for i, case, out, _ in done]))
                entry["logprob_waves"] = lp_waves
            per_b.append(entry)
            print(f"[forest] B={b}: aggregate {entry['aggregate_tok_s']:.2f} tok/s, per-user "
                  f"{entry['per_user_tok_s']:.2f} tok/s, full rounds {entry['full_rounds']} median "
                  f"{entry['full_round_ms_median']} ms (draft {entry['full_draft_ms_median']}, verify+commit "
                  f"{entry['full_verify_commit_ms_median']}, split {entry['split_draft_ms_median']}), committed/req-round "
                  f"{entry['committed_per_request_round']} bs {entry['round_batch_sizes']} match {entry['matching_ids']} "
                  f"div {entry['first_divergences']} breakdown {breakdown} refill {refill}", flush=True)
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
                                          "committed_per_request_round", "matching_ids")} for e in per_b], indent=1),
          flush=True)


if __name__ == "__main__":
    main()
