"""spyre-inference reference: Qwen3-8B + UIUC-SSAIL/Qwen3-8B-XPress-b16 with the speculative_decoding.md recipe
(TP1, fp16, max_model_len 512, max_num_seqs 1, max_num_batched_tokens 64, compile_sizes [1, 16, 64],
SPYRE_ATTN_QUERY_BUCKETS=1,16,64, no prefix caching, num_speculative_tokens 15, xpress_topc 128), offline vllm.LLM
as upstream's tests/e2e/test_xpress_v2.py. Greedy, ignore_eos, bs1 (one request at a time).
Per case: t1 = generate(max_tokens=1) (prefill + first token), tN = generate(max_tokens=NEW); decode tok/s =
(NEW - 1) / (tN - t1). Warmup: every case once at max_tokens=NEW before timing (compile is not counted).
Usage: python si_xpress_bench.py CASES_JSON OUT_JSON [--no-spec] [--new 128]
"""
import argparse
import json
import time

TARGET, TREV = "Qwen/Qwen3-8B", "b968826d9c46dd6066d109eabc6255188de91218"
DRAFT, DREV = "UIUC-SSAIL/Qwen3-8B-XPress-b16", "f098ab5bbe4fce37c4a1093266bcd8ad15df5cb5"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cases")
    ap.add_argument("out")
    ap.add_argument("--no-spec", action="store_true")
    ap.add_argument("--new", type=int, default=128)
    ap.add_argument("--tp", type=int, default=1)
    ap.add_argument("--profile", default=None, help="torch profile (CPU + PrivateUse1) of one timed generate into DIR")
    a = ap.parse_args()
    import torch  # noqa: F401  (autoloads torch_spyre)
    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt

    spec = None if a.no_spec else dict(method="dflash", model=DRAFT, revision=DREV, num_speculative_tokens=15,
                                       xpress_topc=128)
    llm = LLM(model=TARGET, revision=TREV, tokenizer_revision=TREV, dtype="float16", tensor_parallel_size=a.tp,
              max_model_len=512, max_num_seqs=1, max_num_batched_tokens=64, enable_prefix_caching=False,
              compilation_config={"compile_sizes": [1, 16, 64]}, speculative_config=spec, disable_log_stats=False,
              **({"profiler_config": {"profiler": "torch", "torch_profiler_dir": a.profile,
                                      "torch_profiler_activities": ["CPU", "PrivateUse1"],
                                      "torch_profiler_with_stack": False, "torch_profiler_use_gzip": False}}
                 if a.profile else {}))
    cases = json.load(open(a.cases))

    def gen(ids, n):
        p = SamplingParams(temperature=0.0, max_tokens=n, ignore_eos=True)
        t = time.perf_counter()
        r = llm.generate([TokensPrompt(prompt_token_ids=ids)], [p], use_tqdm=False)[0]
        return time.perf_counter() - t, list(r.outputs[0].token_ids)

    def metrics():
        m = {x.name: getattr(x, "value", None) for x in llm.get_metrics()}
        return m.get("vllm:spec_decode_num_draft_tokens"), m.get("vllm:spec_decode_num_accepted_tokens"), \
            m.get("vllm:spec_decode_num_drafts")

    for c in cases:  # warmup: every shape this run uses
        gen(c["input_ids"], a.new)
        gen(c["input_ids"], 1)
    if a.profile:  # one profiled generate of the first case, after the warmup, then stop (no timing rows)
        llm.start_profile()
        gen(cases[0]["input_ids"], a.new)
        llm.stop_profile()
        print("PROFILED", a.profile, flush=True)
        llm.llm_engine.engine_core.shutdown()
        return
    rows = []
    for c in cases:
        t1, _ = gen(c["input_ids"], 1)
        d0 = metrics()
        tn, out = gen(c["input_ids"], a.new)
        d1 = metrics()
        row = dict(subject=c["subject"], prompt_len=len(c["input_ids"]), t1=t1, tn=tn,
                   decode_tps=(len(out) - 1) / (tn - t1), e2e_tps=len(out) / tn, output_ids=out)
        if d0[0] is not None and d1[0] is not None:
            drafts = (d1[2] or 0) - (d0[2] or 0)
            acc = (d1[1] or 0) - (d0[1] or 0)
            row.update(drafted=(d1[0] or 0) - (d0[0] or 0), accepted=acc, rounds=drafts,
                       accept_len=(1 + acc / drafts) if drafts else None)
        rows.append(row)
        print(json.dumps({k: v for k, v in row.items() if k != "output_ids"}), flush=True)
    tps = [r["decode_tps"] for r in rows]
    summary = dict(stack="spyre-inference", spec=not a.no_spec, tp=a.tp, new=a.new, cases=len(rows),
                   mean_decode_tps=sum(tps) / len(tps), total_decode_tps=sum(a.new - 1 for _ in rows) /
                   sum(r["tn"] - r["t1"] for r in rows))
    acc = [r for r in rows if r.get("rounds")]
    if acc:
        summary["accept_len"] = 1 + sum(r["accepted"] for r in acc) / sum(r["rounds"] for r in acc)
    json.dump(dict(summary=summary, rows=rows), open(a.out, "w"))
    print("SUMMARY", json.dumps(summary), flush=True)
    llm.llm_engine.engine_core.shutdown()


if __name__ == "__main__":
    main()
