"""SGLang + Spyre Gemma-4 image-conditioned generation vs the HF fp32 references.

Greedy, same chat-templated prompt as hf_vision_reference.py, one image per request. For each
image: SGLang text, first-STEPS top-1 agreement and logprob match against the HF "causal"
reference (upstream Spyre semantics) and the HF default "bidir" reference.

usage: python sglang_vision_e2e.py <model> <ref_dir> <out.json> <img> [<img> ...]
env:   E2E_TP (default 2), E2E_CTX (4096), E2E_MAX_NEW (48), E2E_STEPS (16),
       E2E_RADIX (0: --disable-radix-cache, as before; 1: prefix cache on, rep 1 then repeats rep 0)
"""

import json
import os
import sys
import time

TP = int(os.environ.get("E2E_TP", "2"))
for k, v in dict(
    TORCH_DEVICE_BACKEND_AUTOLOAD="0", RANK="0", WORLD_SIZE="1", LOCAL_RANK="0", LOCAL_WORLD_SIZE="1",
    SGLANG_FORCE_DEVICE_SPYRE="1", SGLANG_SPYRE_VISION="1",
).items():
    os.environ.setdefault(k, v)

import sglang as sgl  # noqa: E402


def _allow_spyre_gemma4_backends():
    """In-process stand-in for sglang_oot_patches/apply.py's model_hook patch, which the shared
    0.5.23 checkout does not carry yet (only the integrator changes sgl-venv)."""
    import inspect
    import re

    from sglang.srt.arg_groups import model_hook, pipeline

    src = inspect.getsource(model_hook.handle_model_specific_adjustments)
    if '"spyre_paged"' in src:
        return
    src2 = re.sub(r'("aiter",\n)(\s*)\)', r'\1            "spyre",\n            "spyre_paged",\n\2)', src, count=1)
    assert src2 != src, "model_hook anchor moved"
    exec(compile(src2, model_hook.__file__, "exec"), model_hook.__dict__)
    pipeline.handle_model_specific_adjustments = model_hook.handle_model_specific_adjustments


def main():
    _allow_spyre_gemma4_backends()

    model, ref_dir, out_path, images = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4:]
    CTX = int(os.environ.get("E2E_CTX", "4096"))
    MAX_NEW = int(os.environ.get("E2E_MAX_NEW", "48"))
    STEPS = int(os.environ.get("E2E_STEPS", "16"))

    t0 = time.time()
    engine = sgl.Engine(
        model_path=model, device="cpu", attention_backend="spyre_paged", dtype="float16", page_size=128,
        context_length=CTX, max_total_tokens=2 * CTX, max_running_requests=1, chunked_prefill_size=512,
        disable_radix_cache=os.environ.get("E2E_RADIX", "0") != "1", disable_cuda_graph=True, tp_size=TP, log_level="warning",
        port=int(os.environ.get("E2E_PORT", "30000")),  # distinct per concurrent engine on one pod
    )
    print(f"engine up {time.time()-t0:.0f}s", flush=True)


    def load_ref(img, mode):
        p = os.path.join(ref_dir, f"{os.path.splitext(os.path.basename(img))[0]}.{mode}.json")
        return json.load(open(p)) if os.path.exists(p) else None


    results = []
    for rep in range(2):  # rep 0 warms the shapes; rep 1 is timed
        for img in images:
            ref = load_ref(img, "causal") or load_ref(img, "bidir")
            t1 = time.time()
            out = engine.generate(
                prompt=ref["prompt"], image_data=[os.path.abspath(img)],
                sampling_params={"max_new_tokens": MAX_NEW, "temperature": 0.0},
                return_logprob=True, top_logprobs_num=10, logprob_start_len=0 if rep == 0 else -1,
            )
            dt = time.time() - t1
            meta = out["meta_info"]
            gen_ids = [t[1] for t in meta["output_token_logprobs"]]
            tops = meta["output_top_logprobs"]
            rec = dict(image=os.path.basename(img), rep=rep, text=out["text"], seconds=dt, cached_tokens=meta.get("cached_tokens"),
                       prompt_tokens=meta.get("prompt_tokens"), ids=gen_ids,
                   prompt_ids=[t[1] for t in meta.get("input_token_logprobs") or []] if rep == 0 else None)
            for mode in ("causal", "bidir"):
                r = load_ref(img, mode)
                if r is None:
                    continue
                n = min(STEPS, len(r["top_logprobs"]), len(gen_ids))
                # Teacher-forced comparison is only valid while the prefixes agree.
                agree = 0
                while agree < n and gen_ids[agree] == r["generated_ids"][agree]:
                    agree += 1
                dlp = []
                for s in range(agree):
                    ref_lp = dict((int(a), b) for a, b in r["top_logprobs"][s])
                    ours = {int(t[1]): t[0] for t in tops[s] if t is not None}
                    tok = r["generated_ids"][s]
                    if tok in ours:
                        dlp.append(abs(ours[tok] - ref_lp[tok]))
                rec[mode] = dict(prefix_agree=agree, of=n, ref_prompt_tokens=len(r["prompt_ids"]),
                                 max_dlogprob=max(dlp) if dlp else None,
                                 mean_dlogprob=sum(dlp) / len(dlp) if dlp else None, ref_text=r["text"])
            results.append(rec)
            print(json.dumps(rec, indent=None)[:1500], flush=True)
    json.dump(results, open(out_path, "w"), indent=1)
    engine.shutdown()
    print("E2E_DONE")


if __name__ == "__main__":
    main()
