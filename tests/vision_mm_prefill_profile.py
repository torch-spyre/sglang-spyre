"""Profile one long multimodal prefill on Spyre (the mm serve recipe's shape: ~8k text tokens + one
2048x2048 image), SGLang engine at the serve config. Request 1 warms every chunk shape; request 2's
extend forwards are profiled (SPYRE_TORCH_PROF=<dir>:<skip>:<count>, SPYRE_TORCH_PROF_MODE=extend).

usage: python vision_mm_prefill_profile.py <model> <ref json for the chat prompt> <out dir>
env:   E2E_TP (2), MM_TEXT_TOKENS (8192), MMPROF_PORT (30000; distinct per concurrent job),
       MMPROF_FRESH_IMAGES=1 (a new image per request)
"""

import json
import os
import random
import sys
import time

TP = int(os.environ.get("E2E_TP", "2"))
for k, v in dict(TORCH_DEVICE_BACKEND_AUTOLOAD="0", RANK="0", WORLD_SIZE="1", LOCAL_RANK="0", LOCAL_WORLD_SIZE="1",
                 SGLANG_FORCE_DEVICE_SPYRE="1", SGLANG_SPYRE_VISION="1").items():
    os.environ.setdefault(k, v)

import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402


def main():
    sys.path.insert(0, os.path.dirname(__file__))
    from sglang_vision_e2e import _allow_spyre_gemma4_backends

    import sglang as sgl

    _allow_spyre_gemma4_backends()
    model, ref_path, out = sys.argv[1], sys.argv[2], sys.argv[3]
    os.makedirs(out, exist_ok=True)
    n_text = int(os.environ.get("MM_TEXT_TOKENS", "8192"))
    if os.environ.get("PROF_COUNT", "17") != "0":
        os.environ["SPYRE_TORCH_PROF"] = f"{out}:{os.environ.get('PROF_SKIP', '17')}:{os.environ.get('PROF_COUNT', '17')}"
        os.environ.setdefault("SPYRE_TORCH_PROF_MODE", "extend")
    engine = sgl.Engine(
        model_path=model, device="cpu", attention_backend="spyre_paged", dtype="float16", page_size=128,
        context_length=32768, max_total_tokens=65536, max_running_requests=4, chunked_prefill_size=512,
        disable_radix_cache=True, disable_cuda_graph=True, tp_size=TP, log_level=os.environ.get("MMPROF_LOGLEVEL", "warning"),
        # two engines started together on one pod pick the same default ports and their TP groups cross-connect
        port=int(os.environ.get("MMPROF_PORT", "30000")),
    )
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model)
    rng = random.Random(0)
    filler = tok.decode([rng.randrange(1000, min(200000, len(tok) - 1)) for _ in range(n_text)])
    prompt = json.load(open(ref_path))["prompt"].replace("Describe this image in one sentence.", filler)
    img = os.path.join(out, "random_2048.png")
    Image.fromarray(np.random.RandomState(0).randint(0, 255, (2048, 2048, 3), dtype=np.uint8)).save(img)
    res = []
    import subprocess

    spy = None
    for rep in range(int(os.environ.get("MMPROF_REPS", "2"))):
        if os.environ.get("MMPROF_FRESH_IMAGES") == "1" and rep:
            # a new image per request, as in the random-mm serve recipe (the same image hits SGLang's mm cache
            # and skips the vision tower)
            img = os.path.join(out, f"random_2048_{rep}.png")
            Image.fromarray(np.random.RandomState(rep).randint(0, 255, (2048, 2048, 3), dtype=np.uint8)).save(img)
        if rep == 1 and os.environ.get("MMPROF_PYSPY"):
            # sample the TP0 scheduler for the whole warm request (where the non-forward time goes)
            pid = subprocess.run(["pgrep", "-f", "sglang::scheduler_TP0"], capture_output=True, text=True).stdout.split()
            pid = [p for p in pid if os.getpgid(int(p)) == os.getpgid(0)] or pid
            spy = subprocess.Popen([os.environ["MMPROF_PYSPY"], "record", "-p", pid[0], "-d", "60", "-r", "50",
                                    "-f", "raw", "-o", os.path.join(out, "pyspy_tp0.txt")])
        t0 = time.time()
        n = int(os.environ.get("MMPROF_BATCH", "1"))
        new = int(os.environ.get("MMPROF_NEW", "8"))
        sp = {"max_new_tokens": new, "temperature": 0.0, "ignore_eos": True}
        if n == 1:
            o = engine.generate(prompt=prompt, image_data=[img], sampling_params=sp)
        else:  # n concurrent requests: the decode steps run at batch n
            o = engine.generate(prompt=[prompt] * n, image_data=[[img]] * n, sampling_params=sp)[0]
        res.append(dict(rep=rep, seconds=time.time() - t0, prompt_tokens=o["meta_info"]["prompt_tokens"], batch=n))
        print("MMPROF", json.dumps(res[-1]), flush=True)
    if spy is not None:
        spy.wait()
    engine.shutdown()
    print("MMPROF_DONE", json.dumps(res))


if __name__ == "__main__":
    main()
