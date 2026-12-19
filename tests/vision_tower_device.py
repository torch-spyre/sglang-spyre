"""On-card proof: the ported Gemma-4 vision tower compiled on one Spyre card vs HF fp32 on the host.

Same port as vision_tower_cpu_proof.py, moved to the card (fp16 / DL16), the three vision graphs
compiled per budget (upstream compile_vision_graphs), deterministic CP-SAT. Reports rel error,
cosine, and timing per image; also times a warm encode.

usage: python vision_tower_device.py <snapshot> <card> <img> [<img> ...]
env:   VT_BUDGETS=320 (comma list), VT_EAGER=1 (no torch.compile)
"""

import json
import os
import sys
import time

from sglang_spyre_backend import spyre_compile_guard

os.environ.setdefault("SPYRE_COMPILE_DETERMINISTIC", "1")  # this probe keeps the fixed CP-SAT plans
spyre_compile_guard.set_env_defaults()
import torch  # noqa: E402
import torch_spyre  # noqa: E402,F401

torch_spyre._autoload() if hasattr(torch_spyre, "_autoload") else None
spyre_compile_guard.install()
from PIL import Image  # noqa: E402
from safetensors import safe_open  # noqa: E402
from transformers import AutoConfig, AutoProcessor  # noqa: E402
from transformers.models.gemma4 import modeling_gemma4  # noqa: E402

from sglang_spyre_backend.vision.gemma4_vision import SpyreGemma4VisionEncoder  # noqa: E402

snap, card, images = sys.argv[1], int(sys.argv[2]), sys.argv[3:]
torch.spyre.set_device(card)
cfg = AutoConfig.from_pretrained(snap)
idx = json.load(open(os.path.join(snap, "model.safetensors.index.json")))["weight_map"]
keys = [k for k in idx if k.startswith(("model.vision_tower.", "model.embed_vision."))]
weights = {}
for f in sorted({idx[k] for k in keys}):
    with safe_open(os.path.join(snap, f), "pt") as sf:
        for k in keys:
            if idx[k] == f:
                weights[k] = sf.get_tensor(k)
proc = AutoProcessor.from_pretrained(snap)
items = []
for p in images:
    out = proc.image_processor(Image.open(p).convert("RGB"), return_tensors="pt")
    items.append({"pixel_values": out["pixel_values"][0], "pixel_position_ids": out["image_position_ids"][0]})

# HF fp32 reference, fed the same fp16-quantized pixels the port uploads (isolates device numerics).
vcfg = cfg.vision_config
vcfg._attn_implementation = "eager"
ref_tower = modeling_gemma4.Gemma4VisionModel(vcfg).float().eval()
ref_embed = modeling_gemma4.Gemma4MultimodalEmbedder(vcfg, cfg.text_config).float().eval()
ref_tower.load_state_dict({k[19:]: v.float() for k, v in weights.items() if k.startswith("model.vision_tower.")})
ref_embed.load_state_dict({k[19:]: v.float() for k, v in weights.items() if k.startswith("model.embed_vision.")})
refs = []
with torch.inference_mode():
    for it in items:
        pv = ((it["pixel_values"].float() * 2 - 1).half().float() + 1) / 2
        h = ref_tower(pixel_values=pv[None], pixel_position_ids=it["pixel_position_ids"][None]).last_hidden_state
        refs.append(ref_embed(h).float())

enc = SpyreGemma4VisionEncoder(cfg, dtype=torch.float16).eval()
enc.load_weights(weights.items())
enc.process_weights_after_loading()
enc.set_max_soft_tokens(proc.image_processor.max_soft_tokens)
budgets = [int(b) for b in os.environ.get("VT_BUDGETS", "").split(",") if b] or None
print("budgets", enc.set_token_budgets(budgets, 32768), flush=True)
enc.to("spyre")
t0 = time.time()
if os.environ.get("VT_EAGER") != "1":
    enc.warmup()
print(f"warmup {time.time()-t0:.0f}s", flush=True)


def stats(a, b):
    cos = torch.nn.functional.cosine_similarity(a.float(), b, dim=-1)
    return float((a.float() - b).norm() / b.norm()), float(cos.min()), float(cos.mean())


res = []
for rep in range(2):
    for i, it in enumerate(items):
        t0 = time.time()
        got = enc.encode([it])[0]
        dt = time.time() - t0
        rel, cmin, cmean = stats(got, refs[i])
        res.append(dict(img=os.path.basename(images[i]), rep=rep, rel=rel, cos_min=cmin, cos_mean=cmean, sec=dt))
        print(f"rep{rep} {os.path.basename(images[i])} tokens {got.shape[0]} rel {rel:.3e} cos min {cmin:.4f} mean {cmean:.5f} {dt*1000:.0f} ms", flush=True)
ok = all(r["rel"] < 0.1 and r["cos_mean"] > 0.99 for r in res)
print("DEVICE_TOWER", "PASS" if ok else "FAIL", json.dumps(res))
