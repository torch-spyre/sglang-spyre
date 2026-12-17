"""Ministral-3 (Pixtral) vision tower port vs transformers' PixtralVisionModel + Mistral3 projector.

CPU (fp32 port vs fp32 HF, same fp16-quantized pixels; pure-math check) or, with a card index,
the compiled port on one Spyre card (fp16) vs the same fp32 reference.

usage: python vision_pixtral_proof.py <snapshot> <cpu|card index> <img> [<img> ...]
env:   VT_BUDGETS=2048,3040 (comma list)
"""

import json
import os
import sys
import time

from sglang_spyre_backend import spyre_compile_guard

snap, where, images = sys.argv[1], sys.argv[2], sys.argv[3:]
on_card = where != "cpu"
if on_card:
    os.environ.setdefault("SPYRE_COMPILE_DETERMINISTIC", "1")  # this probe keeps the fixed CP-SAT plans
    spyre_compile_guard.set_env_defaults()
import torch  # noqa: E402

if on_card:
    import torch_spyre  # noqa: F401

    torch_spyre._autoload()
    spyre_compile_guard.install()
    torch.spyre.set_device(int(where))
from PIL import Image  # noqa: E402
from safetensors import safe_open  # noqa: E402
from transformers import AutoConfig, AutoProcessor  # noqa: E402
from transformers.models.mistral3 import modeling_mistral3  # noqa: E402
from transformers.models.pixtral import modeling_pixtral  # noqa: E402

from sglang_spyre_backend.vision.pixtral_vision import SpyrePixtralVisionEncoder  # noqa: E402

cfg = AutoConfig.from_pretrained(snap)
idx = json.load(open(os.path.join(snap, "model.safetensors.index.json")))["weight_map"]
keys = [k for k in idx if k.removeprefix("model.").startswith(("vision_tower.", "multi_modal_projector."))]
weights = {}
for f in sorted({idx[k] for k in keys}):
    with safe_open(os.path.join(snap, f), "pt") as sf:
        for k in keys:
            if idx[k] == f:
                weights[k.removeprefix("model.")] = sf.get_tensor(k)
print("vision weights", len(weights), flush=True)
proc = AutoProcessor.from_pretrained(snap)
items = []
for p in images:
    # PixtralProcessor resizes to whole merge windows (patch * spatial_merge = 28 px).
    out = proc.image_processor(Image.open(p).convert("RGB"), return_tensors="pt",
                               patch_size=proc.patch_size * proc.spatial_merge_size)
    pv = out["pixel_values"][0]
    pv = pv.half().float()  # the port uploads fp16 patches
    items.append({"image": pv, "size": tuple(int(v) for v in out["image_sizes"][0])})
print("items", [(tuple(it["image"].shape), it["size"]) for it in items], flush=True)

vcfg = cfg.vision_config
vcfg._attn_implementation = "eager"
ref_tower = modeling_pixtral.PixtralVisionModel(vcfg).float().eval()
ref_proj = modeling_mistral3.Mistral3MultiModalProjector(cfg).float().eval()
pre_t, pre_p = "vision_tower.", "multi_modal_projector."
print(ref_tower.load_state_dict({k[len(pre_t):]: v.float() for k, v in weights.items() if k.startswith(pre_t)},
                                strict=False))
ref_proj.load_state_dict({k[len(pre_p):]: v.float() for k, v in weights.items() if k.startswith(pre_p)})
refs = []
with torch.inference_mode():
    for it in items:
        h = ref_tower(pixel_values=it["image"][None], image_sizes=[it["size"]]).last_hidden_state
        refs.append(ref_proj(h.squeeze(0), [it["size"]]).float())
print("ref tokens", [tuple(r.shape) for r in refs], flush=True)

dtype = torch.float16 if on_card else torch.float32
enc = SpyrePixtralVisionEncoder(cfg, dtype=dtype).eval()
got_names = enc.load_weights([(k, v) for k, v in weights.items()])
assert not (enc.expected_weights() - got_names), sorted(enc.expected_weights() - got_names)[:5]
enc.process_weights_after_loading()
budgets = [int(b) for b in os.environ.get("VT_BUDGETS", "").split(",") if b] or None
print("budgets", enc.set_token_budgets(budgets, 32768), flush=True)
if on_card:
    enc.to("spyre")
    t0 = time.time()
    enc.warmup()
    print(f"warmup {time.time()-t0:.0f}s", flush=True)
res = []
for rep in range(2 if on_card else 1):
    for i, it in enumerate(items):
        t0 = time.time()
        with torch.inference_mode():
            got = enc.encode([it])[0].float()
        dt = time.time() - t0
        cos = torch.nn.functional.cosine_similarity(got, refs[i], dim=-1)
        rel = float((got - refs[i]).norm() / refs[i].norm())
        res.append(dict(img=os.path.basename(images[i]), rel=rel, cos_min=float(cos.min()), cos_mean=float(cos.mean()), sec=dt))
        print(f"rep{rep} {os.path.basename(images[i])} tokens {got.shape[0]} rel {rel:.3e} "
              f"cos min {cos.min():.5f} mean {cos.mean():.6f} {dt*1000:.0f} ms", flush=True)
tol = 0.1 if on_card else 1e-3
print("PIXTRAL_TOWER", "PASS" if all(r["rel"] < tol for r in res) else "FAIL", json.dumps(res))
