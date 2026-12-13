"""HF fp32 reference for image-conditioned Gemma-4 generation (greedy) + per-step top-k logprobs.

Writes one JSON per (image, attention mode): prompt ids, generated ids/text, and for the first
STEPS generated positions the top-10 (token, logprob). Modes: "bidir" = HF default
(use_bidirectional_attention="vision"), "causal" = image tokens causal like upstream Spyre.

usage: python hf_vision_reference.py <snapshot> <out_dir> <img> [<img> ...]
"""

import json
import os
import sys
import time

import torch
from PIL import Image
from transformers import AutoConfig, AutoModelForImageTextToText, AutoProcessor

snap, out_dir, images = sys.argv[1], sys.argv[2], sys.argv[3:]
os.makedirs(out_dir, exist_ok=True)
MAX_NEW = int(os.environ.get("REF_MAX_NEW", "48"))
STEPS = int(os.environ.get("REF_STEPS", "16"))
MODES = os.environ.get("REF_MODES", "bidir,causal").split(",")
PROMPT = os.environ.get("REF_PROMPT", "Describe this image in one sentence.")
torch.set_num_threads(int(os.environ.get("REF_THREADS", "48")))

proc = AutoProcessor.from_pretrained(snap)
t0 = time.time()
DTYPE = getattr(torch, os.environ.get("REF_DTYPE", "float32"))
model = AutoModelForImageTextToText.from_pretrained(snap, dtype=DTYPE, attn_implementation="eager").eval()
print(f"loaded in {time.time()-t0:.0f}s", flush=True)
text_cfg = model.config.text_config

for img in images:
    messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": PROMPT}]}]
    prompt = proc.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
    inputs = proc(text=prompt, images=[Image.open(img).convert("RGB")], return_tensors="pt")
    for mode in MODES:
        text_cfg.use_bidirectional_attention = "vision" if mode == "bidir" else None
        t0 = time.time()
        with torch.inference_mode():
            out = model.generate(
                **inputs, max_new_tokens=MAX_NEW, do_sample=False, output_scores=True, return_dict_in_generate=True
            )
        gen = out.sequences[0, inputs["input_ids"].shape[1]:].tolist()
        tops = []
        for s in out.scores[:STEPS]:
            lp = torch.log_softmax(s[0].float(), -1)
            v, i = lp.topk(10)
            tops.append([[int(a), float(b)] for a, b in zip(i, v)])
        rec = dict(
            image=os.path.basename(img), mode=mode, prompt=prompt, prompt_ids=inputs["input_ids"][0].tolist(),
            generated_ids=gen, text=proc.decode(gen, skip_special_tokens=True), top_logprobs=tops,
            seconds=time.time() - t0,
        )
        name = os.path.join(out_dir, f"{os.path.splitext(os.path.basename(img))[0]}.{mode}.json")
        json.dump(rec, open(name, "w"))
        print(mode, os.path.basename(img), f"{rec['seconds']:.0f}s", repr(rec["text"]), flush=True)
print("REF_DONE")
