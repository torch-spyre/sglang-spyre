"""Ministral-3 prompt token ids for one image + text, three ways (CPU only):
  mistral_common (vLLM tokenizer_mode=mistral, the authority), HF processor (apply_chat_template + PixtralProcessor),
  and SGLang's own multimodal processor path (the ids an SGLang request is scheduled with).

usage: python ministral_prompt_ids.py <snapshot> <img> [prompt text]
"""

import asyncio
import json
import os
import sys

from PIL import Image

snap, img_path = sys.argv[1], sys.argv[2]
text = sys.argv[3] if len(sys.argv) > 3 else "Describe this image in one sentence."
img = Image.open(img_path).convert("RGB")
out = {}

# 1. mistral_common, as vLLM's MistralTokenizer encodes a chat request (needs opencv: run in the vLLM venv)
try:
    from mistral_common.protocol.instruct.messages import ImageChunk, TextChunk, UserMessage
    from mistral_common.protocol.instruct.request import ChatCompletionRequest
    from mistral_common.tokens.tokenizers.mistral import MistralTokenizer

    mt = MistralTokenizer.from_file(os.path.join(snap, "tekken.json"))
    req = ChatCompletionRequest(messages=[UserMessage(content=[ImageChunk(image=img), TextChunk(text=text)])])
    out["mistral_common"] = mt.encode_chat_completion(req).tokens
except Exception as e:
    out["mistral_common_error"] = repr(e)[:300]

# 2. HF
from transformers import AutoProcessor  # noqa: E402

proc = AutoProcessor.from_pretrained(snap)
messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": text}]}]
prompt = proc.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
out["hf_prompt_text"] = prompt
out["hf"] = proc(text=prompt, images=[img], return_tensors="pt")["input_ids"][0].tolist()

# 3. SGLang's processor (the same prompt text an e2e request sends)
try:
    from sglang.srt.managers.multimodal_processor import get_mm_processor, import_processors
    from sglang.srt.server_args import ServerArgs
    from sglang.srt.utils.hf_transformers_utils import get_processor
    from transformers import AutoConfig

    import_processors("sglang.srt.multimodal.processors")
    cfg = AutoConfig.from_pretrained(snap)
    sa = ServerArgs(model_path=snap, device="cpu")
    hf_proc = get_processor(snap)
    mmp = get_mm_processor(cfg, sa, hf_proc, "default")
    r = asyncio.run(mmp.process_mm_data_async(image_data=[img_path], input_text=prompt, request_obj=None))
    out["sglang"] = list(r.input_ids if hasattr(r, "input_ids") else r["input_ids"])
except Exception as e:  # report, the other two still compare
    out["sglang_error"] = repr(e)[:500]

for k in ("mistral_common", "hf", "sglang"):
    if k in out:
        ids = out[k]
        print(k, len(ids), "IMG", ids.count(10), "BREAK", ids.count(12), "END", ids.count(13), "head", ids[:6], "tail", ids[-12:])
print("errors", out.get("mistral_common_error"), out.get("sglang_error"))
json.dump(out, open(os.environ.get("IDS_OUT", "ministral_prompt_ids.json"), "w"))
