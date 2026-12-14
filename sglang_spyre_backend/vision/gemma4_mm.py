"""SGLang glue: serve gemma-4 image input through the Spyre vision tower.

Opt-in with ``SGLANG_SPYRE_VISION=1`` (default off: a gemma-4 checkpoint keeps loading as its
text decoder ``Gemma4ForCausalLM``, ``models.force_text_backbone``). With it on, SGLang builds
its own ``Gemma4ForConditionalGeneration`` (processor, placeholder expansion, multimodal
scheduling and ``general_mm_embed_routine`` unchanged) and this module swaps in what
spyre-inference's ``SpyreGemma4ForConditionalGeneration`` (gemma4_mm.py @ dd9d5d1e) changes:

- the tower: :class:`~sglang_spyre_backend.vision.gemma4_vision.SpyreGemma4VisionEncoder`
  replaces SGLang's TP-sharded ``Gemma4VisionEncoder`` and ``embed_vision`` before weights
  load; the checkpoint's ``vision_tower.*`` / ``embed_vision.*`` go to it, the rest to SGLang.
- ``get_image_feature``: the bucketed, compiled encoder (upstream ``embed_multimodal`` /
  ``EncoderCudaGraphManager``), returning host rows.
- the merge: sglang-spyre embeds text on the host (``model_wrapper``: the embedding gather
  stays on CPU). For this model the embedding's upload hook is skipped
  (``embed_tokens._spyre_host_merge``), so SGLang's ``embed_mm_inputs`` scatters the image
  rows into the host embedding, and the body pre-hook pads the merged ``input_embeds`` to the
  token bucket and uploads it once (decode steps take the same path, text rows only). Upstream builds the same
  ``[T, H]`` image rows on the host and combines them with the on-card text embedding in its
  ``vision_merge`` graph, because vLLM's embedding is on the card; the uploaded rows are the
  same, with one graph fewer.
- audio and video are rejected, as upstream (``embed_multimodal`` raises for video; there is
  no Spyre audio tower).
- image tokens attend causally in the decoder, as upstream's Spyre attention does (SGLang's
  bidirectional image mask is Triton/FA4-only and already falls back to causal).

Budgets: ``SPYRE_VISION_TOKEN_BUDGETS`` (comma list, upstream ``encoder_cudagraph_token_budgets``)
or the default one budget at the processor's ``max_soft_tokens`` (320 at 280).
"""

from __future__ import annotations

import logging
import os
from typing import Any

import torch

logger = logging.getLogger(__name__)

_INSTALLED = False


def enabled() -> bool:
    return os.environ.get("SGLANG_SPYRE_VISION", "0") == "1"


def is_vision_model(model) -> bool:
    return getattr(getattr(model, "vision_tower", None), "_spyre_vision", False)


def _flatten(x) -> list:
    if x is None:
        return []
    if isinstance(x, (list, tuple)):
        return [y for v in x for y in _flatten(v)]
    return [x]


def _image_items(items) -> list[dict[str, torch.Tensor]]:
    """SGLang ``MultimodalDataItem``s -> one ``{pixel_values, pixel_position_ids}`` per image."""
    out = []
    for item in items:
        pvs = _flatten([item.feature])
        pps = _flatten([getattr(item, "image_position_ids", None)])
        if len(pvs) != len(pps):
            raise ValueError("Gemma 4 image item: pixel_values and image_position_ids do not pair up")
        for pv, pp in zip(pvs, pps):
            if pv.dim() == 2:
                pv, pp = pv[None], pp[None]
            for i in range(pv.shape[0]):
                out.append({"pixel_values": pv[i], "pixel_position_ids": pp[i]})
    return out


def _get_image_feature(self, items) -> torch.Tensor:
    enc = self.vision_tower
    hidden = self.config.text_config.hidden_size
    precomputed = []
    for item in items:
        for pv in _flatten([item.feature]):
            if pv.dim() in (2, 3) and pv.shape[-1] == hidden:
                precomputed.append(pv)
    if precomputed:
        if len(precomputed) != len(_flatten([it.feature for it in items])):
            raise NotImplementedError("mixing precomputed and pixel Gemma 4 image items")
        return torch.cat([p.reshape(-1, hidden) for p in precomputed]).to(enc.dtype)
    rows = enc.encode(_image_items(items))
    if not rows:
        return torch.empty(0, hidden, dtype=enc.dtype)
    return torch.cat(rows, dim=0)


def _reject(kind):
    def get_feature(self, items):
        raise NotImplementedError(f"Gemma 4 {kind} input is not supported on Spyre; send images.")

    return get_feature


def install() -> None:
    """Patch SGLang's Gemma4ForConditionalGeneration for the Spyre tower. Idempotent."""
    global _INSTALLED
    if _INSTALLED or not enabled():
        return
    # Out-of-place +1 (SGLang's gemma-4 mm forward shifts positions; RoPE is relative, so the
    # shift is exact up to rounding): keeps forward_batch.positions unmutated for the backend.
    os.environ.setdefault("SGLANG_GEMMA_OUT_OF_PLACE_POSITION_MUTATION", "1")
    from sglang.srt.models import gemma4_mm

    from sglang_spyre_backend.vision.gemma4_vision import SpyreGemma4VisionEncoder

    cls = gemma4_mm.Gemma4ForConditionalGeneration
    orig_init = cls.__init__
    orig_load = cls.load_weights

    def __init__(self, config, quant_config=None, prefix: str = "") -> None:
        orig_init(self, config, quant_config=quant_config, prefix=prefix)
        enc = SpyreGemma4VisionEncoder(config, dtype=torch.float16)
        enc._spyre_vision = True
        # Replace SGLang's sharded tower and embedder before any weight lands in them.
        self.vision_tower = enc
        self.embed_vision = None
        self.audio_tower = None
        self.embed_audio = None
        self.language_model.embed_tokens._spyre_host_merge = True

    def load_weights(self, weights):
        enc = self.vision_tower
        vision: list[tuple[str, torch.Tensor]] = []

        def rest():
            for name, w in weights:
                bare = name[len("model.") :] if name.startswith("model.") else name
                if bare.startswith(("vision_tower.", "embed_vision.")):
                    vision.append((bare, w))
                    continue
                if bare.startswith(("audio_tower.", "embed_audio.")):
                    continue
                yield name, w

        loaded = orig_load(self, rest())
        got = enc.load_weights(vision)
        expected = set(enc.state_dict())  # persistent tensors only (not rope buffers)
        missing = sorted(expected - got)
        if missing:
            raise RuntimeError(f"Gemma 4 vision weights missing from the checkpoint: {missing[:8]}")
        logger.info("Spyre vision: loaded %d Gemma 4 vision tensors", len(got))
        if isinstance(loaded, set):
            loaded |= {f"vision_tower.{n}" for n in got}
        return loaded

    cls.__init__ = __init__
    cls.load_weights = load_weights
    cls.get_image_feature = _get_image_feature
    cls.get_video_feature = _reject("video")
    cls.get_audio_feature = _reject("audio")
    _INSTALLED = True


def post_load(model, *, max_soft_tokens: int | None = None, max_model_len: int = 32768) -> None:
    """Host-side weight rebuild (upstream ``process_weights_after_loading``) and budgets."""
    if not is_vision_model(model):
        return
    enc = model.vision_tower
    enc.process_weights_after_loading()
    if max_soft_tokens is None:
        max_soft_tokens = int(os.environ.get("SPYRE_VISION_MAX_SOFT_TOKENS", "280"))
    enc.set_max_soft_tokens(max_soft_tokens)
    budgets = os.environ.get("SPYRE_VISION_TOKEN_BUDGETS")
    listed = [int(b) for b in budgets.split(",") if b.strip()] if budgets else None
    logger.info("Spyre vision: token budgets %s", enc.set_token_budgets(listed, max_model_len))


def warmup(model) -> None:
    """Compile every budget on the card (upstream: warmup of the encoder graphs)."""
    if is_vision_model(model) and os.environ.get("SPYRE_VISION_COMPILE", "1") == "1":
        model.vision_tower.warmup()


__all__ = ["enabled", "install", "is_vision_model", "post_load", "warmup"]
