"""SGLang glue: serve Ministral-3 (Mistral3ForConditionalGeneration) image input on Spyre.

Opt-in with ``SGLANG_SPYRE_VISION=1``, like gemma-4 (``vision.gemma4_mm``). SGLang's own
``Mistral3ForConditionalGeneration`` (Llava-based: processor, placeholders, text decoder) stays;
its vision tower and projector are replaced before weights load by
:class:`~sglang_spyre_backend.vision.pixtral_vision.SpyrePixtralVisionEncoder`, the port of
spyre-inference's ``SpyrePixtralForConditionalGeneration`` (pixtral.py @ dd9d5d1e), which owns
both and runs them as the bucketed vision graphs. The merge is the host merge of
``vision.gemma4_mm``: the embedding's upload hook is skipped and the body pre-hook uploads
the merged ``input_embeds``.

Budgets: ``SPYRE_VISION_TOKEN_BUDGETS`` or upstream's default ``[2048, 3040]`` at 1540 px (#1995).
"""

from __future__ import annotations

import logging
import os

import torch

from sglang_spyre_backend.vision.gemma4_mm import enabled

logger = logging.getLogger(__name__)

_INSTALLED = False


def is_vision_model(model) -> bool:
    return getattr(getattr(model, "vision_tower", None), "_spyre_pixtral", False)


def _flatten(x) -> list:
    if x is None:
        return []
    if isinstance(x, (list, tuple)):
        return [y for v in x for y in _flatten(v)]
    return [x]


def _image_items(items) -> list[dict]:
    out = []
    for item in items:
        pixel_values, sizes = item.feature, item.image_sizes
        if isinstance(pixel_values, torch.Tensor) and pixel_values.dim() == 3:
            pixel_values = pixel_values[None]
        images = list(pixel_values) if isinstance(pixel_values, torch.Tensor) else _flatten(pixel_values)
        sizes = sizes.tolist() if isinstance(sizes, torch.Tensor) else list(sizes)
        if sizes and not isinstance(sizes[0], (list, tuple)):
            sizes = [sizes]
        if len(images) != len(sizes):
            raise ValueError(f"Mistral3 image item: {len(images)} images vs {len(sizes)} sizes")
        out.extend({"image": img, "size": tuple(int(v) for v in sz)} for img, sz in zip(images, sizes))
    return out


def _get_image_feature(self, items) -> torch.Tensor:
    enc = self.vision_tower
    rows = enc.encode(_image_items(items))
    if not rows:
        return torch.empty(0, enc.out_hidden_size, dtype=enc.dtype)
    return torch.cat(rows, dim=0)


def install() -> None:
    global _INSTALLED
    if _INSTALLED or not enabled():
        return
    from sglang.srt.models import mistral

    from sglang_spyre_backend.vision.pixtral_vision import SpyrePixtralVisionEncoder

    cls = mistral.Mistral3ForConditionalGeneration
    orig_init = cls.__init__
    orig_load = cls.load_weights

    def __init__(self, config, quant_config=None, prefix: str = "") -> None:
        orig_init(self, config, quant_config=quant_config, prefix=prefix)
        enc = SpyrePixtralVisionEncoder(config, dtype=torch.float16)
        enc._spyre_pixtral = True
        # Llava's pad_input_ids defers to the tower's when it has one (SGLang's PixtralHFVisionModel:
        # one pad value per image token); without it Llava's own path reads config.image_size.
        from sglang.srt.managers.mm_utils import pad_mm_tokens

        enc.pad_input_ids = pad_mm_tokens
        self.vision_tower = enc
        self.multi_modal_projector = None
        self.language_model.model.embed_tokens._spyre_host_merge = True

    def load_weights(self, weights):
        enc = self.vision_tower
        vision: list[tuple[str, torch.Tensor]] = []

        def rest():
            for name, w in weights:
                bare = name[len("model.") :] if name.startswith("model.") else name
                if bare.startswith(("vision_tower.", "multi_modal_projector.")):
                    vision.append((bare, w))
                    continue
                yield name, w

        # The Llava loader only routes language_model.* once the vision names are gone.
        loaded = orig_load(self, rest())
        got = enc.load_weights(vision)
        missing = sorted(enc.expected_weights() - got)
        if missing:
            raise RuntimeError(f"Pixtral vision weights missing from the checkpoint: {missing[:8]}")
        logger.info("Spyre vision: loaded %d Pixtral vision tensors", len(got))
        return loaded

    cls.__init__ = __init__
    cls.load_weights = load_weights
    cls.get_image_feature = _get_image_feature
    _INSTALLED = True


def post_load(model, *, max_model_len: int = 32768) -> None:
    if not is_vision_model(model):
        return
    enc = model.vision_tower
    enc.process_weights_after_loading()
    if os.environ.get("SPYRE_VISION_TP", "1") == "1":  # upstream mm_encoder_tp_mode="weight"
        from sglang.srt.distributed import get_tensor_model_parallel_rank, get_tensor_model_parallel_world_size

        size = get_tensor_model_parallel_world_size()
        if size > 1:
            enc.shard_for_tp(get_tensor_model_parallel_rank(), size)
            logger.info("Spyre vision: Pixtral tower sharded over TP %d (rank %d)", size,
                        get_tensor_model_parallel_rank())
    edge = os.environ.get("SPYRE_VISION_LONGEST_EDGE")
    enc.set_max_soft_tokens(int(edge) if edge else None)
    budgets = os.environ.get("SPYRE_VISION_TOKEN_BUDGETS")
    listed = [int(b) for b in budgets.split(",") if b.strip()] if budgets else None
    logger.info("Spyre vision: Pixtral token budgets %s", enc.set_token_budgets(listed, max_model_len))


def warmup(model) -> None:
    if is_vision_model(model) and os.environ.get("SPYRE_VISION_COMPILE", "1") == "1":
        model.vision_tower.warmup()


__all__ = ["install", "is_vision_model", "post_load", "warmup"]
