"""Card-free proof that a radix prefix hit over image tokens rebuilds the same merged embeddings.

With the prefix cache on, a request whose prompt shares a cached prefix starts its extend at a
page boundary (128 on Spyre) that can fall before, inside or after an image. SGLang's
``embed_mm_inputs`` then encodes only the images that overlap the extend and slices their rows
(``get_embedding_chunk``). The Spyre glue keeps that routine and only replaces the tower
(``vision.gemma4_mm`` / ``vision.mistral3_mm`` ``get_image_feature``), so the check is: for every
page-aligned prefix p, the merged ``input_embeds`` of the extend ``[p, L)`` equal rows ``[p, L)``
of the full prefill, bit for bit (tiny fp32 towers on the host, cold and warm mm embedding cache).

Also: an image's pad values (the radix key of its tokens) depend only on its pixels, so a repeat
of the same image matches the cached tokens and a different image does not.
"""

import types

import pytest
import torch

pytest.importorskip("transformers")
pytest.importorskip("sglang")
from sglang.srt.managers import mm_schedule  # noqa: E402
from sglang.srt.managers.mm_utils import embed_mm_inputs, pad_mm_tokens  # noqa: E402
from sglang.srt.managers.req_types import MultimodalDataItem, MultimodalInputs  # noqa: E402
from sglang.srt.multimodal.modality import Modality  # noqa: E402

PAGE = 128
VOCAB, IMG_TOK, BREAK_TOK = 128, 7, 9


def _gemma_model():
    from transformers.models.gemma4 import modeling_gemma4
    from transformers.models.gemma4.configuration_gemma4 import (
        Gemma4Config,
        Gemma4TextConfig,
        Gemma4VisionConfig,
    )

    from sglang_spyre_backend.vision import gemma4_mm
    from sglang_spyre_backend.vision.gemma4_vision import SpyreGemma4VisionEncoder

    vision = Gemma4VisionConfig(
        hidden_size=144, intermediate_size=200, num_hidden_layers=2, num_attention_heads=2,
        num_key_value_heads=2, head_dim=72, patch_size=16, pooling_kernel_size=3,
        position_embedding_size=64, standardize=True,
    )
    vision._attn_implementation = "eager"
    text = Gemma4TextConfig(hidden_size=96, num_hidden_layers=1, num_attention_heads=2,
                            num_key_value_heads=1, head_dim=48, vocab_size=VOCAB, intermediate_size=64)
    cfg = Gemma4Config(text_config=text.to_dict(), vision_config=vision.to_dict())
    g = torch.Generator().manual_seed(0)  # not torch.manual_seed: with torch_spyre loaded it starts the runtime
    ref = modeling_gemma4.Gemma4VisionModel(cfg.vision_config).float().eval()
    emb = modeling_gemma4.Gemma4MultimodalEmbedder(cfg.vision_config, cfg.text_config).float().eval()
    with torch.no_grad():
        for p in list(ref.parameters()) + list(emb.parameters()):
            p.normal_(0, 0.05, generator=g)
    enc = SpyreGemma4VisionEncoder(cfg, dtype=torch.float32).eval()
    weights = [(f"vision_tower.{k}", v) for k, v in ref.state_dict().items()]
    weights += [(f"embed_vision.{k}", v) for k, v in emb.state_dict().items()]
    enc.load_weights(weights)
    enc.process_weights_after_loading()
    enc.set_max_soft_tokens(16)
    enc.set_token_budgets(None, 32768)
    model = types.SimpleNamespace(vision_tower=enc, config=cfg)
    model.get_image_feature = lambda items: gemma4_mm._get_image_feature(model, items)
    return model


def _gemma_item(hp, wp, seed):
    """HF processor layout: [max_patches, 768] pixels, (x, y) positions, -1 padding; 1 offset run."""
    g = torch.Generator().manual_seed(seed)
    n, max_patches = hp * wp, hp * wp + 18
    pv = torch.zeros(max_patches, 768)
    pv[:n] = torch.rand(n, 768, generator=g)
    ys, xs = torch.meshgrid(torch.arange(hp), torch.arange(wp), indexing="ij")
    pos = torch.full((max_patches, 2), -1, dtype=torch.long)
    pos[:n, 0], pos[:n, 1] = xs.flatten(), ys.flatten()
    item = MultimodalDataItem(modality=Modality.IMAGE, feature=pv[None])
    item.set("image_position_ids", pos[None])
    rows = (hp // 3) * (wp // 3)  # pooling kernel 3
    return item, [rows]  # one contiguous run of image tokens


def _pixtral_model():
    from transformers.models.mistral3 import modeling_mistral3
    from transformers.models.mistral3.configuration_mistral3 import Mistral3Config
    from transformers.models.pixtral import modeling_pixtral

    from sglang_spyre_backend.vision import mistral3_mm
    from sglang_spyre_backend.vision.pixtral_vision import SpyrePixtralVisionEncoder

    vision = dict(model_type="pixtral", hidden_size=128, intermediate_size=256, num_hidden_layers=2,
                  num_attention_heads=2, head_dim=64, image_size=224, patch_size=14, num_channels=3,
                  rope_parameters={"rope_theta": 10000.0, "rope_type": "default"})
    text = dict(model_type="mistral", hidden_size=96, num_hidden_layers=1, num_attention_heads=2,
                num_key_value_heads=1, head_dim=48, vocab_size=VOCAB, intermediate_size=64, rms_norm_eps=1e-5)
    cfg = Mistral3Config(vision_config=vision, text_config=text, spatial_merge_size=2,
                         multimodal_projector_bias=False, vision_feature_layer=-1)
    cfg.vision_config._attn_implementation = "eager"
    g = torch.Generator().manual_seed(0)
    ref = modeling_pixtral.PixtralVisionModel(cfg.vision_config).float().eval()
    proj = modeling_mistral3.Mistral3MultiModalProjector(cfg).float().eval()
    with torch.no_grad():
        for m in (ref, proj):
            for name, p in m.named_parameters():
                (p.uniform_(0.5, 1.5, generator=g) if "norm" in name else p.normal_(0, 0.05, generator=g))
    enc = SpyrePixtralVisionEncoder(cfg, dtype=torch.float32).eval()
    weights = [(f"vision_tower.{k}", v) for k, v in ref.state_dict().items()]
    weights += [(f"multi_modal_projector.{k}", v) for k, v in proj.state_dict().items()]
    enc.load_weights(weights)
    enc.process_weights_after_loading()
    enc.set_token_budgets([16, 64], 32768)
    model = types.SimpleNamespace(vision_tower=enc, config=cfg)
    model.get_image_feature = lambda items: mistral3_mm._get_image_feature(model, items)
    return model


def _pixtral_item(h, w, seed):
    """SGLang's pixtral processor: one offset run per patch row ([IMG_BREAK] tokens between rows)."""
    img = torch.zeros(3, 224, 224)
    img[:, :h, :w] = torch.randn(3, h, w, generator=torch.Generator().manual_seed(seed))
    item = MultimodalDataItem(modality=Modality.IMAGE, feature=img[None])
    item.set("image_sizes", [(h, w)])
    return item, [w // 28] * (h // 28)


def _prompt(layout):
    """layout: list of int (that many text tokens) or (item, runs). Returns ids, MultimodalInputs."""
    g = torch.Generator().manual_seed(1)
    ids, items = [], []
    for part in layout:
        if isinstance(part, int):
            ids += torch.randint(10, VOCAB, (part,), generator=g).tolist()
            continue
        item, runs = part
        item.offsets = []
        for r, n in enumerate(runs):
            if r:
                ids.append(BREAK_TOK)
            item.offsets.append((len(ids), len(ids) + n - 1))
            ids += [IMG_TOK] * n
        item.set_pad_value()
        items.append(item)
    mmi = MultimodalInputs(mm_items=items, im_token_id=IMG_TOK)
    from array import array

    return list(pad_mm_tokens(array("q", ids), mmi)), mmi


def _merged(model, emb, mmi, ids, prefix):
    out, _ = embed_mm_inputs(
        mm_inputs_list=[mmi], extend_prefix_lens=[prefix], extend_seq_lens=[len(ids) - prefix],
        input_ids=torch.tensor(ids[prefix:], dtype=torch.int64), input_embedding=emb, multimodal_model=model,
    )
    return out


CASES = {
    # Gemma-4: 2 images of 36 and 64 tokens between text runs, prompt > 4 pages.
    "gemma4": (_gemma_model, lambda: [150, _gemma_item(18, 18, 1), 40, _gemma_item(24, 24, 2), 200]),
    # Ministral-3 (Pixtral): images of 8x6 and 6x8 tokens in rows; page boundaries fall inside them.
    "pixtral": (_pixtral_model, lambda: [100, _pixtral_item(224, 168, 3), 20, _pixtral_item(168, 224, 4), 150]),
}


@pytest.fixture(scope="module", params=sorted(CASES))
def case(request):
    build, layout = CASES[request.param]
    return request.param, build(), layout


@pytest.mark.parametrize("warm_cache", [False, True])
def test_prefix_hit_rebuilds_the_same_embeddings(case, warm_cache):
    name, model, layout = case
    ids, mmi = _prompt(layout())
    emb = torch.nn.Embedding(VOCAB, 96)
    with torch.no_grad():
        emb.weight.normal_(0, 1, generator=torch.Generator().manual_seed(5))
    with torch.inference_mode():
        mm_schedule.init_mm_embedding_cache(1 << 30)
        full = _merged(model, emb, mmi, ids, 0)
        assert full.shape == (len(ids), 96)
        spans = [(s, e) for it in mmi.mm_items for s, e in it.offsets]
        text_rows = emb(torch.tensor(ids).clamp(0, VOCAB - 1))
        for s, e in spans:  # the tower rows really landed on every image token
            assert not torch.isclose(full[s : e + 1], text_rows[s : e + 1]).all(-1).any()
        assert torch.equal(full[: spans[0][0]], text_rows[: spans[0][0]])
        for p in range(PAGE // 4, len(ids), PAGE // 4):  # every 32: before, inside, between, after images
            if not warm_cache:
                mm_schedule.init_mm_embedding_cache(1 << 30)
            got = _merged(model, emb, mmi, ids, p)
            assert torch.equal(got, full[p:]), (name, p, spans)


def test_pad_values_key_the_image_pixels(case):
    name, _, layout = case
    a, _ = _prompt(layout())
    b, _ = _prompt(layout())  # same pixels, new items: same radix key
    assert a == b
    parts = layout()
    parts[1] = (_gemma_item(18, 18, 99) if name == "gemma4" else _pixtral_item(224, 168, 99))
    c, _ = _prompt(parts)  # first image changed: the keys diverge at its first token
    first = min(i for i, (x, y) in enumerate(zip(a, c)) if x != y)
    assert first == parts[0]


def test_llava_wrapper_flush_cache_reaches_the_inner_processor():
    """POST /flush_cache calls mm_processor.clear_preprocess_cache(). SGLang 0.5.x's Llava wrapper (Ministral-3)
    had no mm_preprocess_cache of its own, so the patch delegated to ``inner``; SGLang 1.0.1's wrapper is a factory
    whose ``__new__`` returns the inner processor (base ``__init__`` ran, cache owned), so the patch stands down."""
    from sglang.srt.multimodal.processors import base_processor, llava

    from sglang_spyre_backend.vision.mistral3_mm import patch_llava_processor_cache

    patch_llava_processor_cache()
    patch_llava_processor_cache()  # idempotent
    cls = llava.LlavaMultimodalProcessor
    if "__new__" in vars(cls):
        assert not getattr(cls, "_spyre_cache_patch", False)
        assert cls.clear_preprocess_cache is base_processor.BaseMultimodalProcessor.clear_preprocess_cache
        return
    calls = []
    proc = object.__new__(cls)
    proc.inner = types.SimpleNamespace(clear_preprocess_cache=lambda: calls.append(1))
    proc.clear_preprocess_cache()
    assert calls == [1]
