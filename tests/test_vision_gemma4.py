"""Card-free tests of the Gemma-4 Spyre vision port (sglang_spyre_backend/vision).

A tiny random-weight tower: the port (padded heads, matrix rope, offset-major pool, host tail) in
fp32 must match transformers' Gemma4VisionModel + Gemma4MultimodalEmbedder on the same pixels,
for one image per call and for several images packed into one budget.
"""

import pytest
import torch

transformers = pytest.importorskip("transformers")
from transformers.models.gemma4 import modeling_gemma4  # noqa: E402
from transformers.models.gemma4.configuration_gemma4 import (  # noqa: E402
    Gemma4Config,
    Gemma4TextConfig,
    Gemma4VisionConfig,
)

from sglang_spyre_backend.vision.gemma4_vision import SpyreGemma4VisionEncoder  # noqa: E402
from sglang_spyre_backend.vision.vision_encoder import offset_major  # noqa: E402


def _config():
    vision = Gemma4VisionConfig(
        hidden_size=144, intermediate_size=200, num_hidden_layers=2, num_attention_heads=2,
        num_key_value_heads=2, head_dim=72, patch_size=16, pooling_kernel_size=3,
        position_embedding_size=64, standardize=True,
    )
    vision._attn_implementation = "eager"
    text = Gemma4TextConfig(hidden_size=96, num_hidden_layers=1, num_attention_heads=2,
                            num_key_value_heads=1, head_dim=48, vocab_size=128, intermediate_size=64)
    return Gemma4Config(text_config=text.to_dict(), vision_config=vision.to_dict())


def _image(hp, wp, seed):
    """HF processor layout: [max_patches, 768] pixels in [0,1], (x, y) positions, -1 padding."""
    g = torch.Generator().manual_seed(seed)
    n, max_patches = hp * wp, hp * wp + 18
    pv = torch.zeros(max_patches, 768)
    pv[:n] = torch.rand(n, 768, generator=g)
    pv = ((pv * 2 - 1).half().float() + 1) / 2  # the port uploads fp16 patches
    ys, xs = torch.meshgrid(torch.arange(hp), torch.arange(wp), indexing="ij")
    pos = torch.full((max_patches, 2), -1, dtype=torch.long)
    pos[:n, 0], pos[:n, 1] = xs.flatten(), ys.flatten()
    return {"pixel_values": pv, "pixel_position_ids": pos}


@pytest.fixture(scope="module")
def towers():
    g = torch.Generator().manual_seed(0)  # not torch.manual_seed: with torch_spyre loaded it starts the runtime
    cfg = _config()
    ref = modeling_gemma4.Gemma4VisionModel(cfg.vision_config).float().eval()
    with torch.no_grad():
        for p in ref.parameters():
            p.normal_(0, 0.05, generator=g)
        ref.std_bias.normal_(0, 0.1, generator=g)
        ref.std_scale.uniform_(0.5, 1.5, generator=g)
        for layer in ref.encoder.layers:  # norms around 1, as trained ones are
            for name in ("input_layernorm", "post_attention_layernorm", "pre_feedforward_layernorm",
                         "post_feedforward_layernorm"):
                getattr(layer, name).weight.uniform_(0.5, 1.5, generator=g)
            layer.self_attn.q_norm.weight.uniform_(0.5, 1.5, generator=g)
            layer.self_attn.k_norm.weight.uniform_(0.5, 1.5, generator=g)
    emb = modeling_gemma4.Gemma4MultimodalEmbedder(cfg.vision_config, cfg.text_config).float().eval()
    torch.nn.init.normal_(emb.embedding_projection.weight, 0, 0.05, generator=g)
    enc = SpyreGemma4VisionEncoder(cfg, dtype=torch.float32).eval()
    weights = [(f"vision_tower.{k}", v) for k, v in ref.state_dict().items()]
    weights += [(f"embed_vision.{k}", v) for k, v in emb.state_dict().items()]
    loaded = enc.load_weights(weights)
    assert loaded == set(enc.state_dict())
    enc.process_weights_after_loading()
    enc.set_max_soft_tokens(16)
    return cfg, ref, emb, enc


def _ref(ref, emb, item):
    with torch.inference_mode():
        h = ref(pixel_values=item["pixel_values"][None], pixel_position_ids=item["pixel_position_ids"][None])
        return emb(h.last_hidden_state).float()


def _rel(a, b):
    return float((a.float() - b).norm() / b.norm())


def test_default_budget_is_the_largest_item_rounded_to_a_patch_group(towers):
    *_, enc = towers
    enc.set_max_soft_tokens(280)
    assert enc.set_token_budgets(None, 32768) == [320]  # upstream: "[320] at 280"
    assert enc.set_token_budgets([256, 280], 32768) == [256, 320]
    enc.set_max_soft_tokens(16)


def test_packing_matches_the_encoder_manager(towers):
    *_, enc = towers
    enc.set_token_budgets([64, 128, 256], 32768)
    # sorted by tokens, packed while the largest budget allows
    assert enc.pack([10, 200, 20]) == [([0, 2, 1], 256)]
    assert enc.pack([60, 60, 60]) == [([0, 1, 2], 256)]
    # deferred: alone it needs 128, merged 256 > 64 + 128
    assert enc.pack([64, 70]) == [([0], 64), ([1], 128)]
    with pytest.raises(ValueError):
        enc.pack([300])


def test_offset_major_groups_a_merge_window_per_offset():
    t = torch.arange(36).reshape(6, 6)
    om = offset_major(t, 3)
    assert om.shape == (9, 4)
    # token 0 is the top-left 3x3 window; its offset-0 patch is (0,0), offset 8 is (2,2)
    assert om[0, 0] == 0 and om[8, 0] == 14 and om[0, 1] == 3 and om[0, 2] == 18


@pytest.mark.parametrize("shape", [(6, 9), (9, 6), (12, 12)])
def test_port_matches_hf_one_image(towers, shape):
    _, ref, emb, enc = towers
    enc.set_token_budgets(None, 32768)
    item = _image(*shape, seed=sum(shape))
    got = enc.encode([item])[0]
    want = _ref(ref, emb, item)
    assert got.shape == want.shape
    assert _rel(got, want) < 1e-4


def test_port_matches_hf_packed(towers):
    _, ref, emb, enc = towers
    enc.set_token_budgets([64], 32768)
    items = [_image(6, 9, 1), _image(9, 6, 2), _image(3, 3, 3)]
    outs = enc.encode(items)
    for item, got in zip(items, outs):
        assert _rel(got, _ref(ref, emb, item)) < 1e-4
