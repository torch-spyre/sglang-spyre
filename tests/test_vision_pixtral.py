"""Card-free test of the Pixtral (Ministral-3) Spyre vision port: a tiny random tower in fp32 must
match transformers' PixtralVisionModel + Mistral3MultiModalProjector on the same pixels."""

import pytest
import torch

pytest.importorskip("transformers")
from transformers.models.mistral3 import modeling_mistral3  # noqa: E402
from transformers.models.mistral3.configuration_mistral3 import Mistral3Config  # noqa: E402
from transformers.models.pixtral import modeling_pixtral  # noqa: E402

from sglang_spyre_backend.vision.pixtral_vision import SpyrePixtralVisionEncoder  # noqa: E402


def _config():
    vision = dict(model_type="pixtral", hidden_size=128, intermediate_size=256, num_hidden_layers=2,
                  num_attention_heads=2, head_dim=64, image_size=224, patch_size=14, num_channels=3,
                  rope_parameters={"rope_theta": 10000.0, "rope_type": "default"})
    text = dict(model_type="mistral", hidden_size=96, num_hidden_layers=1, num_attention_heads=2,
                num_key_value_heads=1, head_dim=48, vocab_size=128, intermediate_size=64, rms_norm_eps=1e-5)
    return Mistral3Config(vision_config=vision, text_config=text, spatial_merge_size=2,
                          multimodal_projector_bias=False, vision_feature_layer=-1)


@pytest.fixture(scope="module")
def towers():
    g = torch.Generator().manual_seed(0)  # not torch.manual_seed: with torch_spyre loaded it starts the runtime
    cfg = _config()
    cfg.vision_config._attn_implementation = "eager"
    ref = modeling_pixtral.PixtralVisionModel(cfg.vision_config).float().eval()
    proj = modeling_mistral3.Mistral3MultiModalProjector(cfg).float().eval()
    with torch.no_grad():
        for m in (ref, proj):
            for name, p in m.named_parameters():
                if "norm" in name:
                    p.uniform_(0.5, 1.5, generator=g)
                else:
                    p.normal_(0, 0.05, generator=g)
    enc = SpyrePixtralVisionEncoder(cfg, dtype=torch.float32).eval()
    weights = [(f"vision_tower.{k}", v) for k, v in ref.state_dict().items()]
    weights += [(f"multi_modal_projector.{k}", v) for k, v in proj.state_dict().items()]
    got = enc.load_weights(weights)
    assert got == enc.expected_weights()
    enc.process_weights_after_loading()
    return ref, proj, enc


@pytest.mark.parametrize("hw", [(56, 84), (112, 56), (224, 224)])
def test_port_matches_hf(towers, hw):
    ref, proj, enc = towers
    enc.set_token_budgets([16, 64], 32768)
    h, w = hw
    img = torch.zeros(3, 224, 224)
    img[:, :h, :w] = torch.randn(3, h, w, generator=torch.Generator().manual_seed(h * w)).half().float()
    with torch.inference_mode():
        want = proj(ref(pixel_values=img[None, :, :h, :w], image_sizes=[(h, w)]).last_hidden_state.squeeze(0),
                    [(h, w)]).float()
        got = enc.encode([{"image": img, "size": (h, w)}])[0].float()
    assert got.shape == want.shape == ((h // 28) * (w // 28), 96)
    assert float((got - want).norm() / want.norm()) < 1e-4


def test_default_budgets_follow_upstream():
    enc = SpyrePixtralVisionEncoder(_config(), dtype=torch.float32)
    # 224 px a side -> (224 / 14 / 2)^2 = 64 tokens; upstream's range is (min(2048, largest), largest)
    assert enc.set_token_budgets(None, 32768) == [64]


def test_tp_shards_match_unsharded(towers):
    """shard_for_tp (upstream's parallel vision linears): two ranks with an all-reduce, run in
    threads with a barrier sum, give the unsharded tower's output."""
    import copy
    import threading

    _, _, enc = towers
    enc.set_token_budgets([16, 64], 32768)
    h, w = 112, 84
    img = torch.zeros(3, 224, 224)
    img[:, :h, :w] = torch.randn(3, h, w, generator=torch.Generator().manual_seed(7)).half().float()
    items = [{"image": img, "size": (h, w)}]
    with torch.inference_mode():
        want = enc.encode(items)[0].float()

    size, slots, out = 2, {}, {}
    barrier = threading.Barrier(size)

    def make_reduce(rank):
        def reduce(x):
            slots[rank] = x
            barrier.wait()
            total = sum(slots[r] for r in range(size))
            barrier.wait()
            return total
        return reduce

    ranks = []
    for r in range(size):
        e = copy.deepcopy(enc)
        e.shard_for_tp(r, size)
        for block in e.vision_tower.transformer.layers:
            block._tp_reduce = make_reduce(r)
            assert block.attention.n_heads == 1
        ranks.append(e)

    def run(r):
        with torch.inference_mode():
            out[r] = ranks[r].encode(items)[0].float()

    threads = [threading.Thread(target=run, args=(r,)) for r in range(size)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    for r in range(size):
        assert float((out[r] - want).norm() / want.norm()) < 1e-5
