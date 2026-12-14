"""Card-free: the Spyre Ministral-3 attention (Llama-4 scale on the host, applied before rope;
spyre-inference models/mistral.py) equals SGLang's Ministral3Attention.forward (scale after rope)."""

import types

import pytest
import torch

pytest.importorskip("sglang")
from sglang.srt.layers.rotary_embedding import get_rope  # noqa: E402

from sglang_spyre_backend import mistral  # noqa: E402

ministral3 = pytest.importorskip("sglang.srt.models.ministral3")


def _fake_attention(beta):
    g = torch.Generator().manual_seed(0)  # not torch.manual_seed: it would start the Spyre runtime
    heads, kv_heads, head_dim, hidden = 4, 2, 128, 256
    rope_params = {"beta_fast": 32.0, "beta_slow": 1.0, "factor": 16.0, "llama_4_scaling_beta": beta,
                   "mscale": 1.0, "mscale_all_dim": 1.0, "original_max_position_embeddings": 16384,
                   "rope_theta": 1e9, "rope_type": "yarn", "type": "yarn"}
    rotary = get_rope(head_dim, rotary_dim=head_dim, max_position=262144, base=1e9,
                      rope_scaling=rope_params, is_neox_style=True)
    qkv = torch.nn.Linear(hidden, (heads + 2 * kv_heads) * head_dim, bias=False)
    o = torch.nn.Linear(heads * head_dim, hidden, bias=False)
    with torch.no_grad():
        for lin in (qkv, o):
            lin.weight.copy_(torch.randn(lin.weight.shape, generator=g) * lin.weight.shape[1] ** -0.5)
    seen = {}

    def attn(q, k, v, fb):
        seen["q"], seen["k"] = q.clone(), k.clone()
        return q

    return types.SimpleNamespace(
        qkv_proj=lambda x: (qkv(x), None), o_proj=lambda x: (o(x), None), rotary_emb=rotary, attn=attn,
        q_size=heads * head_dim, kv_size=kv_heads * head_dim, num_heads=heads, head_dim=head_dim,
        llama_4_scaling_beta=beta, max_position_embeddings=16384,
    ), seen, hidden


def test_scale_before_rope_matches_sglang():
    mistral._register_op()
    self, seen, hidden = _fake_attention(0.1)
    positions = torch.tensor([0, 5, 16383, 16384, 40000, 100000, 200000])
    x = torch.randn(positions.shape[0], hidden, generator=torch.Generator().manual_seed(1))
    with torch.inference_mode():
        orig = getattr(ministral3.Ministral3Attention, "_sglang_forward", ministral3.Ministral3Attention.forward)
        want = orig(self, positions, x, None)
        q_want = seen["q"]
        mistral.reset_llama4_scale_cache()
        got = mistral._spyre_ministral3_attention_forward(self, positions, x, None)
        q_got = seen["q"]
    # The op returns the scale in fp16 (the device dtype, as upstream), SGLang casts it to q's dtype.
    assert torch.allclose(q_got, q_want, rtol=2e-3, atol=1e-4)
    assert torch.allclose(got, want, rtol=2e-3, atol=1e-3)
    # the scale actually differs from 1 past original_max_position_embeddings
    s = mistral._llama4_scale_host(positions, 0.1, 16384).flatten()
    assert s[0] == 1 and s[-1] > 1.2
