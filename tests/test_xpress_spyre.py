"""Card-free: the XPress drafter (sglang_spyre_backend.xpress_spyre) against independent torch references.

1. The XPress refiner (spyre-inference's Spyre step helpers + propose_block glue) proposes the same tokens as
   upstream's torch oracle (spyre-inference tests/spec_decode/xpress_reference.merged_refine: vLLM's
   ``hidden_cache`` / ``refine_bias``), over several block widths, top-C shortlists and pass counts.
2. The DFlash backbone's final-norm block rows equal a plain re-statement of vLLM ``DFlashQwen3Model``
   (fc -> hidden_norm -> context K/V with k_norm + RoPE; [anchor, mask * 15] block attending non-causally to the
   committed context and the whole block; fused-add RMSNorm residual stream; final norm) over several rounds.
3. Checkpoint validation follows spyre-inference ``validate_dflash_config`` / ``validate_dflash_weights``.

No card: everything runs on the host in fp32.
"""

import json
import math
import os
import tempfile

import pytest
import torch
import torch.nn.functional as F

from sglang_spyre_backend import xpress_spyre as xs

H, HEADS, KV, D, INTER, LAYERS, V, BLOCK = 64, 4, 2, 64, 96, 2, 320, 16
TAPS = (0, 2, 3)
MASK = V - 1


def hf_config(**kw):
    cfg = dict(architectures=["Qwen3XPressModel"], model_type="qwen3", attention_bias=False, block_size=BLOCK,
               dflash_config=dict(mask_token_id=MASK, target_layer_ids=list(TAPS)), head_dim=D, hidden_act="silu",
               hidden_size=H, intermediate_size=INTER, layer_types=["full_attention"] * LAYERS,
               num_attention_heads=HEADS, num_hidden_layers=LAYERS, num_key_value_heads=KV, num_target_layers=4,
               rms_norm_eps=1e-6, rope_theta=1_000_000.0, tie_word_embeddings=False, vocab_size=V,
               xpress_rank=32, xpress_mlp_hidden=48, xpress_block_size=BLOCK, xpress_num_passes=6,
               sample_from_anchor=False)
    cfg.update(kw)
    return cfg


def state_dict(seed=3):
    g = torch.Generator().manual_seed(seed)

    def w(*shape, s=None):
        return torch.randn(*shape, generator=g) * (s if s is not None else 1.0 / math.sqrt(shape[-1]))

    def n(k):
        return 1.0 + 0.1 * torch.randn(k, generator=g)

    sd = {"fc.weight": w(H, len(TAPS) * H), "hidden_norm.weight": n(H), "norm.weight": n(H)}
    for i in range(LAYERS):
        p = f"layers.{i}."
        sd.update({p + "input_layernorm.weight": n(H), p + "post_attention_layernorm.weight": n(H),
                   p + "self_attn.q_proj.weight": w(HEADS * D, H), p + "self_attn.k_proj.weight": w(KV * D, H),
                   p + "self_attn.v_proj.weight": w(KV * D, H), p + "self_attn.o_proj.weight": w(H, HEADS * D),
                   p + "self_attn.q_norm.weight": n(D), p + "self_attn.k_norm.weight": n(D),
                   p + "mlp.gate_proj.weight": w(INTER, H), p + "mlp.up_proj.weight": w(INTER, H),
                   p + "mlp.down_proj.weight": w(H, INTER)})
    r, m = 32, 48
    sd.update({"xpress_head.w1.weight": w(V, r, s=0.5), "xpress_head.down_h.weight": w(r, H),
               "xpress_head.down_g.weight": w(r, H), "xpress_head.in_proj.weight": w(r, 3 * r),
               "xpress_head.mix.L": w(r, BLOCK, BLOCK, s=0.2), "xpress_head.mlp.gate_proj.weight": w(m, r),
               "xpress_head.mlp.up_proj.weight": w(m, r), "xpress_head.mlp.down_proj.weight": w(r, m),
               "xpress_head.w2.weight": w(V, r, s=0.5)})
    return sd


def write_checkpoint(path, sd=None, **kw):
    from safetensors.torch import save_file

    os.makedirs(path, exist_ok=True)
    with open(os.path.join(path, "config.json"), "w") as f:
        json.dump(hf_config(**kw), f)
    save_file({k: v.contiguous() for k, v in (sd or state_dict()).items()}, os.path.join(path, "model.safetensors"))
    return path


@pytest.fixture(scope="module")
def ckpt():
    return write_checkpoint(tempfile.mkdtemp(prefix="xpress-"))


def target_tables(seed=5):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(V, H, generator=g), torch.randn(V, H, generator=g) * 0.3  # embed, lm_head


def drafter(ckpt, topc=128, passes=None, batch=1):
    hf, cfg, backbone, head_sd = xs.load_checkpoint(ckpt)
    info = xs.validate(hf, target_hidden=H, target_vocab=V, target_layers=4, num_draft_tokens=BLOCK, topc=topc)
    head = xs.XPressHead.from_checkpoint(hf, head_sd, topc=info["topc"], dtype=torch.float32)
    embed, lm = target_tables()
    d = xs.SpyreXPressDrafter(cfg, backbone, head=head, passes=info["passes"] if passes is None else passes,
                              logits_fn=lambda x: x.float() @ lm.t(), embed=embed, dtype=torch.float32)
    d.reset(batch, 256)
    return d, hf, head, embed, lm


def feats(seed, rows):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(rows, len(TAPS) * H, generator=g)


# --------------------------------------------------------------------------- 1. refiner vs upstream oracle


@pytest.mark.parametrize("topc,passes", [(128, 6), (7, 3), (320, 2), (64, 0)])
def test_refiner_matches_upstream_oracle(ckpt, topc, passes):
    d, hf, head, embed, lm = drafter(ckpt, topc=topc, passes=passes, batch=2)
    d.append([feats(1, 37), feats(2, 21)])
    anchors = [11, 200]
    seen = {}
    orig = d.forward_block

    def spy(*a, **k):
        seen["h"] = orig(*a, **k)
        return seen["h"]

    d.forward_block = spy
    got = d.propose(anchors, [None, None])
    hidden = seen["h"].view(2, BLOCK, H)
    base = (hidden.reshape(-1, H) @ lm.t()).view(2, BLOCK, V)
    head.topc = min(topc, V)
    want = xs.merged_refine_reference(head, base, hidden, torch.tensor(anchors), passes)
    assert torch.equal(got, want), (got, want)
    if passes == 0:
        assert torch.equal(got, base[:, 1:].argmax(-1))


def test_refiner_changes_some_drafts(ckpt):
    """The refinement is not a no-op on these weights (else test 1 would not test it)."""
    d, *_ = drafter(ckpt)
    d.append([feats(1, 37)])
    tokens = d.propose([11], [None])
    assert not torch.equal(tokens, d.last["base_draft"])


# --------------------------------------------------------------------------- 2. backbone vs vLLM DFlashQwen3


def _rms(x, w, eps=1e-6):
    return w * (x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps))


def _rope(x, pos, theta=1_000_000.0):
    d = x.shape[-1]
    inv = 1.0 / theta ** (torch.arange(0, d, 2, dtype=torch.float32) / d)
    f = pos.float()[:, None] * inv[None]
    cos, sin = f.cos()[:, None], f.sin()[:, None]
    a, b = x[..., : d // 2], x[..., d // 2 :]
    return torch.cat([a * cos - b * sin, b * cos + a * sin], dim=-1)


class VllmDFlashReference:
    """vLLM ``DFlashQwen3Model`` (``precompute_and_store_context_kv`` + ``forward``) for one request."""

    def __init__(self, sd, embed):
        self.sd, self.embed = sd, embed
        self.k = [[] for _ in range(LAYERS)]
        self.v = [[] for _ in range(LAYERS)]

    def store(self, features, positions):
        sd = self.sd
        ctx = _rms(features @ sd["fc.weight"].t(), sd["hidden_norm.weight"])
        for i in range(LAYERS):
            p = f"layers.{i}.self_attn."
            k = (ctx @ sd[p + "k_proj.weight"].t()).view(-1, KV, D)
            self.k[i].append(_rope(_rms(k, sd[p + "k_norm.weight"]), positions))
            self.v[i].append((ctx @ sd[p + "v_proj.weight"].t()).view(-1, KV, D))

    def forward(self, anchor, start):
        sd = self.sd
        ids = torch.tensor([anchor] + [MASK] * (BLOCK - 1))
        pos = start + torch.arange(BLOCK)
        h, res = self.embed[ids], None
        for i in range(LAYERS):
            p = f"layers.{i}."
            res = h if res is None else h + res
            x = _rms(res, sd[p + "input_layernorm.weight"])
            a = p + "self_attn."
            q = _rope(_rms((x @ sd[a + "q_proj.weight"].t()).view(-1, HEADS, D), sd[a + "q_norm.weight"]), pos)
            kb = _rope(_rms((x @ sd[a + "k_proj.weight"].t()).view(-1, KV, D), sd[a + "k_norm.weight"]), pos)
            vb = (x @ sd[a + "v_proj.weight"].t()).view(-1, KV, D)
            k = torch.cat(self.k[i] + [kb]).repeat_interleave(HEADS // KV, dim=1)
            v = torch.cat(self.v[i] + [vb]).repeat_interleave(HEADS // KV, dim=1)
            o = F.scaled_dot_product_attention(q.transpose(0, 1), k.transpose(0, 1), v.transpose(0, 1))
            h = o.transpose(0, 1).reshape(BLOCK, HEADS * D) @ sd[a + "o_proj.weight"].t()
            res = h + res
            y = _rms(res, sd[p + "post_attention_layernorm.weight"])
            h = (F.silu(y @ sd[p + "mlp.gate_proj.weight"].t()) * (y @ sd[p + "mlp.up_proj.weight"].t())) \
                @ sd[p + "mlp.down_proj.weight"].t()
        return _rms(h + res, sd["norm.weight"])


def test_backbone_matches_vllm_dflash_over_rounds(ckpt):
    d, hf, head, embed, lm = drafter(ckpt)
    ref = VllmDFlashReference(state_dict(), embed)
    prompt = feats(9, 45)
    d.append([prompt])
    ref.store(prompt, torch.arange(45))
    n, anchor = 45, 17
    seen = {}
    orig = d.forward_block

    def spy(*a, **k):
        seen["h"] = orig(*a, **k)
        return seen["h"]

    d.forward_block = spy
    new = None
    for r, commit in enumerate([3, 1, 16, 5]):
        if new is not None:
            ref.store(new, n - new.shape[0] + torch.arange(new.shape[0]))
        d.propose([anchor], [new])
        want = ref.forward(anchor, n)
        torch.testing.assert_close(seen["h"], want, rtol=1e-4, atol=1e-4, msg=f"round {r}")
        new = feats(100 + r, commit)  # the next round's committed rows (anchor + accepted drafts)
        n += commit
        anchor = (anchor * 7 + 3) % V


# --------------------------------------------------------------------------- 3. validation


def test_validation_follows_spyre_inference(ckpt):
    hf = hf_config()
    kw = dict(target_hidden=H, target_vocab=V, target_layers=4, num_draft_tokens=BLOCK)
    assert xs.validate(hf, **kw) == {"topc": 128, "passes": 6}
    assert xs.validate(hf, **kw, topc=4096)["topc"] == V  # min(topc, vocab)
    for bad, msg in [(dict(sample_from_anchor=True), "anchor"), (dict(attention_bias=True), "bias"),
                     (dict(xpress_num_passes=-1), "nonnegative")]:
        with pytest.raises(ValueError, match=msg):
            xs.validate(hf_config(**bad), **kw)
    with pytest.raises(ValueError, match="num-draft-tokens"):
        xs.validate(hf, **{**kw, "num_draft_tokens": 8})
    with pytest.raises(ValueError, match="1 to 1024"):
        xs.validate(hf_config(vocab_size=4096), **{**kw, "target_vocab": 4096}, topc=0)
    with pytest.raises(ValueError, match="hidden size"):
        xs.validate(hf, **{**kw, "target_hidden": 128})
    sd = state_dict()
    sd.pop("layers.1.mlp.up_proj.weight")
    with pytest.raises(ValueError, match="missing"):
        xs.validate_weights(hf, sd)


def test_compiled_graphs_match_eager(ckpt):
    """compile=True (one inductor graph per backbone layer + the four XPress step graphs, each its own code
    object) proposes the same tokens as eager on the host."""
    from unittest.mock import patch

    hf, cfg, backbone, head_sd = xs.load_checkpoint(ckpt)
    embed, lm = target_tables()

    def make(compile_):
        head = xs.XPressHead.from_checkpoint(hf, head_sd, topc=32, dtype=torch.float32)
        d = xs.SpyreXPressDrafter(cfg, backbone, head=head, passes=6, logits_fn=lambda x: x.float() @ lm.t(),
                                  embed=embed, dtype=torch.float32, compile=compile_)
        d.reset(1, 256)
        d.append([feats(1, 37)])
        return d

    with patch("torch.accelerator.is_available", return_value=False):
        c = make(True)
        e = make(False)
        for r in range(3):
            new = None if r == 0 else feats(50 + r, 3)
            assert torch.equal(c.propose([11 + r], [new]), e.propose([11 + r], [new]))
    names = {getattr(f, "_torchdynamo_orig_callable", f).__name__ for f in
             (c._hidden_cache, c._prepare_feedback, c._refine_feedback, c._select_feedback)}
    assert len(names) == 4


def test_graph_bodies_equal_head_methods(ckpt):
    """The weights-as-arguments graph bodies are the XPressHead methods (what spyre-inference compiles)."""
    hf, cfg, backbone, head_sd = xs.load_checkpoint(ckpt)
    head = xs.XPressHead.from_checkpoint(hf, head_sd, topc=64, dtype=torch.float32)
    head.prepare_for_spyre("cpu")
    g = torch.Generator().manual_seed(8)
    h = torch.randn(2 * BLOCK, H, generator=g)
    want = head.project_hidden_cache(h.view(2, BLOCK, H))
    got = xs.xpress_hidden_cache(h, head.down_h.weight, head.down_g.weight, head._hidden_proj_t, BLOCK)
    torch.testing.assert_close(got, want)
    cand = torch.randint(0, V, (2 * (BLOCK - 1) * 64,), generator=g)
    prev = torch.randint(0, V, (2, BLOCK), generator=g)
    a = head.prepare_feedback(cand, prev)
    b = xs.xpress_prepare_feedback(cand, prev, head.w1.weight, head.w2.weight)
    for x, y in zip(a, b):
        torch.testing.assert_close(x, y)
    base = torch.randn(2, BLOCK - 1, 64, generator=g)
    want = head.refine_feedback(base, a[1], got, a[2])
    got2 = xs.xpress_refine_feedback(base, a[1], got, a[2], head._token_proj_t, head._mix_kjc, head.mlp_gate.weight,
                                     head.mlp_up.weight, head.mlp_down.weight)
    torch.testing.assert_close(got2, want)
