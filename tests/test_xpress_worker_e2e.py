"""Card-free: ``--speculative-algorithm DFLASH`` with an XPress draft end to end through an in-process sglang
``Scheduler`` on the Spyre paged attention backend's host code (fp32).

Target: a tiny random dense ``Qwen3ForCausalLM`` (the Qwen3-8B family); draft: a tiny random
``Qwen3XPressModel`` checkpoint (tests/test_xpress_spyre.py's layout: block 16, taps after target layers 0/1/2,
the XPress refiner). Checks:

1. Lossless: greedy output equals the spec-free run of the same target, token for token, with
   - the drafter's own proposals (random weights: mostly rejected), and
   - an oracle that overwrites a random-length prefix of each block with the target's continuation
     (accept lengths 0..15: the bonus, the commit and the committed-rows tap handoff all run).
2. The worker is SpyreDFlashWorker driving SpyreXPressDrafter, its context rows track the committed sequence.

Card safety: eagle_harness_cpu blocks ``torch_spyre._C.start_runtime``; nothing asks for ``device="spyre"``.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ["SPYRE_DFLASH"] = "1"
os.environ["SPYRE_XPRESS_TOPC"] = "16"  # a real shortlist at the tiny vocabulary (128)
import tempfile as _tf  # noqa: E402

# The serving bench's per-round log path (dflash_worker._log_round with drafter timing) runs too.
os.environ["SPYRE_EAGLE_ROUND_LOG"] = os.path.join(_tf.mkdtemp(prefix="xpress-rounds-"), "rounds.jsonl")
import eagle_harness_cpu as cpu  # noqa: E402  (sglang first, card guard)

import math  # noqa: E402
import tempfile  # noqa: E402
from unittest.mock import patch  # noqa: E402

import pytest  # noqa: E402
import torch  # noqa: E402

BLOCK = 16
H = cpu.TARGET_HIDDEN
LAYERS = 4


def target_config() -> dict:
    return dict(architectures=["Qwen3ForCausalLM"], model_type="qwen3", vocab_size=cpu.VOCAB, hidden_size=H,
                intermediate_size=128, num_hidden_layers=LAYERS, num_attention_heads=4, num_key_value_heads=2,
                head_dim=cpu.HEAD, rms_norm_eps=1e-6, hidden_act="silu", max_position_embeddings=cpu.CTX,
                tie_word_embeddings=False, rope_theta=1_000_000.0, attention_bias=False, torch_dtype="float32",
                bos_token_id=1, eos_token_id=2)


def write_target(path: str, seed: int = 11) -> str:
    from transformers import Qwen3Config, Qwen3ForCausalLM

    cfg = dict(target_config())
    for key in ("architectures", "model_type", "torch_dtype"):
        cfg.pop(key)
    model = Qwen3ForCausalLM(Qwen3Config(**cfg)).float().eval()
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for _, p in model.named_parameters():
            if p.dim() == 1:
                p.copy_(1.0 + 0.1 * torch.randn(p.shape, generator=g))
            else:
                p.copy_(torch.randn(p.shape, generator=g) / math.sqrt(p.shape[-1]))
        model.lm_head.weight.mul_(4.0)  # peaked enough that greedy is not decided by rounding
    return cpu._save(path, target_config(), dict(model.state_dict()))


def write_xpress_draft(path: str, seed: int = 21) -> str:
    import test_xpress_spyre as tx

    g = torch.Generator().manual_seed(seed)
    I, D, nh, nkv, r, m = 96, cpu.HEAD, 4, 2, 32, 48
    V = cpu.VOCAB

    def w(*shape, s=None):
        return torch.randn(*shape, generator=g) * (s if s is not None else 1.0 / math.sqrt(shape[-1]))

    def n(k):
        return 1.0 + 0.1 * torch.randn(k, generator=g)

    sd = {"fc.weight": w(H, 3 * H), "hidden_norm.weight": n(H), "norm.weight": n(H)}
    for i in range(2):
        p = f"layers.{i}."
        sd.update({p + "input_layernorm.weight": n(H), p + "post_attention_layernorm.weight": n(H),
                   p + "self_attn.q_proj.weight": w(nh * D, H), p + "self_attn.k_proj.weight": w(nkv * D, H),
                   p + "self_attn.v_proj.weight": w(nkv * D, H), p + "self_attn.o_proj.weight": w(H, nh * D),
                   p + "self_attn.q_norm.weight": n(D), p + "self_attn.k_norm.weight": n(D),
                   p + "mlp.gate_proj.weight": w(I, H), p + "mlp.up_proj.weight": w(I, H),
                   p + "mlp.down_proj.weight": w(H, I)})
    sd.update({"xpress_head.w1.weight": w(V, r, s=0.5), "xpress_head.down_h.weight": w(r, H),
               "xpress_head.down_g.weight": w(r, H), "xpress_head.in_proj.weight": w(r, 3 * r),
               "xpress_head.mix.L": w(r, BLOCK, BLOCK, s=0.2), "xpress_head.mlp.gate_proj.weight": w(m, r),
               "xpress_head.mlp.up_proj.weight": w(m, r), "xpress_head.mlp.down_proj.weight": w(r, m),
               "xpress_head.w2.weight": w(V, r, s=0.5)})
    cfg = tx.hf_config(vocab_size=V, hidden_size=H, intermediate_size=I, num_attention_heads=nh,
                       num_key_value_heads=nkv, head_dim=D, num_target_layers=LAYERS,
                       dflash_config=dict(mask_token_id=V - 1, target_layer_ids=[0, 1, 2]),
                       max_position_embeddings=cpu.CTX)
    return cpu._save(path, cfg, sd)


load_plugins = cpu.load_plugins  # works without the eagle-harness plugin (stock SGLang 0.5.23, sgl-venv)


@pytest.fixture(scope="module")
def models():
    root = tempfile.mkdtemp(prefix="xpress-e2e-")
    return write_target(os.path.join(root, "target")), write_xpress_draft(os.path.join(root, "draft"))


PROMPT = [5, 17, 33, 9, 71, 12, 3, 44, 101, 7, 60, 22, 88, 15, 4, 39, 120, 6, 25, 11]
NEW = 48


def _spec_free(target):
    load_plugins()
    with cpu.host_spyre_kernels():
        sched = cpu.build_scheduler(cpu.server_args(target, None))
        return cpu.generate(sched, PROMPT, NEW)


def _args(target, draft):
    return cpu.server_args(target, None, speculative_algorithm="DFLASH", speculative_draft_model_path=draft,
                           speculative_draft_attention_backend="spyre_paged", speculative_num_draft_tokens=BLOCK)


@pytest.mark.parametrize("oracle", [False, True])
def test_xpress_greedy_is_lossless(models, oracle):
    target, draft = models
    want = _spec_free(target)
    reference = PROMPT + want
    g = torch.Generator().manual_seed(4)
    stats = {"rounds": 0, "planted": 0}
    from sglang_spyre_backend import xpress_spyre as xs

    original = xs.SpyreXPressDrafter.propose

    def propose(self, anchors, new_features, embeds=None):
        tokens = original(self, anchors, new_features, embeds)
        stats["rounds"] += 1
        stats["drafter"] = self
        if oracle:
            n = self.n[0]  # anchor position: the anchor is reference[n]; drafts are reference[n + 1 ..]
            k = int(torch.randint(0, BLOCK, (1,), generator=g))
            for j in range(min(k, BLOCK - 1)):
                if n + 1 + j < len(reference):
                    tokens[0, j] = reference[n + 1 + j]
                    stats["planted"] += 1
        return tokens

    load_plugins()
    with cpu.host_spyre_kernels(), patch.object(xs.SpyreXPressDrafter, "propose", propose):
        sched = cpu.build_scheduler(_args(target, draft))
        worker = getattr(sched, "draft_worker", None)
        got = cpu.generate(sched, PROMPT, NEW)
    assert got == want, f"DFLASH/XPress output differs from spec-free:\n{got}\n{want}"
    assert stats["rounds"] > 0
    if oracle:
        assert stats["rounds"] < NEW // 2, "the oracle's accepted drafts should shorten the run"
    if worker is not None:
        assert type(worker).__name__ == "SpyreDFlashWorker" and worker.xpress
    d = stats["drafter"]
    assert d.xpress_topc == 16 and d.xpress_num_passes == 6
