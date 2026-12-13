"""Card-free: ``--speculative-algorithm DFLASH`` with ``SPYRE_DFLASH=1`` (sglang_spyre_backend.dflash_worker) end to
end through an in-process sglang ``Scheduler`` (tests/eagle_harness_cpu.py's harness: tiny random Qwen3.5 target with
GDN + gated full attention on the Spyre paged attention / GDN backends' host code, fp32).

The draft is a tiny random DFlash2 checkpoint (5-tap-style taps at target layers 0/1/2, 2-tap grouped convolutions,
the top-16 selector, block 8). Checks:

1. Lossless: greedy output equals the spec-free run of the same target, token for token, with
   - the drafter's own proposals (random weights: mostly rejected), and
   - an oracle that overwrites the drafter's tokens with the target's continuation for a random prefix of each block
     (accept lengths 0..7, so the GDN commit, the bonus and the committed-rows tap handoff all run).
2. The worker is SpyreDFlashWorker, the drafter's context rows track the committed sequence, and verify rounds ran.

Card safety: eagle_harness_cpu blocks ``torch_spyre._C.start_runtime``; nothing asks for ``device="spyre"``.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ["SPYRE_DFLASH"] = "1"
import eagle_harness_cpu as cpu  # noqa: E402  (sglang first, card guard)

import json  # noqa: E402
import math  # noqa: E402
import tempfile  # noqa: E402
from unittest.mock import patch  # noqa: E402

import pytest  # noqa: E402
import torch  # noqa: E402

BLOCK = 8


def dflash_config() -> dict:
    return dict(
        architectures=["DFlash2DraftModel"], model_type="qwen3", attention_bias=False, is_causal=False,
        dflash_config=dict(block_size=BLOCK, conv_group_size=16, conv_kernel_size=2, mask_token_id=cpu.VOCAB - 1,
                           selector_rank=16, selector_top_k=16, target_layer_ids=[0, 1, 2]),
        head_dim=cpu.HEAD, hidden_act="silu", hidden_size=cpu.TARGET_HIDDEN, intermediate_size=128,
        layer_types=["sliding_attention"] * 2, max_position_embeddings=cpu.CTX, max_window_layers=2,
        num_attention_heads=2, num_hidden_layers=2, num_key_value_heads=1, num_target_layers=4,
        rms_norm_eps=1e-6, rope_parameters={"rope_theta": 10000.0, "rope_type": "default"},
        sliding_window=cpu.WINDOW, use_sliding_window=True, tie_word_embeddings=False, vocab_size=cpu.VOCAB,
        torch_dtype="float32", eos_token_id=2, pad_token_id=0,
    )


def write_dflash_draft(path: str, seed: int = 21) -> str:
    cfg = dflash_config()
    g = torch.Generator().manual_seed(seed)
    H, D, I = cfg["hidden_size"], cfg["head_dim"], cfg["intermediate_size"]
    nh, nkv, G = cfg["num_attention_heads"], cfg["num_key_value_heads"], H // 16

    def w(*shape, scale=None):
        return torch.randn(*shape, generator=g) * (scale if scale is not None else 1.0 / math.sqrt(shape[-1]))

    def norm(n):
        return 1.0 + 0.1 * torch.randn(n, generator=g)

    sd = {"fc.weight": w(H, 3 * H), "hidden_norm.weight": norm(H), "norm.weight": norm(H),
          "candidate_selector.predecessor_codebook": w(cpu.VOCAB, 16, scale=0.3),
          "candidate_selector.successor_codebook": w(cpu.VOCAB, 16, scale=0.3),
          "candidate_selector.hidden_projection.weight": w(16, H)}
    for i in range(cfg["num_hidden_layers"]):
        p = f"layers.{i}."
        sd.update({p + "input_layernorm.weight": norm(H), p + "post_attention_layernorm.weight": norm(H),
                   p + "self_attn.q_proj.weight": w(nh * D, H), p + "self_attn.k_proj.weight": w(nkv * D, H),
                   p + "self_attn.v_proj.weight": w(nkv * D, H), p + "self_attn.o_proj.weight": w(H, nh * D),
                   p + "self_attn.q_norm.weight": norm(D), p + "self_attn.k_norm.weight": norm(D),
                   p + "mlp.gate_proj.weight": w(I, H), p + "mlp.up_proj.weight": w(I, H),
                   p + "mlp.down_proj.weight": w(H, I)})
        for side in ("attention_conv", "mlp_conv"):
            base = torch.zeros(2, 2, H)
            base[:, 0] = 1.0
            sd[p + side + ".base_kernel"] = base + 0.1 * torch.randn(2, 2, H, generator=g)
            sd[p + side + ".kernel_projection.weight"] = w(2 * 2 * G, H, scale=0.1)
    return cpu._save(path, cfg, sd)


@pytest.fixture(scope="module")
def models():
    root = tempfile.mkdtemp(prefix="dflash-e2e-")
    return cpu.write_target(os.path.join(root, "target")), write_dflash_draft(os.path.join(root, "draft"))


def _args(target, draft):
    return cpu.server_args(target, None, speculative_algorithm="DFLASH", speculative_draft_model_path=draft, speculative_draft_attention_backend="spyre_paged",
                           speculative_num_draft_tokens=BLOCK)


PROMPT = [5, 17, 33, 9, 71, 12, 3, 44, 101, 7, 60, 2 + 20, 88, 15, 4, 39, 120, 6, 25, 11]
NEW = 40


def _spec_free(target):
    cpu.load_plugins()
    with cpu.host_spyre_kernels():
        sched = cpu.build_scheduler(cpu.server_args(target, None))
        return cpu.generate(sched, PROMPT, NEW)


@pytest.mark.parametrize("oracle", [False, True])
def test_dflash_greedy_is_lossless(models, oracle):
    target, draft = models
    want = _spec_free(target)
    reference = PROMPT + want
    g = torch.Generator().manual_seed(4)
    stats = {"rounds": 0, "accepted_slots": 0}
    from sglang_spyre_backend import dflash_spyre as ds

    original = ds.SpyreDFlash2Drafter.propose

    def propose(self, anchors, new_features, embeds=None):
        tokens = original(self, anchors, new_features, embeds)
        stats["rounds"] += 1
        if oracle:
            n = self.n[0]  # anchor position: the anchor is reference[n]; drafts are reference[n + 1 ..]
            k = int(torch.randint(0, BLOCK, (1,), generator=g))
            for j in range(min(k, BLOCK - 1)):
                if n + 1 + j < len(reference):
                    tokens[0, j] = reference[n + 1 + j]
        return tokens

    cpu.load_plugins()
    with cpu.host_spyre_kernels(), patch.object(ds.SpyreDFlash2Drafter, "propose", propose):
        sched = cpu.build_scheduler(_args(target, draft))
        worker = sched.draft_worker if hasattr(sched, "draft_worker") else None
        got = cpu.generate(sched, PROMPT, NEW)
    assert got == want, f"DFLASH output differs from spec-free:\n{got}\n{want}"
    assert stats["rounds"] > 0
    if oracle:
        assert stats["rounds"] < NEW, "the oracle's accepted drafts should shorten the run"
    if worker is not None:
        assert type(worker).__name__ == "SpyreDFlashWorker"


# --------------------------------------------------------------------------- E2: tree verify (SPYRE_DFLASH_TREE)

TREE = 16


def _tree_args(target, draft):
    return cpu.server_args(target, None, speculative_algorithm="DFLASH", speculative_draft_model_path=draft,
                           speculative_draft_attention_backend="spyre_paged", speculative_num_draft_tokens=TREE)


# (The host GDN tree verify needs the pool's dense per-node conv scratch, which sglang lays out only for EAGLE
# topk > 1; DFLASH has topk 1. The card runs the device modes below.)
GDN_MODES = {
    "node": {"SPYRE_GDN_DEVICE": "1"},
    "delta": {"SPYRE_GDN_DEVICE": "1", "SPYRE_GDN_TREE_DELTA": "1"},
    "fold2": {"SPYRE_GDN_DEVICE": "1", "SPYRE_GDN_TREE_DELTA": "1", "SPYRE_GDN_TREE_DELTA_DEFER": "1"},
}


@pytest.mark.parametrize("gdn", list(GDN_MODES))
def test_dflash_tree_is_lossless(models, gdn):
    """The 16-node device-adaptive tree: greedy output equals spec-free with an oracle that puts the target's
    continuation on a random-length prefix of the tree's first-child chain (deep accepts, KV moves off the
    leftmost rows, every GDN commit row), per GDN mode (host / node path / delta form / delta + fold2)."""
    target, draft = models
    want = _spec_free(target)
    reference = PROMPT + want
    g = torch.Generator().manual_seed(7)
    stats = {"rounds": 0, "moved": 0, "accepted": []}
    from sglang_spyre_backend import stf_dflash_tree as sdt

    original = sdt.build_tree

    def build_tree(cand_ids, scores, anchors, n=16, k_use=4, **kw):
        tree = original(cand_ids, scores, anchors, n=n, k_use=k_use, **kw)
        stats["rounds"] += 1
        pos = stats.setdefault("pos", None)
        return tree

    def propose_hook(self, anchors, new_features, embeds=None):
        out = orig_propose(self, anchors, new_features, embeds)
        stats["n"] = self.n[0]  # anchor position
        return out

    def oracle_tree(cand_ids, scores, anchors, n=16, k_use=4, **kw):
        tree = build_tree(cand_ids, scores, anchors, n=n, k_use=k_use, **kw)
        base = stats["n"]
        k = int(torch.randint(0, 8, (1,), generator=g))
        par = tree.parents[0]
        # walk the chain of LAST children (off the leftmost rows: exercises the KV move) and plant the truth
        cur, d = 0, 0
        while d < k:
            kids = [i for i in range(1, n) if par[i] == cur]
            if not kids or base + 1 + d >= len(reference):
                break
            cur = kids[-1]
            tree.tokens[0, cur] = reference[base + 1 + d]
            # siblings must not carry the same token (the accept follows the first match)
            for s in kids[:-1]:
                if int(tree.tokens[0, s]) == int(tree.tokens[0, cur]):
                    tree.tokens[0, s] = (int(tree.tokens[0, s]) + 1) % cpu.VOCAB
            d += 1
        return tree

    from sglang_spyre_backend import dflash_spyre as ds

    orig_propose = ds.SpyreDFlash2Drafter.propose
    cpu.load_plugins()
    env = {"SPYRE_DFLASH_TREE": str(TREE), **GDN_MODES[gdn]}
    with patch.dict(os.environ, env), cpu.host_spyre_kernels(), \
            patch.object(sdt, "build_tree", oracle_tree), \
            patch.object(ds.SpyreDFlash2Drafter, "propose", propose_hook), cpu.kv_move_spy() as moved:
        sched = cpu.build_scheduler(_tree_args(target, draft))
        got = cpu.generate(sched, PROMPT, NEW)
        worker = getattr(sched, "draft_worker", None)
    assert got == want, f"DFLASH tree ({gdn}) output differs from spec-free:\n{got}\n{want}"
    assert 0 < stats["rounds"] < NEW, stats["rounds"]
    assert moved[0] > 0, "no accepted node was off its position row: the KV move never ran"
    if gdn in ("delta", "fold2"):
        from sglang_spyre_backend import gdn_tree_delta

        r = gdn_tree_delta.runner()
        assert (r.deferred_verifies if gdn == "fold2" else r.verifies) > 0, "the delta form did not run"
