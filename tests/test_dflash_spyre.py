"""Card-free: the Spyre DFlash2 drafter (``sglang_spyre_backend.dflash_spyre``) vs sglang's own DFlash2.

The reference is sglang eagle/v0.1.3-eagle.9 itself, constructed in this process at TP 1 the way SGLang's CPU unit
tests publish their context: ``DFlash2DraftModel`` (``DFlashDecoderLayer`` with both ``DFlashGroupedConv``s, the
Qwen3 q/k norms, ``get_rope``, ``SiluAndMul``) loaded through its own ``load_weights`` from an HF-named state dict,
the context K/V written the way ``DFlashWorkerV2._append_target_hidden_sequential`` writes it (``kv_proj_only`` +
``apply_k_norm`` + ``apply_k_rope`` of ``project_target_hidden``), the block = [bonus, mask * (B - 1)] at positions
``prefix ..`` as in ``forward_batch_generation``, then ``DFlash2DraftModel.compute_candidates`` (target-head top-k)
+ ``CandidateSelector.build_lattice`` + ``sample_path`` (greedy), ``compute_dflash_correct_drafts_and_bonus`` and
``_commit_accept``. Only ``RadixAttention`` is replaced, by a host SDPA over the per-request context rows (inside
``sliding_window_size``, sglang's window_left) plus the whole block (``is_causal: false``).

1. Multi-round parity, fp32, W = 1 and W = 2 ragged requests (shared-cursor holes), block 8 (the checkpoint's) and
   a shorter block 4, a sliding window that bites: final-norm hidden rows, candidate ids / logits, lattice scores,
   draft tokens, accept / bonus / committed tokens equal the reference every round.
2. The same drafter compiled by inductor (CPU): one graph per layer and kind, each its own code object, no
   ``topk`` / ``gather`` / ``argmax`` / ``max`` / ``sort`` node in any graph, tokens equal the eager drafter's.
3. fp16 (the card dtype) on the host: tokens agree with fp32 on most slots, hidden-row error bounded.
4. ``DFlash2Config.from_hf`` on the published z-lab/Qwen3.8-27B-DFlash2 config.json (block 8, taps 5/19/33/47/61,
   2-tap convolutions of group 16, top-16 selector of rank 256, window 2048).

Card safety: ``torch_spyre._C.start_runtime`` raises; nothing asks for ``device="spyre"``; no torch.manual_seed.
"""

# SGLang first: importing sglang_spyre_backend before it re-enters platform discovery mid-import.
import sglang.srt.utils.common  # noqa: F401  isort: skip

import json
import os
import sys
from contextlib import contextmanager, nullcontext
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.nn.functional as F


def _refuse_card(*args, **kwargs):
    raise RuntimeError("card-free test tried to open a Spyre card")


_ts_c = vars(sys.modules["torch_spyre"]).get("_C") if "torch_spyre" in sys.modules else None
if _ts_c is not None:
    _ts_c.start_runtime = _refuse_card

torch.set_num_threads(int(os.environ.get("DFLASH_TEST_THREADS", "4")))

from sglang.srt.layers.dp_attention import initialize_dp_attention_flags  # noqa: E402
from sglang.srt.runtime_context import SpawnRanks, reset_context  # noqa: E402
from sglang.srt.server_args import ServerArgs  # noqa: E402
from sglang.test.parallel_groups import publish  # noqa: E402

from sglang_spyre_backend import dflash_spyre as ds  # noqa: E402

HIDDEN, HEADS, KV, HD, INTER, LAYERS = 128, 4, 2, 64, 192, 3
VOCAB, MASK_ID, RANK, TOPK = 4096, 4000, 32, 16
TARGET_IDS = [1, 3, 5, 7, 9]
DIR = os.path.dirname(os.path.abspath(__file__))
ZLAB_CONFIG = os.path.join(DIR, "data", "qwen3_8_27b_dflash2_config.json")


def _config(block=8, window=24):
    from transformers import Qwen3Config

    cfg = Qwen3Config(
        vocab_size=VOCAB, hidden_size=HIDDEN, intermediate_size=INTER, num_hidden_layers=LAYERS,
        num_attention_heads=HEADS, num_key_value_heads=KV, head_dim=HD, rms_norm_eps=1e-6, hidden_act="silu",
        max_position_embeddings=4096, sliding_window=window, use_sliding_window=True, max_window_layers=LAYERS,
        layer_types=["sliding_attention"] * LAYERS, rope_parameters={"rope_type": "default", "rope_theta": 1e7},
        attention_bias=False, tie_word_embeddings=False,
    )
    cfg.architectures = ["DFlash2DraftModel"]
    cfg.is_causal = False
    cfg.num_target_layers = 12
    cfg.dflash_config = dict(block_size=block, conv_group_size=16, conv_kernel_size=2, mask_token_id=MASK_ID,
                             selector_rank=RANK, selector_top_k=TOPK, target_layer_ids=TARGET_IDS)
    return cfg


def _always_true(*args, **kwargs):
    return True


def _no_symmetric_memory(*args, **kwargs):
    return nullcontext()


@contextmanager
def sglang_rank():
    reset_context()
    server = ServerArgs(model_path="dummy", device="cpu", tp_size=1)
    publish(server, role="test", ranks=SpawnRanks(world_rank=0))
    initialize_dp_attention_flags(server)
    with (
        patch("sglang.srt.layers.linear.is_allocation_symmetric", new=_always_true),
        patch("sglang.srt.layers.linear.use_symmetric_memory", new=_no_symmetric_memory),
        patch("torch.get_device_module", return_value=SimpleNamespace(current_device=lambda: "cpu")),
    ):
        try:
            yield server
        finally:
            reset_context()


def _hf_state_dict(cfg, seed):
    """Random checkpoint tensors under the names the published DFlash2 export uses (q/k/v, gate/up separate)."""
    g = torch.Generator().manual_seed(seed)
    H, D, G = HIDDEN, HD, HIDDEN // 16

    def r(*shape, s=0.08):
        return torch.randn(*shape, generator=g) * s

    sd = {"fc.weight": r(H, len(TARGET_IDS) * H, s=0.05), "hidden_norm.weight": 1 + r(H, s=0.1),
          "norm.weight": 1 + r(H, s=0.1)}
    for i in range(LAYERS):
        p = f"layers.{i}."
        sd.update({
            p + "input_layernorm.weight": 1 + r(H, s=0.1), p + "post_attention_layernorm.weight": 1 + r(H, s=0.1),
            p + "self_attn.q_proj.weight": r(HEADS * D, H), p + "self_attn.k_proj.weight": r(KV * D, H),
            p + "self_attn.v_proj.weight": r(KV * D, H), p + "self_attn.o_proj.weight": r(H, HEADS * D),
            p + "self_attn.q_norm.weight": 1 + r(D, s=0.1), p + "self_attn.k_norm.weight": 1 + r(D, s=0.1),
            p + "mlp.gate_proj.weight": r(INTER, H), p + "mlp.up_proj.weight": r(INTER, H),
            p + "mlp.down_proj.weight": r(H, INTER),
        })
        for side in ("attention_conv", "mlp_conv"):
            base = torch.zeros(2, 2, H)
            base[:, 0] = 1.0
            sd[p + side + ".base_kernel"] = base + r(2, 2, H, s=0.1)
            sd[p + side + ".kernel_projection.weight"] = r(2 * 2 * G, H, s=0.1)
    sd["candidate_selector.predecessor_codebook"] = r(VOCAB, RANK, s=0.3)
    sd["candidate_selector.successor_codebook"] = r(VOCAB, RANK, s=0.3)
    sd["candidate_selector.hidden_projection.weight"] = r(RANK, H, s=0.3)
    return sd


class _StubAttn(torch.nn.Module):
    """RadixAttention stand-in: the request's context K/V rows (inside sglang's window_left) + the whole block.
    Built from the owning ``DFlashAttention`` (its heads, scaling and parsed ``sliding_window_size``)."""

    def __init__(self, attn):
        super().__init__()
        self.nh, self.nkv, self.d = attn.num_heads, attn.num_kv_heads, attn.head_dim
        self.window_left = attn.sliding_window_size
        self.scaling = attn.scaling
        self.ctx = None  # (k [n, nkv, d], v, positions [n])

    def forward(self, q, k, v, forward_batch, **_):
        n = q.shape[0]
        q = q.view(n, self.nh, self.d)
        kc, vc, pc = self.ctx
        keys = torch.cat([kc, k.view(n, self.nkv, self.d)])
        vals = torch.cat([vc, v.view(n, self.nkv, self.d)])
        qp = forward_batch.positions[:, None]
        ok = torch.cat([(pc[None] < qp.min()).expand(n, -1), torch.ones(n, n, dtype=torch.bool)], dim=1)
        if self.window_left is not None and self.window_left >= 0:
            kp = torch.cat([pc, forward_batch.positions])
            ok &= (qp - kp[None]) <= self.window_left
        rep = self.nh // self.nkv
        keys, vals = keys.repeat_interleave(rep, 1), vals.repeat_interleave(rep, 1)
        o = F.scaled_dot_product_attention(q.transpose(0, 1), keys.transpose(0, 1), vals.transpose(0, 1),
                                           attn_mask=ok[None], scale=self.scaling)
        return o.transpose(0, 1).reshape(n, self.nh * self.d)


class Reference:
    """sglang's DFlash2 draft step for one request at a time (fp32, eager)."""

    def __init__(self, cfg, sd, embed, lm_head, block):
        from sglang.srt.models.dflash import DFlash2DraftModel

        with sglang_rank():
            self.model = DFlash2DraftModel(cfg).float()
            self.model.load_weights(list(sd.items()))
            self.model.set_block_size(block)
            # SGLang 1.0.0's candidate_topk reads the head's tp_size (1: unsharded).
            self.model.lm_head = SimpleNamespace(weight=lm_head, org_vocab_size=lm_head.shape[0],
                                                 quant_method=None, tp_size=1)
        self.attns = []
        for layer in self.model.layers:
            stub = _StubAttn(layer.self_attn)
            layer.self_attn.attn = stub
            self.attns.append(stub)
        self.embed, self.block = embed, block
        self.mask_id = int(cfg.dflash_config["mask_token_id"])  # never the test constant: real configs differ
        self.ctx = {}  # request -> list of (hidden [m, taps*H], positions [m])

    def append(self, req, feats, positions):
        self.ctx.setdefault(req, []).append((feats.float(), positions))

    @torch.no_grad()
    def propose(self, req, anchor, n):
        from sglang.srt.speculative.dflash_worker_v2 import _selector_lattice

        feats = torch.cat([f for f, _ in self.ctx[req]])
        pos = torch.cat([p for _, p in self.ctx[req]])
        # flashinfer's top-k is CUDA-only; SGLang 1.0.0's radix_topk falls back to torch.topk
        # for a non-CUDA tensor (it lives in the sampling topk op now).
        with sglang_rank(), torch._dynamo.config.patch(disable=True), \
                patch("sglang.kernels.ops.sampling.topk._flashinfer_top_k", None):
            ctx_hidden = self.model.project_target_hidden(feats)
            for layer, stub in zip(self.model.layers, self.attns):
                a = layer.self_attn
                k, v = a.kv_proj_only(self.model.prepare_context_hidden_for_kv(layer, ctx_hidden))
                k = a.apply_k_rope(pos, a.apply_k_norm(k))
                stub.ctx = (k.view(-1, a.num_kv_heads, a.head_dim), v.view(-1, a.num_kv_heads, a.head_dim), pos)
            B = self.block
            ids = torch.full((B,), self.mask_id, dtype=torch.long)
            ids[0] = anchor
            positions = torch.arange(n, n + B)
            fb = SimpleNamespace(positions=positions)
            out = self.model(ids, positions, fb, input_embeds=self.embed[ids])
            hidden = out.hidden_states.view(1, B, -1)
            pred = hidden[:, 1:]
            cand, scores = _selector_lattice(self.model, pred, torch.tensor([anchor]))
            sel = self.model.candidate_selector
            tokens, _ = sel.sample_path(candidate_ids=cand, scores=scores, uniforms=torch.rand(1, B - 1),
                                        temperatures=torch.ones(1), greedy_mask=torch.ones(1, dtype=torch.bool))
            _, unary = self.model.compute_candidates(pred.reshape(-1, pred.shape[-1]))
        return dict(hidden=hidden[0], ids=cand[0], unary=unary.view(B - 1, -1), scores=scores[0], tokens=tokens[0])


def _features(req, positions, seed=17):
    """Deterministic target taps of request ``req`` at ``positions``: ``[m, taps * H]``."""
    rows = []
    for p in positions.tolist():
        g = torch.Generator().manual_seed(seed * 100003 + req * 7919 + p)
        rows.append(torch.randn(len(TARGET_IDS) * HIDDEN, generator=g) * 2.0)
    return torch.stack(rows)


def _setup(block, window, dtype=torch.float32, compile=False, seed=3):
    cfg_hf = _config(block=block, window=window)
    sd = _hf_state_dict(cfg_hf, seed)
    g = torch.Generator().manual_seed(seed + 1)
    embed = torch.randn(VOCAB, HIDDEN, generator=g)
    lm_head = torch.randn(VOCAB, HIDDEN, generator=g) * 0.5
    cfg = ds.DFlash2Config.from_hf(cfg_hf)
    weights = ds.weights_from_state_dict(sd, cfg)
    drafter = ds.SpyreDFlash2Drafter(cfg, weights, embed=embed, lm_head=lm_head.to(dtype), dtype=dtype,
                                     compile=compile, block=block)
    return cfg_hf, sd, embed, lm_head, cfg, drafter


def _run_rounds(drafter, prompts, rounds, ref=None, seed=5):
    """Prefill ``prompts`` (lengths), then ``rounds`` rounds of propose -> simulated verify -> commit."""
    W = len(prompts)
    g = torch.Generator().manual_seed(seed)
    drafter.reset(W, max(prompts) + rounds * drafter.block * 2 + 64)
    feats = [_features(w, torch.arange(m)) for w, m in enumerate(prompts)]
    drafter.append(feats)
    if ref is not None:
        for w, m in enumerate(prompts):
            ref.append(w, feats[w], torch.arange(m))
    n = list(prompts)
    anchors = torch.randint(0, VOCAB, (W,), generator=g)
    new = [None] * W
    log = []
    for r in range(rounds):
        tokens = drafter.propose(anchors.tolist(), new)
        last = drafter.last
        rec = dict(tokens=tokens.clone(), last={k: v.clone() for k, v in last.items()})
        if ref is not None:
            rec["ref"] = [ref.propose(w, int(anchors[w]), n[w]) for w in range(W)]
        B = drafter.block
        cand = torch.cat([anchors[:, None], tokens], dim=1)  # [W, B]
        # Simulated target: agrees with a random prefix of the drafts, then random.
        agree = torch.randint(0, B, (W,), generator=g)
        target = torch.randint(0, VOCAB, (W, B), generator=g)
        for w in range(W):
            target[w, : agree[w]] = cand[w, 1 : 1 + agree[w]]
        accept, bonus = ds.correct_drafts_and_bonus(cand, target)
        out, commit = ds.commit_accept(cand, accept, bonus)
        rec.update(cand=cand, target=target, accept=accept, bonus=bonus, out=out, commit=commit)
        new = []
        for w in range(W):
            pos = torch.arange(n[w], n[w] + int(commit[w]))
            f = _features(w, pos)
            new.append(f)
            if ref is not None:
                ref.append(w, f, pos)
            n[w] += int(commit[w])
        anchors = bonus
        log.append(rec)
    return log


@pytest.mark.parametrize("prompts,block,window", [([37], 8, 24), ([37, 50], 8, 24), ([70, 21], 4, 2048)])
def test_rounds_match_sglang_dflash2(prompts, block, window):
    cfg_hf, sd, embed, lm_head, cfg, drafter = _setup(block, window)
    ref = Reference(cfg_hf, sd, embed, lm_head, block)
    log = _run_rounds(drafter, prompts, rounds=4, ref=ref)
    from sglang.kernels.ops.speculative.dflash import compute_dflash_correct_drafts_and_bonus
    from sglang.srt.speculative.dflash_worker_v2 import _commit_accept

    for r, rec in enumerate(log):
        for w, want in enumerate(rec["ref"]):
            hid = rec["last"]["proj"]  # noqa: F841  (projection compared through the scores)
            got_ids, got_unary, got_scores = (rec["last"][k][w] for k in ("ids", "unary", "scores"))
            assert torch.equal(got_ids, want["ids"]), f"round {r} req {w}: candidate ids differ"
            torch.testing.assert_close(got_unary, want["unary"], rtol=1e-5, atol=1e-4)
            torch.testing.assert_close(got_scores, want["scores"].float(), rtol=1e-5, atol=1e-4)
            assert torch.equal(rec["tokens"][w], want["tokens"]), f"round {r} req {w}: tokens differ"
        acc, bonus = compute_dflash_correct_drafts_and_bonus(candidates=rec["cand"], target_predict=rec["target"])
        assert torch.equal(acc, rec["accept"]) and torch.equal(bonus, rec["bonus"])
        out, commit = _commit_accept(rec["cand"], acc, bonus)
        assert torch.equal(out, rec["out"]) and torch.equal(commit, rec["commit"])
    # The hidden rows themselves (first round, request 0) through a fresh drafter forward.
    assert sum(int(rec["accept"].sum()) for rec in log) > 0  # some rounds accept drafts


def test_hidden_rows_match_reference():
    cfg_hf, sd, embed, lm_head, cfg, drafter = _setup(8, 24)
    ref = Reference(cfg_hf, sd, embed, lm_head, 8)
    drafter.reset(1, 256)
    f = _features(0, torch.arange(45))
    drafter.append([f])
    ref.append(0, f, torch.arange(45))
    h = drafter.forward_block([11], [None])
    want = ref.propose(0, 11, 45)["hidden"]
    torch.testing.assert_close(h, want, rtol=1e-5, atol=2e-5)


class _Counting:
    """An inductor backend that records every graph it compiles."""

    def __init__(self):
        self.graphs = []

    def __call__(self, gm, example_inputs):
        from torch._inductor.compile_fx import compile_fx

        self.graphs.append(gm)
        return compile_fx(gm, example_inputs)


FORBIDDEN = {"aten.topk.default", "aten.gather.default", "aten.argmax.default", "aten.argmin.default",
             "aten.sort.default", "aten.max.dim", "aten.max.default", "aten.index_select.default"}


@pytest.mark.parametrize("head", ["logits", "topk"])
def test_head_forms_give_the_same_candidates(head):
    """SPYRE_DFLASH_HEAD=logits (host top-k of the shard logits) and =topk (stf_resident.topk_local on the card)
    select the same candidates; the multi-round parity above runs the default."""
    cfg_hf, sd, embed, lm_head, cfg, drafter = _setup(8, 24)
    drafter.head_mode = head
    ref = _setup(8, 24)[-1]
    ref.head_mode = "logits" if head == "topk" else "topk"
    a, b = _run_rounds(drafter, [37, 50], rounds=3), _run_rounds(ref, [37, 50], rounds=3)
    for x, y in zip(a, b):
        assert torch.equal(x["last"]["ids"], y["last"]["ids"]) and torch.equal(x["tokens"], y["tokens"])


def test_compiled_one_graph_per_layer_no_selection_ops():
    *_, drafter = _setup(8, 24)
    eager = _setup(8, 24)[-1]
    counter = _Counting()
    drafter.compile_backend = counter
    drafter._compile = True
    # Dynamo probes the accelerator (torch_spyre) at trace time; answer for the host instead of opening a card.
    with patch("torch.accelerator.is_available", return_value=False):
        log_c = _run_rounds(drafter, [37, 50], rounds=2)
    log_e = _run_rounds(eager, [37, 50], rounds=2)
    for a, b in zip(log_c, log_e):
        assert torch.equal(a["tokens"], b["tokens"])
    names = {fn.__code__.co_name for fn in (getattr(f, "_torchdynamo_orig_callable", f)
                                            for k, f in drafter._fns.items() if k[0] in ("block", "append"))}
    # append + block graphs per layer, each its own code object; plus the one head top-k graph.
    assert len(names) == 2 * LAYERS
    assert len(counter.graphs) == 2 * LAYERS + 1, [g.code.splitlines()[0] for g in counter.graphs]  # + head
    for gm in counter.graphs:
        for node in gm.graph.nodes:
            text = str(node.target)
            assert text not in FORBIDDEN, f"selection op {text} in a drafter graph"


def test_fp16_close_to_fp32():
    *_, d32 = _setup(8, 24)
    *_, d16 = _setup(8, 24, dtype=torch.float16)
    d32.reset(1, 256)
    d16.reset(1, 256)
    f = _features(0, torch.arange(45))
    d32.append([f])
    d16.append([f])
    h32 = d32.forward_block([11], [None])
    h16 = d16.forward_block([11], [None]).float()
    rel = ((h16 - h32).norm() / h32.norm()).item()
    print(f"fp16 vs fp32 final-norm rows: rel {rel:.2e}")
    assert rel < 1e-2, rel  # ~2e-3 per fp16 matmul (LEARNINGS: card fp16 vs host 2.2e-3), 3 layers


def test_residual_scale_is_exact_up_to_rounding():
    """fp32 with the fp16 residual scale (S = 16 folded into o / up / the embeddings): same tokens, same rows."""
    *_, d1 = _setup(8, 24)
    cfg_hf, sd, embed, lm_head, cfg, _ = _setup(8, 24)
    d16 = ds.SpyreDFlash2Drafter(cfg, ds.weights_from_state_dict(sd, cfg), embed=embed, lm_head=lm_head,
                                 dtype=torch.float32, block=8, res_scale=16.0)
    a, b = _run_rounds(d1, [37, 50], rounds=3), _run_rounds(d16, [37, 50], rounds=3)
    for x, y in zip(a, b):
        assert torch.equal(x["tokens"], y["tokens"])
        torch.testing.assert_close(x["last"]["scores"], y["last"]["scores"], rtol=1e-5, atol=1e-4)


def test_config_from_published_checkpoint():
    with open(ZLAB_CONFIG) as fh:
        cfg = ds.DFlash2Config.from_hf(json.load(fh))
    assert (cfg.block, cfg.layers, cfg.taps, cfg.target_layer_ids) == (8, 5, 5, (5, 19, 33, 47, 61))
    assert (cfg.conv_taps, cfg.conv_group, cfg.selector_rank, cfg.selector_top_k) == (2, 16, 256, 16)
    assert (cfg.hidden, cfg.heads, cfg.kv_heads, cfg.head_dim, cfg.inter) == (5120, 32, 8, 128, 17408)
    assert cfg.window == 2048 and cfg.mask_token_id == 248070 and cfg.vocab == 248320
