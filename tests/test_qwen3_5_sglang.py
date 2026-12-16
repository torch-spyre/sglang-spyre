"""Card-free: SGLang Qwen3.5 layers with the Spyre overrides vs HuggingFace.

Everything runs on CPU in fp32, in this process: no Engine, no subprocess, no
torch_spyre, no device="spyre". SGLang's process context is published the way
its own CPU unit tests do (``sglang.test.parallel_groups.publish``), so the
real ``Qwen3_5*`` constructors and weight loaders run, at TP=1 and per rank of
TP=4 / TP=2 (row-parallel partials are summed by hand, standing in for the
layer boundary's all-reduce).

1. ``Qwen3_5GatedDeltaNet`` through ``spyre_gdn_forward`` +
   ``torch.ops.sglang_spyre.gdn_core`` + ``SpyreGDNAttnBackend`` over a real
   ``HybridReqToTokenPool`` / ``MambaPool``: ragged two-request prefill, a
   chunked-prefill continuation, batched decode with bucket-padding rows;
   outputs and pool states vs HF ``Qwen3_5GatedDeltaNet`` + ``DynamicCache``.
2. Speculative verify: 4 draft tokens with per-step intermediates, commit of
   accepted length 2 through ``HybridLinearAttnBackend.update_mamba_state_after_mtp_verify``
   (Triton scatter swapped for torch) == two sequential decodes; EAGLE tree
   verify (topk 2) follows each row's parent and commits the accepted path.
3. ``Qwen3_5AttentionDecoderLayer.self_attention`` in the Spyre form (regrouped
   q/gate rows, permuted partial RoPE as a full-head 2x2 rotation) vs HF
   ``Qwen3_5Attention``.
4. A tiny ``Qwen3_5ForCausalLM`` (GDN + full-attention layers) loaded with
   SGLang's ``load_weights`` from an HF state dict, run through SGLang's layer
   boundaries under a forward context with ``HybridLinearAttnBackend``
   (full attention: a host reference backend) vs HF ``Qwen3_5ForCausalLM``.
"""

# SGLang first: importing sglang_spyre_backend before it re-enters platform
# discovery mid-import.
import sglang.srt.utils.common  # noqa: F401  isort: skip

import os
import sys
from contextlib import contextmanager, nullcontext
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.nn.functional as F

torch.set_num_threads(int(os.environ.get("GDN_TEST_THREADS", "8")))
# fp32 conv states for an exact comparison (Spyre serving uses fp16, see
# qwen3_5.force_text_only; SGLang's default is bf16).
os.environ["SGLANG_MAMBA_CONV_DTYPE"] = "float32"

from sglang.srt.configs.qwen3_5 import Qwen3_5TextConfig as SglQwen3_5TextConfig  # noqa: E402
from sglang.srt.layers.dp_attention import initialize_dp_attention_flags  # noqa: E402
from sglang.srt.mem_cache.memory_pool import HybridReqToTokenPool  # noqa: E402
from sglang.srt.model_executor.forward_batch_info import ForwardBatch, ForwardMode  # noqa: E402
from sglang.srt.runtime_context import SpawnRanks, reset_context  # noqa: E402
from sglang.srt.server_args import ServerArgs  # noqa: E402
from sglang.test.parallel_groups import publish  # noqa: E402
from transformers import DynamicCache  # noqa: E402
from transformers.models.qwen3_5 import modeling_qwen3_5 as hf  # noqa: E402
from transformers.models.qwen3_5.configuration_qwen3_5 import (  # noqa: E402
    Qwen3_5TextConfig as HfQwen3_5TextConfig,
)

from sglang_spyre_backend import gdn_backend, qwen3_5  # noqa: E402


def _refuse_card(*args, **kwargs):
    raise RuntimeError("card-free test tried to open a Spyre card")


# Platform discovery imports torch_spyre; anything that lazily starts its
# runtime (e.g. torch.manual_seed seeding every custom device) would open a
# card that a running job may own. Fail instead. vars() avoids torch_spyre's
# module __getattr__, which itself opens the card.
_ts_c = vars(sys.modules["torch_spyre"]).get("_C") if "torch_spyre" in sys.modules else None
if _ts_c is not None:
    _ts_c.start_runtime = _refuse_card

# Qwen3.8-27B head ratios scaled down (16 k-heads / 48 v-heads -> 4 / 12;
# attention 24 q / 4 kv heads -> 4 / 2; head_dim 256 / rotary 64 -> 16 / 4).
HK, HV, DK, DV, HIDDEN, KCONV = 4, 12, 16, 8, 32, 4
NH, NKV, HD = 4, 2, 16
ROPE = {
    "rope_type": "default",
    "rope_theta": 10000.0,
    "partial_rotary_factor": 0.25,
    "mrope_section": [1, 1, 0],
    "mrope_interleaved": True,
}


def _cfg_kwargs(num_layers=1, interval=4):
    return dict(
        vocab_size=96,
        hidden_size=HIDDEN,
        intermediate_size=48,
        num_hidden_layers=num_layers,
        num_attention_heads=NH,
        num_key_value_heads=NKV,
        head_dim=HD,
        linear_num_key_heads=HK,
        linear_num_value_heads=HV,
        linear_key_head_dim=DK,
        linear_value_head_dim=DV,
        linear_conv_kernel_dim=KCONV,
        full_attention_interval=interval,
        layer_types=[
            "full_attention" if (i + 1) % interval == 0 else "linear_attention"
            for i in range(num_layers)
        ],
        rms_norm_eps=1e-6,
        hidden_act="silu",
        max_position_embeddings=256,
        tie_word_embeddings=False,
    )


def _hf_config(**kw):
    cfg = HfQwen3_5TextConfig(**_cfg_kwargs(**kw), rope_parameters=dict(ROPE))
    cfg._attn_implementation = "eager"
    return cfg


def _sgl_config(**kw):
    cfg = SglQwen3_5TextConfig(
        **_cfg_kwargs(**kw),
        partial_rotary_factor=0.25,
        rope_parameters=dict(ROPE),
        torch_dtype=torch.float32,
    )
    cfg.model_type = "qwen3_5_text"
    return cfg


def _randomize(module, seed):
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for name, p in module.named_parameters():
            p.copy_(torch.randn(p.shape, generator=g) * 0.3)
            if name.endswith("A_log"):
                p.copy_(torch.empty(p.shape).uniform_(0.01, 2.0, generator=g).log())
            elif name.endswith("norm.weight") and p.dim() == 1 and "linear_attn" in name:
                p.copy_(1.0 + 0.2 * torch.randn(p.shape, generator=g))
    return module


def _close(a, b, tol=3e-5):
    assert a.shape == b.shape, (a.shape, b.shape)
    err = (a - b).abs().max().item()
    scale = max(b.abs().max().item(), 1.0)
    assert err <= tol * scale, f"max abs err {err:.3e} (ref max {scale:.3e})"


def _always_true(*args, **kwargs):
    return True


def _no_symmetric_memory(*args, **kwargs):
    return nullcontext()


@contextmanager
def sglang_rank(tp_size=1, rank=0, **server_kw):
    """Publish SGLang's process context for one TP rank (no process group)."""
    reset_context()
    server = ServerArgs(model_path="dummy", device="cpu", tp_size=tp_size, **server_kw)
    publish(server, role="test", ranks=SpawnRanks(world_rank=rank))
    initialize_dp_attention_flags(server)
    with (
        # Plain functions, not Mocks, so Dynamo can trace through them.
        patch("sglang.srt.layers.linear.is_allocation_symmetric", new=_always_true),
        patch("sglang.srt.layers.linear.use_symmetric_memory", new=_no_symmetric_memory),
    ):
        try:
            yield server
        finally:
            reset_context()


def _host_device_module():
    """Constructors ask ``torch.get_device_module()`` for the current device; on
    this host that is torch_spyre's module, so answer for the CPU instead (as
    SGLang's own CPU tests do). Only around construction: Dynamo inspects it."""
    return patch(
        "torch.get_device_module",
        return_value=SimpleNamespace(current_device=lambda: "cpu"),
    )


@pytest.fixture(scope="module", autouse=True)
def _installed():
    qwen3_5.install()
    yield


# ---------------------------------------------------------------------------
# helpers: weights, pools, batches
# ---------------------------------------------------------------------------


def _load_gdn(module, hf_mod):
    sd = {k: v.detach().clone() for k, v in hf_mod.state_dict().items()}
    qkvz = module.in_proj_qkvz.weight
    qkvz.weight_loader(qkvz, sd["in_proj_qkv.weight"], (0, 1, 2))
    qkvz.weight_loader(qkvz, sd["in_proj_z.weight"], 3)
    ba = module.in_proj_ba.weight
    ba.weight_loader(ba, sd["in_proj_b.weight"], 0)
    ba.weight_loader(ba, sd["in_proj_a.weight"], 1)
    conv = module.conv1d.weight
    conv.weight_loader(conv, sd["conv1d.weight"])
    module.A_log.weight_loader(module.A_log, sd["A_log"])
    module.dt_bias.weight_loader(module.dt_bias, sd["dt_bias"])
    module.norm.weight.data.copy_(sd["norm.weight"])
    out = module.out_proj.weight
    out.weight_loader(out, sd["out_proj.weight"])


def _make_pool(cfg, *, size=4, draft_tokens=None, topk=1):
    params = cfg.mamba2_cache_params
    return HybridReqToTokenPool(
        size=size,
        mamba_size=size,
        mamba_spec_state_size=size,
        max_context_len=256,
        device="cpu",
        enable_memory_saver=False,
        cache_params=params,
        mamba_layer_ids=list(cfg.linear_layer_ids),
        enable_mamba_extra_buffer=False,
        speculative_num_draft_tokens=draft_tokens,
        # topk 1: SGLang dedups the conv scratch into overlapping chain windows;
        # topk > 1 (tree): one dense window per draft row.
        speculative_eagle_topk=topk if draft_tokens else None,
        enable_overlap_schedule=False,
    )


class _FakeTokenKVPool:
    """What SGLang 1.0.0's MambaAttnBackendBase reads off the KV pool: its
    layer router (state layers bound to the mamba pool, as
    ``StateStorage.bind_routes`` does) and its token id spaces."""

    layer_transfer_counter = None
    start_layer = 0
    follows_target_swa_ids = False

    def id_spaces(self):
        from sglang.srt.mem_cache.kv.alloc.id_space import IdSpace, IdSpaceKind

        return {IdSpaceKind.FULL: IdSpace(key=("full", None))}


def _fake_token_kv_pool(pool):
    from sglang.srt.mem_cache.kv.decl import STATE_PART
    from sglang.srt.mem_cache.kv.router import KVLayerRouter

    token_pool = _FakeTokenKVPool()
    router = KVLayerRouter.from_layer_maps(token_pool, [])
    router.bind_part(
        sub_pool=pool.state_sub_pool,
        part=STATE_PART,
        view=pool.mamba_pool,
        indices=pool.mamba_map,
    )
    token_pool.layer_router = router
    return token_pool


def _make_backend(pool, server):
    from sglang.srt.mem_cache.kv.alloc.runner_ids import RunnerIds

    token_to_kv_pool = _fake_token_kv_pool(pool)
    runner = SimpleNamespace(
        server_args=server,
        device="cpu",
        is_draft_worker=False,
        req_to_token_pool=pool,
        token_to_kv_pool=token_to_kv_pool,
        model_config=SimpleNamespace(hf_text_config=SimpleNamespace(mamba_chunk_size=64)),
    )
    runner.runner_ids = RunnerIds(
        req_to_token=pool.req_to_token,
        token_to_kv_pool_allocator=None,
        token_to_kv_pool=token_to_kv_pool,
        page_size=1,
        device="cpu",
    )
    return gdn_backend.SpyreGDNAttnBackend(runner)


def _batch(mode, req_rows, *, lens=None, prefix=None, draft=None, pad=0):
    bs = len(req_rows)
    if mode == ForwardMode.DECODE:
        n = bs
    elif mode == ForwardMode.TARGET_VERIFY:
        n = bs * draft
    else:
        n = sum(lens)
    n_rows = n + pad
    fb = ForwardBatch(
        forward_mode=mode,
        batch_size=bs,
        input_ids=torch.zeros(n_rows, dtype=torch.long),
        req_pool_indices=torch.tensor(req_rows, dtype=torch.int64),
        seq_lens=torch.ones(bs, dtype=torch.int64),
        out_cache_loc=torch.zeros(n, dtype=torch.int64),
        seq_lens_sum=bs,
    )
    if mode.is_extend() and mode != ForwardMode.TARGET_VERIFY:
        starts = [sum(lens[:i]) for i in range(bs)]
        fb.extend_seq_lens = torch.tensor(lens, dtype=torch.int32)
        fb.extend_prefix_lens = torch.tensor(prefix, dtype=torch.int32)
        fb.extend_start_loc = torch.tensor(starts, dtype=torch.int32)
        fb.extend_seq_lens_cpu = list(lens)
        fb.extend_prefix_lens_cpu = list(prefix)
    if mode == ForwardMode.TARGET_VERIFY:
        fb.spec_info = SimpleNamespace(draft_token_num=draft, ragged_verify_layout=None)
    return fb


def _tree_batch(next_token, next_sibling, req_rows=(0,)):
    t = len(next_token)
    fb = _batch(ForwardMode.TARGET_VERIFY, list(req_rows), draft=t)
    fb.spec_info.retrieve_next_token = torch.tensor([next_token] * len(req_rows))
    fb.spec_info.retrieve_next_sibling = torch.tensor([next_sibling] * len(req_rows))
    return fb


def _hf_gdn(seed=0):
    cfg = _hf_config()
    mod = hf.Qwen3_5GatedDeltaNet(cfg, layer_idx=0).float().eval()
    _randomize(mod, seed)
    with torch.no_grad():
        mod.norm.weight.copy_(1.0 + 0.2 * torch.randn(DV))
    return cfg, mod


def _hf_run(mod, cfg, h, chunks):
    """HF reference over ``chunks`` ([(start, end), ...]) of one sequence."""
    cache = DynamicCache(config=cfg)
    outs = []
    with torch.no_grad():
        for s, e in chunks:
            outs.append(mod(h[None, s:e], cache_params=cache)[0])
    layer = cache.layers[0]
    # HF conv cache keeps K inputs (SGLang K-1); HF ssm is [HV, K, V] (SGLang [HV, V, K]).
    return torch.cat(outs), layer.conv_states[0][0, :, 1:], layer.recurrent_states[0][0].transpose(-1, -2)


# ---------------------------------------------------------------------------
# 1. GDN layer vs HF: prefill (ragged + continuation) and padded batched decode
# ---------------------------------------------------------------------------


def _build_gdn_rank(hf_mod, tp, rank, draft_tokens=None, size=4, topk=1):
    from sglang.srt.models.qwen3_5 import Qwen3_5GatedDeltaNet

    cfg = _sgl_config()
    with _host_device_module():
        module = Qwen3_5GatedDeltaNet(cfg, layer_id=0).float().eval()
    _load_gdn(module, hf_mod)
    qwen3_5.prepare_gdn_layer(module)
    pool = _make_pool(cfg, draft_tokens=draft_tokens, size=size, topk=topk)
    return cfg, module, pool


def _run_schedule(module, backend, pool, schedule, hs):
    """Run ``schedule``: list of (mode, [(req, slot_tokens)], pad) steps."""
    outs = {}
    with torch.no_grad():
        for mode, reqs, pad in schedule:
            rows = [r for r, _ in reqs]
            if mode == ForwardMode.DECODE:
                toks = [hs[r][t : t + 1] for r, (t, _) in reqs]
                fb = _batch(mode, rows, pad=pad)
            else:
                toks = [hs[r][s:e] for r, (s, e) in reqs]
                fb = _batch(
                    mode, rows, lens=[e - s for _, (s, e) in reqs],
                    prefix=[s for _, (s, _e) in reqs], pad=pad,
                )
            x = torch.cat(toks + [torch.zeros(pad, HIDDEN)])
            backend.init_forward_metadata(fb)
            y = module(x, fb)
            assert y.shape == (x.shape[0], HIDDEN)
            if pad:
                assert y[-pad:].abs().max().item() == 0.0, "bucket-padding rows must be inert"
            off = 0
            for r, _ in reqs:
                n = 1 if mode == ForwardMode.DECODE else _[1] - _[0]
                outs.setdefault(r, []).append(y[off : off + n])
                off += n
    return {r: torch.cat(v) for r, v in outs.items()}


def _schedule(len0, len1, split0, decode_steps):
    """req 0: prefill in two chunks (continuation); req 1: one chunk; then decode."""
    sched = [
        (ForwardMode.EXTEND, [(0, (0, split0)), (1, (0, len1))], 0),
        (ForwardMode.EXTEND, [(0, (split0, len0))], 3),
    ]
    for i in range(decode_steps):
        sched.append((ForwardMode.DECODE, [(0, (len0 + i, None)), (1, (len1 + i, None))], 2))
    return sched


@pytest.mark.parametrize("len0,len1,split0", [(9, 3, 5), (70, 37, 40)])
def test_gdn_layer_tp1_matches_hf(len0, len1, split0):
    hf_cfg, hf_mod = _hf_gdn(seed=1)
    steps = 3
    g = torch.Generator().manual_seed(2)
    hs = {0: torch.randn(len0 + steps, HIDDEN, generator=g), 1: torch.randn(len1 + steps, HIDDEN, generator=g)}
    ref0 = _hf_run(hf_mod, hf_cfg, hs[0], [(0, split0), (split0, len0)] + [(t, t + 1) for t in range(len0, len0 + steps)])
    ref1 = _hf_run(hf_mod, hf_cfg, hs[1], [(0, len1)] + [(t, t + 1) for t in range(len1, len1 + steps)])

    with sglang_rank(1, 0) as server:
        cfg, module, pool = _build_gdn_rank(hf_mod, 1, 0)
        # request rows 1, 2 -> mamba slots 3, 1 (non-identity on purpose)
        pool.req_index_to_mamba_index_mapping[torch.tensor([1, 2])] = torch.tensor([3, 1]).to(
            pool.req_index_to_mamba_index_mapping.dtype
        )
        backend = _make_backend(pool, server)
        sched = [
            (mode, [(r + 1, span) for r, span in reqs], pad)
            for mode, reqs, pad in _schedule(len0, len1, split0, steps)
        ]
        outs = _run_schedule(module, backend, pool, sched, {1: hs[0], 2: hs[1]})
        cache = pool.mamba_pool.mamba2_layer_cache(pool.mamba_map[0])
        for row, slot, ref in ((1, 3, ref0), (2, 1, ref1)):
            _close(outs[row], ref[0])
            _close(cache.conv[0][slot].float(), ref[1])
            _close(cache.temporal[slot], ref[2])


@pytest.mark.parametrize("tp", [2, 4])
def test_gdn_layer_tp_partials_sum_to_hf(tp):
    hf_cfg, hf_mod = _hf_gdn(seed=3)
    len0, len1, split0, steps = 21, 6, 13, 2
    g = torch.Generator().manual_seed(4)
    hs = {0: torch.randn(len0 + steps, HIDDEN, generator=g), 1: torch.randn(len1 + steps, HIDDEN, generator=g)}
    ref0 = _hf_run(hf_mod, hf_cfg, hs[0], [(0, split0), (split0, len0)] + [(t, t + 1) for t in range(len0, len0 + steps)])
    ref1 = _hf_run(hf_mod, hf_cfg, hs[1], [(0, len1)] + [(t, t + 1) for t in range(len1, len1 + steps)])
    total = {}
    ssm_parts = []
    for rank in range(tp):
        with sglang_rank(tp, rank) as server:
            cfg, module, pool = _build_gdn_rank(hf_mod, tp, rank)
            assert module.in_proj_qkvz.weight.shape[0] == (2 * HK * DK + 2 * HV * DV) // tp
            pool.req_index_to_mamba_index_mapping[torch.tensor([0, 1])] = torch.tensor([1, 2]).to(
                pool.req_index_to_mamba_index_mapping.dtype
            )
            backend = _make_backend(pool, server)
            outs = _run_schedule(module, backend, pool, _schedule(len0, len1, split0, steps), hs)
            for r, y in outs.items():
                total[r] = total.get(r, 0) + y  # the layer boundary's all-reduce
            ssm_parts.append(pool.mamba_pool.mamba2_layer_cache(pool.mamba_map[0]).temporal[1].clone())
    _close(total[0], ref0[0])
    _close(total[1], ref1[0])
    _close(torch.cat(ssm_parts, dim=0), ref0[2])


# ---------------------------------------------------------------------------
# 2. verify with intermediates + commit of accepted length 2
# ---------------------------------------------------------------------------


def _hybrid(backend, full_layers=()):
    from sglang.srt.layers.attention.hybrid_linear_attn_backend import HybridLinearAttnBackend

    class _NoFullAttn:
        token_to_kv_pool = None
        runner_ids = None
        needs_cpu_seq_lens = False
        use_captured_forward_metadata_for_breakable_cuda_graph = False
        req_to_token_pool = backend.req_to_token_pool

        def init_forward_metadata(self, forward_batch):
            pass

    return HybridLinearAttnBackend(_NoFullAttn(), backend, list(full_layers))


def test_verify_then_commit_accept_two_equals_sequential_decode():
    hf_cfg, hf_mod = _hf_gdn(seed=5)
    prefill, draft = 11, 4
    g = torch.Generator().manual_seed(6)
    h = torch.randn(prefill + draft + 1, HIDDEN, generator=g)
    with sglang_rank(1, 0, speculative_algorithm=None) as server:
        cfg, module, pool = _build_gdn_rank(hf_mod, 1, 0, draft_tokens=draft)
        assert pool.mamba_pool.mamba_cache.intermediate_ssm is not None
        mapping = pool.req_index_to_mamba_index_mapping
        mapping[torch.tensor([0, 1])] = torch.tensor([2, 3]).to(mapping.dtype)  # A: slot 2, B: slot 3
        backend = _make_backend(pool, server)
        hybrid = _hybrid(backend)
        cache = pool.mamba_pool.mamba2_layer_cache(pool.mamba_map[0])
        with torch.no_grad():
            # Same prompt into both requests.
            fb = _batch(ForwardMode.EXTEND, [0, 1], lens=[prefill, prefill], prefix=[0, 0])
            hybrid.init_forward_metadata(fb)
            module(torch.cat([h[:prefill], h[:prefill]]), fb)
            conv_before = cache.conv[0][2].clone()
            ssm_before = cache.temporal[2].clone()

            # A: verify 4 draft tokens (with 2 bucket-padding rows).
            fb = _batch(ForwardMode.TARGET_VERIFY, [0], draft=draft, pad=2)
            hybrid.init_forward_metadata(fb)
            y_verify = module(torch.cat([h[prefill : prefill + draft], torch.zeros(2, HIDDEN)]), fb)
            # verify does not touch the committed state
            assert torch.equal(cache.conv[0][2], conv_before)
            assert torch.equal(cache.temporal[2], ssm_before)

            # B: the same 4 tokens as sequential decodes.
            seq_out, seq_ssm, seq_conv = [], [], []
            for t in range(prefill, prefill + draft):
                fb = _batch(ForwardMode.DECODE, [1])
                hybrid.init_forward_metadata(fb)
                seq_out.append(module(h[t : t + 1], fb))
                seq_ssm.append(cache.temporal[3].clone())
                seq_conv.append(cache.conv[0][3].clone())
            _close(y_verify[:draft], torch.cat(seq_out))
            inter = pool.mamba_pool.mamba_cache
            for t in range(draft):
                _close(inter.intermediate_ssm[0, 0, t], seq_ssm[t])
                _close(inter.intermediate_conv_window[0][0, 0, t].float(), seq_conv[t].float())

            # Commit accepted length 2 (last correct step 1) for A, as
            # spec_utils does after a verify (metadata of the verify forward).
            fb = _batch(ForwardMode.TARGET_VERIFY, [0], draft=draft)
            hybrid.init_forward_metadata(fb)
            hybrid.update_mamba_state_after_mtp_verify(
                last_correct_step_indices=torch.tensor([1]),
                mamba_track_indices=None,
                mamba_steps_to_track=None,
                model=None,
                req_pool_indices=torch.tensor([0]),
            )
            _close(cache.temporal[2], seq_ssm[1])
            _close(cache.conv[0][2].float(), seq_conv[1].float())

            # Reference C: rebuild B's state after exactly 2 decodes and compare
            # the next decode token from A and C.
            mapping[torch.tensor([2])] = torch.tensor([1]).to(mapping.dtype)
            fb = _batch(ForwardMode.EXTEND, [2], lens=[prefill + 2], prefix=[0])
            hybrid.init_forward_metadata(fb)
            module(h[: prefill + 2], fb)
            _close(cache.temporal[1], cache.temporal[2])
            nxt = h[prefill + 2 : prefill + 3]
            fb = _batch(ForwardMode.DECODE, [0, 2])
            hybrid.init_forward_metadata(fb)
            y = module(torch.cat([nxt, nxt]), fb)
            _close(y[0:1], y[1:2])


def test_commit_scatter_is_patched_for_host_tensors():
    from sglang.srt.layers.attention import hybrid_linear_attn_backend as hmod

    assert getattr(hmod.scatter_mamba_states_after_mtp_verify, "_spyre_original", None) is not None
    # Two layers, 3 slots (+1), 2 steps; rows 0/1 commit steps 1/0 into slots 2/0, row 2 is padding.
    temporal = torch.zeros(2, 4, 3, 2, 2)
    inter = torch.randn(2, 4, 2, 3, 2, 2)
    conv = [torch.zeros(2, 4, 5, 3)]
    win = [torch.randn(2, 4, 2, 5, 3)]
    caches = SimpleNamespace(temporal=temporal, intermediate_ssm=inter, conv=conv, intermediate_conv_window=win)
    hmod.scatter_mamba_states_after_mtp_verify(
        caches, torch.tensor([2, 0, -1]), torch.tensor([1, 0, 1]), None, None
    )
    assert torch.equal(temporal[:, 2], inter[:, 0, 1])
    assert torch.equal(temporal[:, 0], inter[:, 1, 0])
    assert torch.equal(conv[0][:, 2], win[0][:, 0, 1])
    assert temporal[:, 1].abs().sum() == 0 and temporal[:, 3].abs().sum() == 0


# ---------------------------------------------------------------------------
# 3. full attention: q/gate split + permuted partial RoPE vs HF
# ---------------------------------------------------------------------------


class _CausalHostAttention(torch.nn.Module):
    """Stand-in for RadixAttention on one sequence: causal GQA SDPA."""

    def __init__(self, nh, nkv, hd, scaling):
        super().__init__()
        self.nh, self.nkv, self.hd, self.scaling = nh, nkv, hd, scaling

    def forward(self, q, k, v, forward_batch=None, **kw):
        n = q.shape[0]
        q = q.view(n, self.nh, self.hd).transpose(0, 1)
        k = k.view(n, self.nkv, self.hd).transpose(0, 1).repeat_interleave(self.nh // self.nkv, 0)
        v = v.view(n, self.nkv, self.hd).transpose(0, 1).repeat_interleave(self.nh // self.nkv, 0)
        o = F.scaled_dot_product_attention(q, k, v, is_causal=True, scale=self.scaling)
        return o.transpose(0, 1).reshape(n, -1)


def _hf_attention(seed):
    cfg = _hf_config(num_layers=4, interval=4)
    attn = hf.Qwen3_5Attention(cfg, layer_idx=3).float().eval()
    _randomize(attn, seed)
    rot = hf.Qwen3_5TextRotaryEmbedding(cfg)
    return cfg, attn, rot


def _load_attention(layer, hf_attn):
    sd = {k: v.detach().clone() for k, v in hf_attn.state_dict().items()}
    qkv = layer.qkv_proj.weight
    for shard in ("q", "k", "v"):
        qkv.weight_loader(qkv, sd[f"{shard}_proj.weight"], shard)
    o = layer.o_proj.weight
    o.weight_loader(o, sd["o_proj.weight"])
    layer.q_norm.weight.weight_loader(layer.q_norm.weight, sd["q_norm.weight"])
    layer.k_norm.weight.weight_loader(layer.k_norm.weight, sd["k_norm.weight"])


@pytest.mark.parametrize("tp", [1, 2])
def test_full_attention_split_gate_partial_rope_matches_hf(tp):
    from sglang.srt.models.qwen3_5 import Qwen3_5AttentionDecoderLayer

    hf_cfg, hf_attn, hf_rot = _hf_attention(seed=7)
    n, offset = 13, 5
    g = torch.Generator().manual_seed(8)
    h = torch.randn(n, HIDDEN, generator=g)
    positions = torch.arange(offset, offset + n)
    with torch.no_grad():
        cos, sin = hf_rot(h[None], positions[None])
        mask = torch.full((n, n), float("-inf")).triu(1)[None, None]
        ref = hf_attn(h[None], (cos, sin), attention_mask=mask)[0][0]
    assert hf_rot.inv_freq.numel() == HD // 8  # partial rotary: 4 of 16 dims

    total = 0
    for rank in range(tp):
        with sglang_rank(tp, rank):
            with _host_device_module():
                layer = Qwen3_5AttentionDecoderLayer(
                    _sgl_config(num_layers=4, interval=4), layer_id=3, build_stages=False
                ).float().eval()
            _load_attention(layer, hf_attn)
            assert layer.rotary_emb.rotary_dim == 4
            layer.attn = _CausalHostAttention(layer.num_heads, layer.num_kv_heads, HD, layer.scaling)
            qwen3_5.prepare_attention_layer(layer)
            assert layer._spyre_qkv_regrouped
            qwen3_5.prepare_attention_layer(layer)  # idempotent
            with torch.no_grad():
                out = layer.self_attention(positions, h, None)
                # mRoPE-shaped positions (text: equal rows) give the same result
                out3 = layer.self_attention(positions.expand(3, -1), h, None)
            _close(out3, out, 0)
            total = total + out
    _close(total, ref, 5e-5)


def test_rope_permutation_reproduces_hf_rotate_half():
    hd, rd = 16, 4
    g = torch.Generator().manual_seed(9)
    x = torch.randn(3, 2, hd, generator=g)
    inv = 1.0 / (10000 ** (torch.arange(0, rd, 2).float() / rd))
    pos = torch.tensor([0, 7, 30])
    freqs = pos[:, None].float() * inv
    emb = torch.cat([freqs, freqs], -1)
    cos, sin = emb.cos()[:, None], emb.sin()[:, None]
    xr, xp = x[..., :rd], x[..., rd:]
    rot_half = torch.cat([-xr[..., rd // 2 :], xr[..., : rd // 2]], -1)
    ref = torch.cat([xr * cos + rot_half * sin, xp], -1)
    perm = qwen3_5.rope_dim_permutation(hd, rd)
    cache = qwen3_5.build_rotation_cache(torch.cat([freqs.cos(), freqs.sin()], -1), hd)
    ours = qwen3_5._rotate(x[..., perm].reshape(3, -1), cache.view(-1, 2, 2, hd // 2), hd)
    _close(ours.view(3, 2, hd), ref[..., perm], 1e-6)


# ---------------------------------------------------------------------------
# 4. tiny Qwen3_5ForCausalLM: SGLang classes + boundaries + pools vs HF
# ---------------------------------------------------------------------------


class _HostFullAttnBackend:
    """Reference full-attention backend: per (layer, request row) host KV lists."""

    needs_cpu_seq_lens = False
    use_captured_forward_metadata_for_breakable_cuda_graph = False
    runner_ids = None
    token_to_kv_pool = None

    def __init__(self, req_to_token_pool):
        self.req_to_token_pool = req_to_token_pool
        self.kv: dict = {}
        self.spans = []

    def init_forward_metadata(self, fb):
        bs = fb.batch_size
        rows = fb.req_pool_indices.tolist()
        lens = [1] * bs if fb.forward_mode.is_decode() else list(fb.extend_seq_lens_cpu)
        starts = [sum(lens[:i]) for i in range(bs)]
        self.spans = list(zip(rows, starts, lens))

    def init_forward_metadata_out_graph(self, fb, in_capture=False):
        self.init_forward_metadata(fb)

    def _forward(self, q, k, v, layer, fb, save_kv_cache=True, **kw):
        nh, nkv, hd = layer.tp_q_head_num, layer.tp_k_head_num, layer.head_dim
        out = torch.zeros(q.shape[0], nh * hd)
        for row, s, n in self.spans:
            key = (layer.layer_id, row)
            pk, pv = self.kv.get(key, (torch.zeros(0, nkv, hd), torch.zeros(0, nkv, hd)))
            kk = torch.cat([pk, k[s : s + n].view(n, nkv, hd)])
            vv = torch.cat([pv, v[s : s + n].view(n, nkv, hd)])
            self.kv[key] = (kk, vv)
            qq = q[s : s + n].view(n, nh, hd).transpose(0, 1)
            kt = kk.transpose(0, 1).repeat_interleave(nh // nkv, 0)
            vt = vv.transpose(0, 1).repeat_interleave(nh // nkv, 0)
            total = kk.shape[0]
            mask = torch.ones(n, total, dtype=torch.bool).tril(total - n)
            o = F.scaled_dot_product_attention(qq, kt, vt, attn_mask=mask, scale=layer.scaling)
            out[s : s + n] = o.transpose(0, 1).reshape(n, -1)
        return out

    forward_extend = _forward
    forward_decode = _forward


def test_tiny_causal_lm_prefill_and_decode_matches_hf():
    from sglang.srt.model_executor.forward_context import ForwardContext, forward_context
    from sglang.srt.models.qwen3_5 import Qwen3_5ForCausalLM

    hf_cfg = _hf_config(num_layers=4, interval=2)
    hf_model = hf.Qwen3_5ForCausalLM(hf_cfg).float().eval()
    _randomize(hf_model, seed=11)
    prompt, steps = 9, 3
    ids = torch.randint(0, 96, (prompt + steps,), generator=torch.Generator().manual_seed(12))
    with torch.no_grad():
        ref = hf_model.model(input_ids=ids[None]).last_hidden_state[0]

    with sglang_rank(1, 0) as server:
        from sglang.srt.runtime_context import get_parallel

        # A single pipeline stage, as a one-process launch would build it.
        get_parallel().override_permanently(
            pp_group=SimpleNamespace(
                world_size=1, rank_in_group=0, is_first_rank=True, is_last_rank=True
            )
        )
        cfg = _sgl_config(num_layers=4, interval=2)
        assert cfg.layers_block_type == ["linear_attention", "attention"] * 2
        with _host_device_module():
            model = Qwen3_5ForCausalLM(cfg).float().eval()
        weights = [(k[len("model."):], v.detach().clone()) for k, v in hf_model.state_dict().items() if k.startswith("model.")]
        model.load_weights(weights)
        assert qwen3_5.post_load(model) == 4
        pool = _make_pool(cfg)
        pool.req_index_to_mamba_index_mapping[torch.tensor([1])] = torch.tensor([2]).to(
            pool.req_index_to_mamba_index_mapping.dtype
        )
        linear = _make_backend(pool, server)
        full = _HostFullAttnBackend(pool)
        from sglang.srt.layers.attention.hybrid_linear_attn_backend import HybridLinearAttnBackend

        hybrid = HybridLinearAttnBackend(full, linear, list(cfg.full_attention_layer_ids))
        outs = []
        with torch.no_grad(), forward_context(ForwardContext(attn_backend=hybrid)):
            fb = _batch(ForwardMode.EXTEND, [1], lens=[prompt], prefix=[0])
            fb.positions = torch.arange(prompt)
            hybrid.init_forward_metadata(fb)
            outs.append(model(ids[:prompt], fb.positions, fb))
            for t in range(prompt, prompt + steps):
                fb = _batch(ForwardMode.DECODE, [1])
                fb.positions = torch.tensor([t])
                hybrid.init_forward_metadata(fb)
                outs.append(model(ids[t : t + 1], fb.positions, fb))
    _close(torch.cat(outs), ref, 1e-4)


def test_gdn_forward_compiles_around_the_opaque_op():
    """Dynamo traces the projections and keeps ``gdn_core`` one opaque node
    (fake impl, hoisted LayerName), as the per-block compile on Spyre does."""
    hf_cfg, hf_mod = _hf_gdn(seed=13)
    g = torch.Generator().manual_seed(14)
    h = torch.randn(7, HIDDEN, generator=g)
    with sglang_rank(1, 0) as server:
        cfg, module, pool = _build_gdn_rank(hf_mod, 1, 0)
        backend = _make_backend(pool, server)
        graphs = []

        def count_backend(gm, example_inputs):
            graphs.append(gm)
            return gm.forward

        compiled = torch.compile(module, backend=count_backend, fullgraph=True, dynamic=False)
        # Dynamo probes the current accelerator (torch_spyre here), which would
        # start its runtime and open a card; trace as on a CPU-only host.
        with torch.no_grad(), patch("torch.accelerator.is_available", return_value=False):
            fb = _batch(ForwardMode.EXTEND, [0], lens=[5], prefix=[0])
            backend.init_forward_metadata(fb)
            y_c = compiled(h[:5], fb)
            pool.mamba_pool.mamba_cache.conv[0].zero_()
            pool.mamba_pool.mamba_cache.temporal.zero_()
            backend.init_forward_metadata(fb)
            y_e = module(h[:5], fb)
        _close(y_c, y_e, 0)
        assert len(graphs) == 1
        ops = [n.target for n in graphs[0].graph.nodes if n.op == "call_function"]
        # fullgraph: one graph, three linears around exactly one opaque gdn_core node
        gdn_ops = (torch.ops.sglang_spyre.gdn_core, torch.ops.sglang_spyre.gdn_core.default)
        assert sum(op in gdn_ops for op in ops) == 1
        assert sum(op is F.linear for op in ops) == 3


def test_install_swaps_backend_and_text_only_config():
    from sglang.srt.layers.attention.linear import gdn_backend as sgl_gdn
    from sglang.srt.models import qwen3_5 as qmod

    assert sgl_gdn.GDNAttnBackend is gdn_backend.SpyreGDNAttnBackend
    assert qmod.Qwen3_5GatedDeltaNet.forward is qwen3_5.spyre_gdn_forward
    assert qmod.Qwen3_5AttentionDecoderLayer.self_attention is qwen3_5.spyre_self_attention
    cfg = SimpleNamespace(model_type="qwen3_5", language_model_only=False)
    assert qwen3_5.force_text_only(cfg).language_model_only is True
    other = SimpleNamespace(model_type="llama")
    assert not hasattr(qwen3_5.force_text_only(other), "language_model_only")


def _device_mode_schedule(module, backend, hybrid, pool, h0, h1, prefill=9, draft=4):
    """req 0: prefill, 3 bs=1 decodes, req 1 prefill, 1 decode, verify 4 + commit 2,
    2 decodes. Returns req 0's outputs and its final pool states."""
    outs = []
    with torch.no_grad():
        fb = _batch(ForwardMode.EXTEND, [0], lens=[prefill], prefix=[0])
        hybrid.init_forward_metadata(fb)
        outs.append(module(h0[:prefill], fb))
        t = prefill
        for _ in range(3):
            fb = _batch(ForwardMode.DECODE, [0])
            hybrid.init_forward_metadata(fb)
            outs.append(module(h0[t : t + 1], fb))
            t += 1
        fb = _batch(ForwardMode.EXTEND, [1], lens=[5], prefix=[0])
        hybrid.init_forward_metadata(fb)
        module(h1[:5], fb)
        fb = _batch(ForwardMode.DECODE, [0])
        hybrid.init_forward_metadata(fb)
        outs.append(module(h0[t : t + 1], fb))
        t += 1
        fb = _batch(ForwardMode.TARGET_VERIFY, [0], draft=draft)
        hybrid.init_forward_metadata(fb)
        outs.append(module(h0[t : t + draft], fb))
        hybrid.update_mamba_state_after_mtp_verify(
            last_correct_step_indices=torch.tensor([1]),
            mamba_track_indices=None,
            mamba_steps_to_track=None,
            model=None,
            req_pool_indices=torch.tensor([0]),
        )
        t += 2
        for _ in range(2):
            fb = _batch(ForwardMode.DECODE, [0])
            hybrid.init_forward_metadata(fb)
            outs.append(module(h0[t : t + 1], fb))
            t += 1
    return torch.cat(outs)


@pytest.mark.parametrize("tp", [1, 4])
def test_gdn_device_mode_matches_host_mode(tp, monkeypatch):
    """SPYRE_GDN_DEVICE=1 on CPU: bs=1 decodes take the device-resident path
    (padded in_proj_ba, gdn_device step, states held by DeviceGDNStates), and the
    host extend / verify / commit around them sync the pool; every output and the
    final pool states equal the default host mode."""
    hf_cfg, hf_mod = _hf_gdn(seed=17)
    g = torch.Generator().manual_seed(18)
    h0 = torch.randn(24, HIDDEN, generator=g)
    h1 = torch.randn(5, HIDDEN, generator=g)
    results = {}
    for mode in ("0", "1"):
        monkeypatch.setenv("SPYRE_GDN_DEVICE", mode)
        total, states = 0, []
        for rank in range(tp):
            with sglang_rank(tp, rank, speculative_algorithm=None) as server:
                cfg, module, pool = _build_gdn_rank(hf_mod, tp, rank, draft_tokens=4)
                padded = getattr(module, "_spyre_ba_padded", False)
                assert padded == (mode == "1")
                if padded:
                    assert module.in_proj_ba.weight.shape[0] == 64
                pool.req_index_to_mamba_index_mapping[torch.tensor([0, 1])] = torch.tensor(
                    [2, 1]
                ).to(pool.req_index_to_mamba_index_mapping.dtype)
                backend = _make_backend(pool, server)
                y = _device_mode_schedule(module, backend, _hybrid(backend), pool, h0, h1)
                if mode == "1":
                    # one upload after the host prefill; verify + commit stay on the card
                    assert backend.dev_states is not None and backend.dev_states.uploads == 1
                    assert backend.dev_states.downloads == 0 and not backend.dev_states.pending
                    assert backend.dev_states.tree_verifies == 1
                    backend._flush_slots([2])
                cache = pool.mamba_pool.mamba2_layer_cache(pool.mamba_map[0])
                states.append((cache.conv[0][2].clone(), cache.temporal[2].clone()))
                total = total + y
        results[mode] = (total, states)
    _close(results["1"][0], results["0"][0])
    for (c1, s1), (c0, s0) in zip(results["1"][1], results["0"][1]):
        # not bitwise: device mode pads short blocks to 8 rows, and the CPU
        # projection matmul rounds differently at another row count (1 ulp)
        _close(c1.float(), c0.float())
        _close(s1, s0)


def test_tree_verify_follows_parents_and_commits_accepted_path():
    """EAGLE tree verify (topk > 1): SGLang's example tree 0 -> {1, 2}, 1 -> 3.
    Each row's state equals sequential decodes along its root path; committing
    row 3 (accepted path 0, 1, 3) leaves the state of decoding h0, h1, h3."""
    assert gdn_backend.tree_parents([1, 3, -1, -1], [-1, 2, -1, -1]) == [-1, 0, 0, 1]
    hf_cfg, hf_mod = _hf_gdn(seed=15)
    prefill = 7
    g = torch.Generator().manual_seed(16)
    h = torch.randn(prefill + 4, HIDDEN, generator=g)
    tree = h[prefill:]
    paths = {0: [0], 1: [0, 1], 2: [0, 2], 3: [0, 1, 3]}
    with sglang_rank(1, 0) as server:
        cfg, module, pool = _build_gdn_rank(hf_mod, 1, 0, draft_tokens=4, size=8, topk=2)
        mapping = pool.req_index_to_mamba_index_mapping
        backend = _make_backend(pool, server)
        backend.topk = 2  # as published by --speculative-eagle-topk 2
        hybrid = _hybrid(backend)
        cache = pool.mamba_pool.mamba2_layer_cache(pool.mamba_map[0])
        inter = pool.mamba_pool.mamba_cache
        with torch.no_grad():
            rows = list(range(5))
            mapping[torch.tensor(rows)] = torch.tensor([r + 1 for r in rows]).to(mapping.dtype)
            fb = _batch(ForwardMode.EXTEND, rows, lens=[prefill] * 5, prefix=[0] * 5)
            hybrid.init_forward_metadata(fb)
            module(torch.cat([h[:prefill]] * 5), fb)
            # request 0 verifies the tree; requests 1..4 replay each root path
            fb = _tree_batch([1, 3, -1, -1], [-1, 2, -1, -1])
            hybrid.init_forward_metadata(fb)
            assert backend.step.parents == [[-1, 0, 0, 1]]
            y_tree = module(tree, fb)
            for node, path in paths.items():
                req = node + 1
                for t in path:
                    fb = _batch(ForwardMode.DECODE, [req])
                    hybrid.init_forward_metadata(fb)
                    y = module(tree[t : t + 1], fb)
                _close(y_tree[node : node + 1], y)
                _close(inter.intermediate_ssm[0, 0, node], cache.temporal[req + 1])
                _close(inter.intermediate_conv_window[0][0, 0, node].float(), cache.conv[0][req + 1].float())
            fb = _tree_batch([1, 3, -1, -1], [-1, 2, -1, -1])
            hybrid.init_forward_metadata(fb)
            hybrid.update_mamba_state_after_mtp_verify(
                last_correct_step_indices=torch.tensor([3]),
                mamba_track_indices=None,
                mamba_steps_to_track=None,
                model=None,
                req_pool_indices=torch.tensor([0]),
            )
            _close(cache.temporal[1], cache.temporal[5])
            _close(cache.conv[0][1].float(), cache.conv[0][5].float())


@pytest.mark.parametrize("tp", [1, 4])
@pytest.mark.parametrize("accept", [0, 3, 5])
def test_tree_verify_device_mode_matches_host_mode(tp, accept, monkeypatch):
    """SPYRE_GDN_DEVICE=1: an EAGLE tree verify (parents from retrieve_next_token /
    retrieve_next_sibling) runs node by node on the device path from the parent
    states, the commit of the accepted node stays there, and the decodes after
    it continue from it: outputs and final pool states == host mode."""
    nt = [1, 3, 5, -1, 6, -1, 7, -1]  # 0 -> {1, 2}; 1 -> {3, 4}; 2 -> 5; 4 -> 6; 6 -> 7
    ns = [-1, 2, -1, 4, -1, -1, -1, -1]
    parents = gdn_backend.tree_parents(nt, ns)
    assert parents == [-1, 0, 0, 1, 1, 2, 4, 6]
    hf_cfg, hf_mod = _hf_gdn(seed=19)
    g = torch.Generator().manual_seed(20)
    prefill = 11
    h = torch.randn(prefill + 8 + 2, HIDDEN, generator=g)
    results = {}
    for mode in ("0", "1"):
        monkeypatch.setenv("SPYRE_GDN_DEVICE", mode)
        total, states = 0, []
        for rank in range(tp):
            with sglang_rank(tp, rank) as server:
                cfg, module, pool = _build_gdn_rank(hf_mod, tp, rank, draft_tokens=8, size=4, topk=2)
                pool.req_index_to_mamba_index_mapping[torch.tensor([0])] = torch.tensor([2]).to(
                    pool.req_index_to_mamba_index_mapping.dtype
                )
                backend = _make_backend(pool, server)
                backend.topk = 2
                hybrid = _hybrid(backend)
                outs = []
                with torch.no_grad():
                    fb = _batch(ForwardMode.EXTEND, [0], lens=[prefill], prefix=[0])
                    hybrid.init_forward_metadata(fb)
                    outs.append(module(h[:prefill], fb))
                    fb = _tree_batch(nt, ns)
                    hybrid.init_forward_metadata(fb)
                    outs.append(module(h[prefill : prefill + 8], fb))
                    hybrid.update_mamba_state_after_mtp_verify(
                        last_correct_step_indices=torch.tensor([accept]),
                        mamba_track_indices=None,
                        mamba_steps_to_track=None,
                        model=None,
                        req_pool_indices=torch.tensor([0]),
                    )
                    for t in range(prefill + 8, prefill + 10):
                        fb = _batch(ForwardMode.DECODE, [0])
                        hybrid.init_forward_metadata(fb)
                        outs.append(module(h[t : t + 1], fb))
                if mode == "1":
                    ds = backend.dev_states
                    assert ds is not None and not ds.pending and ds.downloads == 0
                    assert ds.tree_verifies == 1  # the verify ran on the device path
                    backend._flush_slots([2])
                cache = pool.mamba_pool.mamba2_layer_cache(pool.mamba_map[0])
                states.append((cache.conv[0][2].clone(), cache.temporal[2].clone()))
                total = total + torch.cat(outs)
        results[mode] = (total, states)
    _close(results["1"][0], results["0"][0])
    for (c1, s1), (c0, s0) in zip(results["1"][1], results["0"][1]):
        _close(c1.float(), c0.float())
        _close(s1, s0)
