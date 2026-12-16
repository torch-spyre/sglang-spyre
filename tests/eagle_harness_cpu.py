"""Card-free, in-process EAGLE-4 harness runs on the Spyre backend (helpers for test_eagle_harness_*.py).

A real sglang ``Scheduler`` is built in this process (no ``sgl.Engine``, no subprocess): ``load_plugins()``
registers the eagle-harness plugin (and with it ``sglang_spyre_backend.eagle_harness_port``), the target is a
tiny random ``Qwen3_5ForCausalLM`` (GDN + gated full attention) checkpoint and the draft a tiny random
``LlamaForCausalLMEagle4`` checkpoint written to a temporary directory. The target runs the Spyre paged
attention backend's own host code on host pages (``spyre_paged``, fp32) and the Spyre GDN backend; the draft
runs ``spyre_paged`` for its prefill extend and the harness's draft rows through ``SpyreDraftRowAttention``;
both bodies take the host half of ``bodify_model_for_spyre`` (token buckets, opaque attention op).

Card safety: ``torch_spyre._C.start_runtime`` raises before anything else imports torch_spyre's runtime;
nothing here asks for ``device="spyre"``.
"""

# SGLang first: importing sglang_spyre_backend before it re-enters platform discovery mid-import.
import sglang.srt.utils.common  # noqa: F401  isort: skip

import json
import math
import os
import sys
import tempfile
from array import array
from contextlib import contextmanager
from typing import Dict, List, Optional

import torch


def _refuse_card(*args, **kwargs):
    raise RuntimeError("card-free test tried to open a Spyre card")


_ts_c = vars(sys.modules["torch_spyre"]).get("_C") if "torch_spyre" in sys.modules else None
if _ts_c is not None:
    _ts_c.start_runtime = _refuse_card

os.environ.setdefault("SGLANG_MAMBA_CONV_DTYPE", "float32")
os.environ["SGLANG_SPYRE_HOST_BODY"] = "1"
os.environ.pop("SGLANG_FORCE_DEVICE_SPYRE", None)

VOCAB = 128
TARGET_HIDDEN = 64
DRAFT_HIDDEN = 64
HEAD = 64  # whole 64-element sticks, as on the card
PAGE = 64
CTX = 512
WINDOW = 24  # small enough that the draft's sliding window bites within a short run


def target_config() -> dict:
    layers = 4
    return dict(
        architectures=["Qwen3_5ForCausalLM"],
        model_type="qwen3_5_text",
        vocab_size=VOCAB,
        hidden_size=TARGET_HIDDEN,
        intermediate_size=128,
        num_hidden_layers=layers,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=HEAD,
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        linear_key_head_dim=32,
        linear_value_head_dim=32,
        linear_conv_kernel_dim=4,
        full_attention_interval=2,
        layer_types=["linear_attention" if (i + 1) % 2 else "full_attention" for i in range(layers)],
        rms_norm_eps=1e-6,
        hidden_act="silu",
        max_position_embeddings=CTX,
        tie_word_embeddings=False,
        attn_output_gate=True,
        rope_parameters={
            "rope_type": "default",
            "rope_theta": 10000.0,
            "partial_rotary_factor": 0.25,
        },
        torch_dtype="float32",
        bos_token_id=1,
        eos_token_id=2,
    )


def draft_config() -> dict:
    return dict(
        architectures=["LlamaForCausalLMEagle4"],
        model_type="llama",
        vocab_size=VOCAB,
        draft_vocab_size=VOCAB,
        hidden_size=DRAFT_HIDDEN,
        target_hidden_size=TARGET_HIDDEN,
        intermediate_size=128,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=2,
        head_dim=HEAD,
        hidden_act="silu",
        rms_norm_eps=1e-6,
        max_position_embeddings=CTX,
        rope_parameters={"rope_theta": 10000.0, "rope_type": "default"},
        sliding_window=WINDOW,
        use_sliding_window=True,
        layer_types=["sliding_attention"],
        eagle_config={"eagle_aux_hidden_state_layer_ids": [0, 1, 2], "use_aux_hidden_state": True},
        efficient_lm_head_config={"num_candidates": 32, "rank": 64, "type": "low_rank"},
        fc_norm=True,
        norm_output=True,
        num_aux_hidden_states=3,
        attention_bias=False,
        mlp_bias=False,
        tie_word_embeddings=False,
        torch_dtype="float32",
        bos_token_id=1,
        eos_token_id=2,
        pad_token_id=0,
    )


def _save(path: str, config: dict, tensors: Dict[str, torch.Tensor]) -> str:
    from safetensors.torch import save_file

    os.makedirs(path, exist_ok=True)
    with open(os.path.join(path, "config.json"), "w") as f:
        json.dump(config, f, indent=1)
    save_file({k: v.contiguous() for k, v in tensors.items()}, os.path.join(path, "model.safetensors"))
    return path


def write_target(path: str, seed: int = 11) -> str:
    """A random tiny Qwen3.5 text checkpoint (HF's own module names and init, then scaled noise)."""
    from transformers.models.qwen3_5 import modeling_qwen3_5 as hf
    from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig

    cfg = dict(target_config())
    for key in ("architectures", "model_type", "torch_dtype"):
        cfg.pop(key)
    hf_cfg = Qwen3_5TextConfig(**cfg)
    model = hf.Qwen3_5ForCausalLM(hf_cfg).float().eval()
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for name, p in model.named_parameters():
            if name.endswith("A_log") or name.endswith("dt_bias"):
                p.copy_(0.5 * torch.randn(p.shape, generator=g))
            elif p.dim() == 1:
                p.copy_(1.0 + 0.1 * torch.randn(p.shape, generator=g))
            else:
                p.copy_(torch.randn(p.shape, generator=g) / math.sqrt(p.shape[-1]))
        model.lm_head.weight.mul_(4.0)  # peaked enough that greedy is not decided by rounding
    return _save(path, target_config(), dict(model.state_dict()))


def write_draft(path: str, seed: int = 12) -> str:
    """A random tiny EAGLE-4 draft checkpoint (the tensor names of EAGLE-Corp/Qwen3.8-27B-EAGLE4)."""
    cfg = draft_config()
    g = torch.Generator().manual_seed(seed)
    H, T, I, D = DRAFT_HIDDEN, TARGET_HIDDEN, cfg["intermediate_size"], HEAD
    nh, nkv, rank = cfg["num_attention_heads"], cfg["num_key_value_heads"], cfg["efficient_lm_head_config"]["rank"]

    def w(*shape, scale=None):
        return torch.randn(*shape, generator=g) * (scale if scale is not None else 1.0 / math.sqrt(shape[-1]))

    def norm(n):
        return 1.0 + 0.1 * torch.randn(n, generator=g)

    p = "layers.0."
    sd = {
        "fc.weight": w(H, 3 * T),
        "norm.weight": norm(H),
        p + "input_layernorm.weight": norm(H),
        p + "hidden_norm.weight": norm(H),
        p + "post_attention_layernorm.weight": norm(H),
        p + "self_attn.q_proj.weight": w(nh * D, 2 * H),
        p + "self_attn.k_proj.weight": w(nkv * D, 2 * H),
        p + "self_attn.v_proj.weight": w(nkv * D, 2 * H),
        p + "self_attn.o_proj.weight": w(H, nh * D),
        p + "mlp.gate_proj.weight": w(I, H),
        p + "mlp.up_proj.weight": w(I, H),
        p + "mlp.down_proj.weight": w(H, I),
        "lm_head.weight": w(VOCAB, H, scale=1.0),
        "efficient_lm_head.weight": w(VOCAB, rank, scale=1.0),
        "efficient_lm_head_down_proj.weight": w(rank, H),
        "embed_tokens.weight": w(VOCAB, H, scale=1.0),
    }
    for i in range(3):
        sd[f"fc_norm.{i}.weight"] = norm(T)
    return _save(path, cfg, sd)


def write_cost_profile(path: str, target: str, draft: str, *, tp_size: int = 1, dtype: str = "torch.float32") -> str:
    """A synthetic offline ``data_path`` fitted by the harness's own ``core/calibration.fit_step_timings`` from
    whole-step timings: target / draft step ratio ~10 and verify(8) / verify(1) ~1.25 (inside the cost model's
    5..100 and 0.85..4.0 checks), both growing with the cache length; keyed for this setup (``key.json``)."""
    from eagle_harness.core.calibration import (
        AttentionShape,
        CalibrationPaths,
        MeasureParams,
        StepTiming,
        fit_step_timings,
    )
    from eagle_harness.core.limits import ComputeIntensity, draft_query_lens, verify_buckets
    from eagle_harness.core.live_costs import CostKey, config_digest, write_key
    from sglang.version import __version__ as sglang_version

    step, stop = 128, 2048
    params = MeasureParams(
        context_step=step, context_stop=stop, batch_size=1, verify_num=16, node_top_k=4, loop_top_m=16, repeat_cnt=1
    )
    caches = range(step // 2, stop + 1, step // 32)
    intensity = ComputeIntensity.HIGH

    def timings(queries, base, per_query, per_cache):
        return [StepTiming(q, c, base + per_query * (q - 1) + per_cache * c * (1 + q / 16)) for q in queries for c in caches]

    target_q = sorted(q for q in verify_buckets(1, intensity) if q <= 16)
    draft_q = [q for q in draft_query_lens(1, intensity) if q <= 4]
    fit_step_timings(
        CalibrationPaths(path),
        params,
        intensity,
        (AttentionShape(1, 1, WINDOW), timings(draft_q, 1000.0, 20.0, 0.05)),
        (AttentionShape(2), timings(target_q, 10000.0, 170.0, 0.5)),
        tp_size=tp_size,
    )
    write_key(
        path,
        CostKey(
            gpu="IBM Spyre AIU",
            gpu_count=tp_size,
            model=config_digest(target),
            draft=config_digest(draft),
            engine=f"sglang {sglang_version}",
            dtype=dtype,
        ),
    )
    return path


# --------------------------------------------------------------------------- host-pages Spyre backend


def _host_convert(t, device=None, dtype=None, device_layout=None, dynamic=None):
    if t is None:
        return None
    if t.dtype == torch.int32:
        return t.long()
    return t if dtype is None or t.dtype == dtype else t.to(dtype)


@contextmanager
def host_spyre_kernels():
    """The Spyre paged attention kernels, eagerly on host pages (fp32) through the Python tile
    walk, as the card-free attention tests run them; the backend allocates its pages on the host."""
    from unittest.mock import patch

    from sglang_spyre_backend import attention as spyre_attn
    from sglang_spyre_backend import eagle_harness_port as port
    from sglang_spyre_backend import spyre_attention as sa
    from sglang_spyre_backend import attn_select
    from sglang_spyre_backend.custom_ops import utils as cu

    original_init = spyre_attn.SpyreAttentionBackend.__init__

    def host_init(self, model_runner):
        original_init(self, model_runner)
        self.device = torch.device("cpu")
        self.model_dtype = torch.float32

    common = [
        patch.object(sa, "convert", _host_convert),
        patch.object(spyre_attn, "convert", _host_convert),
        patch.object(cu, "convert", _host_convert),
        patch.object(spyre_attn.SpyreAttentionBackend, "__init__", host_init),
    ]
    if attn_select.legacy():  # the 0ccdbf6 path (attn_select.py): Python page walk, head-major kernels
        from sglang_spyre_backend.ops import batched_decode_head_major as bdhm
        from sglang_spyre_backend.ops import tile_loop

        patches = [
            patch.object(tile_loop, "USE_FOR_EACH_TILE", False),
            patch.object(bdhm, "USE_FOR_EACH_TILE", False),
            patch.object(sa, "USE_FOR_EACH_TILE", False),
            patch.object(sa, "_page_attn_prefill_compiled", sa.page_attn_head_major_prefill_kernel),
            patch.object(sa, "_page_attn_decode_compiled", sa.page_attn_head_major_decode_kernel),
            patch.object(sa, "_batched_decode_compiled", sa.batched_decode_head_major_kernel),
            patch.object(sa, "_reshape_compiled", sa.reshape_and_cache_head_major_kernel),
            patch.object(sa, "_run_with_capped_cores", lambda units, fn, *args: fn(*args)),
            patch.object(sa.SpyreHeadMajorAttention, "allocate_pages", staticmethod(_host_pages)),
        ] + common
    else:
        from torch_spyre._inductor import wsr

        from _attn_helpers import python_for_each_tile

        patches = [
            patch.object(wsr, "for_each_tile", python_for_each_tile),
            patch.object(sa, "_page_attn_prefill_compiled", sa.page_attn_prefill),
            patch.object(sa, "_batched_decode_compiled", sa.batched_decode),
            patch.object(sa, "_scatter_rows_compiled", sa._scatter_rows_kernel),
            patch.object(sa, "_reshape_compiled", sa.reshape_and_cache_kernel),
            patch.object(sa, "_run_with_capped_cores", lambda units, fn, *args, **kw: fn(*args, **kw)),
            patch.object(sa.SpyreAttentionImpl, "allocate_pages", staticmethod(_host_pages)),
        ] + common
    for p in patches:
        p.start()
    try:
        yield
    finally:
        for p in reversed(patches):
            p.stop()


def _host_pages(num_pages, num_kv_heads, block_size, head_size, dtype, device):
    from sglang_spyre_backend.spyre_attention import SpyrePagedKVCache

    shape = (num_pages, num_kv_heads, block_size, head_size)
    return SpyrePagedKVCache(torch.zeros(shape, dtype=dtype), torch.zeros(shape, dtype=dtype))


# --------------------------------------------------------------------------- oracle draft


@contextmanager
def oracle_draft(reference: List[int], confidence):
    """Steer the random draft onto the target's greedy continuation ``reference`` (prompt + output tokens).

    Every row's first candidate becomes the reference token two positions past the row (an EAGLE draft row at
    position ``p`` takes the token at ``p + 1`` and proposes the one at ``p + 2``), with probability
    ``confidence(round)`` (``round``: decode rounds drafted so far); its other candidates keep the draft's own (distinct) tokens. The verify must stay lossless
    whatever the draft proposes; the steering makes long accepts, tree KV moves off the leftmost path and,
    through ``confidence``, the cost model's every width happen.
    """
    from unittest.mock import patch

    require_harness()
    from eagle_harness.sglang import draft_extend, draft_steps
    from sglang_spyre_backend import eagle_harness_port as port

    cls = port.spyre_draft_row_attention_cls()
    rows_state: dict = {}
    tree_rows, extend_rows = cls.build_tree_rows, cls.build_extend_rows
    original_topk = draft_steps.draft_topk

    def build_tree_rows(self, ancestors, seq_lens, req, slots, positions, *, bs, step):
        tree_rows(self, ancestors, seq_lens, req, slots, positions, bs=bs, step=step)
        rows_state.update(pos=positions[: bs * ancestors.shape[1]].clone(), last=None)

    def build_extend_rows(self, seq_lens, req, accept_lens, slots, positions, last, *, bs, width):
        extend_rows(self, seq_lens, req, accept_lens, slots, positions, last, bs=bs, width=width)
        rows_state.update(pos=positions[: bs * width].clone(), last=last[:bs].clone())
        rows_state["round"] = rows_state.get("round", 0) + 1  # one decode draft extend per round

    def draft_topk(model, hidden, k):
        probs, tokens = original_topk(model, hidden, k)
        pos = rows_state["pos"]
        if rows_state["last"] is not None:
            pos = pos[rows_state["last"].long()]
        conf = float(confidence(rows_state.get("round", 0)))
        out_t, out_p = tokens.clone(), probs.clone()
        for r, p in enumerate(pos.tolist()):
            if p + 2 >= len(reference):
                continue
            want = reference[p + 2]
            rest = [t for t in tokens[r].tolist() if t != want][: k - 1]
            out_t[r] = torch.tensor([want] + rest, dtype=tokens.dtype)
            # The other candidates share at most min(conf, 1 - conf): a hopeless row (small conf) has a small total
            # mass, as a draft unsure of every candidate does, and the row never sums past 1.
            tail = torch.linspace(1.0, 0.5, k - 1) if k > 1 else torch.zeros(0)
            tail = min(conf, 1.0 - conf) * tail / max(float(tail.sum()), 1e-9)
            out_p[r] = torch.cat([torch.tensor([conf]), tail]).to(probs.dtype)
        return out_p, out_t

    with (
        patch.object(cls, "build_tree_rows", build_tree_rows),
        patch.object(cls, "build_extend_rows", build_extend_rows),
        patch.object(draft_steps, "draft_topk", draft_topk),
        patch.object(draft_extend, "draft_topk", draft_topk),
    ):
        yield


@contextmanager
def kv_move_spy():
    """Count the KV slots the target's tree accepts move (``SpyreAttentionBackend.move_kv`` entries with
    ``src != dst``)."""
    from unittest.mock import patch

    from sglang_spyre_backend import attention as spyre_attn

    moved = [0]
    original = spyre_attn.SpyreAttentionBackend.move_kv

    def move_kv(self, src, dst):
        moved[0] += int((src != dst).sum())
        return original(self, src, dst)

    with patch.object(spyre_attn.SpyreAttentionBackend, "move_kv", move_kv):
        yield moved


def read_rounds(path: str) -> List[dict]:
    if not os.path.exists(path):
        return []
    return [json.loads(line) for line in open(path) if line.strip()]


# --------------------------------------------------------------------------- in-process scheduler


def harness_unusable_reason() -> Optional[str]:
    """Why the EAGLE-4 harness cannot run on this sglang, or None.

    Two independent refusals: eagle-harness 0.1.5 checks sglang's hook table at
    load time and registers nothing when it differs (``eagle_harness.compat``
    names every missing hook; it needs sglang 0.5.23 + its eagle hooks), and
    SGLang 1.0.0 has no ``speculative_algorithm_config`` argument with which to
    hand the harness its mode, so its scheduler cannot even request
    EAGLE_HARNESS. Both are host properties, not this port's."""
    import importlib.util
    import inspect

    if importlib.util.find_spec("eagle_harness") is None:
        return "eagle_harness is not installed (put the eagle-harness package on PYTHONPATH)"
    from sglang.srt.server_args import ServerArgs

    if "speculative_algorithm_config" not in inspect.signature(ServerArgs).parameters:
        return "sglang has no speculative_algorithm_config argument (SGLang 1.0.0): the harness config cannot be passed"
    from eagle_harness.compat import check

    report = check("sglang")
    return None if report.ok else report.refusal()


def require_harness() -> None:
    """Skip the calling test when the EAGLE-4 harness cannot run on this sglang."""
    import pytest

    reason = harness_unusable_reason()
    if reason is not None:
        pytest.skip(reason)


def server_args(target: str, draft: Optional[str], *, harness_config: Optional[dict] = None, **kw):
    from sglang.srt.server_args import ServerArgs

    if draft is not None:
        require_harness()

    args = dict(
        model_path=target,
        tokenizer_path=target,
        skip_tokenizer_init=True,
        device="cpu",
        dtype="float32",
        attention_backend="spyre_paged",
        page_size=PAGE,
        context_length=CTX,
        max_running_requests=1,
        max_total_tokens=8 * CTX,
        chunked_prefill_size=256,
        disable_cuda_graph=True,
        disable_overlap_schedule=True,
        disable_radix_cache=True,
        mem_fraction_static=0.5,
        random_seed=1,
        watchdog_timeout=3600,
        log_level="warning",
    )
    if draft is not None:
        args.update(
            speculative_algorithm="EAGLE_HARNESS",
            speculative_draft_model_path=draft,
            speculative_draft_attention_backend="spyre_paged",
            speculative_num_steps=12,
            speculative_eagle_topk=4,
            speculative_num_draft_tokens=16,
            speculative_algorithm_config=json.dumps(harness_config or {"mode": "static"}),
        )
    args.update(kw)
    return ServerArgs(**args)


_PLUGINS = [False]


def load_plugins() -> None:
    if _PLUGINS[0]:
        return
    from sglang.srt.plugins import load_plugins as sglang_load_plugins

    sglang_load_plugins()
    # sglang seeds through torch.manual_seed, which also seeds (and so opens) every custom device: host only.
    import torch.random

    torch.random._seed_custom_device = lambda seed: None
    import sglang_spyre_backend.register  # noqa: F401  (init_backend imports it in a scheduler)
    from sglang_spyre_backend import custom_ops, eagle_harness_port, qwen3_5

    import importlib.util

    if importlib.util.find_spec("eagle_harness") is not None:  # eagle-venv; stock SGLang (sgl-venv) has no plugin
        assert eagle_harness_port._INSTALLED, "the eagle-harness plugin did not register (hook_problems?)"
    qwen3_5.install()
    from sglang_spyre_backend import qwen3_dense

    qwen3_dense.install()
    custom_ops._install_post_load_hook()
    _PLUGINS[0] = True


def teardown_scheduler() -> None:
    """Undo a scheduler's process-wide state (its process groups) so this process can build another."""
    from sglang.srt.distributed import bootstrap
    from sglang.srt.distributed.parallel_state import destroy_distributed_environment, destroy_model_parallel

    destroy_model_parallel()
    destroy_distributed_environment()
    bootstrap.reset_parallel_initialised()
    # The delta-tree runner is a process singleton: a scheduler torn down with
    # an accepted-but-uncommitted verify would hand its pending state (and its
    # compiled fold plans) to the next scheduler this process builds.
    from sglang_spyre_backend import gdn_tree_delta

    gdn_tree_delta.reset()


def build_scheduler(args):
    from sglang.srt.managers.scheduler import Scheduler
    from sglang.srt.runtime_context import SpawnRanks, publish, reset_context
    from sglang.srt.server_args import PortArgs

    from sglang.srt.distributed import bootstrap

    if bootstrap._PARALLEL_INITIALISED:
        teardown_scheduler()
    reset_context()
    port_args = PortArgs.init_new(args)
    publish(args, role="scheduler", ranks=SpawnRanks(world_rank=0, gpu_id=0))
    return Scheduler(args, port_args)


def generate(scheduler, prompt: List[int], max_new_tokens: int, rid: str = "r0", max_steps: int = 10_000):
    """Greedy-generate through the scheduler's own loop (ingest replaced by a direct request)."""
    from sglang.srt.managers.io_struct import TokenizedGenerateReqInput
    from sglang.srt.sampling.sampling_params import SamplingParams

    params = SamplingParams(max_new_tokens=max_new_tokens, temperature=0.0, ignore_eos=True)
    params.normalize(None)
    params.verify(VOCAB)
    req = TokenizedGenerateReqInput(
        rid=rid,
        input_text=None,
        input_ids=array("q", prompt),
        input_embeds=None,
        mm_inputs=None,
        token_type_ids=None,
        sampling_params=params,
        return_logprob=False,
        logprob_start_len=-1,
        top_logprobs_num=0,
        token_ids_logprob=None,
        stream=False,
    )
    scheduler.handle_generate_request(req)
    tracked = [r for r in scheduler.waiting_queue if r.rid == rid]
    assert tracked, "request was not queued"
    r = tracked[0]
    for _ in range(max_steps):
        plan = scheduler.get_next_batch_to_run(running_batch=scheduler.running_batch, last_batch=scheduler.last_batch)
        scheduler.running_batch = plan.running_batch
        batch = plan.batch_to_run
        if batch:
            result = scheduler.run_batch(batch)
            scheduler.process_batch_result(batch, result)
        scheduler.last_batch = batch
        if r.finished():
            # SGLang 0.5.23 keeps a spec round's over-accepted tail in output_ids and caps the emitted output at
            # finished_len (Req.update_finish_state); return what a client receives.
            out, cap = list(r.output_ids), getattr(r, "finished_len", None)
            return out[:cap] if cap is not None else out
    raise RuntimeError(f"request {rid} did not finish in {max_steps} steps: {len(r.output_ids)} tokens")


def main():  # pragma: no cover - debugging entry point
    import logging

    logging.basicConfig(level=logging.INFO)
    root = tempfile.mkdtemp(prefix="eagle-harness-cpu-")
    target = write_target(os.path.join(root, "target"))
    draft = write_draft(os.path.join(root, "draft"))
    load_plugins()
    mode = sys.argv[1] if len(sys.argv) > 1 else "target"
    prompt = list(torch.randint(3, VOCAB, (37,), generator=torch.Generator().manual_seed(5)).tolist())
    log = os.path.join(root, "rounds.jsonl")
    os.environ["SPYRE_EAGLE_ROUND_LOG"] = log
    with host_spyre_kernels(), torch.no_grad():
        sched = build_scheduler(server_args(target, None if mode == "target" else draft))
        out = generate(sched, prompt, 40)
    print("OUT", mode, out)
    if os.path.exists(log):
        rows = [json.loads(line) for line in open(log)]
        print("ROUNDS", len(rows), "widths", sorted({r["width"] for r in rows}), "accepts", [r["accept"] for r in rows])


if __name__ == "__main__":
    main()
