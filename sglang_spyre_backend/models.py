# Copyright 2026 The Spyre-Inference Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Model-specific Spyre adaptations for SGLang's model classes.

Ported from ``spyre_inference/models/gemma4.py`` at
``0ccdbf6ac2da7faacf98db93464b274fb8f40126``:

- ``repair_head_dim_access`` (#717): transformers >= 5.16 makes gemma-4's bare
  ``config.head_dim`` / ``config.num_key_value_heads`` raise, and SGLang reads
  them in its config normalization. Applied when the config is parsed.
- ``force_text_backbone``: a gemma-4 checkpoint is served through its text
  decoder ``Gemma4ForCausalLM``, so the vision tower's weights are skipped.
  spyre-inference applies this to tower-free checkpoints by default; SGLang
  text serving on Spyre has no vision path, so it is applied to every gemma-4
  checkpoint here and an image request is rejected by the engine.
- ``configure_gemma4_moe_layers`` (#802): full-softmax routing over the raw
  router logits and a ``gelu_tanh`` expert recipe, with Gemma's per-expert output
  scale folded into the down-projection stack (``_fold_gemma4_expert_scale``)
  instead of into the routing weights.

Router (#877): SGLang's ``Gemma4Router`` already returns logits in the weight
dtype, which is what spyre-inference's ``SpyreGateLinear`` restores on vLLM, so
it needs no change.
"""

from __future__ import annotations

import logging
import os
from functools import partial
from typing import Any

import torch

from sglang_spyre_backend.moe import (
    SpyreMoERecipe,
    configure_spyre_moe_layer,
    prepare_moe_layer,
    spyre_moe_forward,
)

logger = logging.getLogger(__name__)

_GEMMA4_FULL_ATTENTION_ATTRS = {
    "global_head_dim": "head_dim",
    "num_global_key_value_heads": "num_key_value_heads",
}
_GEMMA4_TEXT_MODEL_TYPES = {"gemma4", "gemma4_text"}
GEMMA4_TEXT_BACKBONE = "Gemma4ForCausalLM"
GEMMA4_MULTIMODAL = "Gemma4ForConditionalGeneration"


def repair_head_dim_access(config: Any) -> None:
    """Upstream ``repair_head_dim_access``: restore the <=5.14 bare-attribute view."""
    if getattr(config, "model_type", None) not in _GEMMA4_TEXT_MODEL_TYPES:
        return
    text_config = getattr(config, "text_config", config)
    for cfg in {id(config): config, id(text_config): text_config}.values():
        cfg.allow_global_per_layer_attribute_access = True
    per_layer = getattr(text_config, "per_layer_config", None)
    layer_types = getattr(text_config, "layer_types", None)
    if per_layer is not None and layer_types:
        full_idx = [i for i, lt in enumerate(layer_types) if lt == "full_attention"]
        for global_attr, src_attr in _GEMMA4_FULL_ATTENTION_ATTRS.items():
            if hasattr(text_config, global_attr) or not full_idx:
                continue
            values = {getattr(per_layer[i], src_attr) for i in full_idx}
            if len(values) == 1:
                setattr(text_config, global_attr, values.pop())


def _serve_vision(config: Any) -> bool:
    """``SGLANG_SPYRE_VISION=1`` and a gemma-4 checkpoint with a vision tower: keep the
    multimodal architecture (upstream's default for a vision checkpoint) instead of
    pinning the text decoder."""
    from sglang_spyre_backend.vision import gemma4_mm as vision_gemma4

    return (
        vision_gemma4.enabled()
        and getattr(config, "model_type", None) in _GEMMA4_TEXT_MODEL_TYPES
        and getattr(config, "vision_config", None) is not None
    )


def force_text_backbone(config: Any) -> Any:
    """Serve a gemma-4 checkpoint through its text decoder (upstream
    ``GEMMA4_TEXT_BACKBONE_OVERRIDE``): the text config becomes the model config,
    so SGLang builds ``Gemma4ForCausalLM`` and skips the towers' weights."""
    if getattr(config, "model_type", None) not in _GEMMA4_TEXT_MODEL_TYPES:
        return config
    text_config = getattr(config, "text_config", None)
    if text_config is None:
        return config
    if getattr(config, "audio_config", None) is not None and getattr(
        config, "vision_config", None
    ) is None:
        raise NotImplementedError(
            "gemma-4 audio is not supported on Spyre; use a text-only or vision checkpoint."
        )
    text_config.architectures = [GEMMA4_TEXT_BACKBONE]
    # SGLang's own gemma-4 normalization (hf_transformers/config.py) keys on the
    # multimodal model_type; apply its mapping to the text config here. Base
    # attributes describe the full-attention layers, ``swa_*`` the sliding ones.
    swa_head_dim = text_config.head_dim
    swa_kv_heads = text_config.num_key_value_heads
    text_config.swa_head_dim = swa_head_dim
    text_config.swa_v_head_dim = swa_head_dim
    text_config.swa_num_key_value_heads = swa_kv_heads
    if getattr(text_config, "global_head_dim", None) is not None:
        text_config.head_dim = text_config.global_head_dim
    if getattr(text_config, "num_global_key_value_heads", None) is not None:
        text_config.num_key_value_heads = text_config.num_global_key_value_heads
    if not hasattr(text_config, "v_head_dim"):
        text_config.v_head_dim = text_config.head_dim
    for key in ("_name_or_path", "torch_dtype", "dtype"):
        if hasattr(config, key) and getattr(config, key, None) is not None:
            try:
                setattr(text_config, key, getattr(config, key))
            except Exception:
                pass
    logger.info("gemma-4: loading text-only backbone %s.", GEMMA4_TEXT_BACKBONE)
    return text_config


def _fold_gemma4_expert_scale(down_weight: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """Fold Gemma's output scale into the source down-projection stack."""
    return down_weight * scale.detach().to(down_weight.dtype).view(-1, 1, 1)


def configure_gemma4_moe_layers(layers) -> int:
    """Opt every gemma-4 MoE block into Spyre (upstream ``configure_gemma4_moe_layers``)."""
    configured = 0
    for decoder in layers:
        moe = getattr(decoder, "moe", None)
        if moe is None:
            continue
        configure_spyre_moe_layer(
            moe.experts,
            SpyreMoERecipe(
                activation="gelu_tanh",
                routing="full_softmax",
                prepare_down_weight=partial(_fold_gemma4_expert_scale, scale=moe.per_expert_scale),
                # spyre-inference #1632: four experts per trip for 128..512-token batches
                # (at 1,024 tokens four are slower than one at TP 4 shapes).
                expert_group=4,
                expert_group_tokens=(128, 512),
            ),
            top_k=moe.topk.topk_config.top_k,
        )
        moe._spyre_moe = True
        moe._spyre_moe_key = f"moe.{moe.layer_id}"
        # Built here, outside any trace: with SPYRE_SHARED_LAYER_GRAPHS (reference-typed LayerName) an opaque
        # object created inside the block graph is a graph break (one per layer per decode step).
        from sglang_spyre_backend.opaque import LayerName

        moe._spyre_moe_ln = LayerName(moe._spyre_moe_key)
        configured += 1
    if configured:
        logger.info("Spyre: configured %d Gemma-4 MoE layers.", configured)
    return configured


def _gemma4_moe_forward(self, hidden_states: torch.Tensor, router_logits: torch.Tensor):
    """``Gemma4MoE.forward`` on Spyre: experts from raw router logits, scale folded.

    The per-layer key reaches the op only as a hoisted ``LayerName``; branching on
    it here would make Dynamo guard on its value and compile one graph per layer.
    """
    if not getattr(self, "_spyre_moe", False):
        return self._sglang_forward(hidden_states, router_logits)
    from sglang_spyre_backend.opaque import LayerName

    num_tokens, hidden_dim = hidden_states.shape
    if (
        torch.compiler.is_compiling()
        and num_tokens % self.experts.spyre_moe_stick == 0
        and _moe_in_graph()
    ):
        # spyre-inference SpyreMoERunner / apply_monolithic: a stick-aligned batch traces the
        # experts into the block graph (grouped loop, #1630/#1632); other batches stay opaque (#1175).
        from sglang_spyre_backend.moe import spyre_moe_forward_in_graph

        return spyre_moe_forward_in_graph(self.experts, hidden_states, router_logits).view(num_tokens, hidden_dim)
    from sglang_spyre_backend.opaque import SHARED_LAYER_GRAPHS

    name = self._spyre_moe_ln if SHARED_LAYER_GRAPHS else LayerName(self._spyre_moe_key)
    out = torch.ops.sglang_spyre.moe_forward(hidden_states, router_logits, name)
    return out.view(num_tokens, hidden_dim)


def _gemma4_next_stream_one_allreduce(self, hidden_states, residual, per_layer_input, forward_batch):
    """``Gemma4DecoderLayer._next_stream`` with the dense-MLP and MoE partials reduced together.

    spyre-inference #1305 (``_fused_ffn_forward``): each part feeds its own RMSNorm, so they cannot
    be summed first, but one all-reduce of the two stacked replaces two. Same math as SGLang's
    unfused path otherwise; layers with PLE or without the MoE block keep SGLang's forward.
    """
    from sglang.srt.layers.layer_boundary import SumGroup

    if not self.enable_moe_block or getattr(self, "has_ple", False) or not _one_allreduce_applies():
        return self._sglang_next_stream(hidden_states, residual, per_layer_input, forward_batch)
    mlp_part = self.mlp(hidden_states)
    router_logits = self.router(residual)
    moe_part = self.moe(self.pre_feedforward_layernorm_2(residual), router_logits)
    mlp_out, moe_out = self.ffn_boundary.sum_part(
        torch.stack((mlp_part, moe_part)), forward_batch, SumGroup.TP
    ).unbind(0)
    hidden_states = self.post_feedforward_layernorm_1(mlp_out) + self.post_feedforward_layernorm_2(moe_out)
    hidden_states = self.post_feedforward_layernorm(hidden_states) + residual
    return hidden_states * self.layer_scalar


_MOE_IN_GRAPH: list = []


def _moe_in_graph() -> bool:
    """``SPYRE_MOE_IN_GRAPH`` = 1 | 0 | auto (default): auto traces stick-aligned MoE batches into the
    block graph only on torch-spyre >= 57f6bd95 (dev765, the pf/pf3 stack), which carries
    torch-spyre#6270 (LX accumulators); without it upstream measured the grouped loop 0.72x."""
    if not _MOE_IN_GRAPH:
        v = os.environ.get("SPYRE_MOE_IN_GRAPH", "auto")
        if v == "auto":
            from sglang_spyre_backend.attn_select import torch_spyre_runs_port

            _MOE_IN_GRAPH.append(bool(torch_spyre_runs_port()))
        else:
            _MOE_IN_GRAPH.append(v == "1")
    return _MOE_IN_GRAPH[0]


_ONE_ALLREDUCE: list = []


def _one_allreduce_applies() -> bool:
    """Cached (decided once per process, outside the traced blocks' concern): TP > 1 and the MoE output owes exactly the dense MLP's TP sum: no EP, MoE-TP = TP, and the
    experts did not already sum it (then stacking would sum it twice)."""
    if _ONE_ALLREDUCE:
        return _ONE_ALLREDUCE[0]
    if os.environ.get("SPYRE_GEMMA4_ONE_ALLREDUCE", "1") != "1":
        _ONE_ALLREDUCE.append(False)
        return False
    from sglang.srt.layers.moe.utils import post_experts_output_is_complete
    from sglang.srt.runtime_context import get_parallel

    p = get_parallel()
    _ONE_ALLREDUCE.append(
        p.tp_size > 1
        and p.moe_ep_size == 1
        and p.moe_tp_size == p.tp_size
        and not post_experts_output_is_complete(is_tp_path=True)
    )
    logger.info("Spyre gemma-4: dense-MLP + MoE outputs in one all-reduce: %s", _ONE_ALLREDUCE[0])
    return _ONE_ALLREDUCE[0]


_INSTALLED = False


def _patch_final_logit_softcap() -> None:
    """Take SGLang's host softcap path, not its Triton kernel.

    ``LogitsProcessor`` applies ``final_logit_softcapping`` (gemma-4: 30.0) with a
    Triton kernel unless the engine is the CPU one. On Spyre the LM head returns
    host logits, as spyre-inference's ``SpyreLogitsProcessor._apply_head`` does,
    so the softcap is the same ``cap * tanh(logits / cap)`` vLLM applies.
    """
    from sglang.srt.layers import logits_processor as lp

    lp._is_cpu = True


def install_config_hooks() -> None:
    """The config-parse repair alone: runs in every process, from activate()."""
    _patch_config_parse()


def _replicable_heads(num_heads: int, num_kv_heads: int, tp_size: int) -> bool:
    """Heads that TP shards without padding: query heads split evenly, and KV heads either split
    evenly or replicate (``QKVParallelLinear``: ``tp_size % kv == 0`` gives ``tp_size // kv`` replicas)."""
    if tp_size <= 1 or num_heads % tp_size:
        return False
    return num_kv_heads % tp_size == 0 or tp_size % num_kv_heads == 0


def _patch_unaligned_cpu_tp() -> None:
    """Keep replicable KV heads unpadded on SGLang's ``device == "cpu"`` load path.

    Spyre serves through ``ModelRunner``'s cpu branch, which runs
    ``update_config.adjust_config_with_unaligned_cpu_tp``. When the total KV heads do not divide the TP
    size it pads them (gemma-4 at TP4: full-attention KV heads 2 -> 4, query heads 16 -> 32) and relies on
    ``linear.py``'s ``_is_cpu`` loader branch to zero-pad the checkpoint rows. That branch is off on
    Spyre, so the checkpoint k_proj [2 x 512 rows] was narrowed at rank 3's padded offset 1536 and the
    load failed (IndexError, start out of range [-1024, 1024]). vLLM (spyre-inference) keeps 2 KV heads
    and replicates each over tp/2 ranks; ``QKVParallelLinear`` does the same when the config is left
    alone. So when the query heads split evenly and the KV heads replicate, the padded counts are put
    back (everything else the function does, MoE intermediate padding and the ``original_*`` stamps,
    is kept)."""
    from sglang.srt.model_executor import model_runner

    original = model_runner.adjust_config_with_unaligned_cpu_tp
    if getattr(original, "_spyre_replicated_kv", False):
        return

    def adjust_config_with_unaligned_cpu_tp(model_config, load_config, tp_size):
        heads = model_config.num_attention_heads
        kv_heads = model_config.get_total_num_kv_heads()
        configs = [model_config, model_config.hf_config, model_config.hf_text_config]
        keys = ("num_attention_heads", "num_key_value_heads")
        saved = [(c, {k: vars(c)[k] for k in keys if k in vars(c)}) for c in {id(c): c for c in configs}.values()]
        out = original(model_config, load_config, tp_size)
        if _replicable_heads(heads, kv_heads, tp_size) and out.get_total_num_kv_heads() != kv_heads:
            for config, values in saved:
                for key in keys:
                    if key in values:
                        setattr(config, key, values[key])
                    elif key in vars(config):
                        delattr(config, key)
            logger.info(
                "Spyre TP%d: keeping %d query / %d KV heads (KV replicated x%d) instead of SGLang's cpu head padding.",
                tp_size, heads, kv_heads, max(1, tp_size // kv_heads),
            )
        return out

    adjust_config_with_unaligned_cpu_tp._spyre_replicated_kv = True
    model_runner.adjust_config_with_unaligned_cpu_tp = adjust_config_with_unaligned_cpu_tp


def install() -> None:
    """Patch SGLang's config parse, final-logit softcap and gemma-4 MoE forward."""
    global _INSTALLED
    if _INSTALLED:
        return
    _patch_config_parse()
    _patch_unaligned_cpu_tp()
    _patch_final_logit_softcap()
    try:
        from sglang.srt.models.gemma4_causal import Gemma4MoE

        Gemma4MoE._sglang_forward = Gemma4MoE.forward
        Gemma4MoE.forward = _gemma4_moe_forward
        from sglang.srt.models.gemma4_causal import Gemma4DecoderLayer

        Gemma4DecoderLayer._sglang_next_stream = Gemma4DecoderLayer._next_stream
        Gemma4DecoderLayer._next_stream = _gemma4_next_stream_one_allreduce
    except ImportError:
        logger.debug("SGLang has no gemma4_causal; skipping the gemma-4 MoE adaptation")
    from sglang_spyre_backend import qwen3_5

    qwen3_5.install()
    from sglang_spyre_backend import qwen3_dense

    qwen3_dense.install()  # one compiled graph per Qwen3 layer (no layer_boundary graph breaks)
    from sglang_spyre_backend.vision import gemma4_mm as vision_gemma4
    from sglang_spyre_backend.vision import mistral3_mm as vision_mistral3

    vision_gemma4.install()
    vision_mistral3.install()
    from sglang_spyre_backend import gemma4_plain, mistral

    mistral.install()
    gemma4_plain.install()
    _INSTALLED = True


def _patch_config_parse() -> None:
    from sglang.srt.hf_transformers import config as hf_config_mod

    parser_cls = hf_config_mod.HfModelConfigParser
    if getattr(parser_cls, "_spyre_patched", False):
        return
    original_parse = parser_cls.parse

    def parse(self, model, trust_remote_code, revision=None, **kwargs):
        from transformers import AutoConfig

        # Load once ourselves to repair the gemma-4 view before SGLang reads it.
        real_from_pretrained = AutoConfig.from_pretrained

        def from_pretrained(*args, **kw):
            cfg = real_from_pretrained(*args, **kw)
            repair_head_dim_access(cfg)
            if _serve_vision(cfg):
                # SGLang's own Gemma4ForConditionalGeneration, its vision tower swapped for the
                # Spyre port (vision.gemma4_mm); SGLang normalizes the multimodal config itself.
                return cfg
            return force_text_backbone(cfg)

        AutoConfig.from_pretrained = from_pretrained
        try:
            config = original_parse(self, model, trust_remote_code, revision, **kwargs)
        finally:
            AutoConfig.from_pretrained = real_from_pretrained
        # Applied to the parsed result: SGLang 0.5.23 loads hybrid configs
        # (qwen3_5) through _try_load_raw_mamba_config, not AutoConfig.
        from sglang_spyre_backend.qwen3_5 import force_text_only

        return force_text_only(config)

    parser_cls.parse = parse
    parser_cls._spyre_patched = True


def post_load(model: torch.nn.Module) -> None:
    """Load-time adaptations that need the loaded weights (upstream load fix-ups)."""
    from sglang_spyre_backend import qwen3_5

    if qwen3_5.is_qwen3_5(model):
        # Host-side GDN params and the regrouped attention projections, before
        # the weights are transposed and moved; the RoPE cache goes to Spyre.
        qwen3_5.post_load(model, device=torch.device("spyre"), dtype=torch.float16)
    body = getattr(model, "model", None)
    layers = getattr(body, "layers", None) if body is not None else None
    from sglang_spyre_backend.vision import gemma4_mm as vision_gemma4
    from sglang_spyre_backend.vision import mistral3_mm as vision_mistral3

    # The multimodal model's text half: ``model.model`` aliases its ``language_model``.
    vision_gemma4.post_load(model)
    vision_mistral3.post_load(model)
    from sglang_spyre_backend import mistral

    mistral.post_load(model)
    if layers is not None and type(model).__name__ in (GEMMA4_TEXT_BACKBONE, GEMMA4_MULTIMODAL):
        is_moe = getattr(getattr(model.config, "text_config", model.config), "enable_moe_block", False)
        if not configure_gemma4_moe_layers(layers) and is_moe:
            raise RuntimeError(
                "gemma-4 MoE checkpoint, but no decoder layer exposes `moe`: SGLang has "
                "moved it; update configure_gemma4_moe_layers."
            )
        _one_allreduce_applies()  # decide before the blocks are traced
        # spyre-inference #1912: Gemma-4 measured close to fp32 with 2-byte norms.
        # Gemma-4 builds every Gemma4RMSNorm with scale_shift=0, so the weight needs no fold.
        for norm in body.modules():
            if type(norm).__name__ in ("RMSNorm", "Gemma4RMSNorm") and not getattr(norm, "scale_shift", 0.0):
                norm.spyre_activation_dtype = True
        if _moe_in_graph():
            # The in-graph expert loop is a for_each_tile scan whose while_loop lowering reads the
            # loop index with .item(); the block graphs compile without fullgraph, which then needs
            # capture_scalar_outputs (spyre-inference model_wrapper.py embed_multimodal, same reason).
            torch._dynamo.config.capture_scalar_outputs = True
        for decoder in layers:
            moe = getattr(decoder, "moe", None)
            if moe is not None and getattr(moe, "_spyre_moe", False):
                prepare_moe_layer(moe.experts)
                # Folded into the down stack; the routing weights must not apply it twice.
                moe.per_expert_scale.data.fill_(1.0)


__all__ = [
    "configure_gemma4_moe_layers",
    "force_text_backbone",
    "install",
    "post_load",
    "repair_head_dim_access",
]
