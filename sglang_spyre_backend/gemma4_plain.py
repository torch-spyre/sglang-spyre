"""Gemma-4 text decoder as an explicit hidden-stream loop on Spyre: one compiled graph per layer.

SGLang 0.5.23's ``Gemma4DecoderLayer`` / ``Gemma4TextModel`` carry the residual stream and the TP sums in
``layer_boundary`` objects (``attn_boundary`` / ``ffn_boundary`` / ``residual_batch``), which dynamo cannot trace,
so every compiled decoder block breaks at its boundaries (finish/spec a0c61e1 measured ~20 breaks per layer on
Qwen3; ``qwen3_dense`` and ``qwen3_5.install_plain_decoder`` replace them the same way).

This is the structure vLLM's ``Gemma4DecoderLayer`` has, which spyre-inference compiles per layer, with
spyre-inference #1305's ``_fused_ffn_forward`` tail (dense-MLP and MoE partials reduced by one all-reduce):
input RMSNorm, self-attention (its core stays the opaque Spyre op) with the row-parallel partial reduced
in-graph, post-attention RMSNorm + residual, the dense MLP on ``pre_feedforward_layernorm`` and the MoE on
``pre_feedforward_layernorm_2`` of the same stream, their post norms summed, the post-FFN norm + residual,
the optional per-layer input (PLE), and the layer scalar. The math is SGLang's unfused path; only the
bookkeeping objects are gone.

``SPYRE_GEMMA4_PLAIN_DECODER=0`` keeps SGLang's own forwards (A/B). Aux hidden-state capture (DFlash/EAGLE)
and pipeline parallelism fall back to SGLang's forwards.
"""

from __future__ import annotations

import logging
import os

import torch

logger = logging.getLogger(__name__)

_INSTALLED = False


def enabled() -> bool:
    return os.environ.get("SPYRE_GEMMA4_PLAIN_DECODER", "1") == "1"


def _reduce(x: torch.Tensor) -> torch.Tensor:
    from sglang_spyre_backend.qwen3_5 import _reduce as reduce_tp

    return reduce_tp(x)


def layer_forward(self, positions, hidden_states, per_layer_input, forward_batch, capture_output=None, **kwargs):
    if capture_output is not None:
        return self._sglang_forward(positions, hidden_states, per_layer_input, forward_batch,
                                    capture_output=capture_output, **kwargs)
    residual = hidden_states
    hidden_states = self.input_layernorm(hidden_states)
    hidden_states = _reduce(
        self.self_attn(positions=positions, hidden_states=hidden_states, forward_batch=forward_batch)
    )
    hidden_states = self.post_attention_layernorm(hidden_states) + residual
    residual = hidden_states
    if self.enable_moe_block:
        mlp_part = self.mlp(self.pre_feedforward_layernorm(hidden_states))
        router_logits = self.router(residual)
        moe_part = self.moe(self.pre_feedforward_layernorm_2(residual), router_logits)
        mlp_out, moe_out = _reduce(torch.stack((mlp_part, moe_part))).unbind(0)
        hidden_states = self.post_feedforward_layernorm_1(mlp_out) + self.post_feedforward_layernorm_2(moe_out)
    else:
        hidden_states = _reduce(self.mlp(self.pre_feedforward_layernorm(hidden_states)))
    hidden_states = self.post_feedforward_layernorm(hidden_states) + residual
    if self.has_ple and per_layer_input is not None:
        gate, _ = self.per_layer_input_gate(hidden_states)
        gate = torch.nn.functional.gelu(gate, approximate="tanh")
        contribution, _ = self.per_layer_projection(gate * per_layer_input)
        hidden_states = hidden_states + self.post_per_layer_input_norm(contribution)
    return hidden_states * self.layer_scalar


def model_forward(self, input_ids, positions, forward_batch, input_embeds=None, per_layer_inputs=None,
                  pp_proxy_tensors=None, **kwargs):
    if (pp_proxy_tensors is not None or not self.pp_group.is_first_rank or not self.pp_group.is_last_rank
            or getattr(self, "layers_to_capture", None)):
        return self._sglang_forward(input_ids, positions, forward_batch, input_embeds=input_embeds,
                                    per_layer_inputs=per_layer_inputs, pp_proxy_tensors=pp_proxy_tensors, **kwargs)
    # SGLang 1.0.1: given embeddings are kept (the ids still feed the per-layer table).
    if input_embeds is None:
        if input_ids is None:
            raise ValueError("input_ids or input_embeds is required")
        input_embeds = self.embed_tokens(input_ids)
    if per_layer_inputs is None and input_ids is not None:
        per_layer_inputs = self.get_per_layer_inputs(input_ids)
    per_layer_inputs = self.project_per_layer_inputs(input_embeds, per_layer_inputs)
    hidden_states = input_embeds
    for i in range(self.start_layer, self.end_layer):
        pli = per_layer_inputs[:, i, :] if per_layer_inputs is not None else None
        hidden_states = self.layers[i](positions=positions, hidden_states=hidden_states, per_layer_input=pli,
                                       forward_batch=forward_batch, **kwargs)
    return self.norm(hidden_states)


def install() -> None:
    """Patch SGLang's Gemma-4 decoder layer and text-model forwards (idempotent)."""
    global _INSTALLED
    if _INSTALLED or not enabled():
        return
    try:
        from sglang.srt.models import gemma4_causal as g
    except ImportError:
        return
    g.Gemma4DecoderLayer._sglang_forward = g.Gemma4DecoderLayer.forward
    g.Gemma4DecoderLayer.forward = layer_forward
    g.Gemma4TextModel._sglang_forward = g.Gemma4TextModel.forward
    g.Gemma4TextModel.forward = model_forward
    _INSTALLED = True
    logger.info("Spyre gemma-4: plain hidden-stream decoder loop installed (one compiled graph per layer)")


__all__ = ["enabled", "install", "layer_forward", "model_forward"]
