"""Ministral-3 text decoder on Spyre: Llama-4 attention temperature scaling.

Ported from ``spyre_inference/models/mistral.py`` at ``dd9d5d1e``. SGLang's
``Ministral3Attention`` computes ``1 + beta * log(1 + floor(pos / orig_max))`` inside the
decoder block and multiplies the rank-3 rope output by it. On Spyre that fails twice, as
upstream found on vLLM's ``MistralAttention``: the int64 -> float convert has no torch-spyre
typecast, and the broadcast multiply of the rotated q against the scale lowers as a mixed-EA
pointwise (the decode block's "mixed EA ... stick maps to host dim 3 of size 64"). Upstream's
fix, unchanged here:

- the scale runs on the host behind an opaque op (``torch.ops.sglang_spyre.llama4_attn_scale``),
  computed once per step and shared by every layer (single-slot cache, reset per body forward);
- it is applied to the 2-D q *before* rope: rope is a per-token linear rotation and the scale a
  per-token scalar, so ``R(s*q) == s*R(q)``.
"""

from __future__ import annotations

import logging

import torch

from sglang_spyre_backend.custom_ops.utils import convert, direct_register_custom_op

logger = logging.getLogger(__name__)

# Single-slot cache holding ``(key, positions, scale)``; see ``_llama4_attn_scale_op``.
_llama4_scale_cache: tuple | None = None


def _llama4_scale_host(positions: torch.Tensor, beta: float, original_max_position_embeddings: int) -> torch.Tensor:
    """SGLang's / vLLM's ``_get_llama_4_attn_scale``: ``[T, 1]``."""
    pos = positions.to(torch.float32)
    return (1 + beta * torch.log(1 + torch.floor(pos / original_max_position_embeddings))).unsqueeze(-1)


def _llama4_attn_scale_op(
    positions: torch.Tensor, beta: float, original_max_position_embeddings: int
) -> torch.Tensor:
    """The scale on the host, cached across the layers of one step (upstream: no contents in the
    key, freshness from ``reset_llama4_scale_cache`` at the step boundary)."""
    global _llama4_scale_cache
    key = (positions.data_ptr(), tuple(positions.shape), beta, original_max_position_embeddings, str(positions.device))
    if _llama4_scale_cache is not None and _llama4_scale_cache[0] == key:
        return _llama4_scale_cache[2]
    scaling = _llama4_scale_host(convert(positions, device="cpu"), beta, original_max_position_embeddings)
    scaling = convert(scaling, device=positions.device, dtype=torch.float16)
    # Hold ``positions``: a freed address could be reused within the step and hit.
    _llama4_scale_cache = (key, positions, scaling)
    return scaling


def reset_llama4_scale_cache(*_args, **_kwargs) -> None:
    global _llama4_scale_cache
    _llama4_scale_cache = None


def _llama4_attn_scale_fake(positions: torch.Tensor, beta: float, original_max_position_embeddings: int) -> torch.Tensor:
    return torch.empty((positions.shape[0], 1), dtype=torch.float16, device=positions.device)


_REGISTERED = False


def _register_op() -> None:
    global _REGISTERED
    if _REGISTERED:
        return
    direct_register_custom_op(
        op_name="llama4_attn_scale", op_func=_llama4_attn_scale_op, fake_impl=_llama4_attn_scale_fake
    )
    _REGISTERED = True


def _spyre_ministral3_attention_forward(self, positions: torch.Tensor, hidden_states: torch.Tensor, forward_batch):
    """``Ministral3Attention.forward`` with the scale applied before rope (upstream
    ``SpyreMistralAttention.forward``)."""
    if getattr(self, "llama_4_scaling_beta", None) is None:
        return self._sglang_forward(positions, hidden_states, forward_batch)
    qkv, _ = self.qkv_proj(hidden_states)
    q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)
    scale = torch.ops.sglang_spyre.llama4_attn_scale(
        positions, float(self.llama_4_scaling_beta), int(self.max_position_embeddings)
    )
    q = (q * scale).to(q.dtype)
    q, k = self.rotary_emb(positions, q, k)
    attn_output = self.attn(q, k, v, forward_batch)
    output, _ = self.o_proj(attn_output)
    return output


_INSTALLED = False


def install() -> None:
    global _INSTALLED
    if _INSTALLED:
        return
    try:
        from sglang.srt.models.ministral3 import Ministral3Attention
    except ImportError:
        return
    _register_op()
    Ministral3Attention._sglang_forward = Ministral3Attention.forward
    Ministral3Attention.forward = _spyre_ministral3_attention_forward
    install_plain_decoder()
    _INSTALLED = True


def post_load(model) -> None:
    """Reset the step cache at every body forward (upstream resets once per model forward)."""
    try:
        from sglang.srt.models.ministral3 import Ministral3Model
    except ImportError:
        return
    for m in model.modules():
        if isinstance(m, Ministral3Model) and not getattr(m, "_spyre_scale_reset", False):
            m.register_forward_pre_hook(reset_llama4_scale_cache)
            m._spyre_scale_reset = True


__all__ = ["install", "post_load", "reset_llama4_scale_cache"]


# ---------------------------------------------------------------------------
# Plain (hidden, residual) decoder loop for Ministral-3 (finish/spec a0c61e1's Qwen3 treatment): SGLang
# 0.5.23's Llama layers carry the residual stream and TP sums in layer_boundary objects, which dynamo cannot
# trace, so each compiled block breaks at its boundaries. Same math; SPYRE_MINISTRAL3_PLAIN_DECODER=0 restores
# SGLang's forwards. Aux capture / PP fall back to them.
# ---------------------------------------------------------------------------


def _reduce_if_partial(x: torch.Tensor, linear) -> torch.Tensor:
    from sglang_spyre_backend.qwen3_5 import _reduce

    return x if getattr(linear, "reduce_results", False) else _reduce(x)


def ministral3_layer_forward(self, positions, hidden_states, forward_batch, residual=None, capture_output=None, **_):
    if residual is None:
        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)
    else:
        hidden_states, residual = self.input_layernorm(hidden_states, residual)
    hidden_states = _reduce_if_partial(
        self.self_attn(positions=positions, hidden_states=hidden_states, forward_batch=forward_batch),
        self.self_attn.o_proj,
    )
    hidden_states, residual = self.post_attention_layernorm(hidden_states, residual)
    hidden_states = _reduce_if_partial(self.mlp(hidden_states), self.mlp.down_proj)
    return hidden_states, residual


def ministral3_model_forward(self, input_ids, positions, forward_batch, input_embeds=None, pp_proxy_tensors=None):
    if (pp_proxy_tensors is not None or not self.pp_group.is_first_rank or not self.pp_group.is_last_rank
            or getattr(self, "layers_to_capture", None)):
        return self._sglang_forward(input_ids, positions, forward_batch, input_embeds, pp_proxy_tensors)
    hidden_states = self.embed_tokens(input_ids) if input_embeds is None else input_embeds
    residual = None
    for i in range(self.start_layer, self.end_layer):
        hidden_states, residual = self.layers[i](positions, hidden_states, forward_batch, residual=residual)
    hidden_states, _ = self.norm(hidden_states, residual)
    return hidden_states


def install_plain_decoder() -> None:
    import os

    if os.environ.get("SPYRE_MINISTRAL3_PLAIN_DECODER", "1") != "1":
        return
    try:
        from sglang.srt.models import ministral3 as m3
    except ImportError:
        return
    if getattr(m3.Ministral3DecoderLayer, "_spyre_plain", False):
        return
    m3.Ministral3DecoderLayer._sglang_forward = m3.Ministral3DecoderLayer.forward
    m3.Ministral3DecoderLayer.forward = ministral3_layer_forward
    m3.Ministral3DecoderLayer._spyre_plain = True
    m3.Ministral3Model._sglang_forward = m3.Ministral3Model.forward
    m3.Ministral3Model.forward = ministral3_model_forward
    logger.info("Spyre Ministral-3: plain (hidden, residual) decoder loop installed")
