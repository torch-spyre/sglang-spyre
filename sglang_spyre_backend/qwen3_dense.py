"""Qwen3 (dense) decoder as an explicit ``(hidden, residual)`` loop on Spyre: one compiled graph per layer.

SGLang 0.5.23's ``Qwen3DecoderLayer`` / ``Qwen3Model`` carry the residual stream (and the TP all-reduce) in
``layer_boundary`` objects (``attn_boundary.prepare/finish``, ``residual_batch``; the ``Contribution`` /
``DeclaredSum`` / ``OwedOutput`` classes of ``layer_boundary/residual/stream.py``), which dynamo cannot trace:
every compiled block broke ~20 times (Qwen3-8B TP1 decode: 721 compiled-region calls and dynamo cache lookups per
step, ~21 ms of host time, against spyre-inference's 77: one graph per layer plus the attention op).

This is the structure vLLM's ``Qwen3DecoderLayer.forward`` (what spyre-inference compiles per layer) has, and
the same treatment ``qwen3_5.install_plain_decoder`` gives Qwen3.5: input RMSNorm with the fused residual add,
self-attention (its attention core stays the opaque Spyre op), the row-parallel partials (``reduce_results=False``
upstream) reduced in-graph, post-attention RMSNorm with the residual add, MLP. The math is unchanged; only the
bookkeeping objects are gone. DFlash/EAGLE aux capture keeps SGLang's semantics: ``layers_to_capture`` holds
``k + 1`` for "after target layer k", captured as the residual stream entering that layer.

``SPYRE_QWEN3_PLAIN_DECODER=0`` keeps SGLang's own forwards (A/B).
"""

from __future__ import annotations

import logging
import os

logger = logging.getLogger(__name__)

_INSTALLED = False


def enabled() -> bool:
    return os.environ.get("SPYRE_QWEN3_PLAIN_DECODER", "1") == "1"


def layer_forward(self, positions, hidden_states, forward_batch, residual=None, capture_output=None, **_):
    from sglang_spyre_backend.qwen3_5 import _layer_ffn, _layer_input, _reduce

    hidden_states, residual = _layer_input(self, hidden_states, residual)
    hidden_states = _reduce(
        self.self_attn(positions=positions, hidden_states=hidden_states, forward_batch=forward_batch)
    )
    return _layer_ffn(self, hidden_states, residual)


def model_forward(self, input_ids, positions, forward_batch, input_embeds=None, pp_proxy_tensors=None):
    from sglang.srt.layers.aux_hidden_states import AuxHiddenStateList

    if pp_proxy_tensors is not None or not self.pp_group.is_first_rank or not self.pp_group.is_last_rank:
        raise NotImplementedError("Spyre Qwen3: pipeline parallelism is not supported")
    hidden_states = self.embed_tokens(input_ids) if input_embeds is None else input_embeds
    residual = None
    aux_hidden_states = AuxHiddenStateList()
    capture = set(getattr(self, "layers_to_capture", None) or ())
    for i in range(self.start_layer, self.end_layer):
        if i in capture:
            # SGLang captures "before layer i": the residual stream entering it (the embeddings at layer 0).
            aux_hidden_states.append(hidden_states if residual is None else hidden_states + residual)
        hidden_states, residual = self.layers[i](positions, hidden_states, forward_batch, residual=residual)
    hidden_states, _ = self.norm(hidden_states, residual)
    return (hidden_states, aux_hidden_states) if len(aux_hidden_states) else hidden_states


def install() -> None:
    """Patch SGLang's Qwen3 dense decoder layer and model forwards (idempotent)."""
    global _INSTALLED
    if _INSTALLED or not enabled():
        return
    try:
        from sglang.srt.models import qwen3 as qmod
    except ImportError:
        logger.debug("SGLang has no qwen3 model; skipping the Qwen3 plain decoder")
        return
    qmod.Qwen3DecoderLayer._sglang_forward = qmod.Qwen3DecoderLayer.forward
    qmod.Qwen3DecoderLayer.forward = layer_forward
    qmod.Qwen3Model._sglang_forward = qmod.Qwen3Model.forward
    qmod.Qwen3Model.forward = model_forward
    _INSTALLED = True
    logger.info("Spyre Qwen3: plain (hidden, residual) decoder loop installed (one compiled graph per layer)")
