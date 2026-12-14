"""Opaque attention and MoE ops at the block-graph boundary.

spyre-inference compiles each transformer block as one graph and keeps two
things out of it: the attention core, behind vLLM's
``unified_attention_with_output`` custom op (its per-sequence loop cannot be
captured with ``fullgraph=True``), and the MoE dispatch, behind
``moe_forward`` for token counts that are not a whole stick (#1175). This module
gives SGLang the same two boundaries as ``torch.ops.sglang_spyre.*`` ops: the
block graph sees one opaque node, and the op body runs spyre-inference's own
compiled kernels eagerly.

Layers are named the way vLLM names them: the op takes a ``LayerName``, vLLM's
hoisted value-type opaque object (``vllm/utils/torch_utils.py``), built inside
the traced frame from the layer's string name. Dynamo lifts it to a graph input
instead of baking it in as a constant, so identical blocks share one compiled
graph rather than one per layer (spyre-inference's block-sharing precondition,
``block_sharing_defeated_by``).
"""

from typing import Optional

import torch
from torch._library.opaque_object import register_opaque_type
from torch._opaque_base import OpaqueBase

from sglang_spyre_backend.custom_ops.utils import direct_register_custom_op

_ATTN_LAYERS: dict[str, torch.nn.Module] = {}
_MOE_LAYERS: dict[str, torch.nn.Module] = {}
_ATTN_BACKEND: list = [None]


class LayerName(OpaqueBase):
    """A module name as a hoisted torch opaque value (vLLM's ``LayerName``)."""

    def __init__(self, value: str):
        self.value = value

    def __eq__(self, other):
        return isinstance(other, LayerName) and self.value == other.value

    def __hash__(self):
        return hash(self.value)

    def __fx_repr__(self):
        return (f"LayerName({self.value!r})", {"LayerName": LayerName})


# SPYRE_SHARED_LAYER_GRAPHS=1: a reference-typed opaque object (a graph input guarded by type only) that each
# layer carries prebuilt as ``module._spyre_ln``. Measured (iter 01, TORCH_LOGS=recompiles): with the value type,
# every traced read of the layer's ``spyre_layer_name`` string installs a CONSTANT_MATCH guard (``... ==
# 'gdn.61'``), so the 48 GDN layers (and the 16 attention layers) each compile and cache their own block graph per
# token bucket: 572 recompiles in a 2-prompt run, ~190 s of compile per verify width, and a 48-entry dynamo
# cache scan on every block call. With the reference type and the prebuilt object, identical blocks share one
# graph (CPU inductor: 1 compile for N blocks, outputs exact).
SHARED_LAYER_GRAPHS = __import__("os").environ.get("SPYRE_SHARED_LAYER_GRAPHS", "1") == "1"  # default on (iter 01)
if SHARED_LAYER_GRAPHS:
    register_opaque_type(LayerName, typ="reference")
else:
    register_opaque_type(LayerName, typ="value", hoist=True)


def layer_name_of(module) -> "LayerName":
    """The ``LayerName`` a traced forward passes for ``module``: the prebuilt object (shared graphs), else one
    built from the module's name string (a per-layer constant guard)."""
    if SHARED_LAYER_GRAPHS:
        return module._spyre_ln
    return LayerName(module.spyre_layer_name)


def set_layer_name(module, name: str) -> None:
    """Name ``module`` for the opaque ops; the prebuilt object is made here, outside any trace."""
    module.spyre_layer_name = name
    module._spyre_ln = LayerName(name)


def set_attention_backend(backend) -> None:
    """The backend whose per-step metadata the attention op reads."""
    _ATTN_BACKEND[0] = backend


def register_attention_layers(model: torch.nn.Module) -> int:
    """Name every ``RadixAttention`` of ``model`` for the opaque op. Names are unique across the models of a
    process: a draft model's layer 0 does not take the target's ``attn.0``."""
    from sglang.srt.layers.radix_attention import RadixAttention

    count = 0
    for module in model.modules():
        if isinstance(module, RadixAttention):
            name = f"attn.{module.layer_id}"
            serial = 1
            while _ATTN_LAYERS.get(name, module) is not module:
                name = f"attn.{module.layer_id}.{serial}"
                serial += 1
            set_layer_name(module, name)
            _ATTN_LAYERS[name] = module
            count += 1
    return count


def attention_backend_for_call():
    """The backend an attention call runs on: the forward context's (sglang sets it per forward; the EAGLE-4
    harness's draft rows set their own, ``draft_steps.forward_draft_rows``), or its full-attention half for a
    hybrid backend; else the last Spyre backend constructed."""
    try:
        from sglang.srt.model_executor.forward_context import get_attn_backend, has_forward_context
    except ImportError:  # pragma: no cover - older sglang
        has_forward_context = None
    if has_forward_context is not None and has_forward_context():
        backend = get_attn_backend()
        for candidate in (backend, getattr(backend, "full_attn_backend", None)):
            if candidate is not None and hasattr(candidate, "_forward_impl"):
                return candidate
    return _ATTN_BACKEND[0]


def register_moe_layer(name: str, experts: torch.nn.Module) -> None:
    _MOE_LAYERS[name] = experts


def _unified_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    layer_name: LayerName,
    out_dim: int,
    save_kv_cache: bool,
) -> torch.Tensor:
    backend = attention_backend_for_call()
    assert backend is not None, "no Spyre attention backend is active"
    layer = _ATTN_LAYERS[layer_name.value]
    has_kv = k.numel() > 0
    return backend._forward_impl(
        q, k if has_kv else None, v if has_kv else None, layer, save_kv_cache and has_kv
    )


def _unified_attention_fake(q, k, v, layer_name, out_dim, save_kv_cache):
    return q.new_empty((q.shape[0], out_dim))


def _unified_attention_with_output(
    query: torch.Tensor,
    output: torch.Tensor,
    layer_name: LayerName,
    kv_cache_dummy_dep: Optional[torch.Tensor] = None,
) -> None:
    """The attention core only (spyre-inference's ``unified_attention_with_output``): the staged query rows of
    ``layer_name`` into ``output`` (both the impl's staging buffers). The KV write and the staging copies are
    traced into the block graph by :func:`spyre_radix_attention_forward`; ``kv_cache_dummy_dep`` orders this
    read after that write."""
    layer = _ATTN_LAYERS[layer_name.value]
    # The backend whose pages the traced write stored into (prepare_traced_layers), not the forward context's.
    backend = getattr(layer, "_spyre_kv_backend", None) or attention_backend_for_call()
    assert backend is not None, "no Spyre attention backend is active"
    backend._forward_core(query, output, layer)


def _unified_attention_with_output_fake(query, output, layer_name, kv_cache_dummy_dep=None) -> None:
    return None


def _moe_forward(
    x: torch.Tensor, router_logits: torch.Tensor, layer_name: LayerName
) -> torch.Tensor:
    from sglang_spyre_backend.moe import spyre_moe_forward

    return spyre_moe_forward(_MOE_LAYERS[layer_name.value], x, router_logits)


def _moe_forward_fake(x, router_logits, layer_name):
    return torch.empty_like(x)


from sglang_spyre_backend.model_wrapper import full_guards  # noqa: E402

direct_register_custom_op(
    op_name="unified_attention",
    op_func=full_guards(_unified_attention),
    fake_impl=_unified_attention_fake,
)
direct_register_custom_op(
    op_name="unified_attention_with_output",
    op_func=full_guards(_unified_attention_with_output),
    mutates_args=["output"],
    fake_impl=_unified_attention_with_output_fake,
)
direct_register_custom_op(
    op_name="moe_forward",
    op_func=full_guards(_moe_forward),
    fake_impl=_moe_forward_fake,
)


def spyre_radix_attention_forward(
    self,
    q,
    k,
    v,
    forward_batch=None,
    save_kv_cache: bool = True,
    key_value_num_tokens=None,
    **kwargs,
):
    """``RadixAttention.forward`` on Spyre: one opaque op per layer call."""
    if kwargs:
        raise NotImplementedError(
            f"Spyre attention does not support {sorted(kwargs)} (sinks, rope fusion, ...)"
        )
    if getattr(self, "spyre_traced_kv", False):
        return _traced_kv_attention(self, q, k, v, bool(save_kv_cache))
    if k is None:
        k = v = q.new_empty(0)
    out_dim = self.tp_q_head_num * self.v_head_dim
    return torch.ops.sglang_spyre.unified_attention(
        q, k, v, layer_name_of(self), out_dim, bool(save_kv_cache)
    )


def _traced_kv_attention(layer, q, k, v, save_kv_cache: bool):
    """spyre-inference's ``Attention.forward`` split (``v1/attention/attn_layer.py``): the KV write and the
    query / output staging copies are traced into the block graph (one fused Spyre graph per block instead
    of eager kernels and copies per layer), only the attention core stays opaque.

    The layer carries (set by ``SpyreAttentionBackend.prepare_traced_layers``): ``spyre_kv_rows`` (the
    head-major K / V row views of its pages), ``spyre_slots`` (the step's per-KV-head write index, published
    once per forward for the padded token bucket) and ``spyre_staging`` (the impl's query / output staging
    buffers).
    """
    from sglang_spyre_backend.attn_select import reshape_and_cache_kv_kernel

    reshape_and_cache_kernel = reshape_and_cache_kv_kernel()

    rows = q.shape[0]
    heads, kv_heads, head = layer.tp_q_head_num, layer.tp_k_head_num, layer.qk_head_dim
    dep = None
    slots = layer.spyre_slots.slots
    if save_kv_cache and k is not None and v is not None and slots is not None:
        k_rows, v_rows = layer.spyre_kv_rows
        reshape_and_cache_kernel(
            k.reshape(rows, kv_heads, head), v.reshape(rows, kv_heads, head), k_rows, v_rows, slots
        )
        dep = k_rows
    q_in, out_buf = layer.spyre_staging
    q_in[:rows] = q.reshape(rows, heads, head)
    torch.ops.sglang_spyre.unified_attention_with_output(
        q_in, out_buf, layer_name_of(layer), kv_cache_dummy_dep=dep
    )
    output = torch.empty((rows, heads, head), dtype=q.dtype, device=q.device)
    output.copy_(out_buf[:rows])
    return output.reshape(rows, heads * layer.v_head_dim)


__all__ = [
    "LayerName",
    "register_attention_layers",
    "register_moe_layer",
    "set_attention_backend",
    "spyre_radix_attention_forward",
]
