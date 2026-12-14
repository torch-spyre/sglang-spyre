"""Qwen3.5 (``qwen3_5``, dense, text-only) layer overrides for Spyre.

SGLang's ``Qwen3_5*`` constructors and weight loaders are kept, so sharded
parameters load unchanged; only two forwards are replaced (``install``):

* ``Qwen3_5GatedDeltaNet.forward`` (``models/qwen3_5.py`` ~L979): the
  ``in_proj_qkvz`` / ``in_proj_ba`` projections stay in the compiled block (on
  Spyre), the conv + gates + delta rule + gated RMSNorm run behind the opaque
  op ``torch.ops.sglang_spyre.gdn_core`` on the host
  (:class:`~sglang_spyre_backend.gdn_backend.SpyreGDNAttnBackend`, which reads
  and writes the MambaPool by request slot), and ``out_proj`` is back in the
  block. The row-parallel ``out_proj`` keeps ``reduce_results=False``: the layer
  boundary's ``sum_output`` all-reduces it (``layer_boundary/ops.py``), as for
  every other SGLang model.
* ``Qwen3_5AttentionDecoderLayer.self_attention`` (~L1620): hf-adapters'
  Spyre form of the gated full attention (``hf_qwen3_5.py``
  ``_split_gated_q_projection`` + ``rope_dim_permutation``). At load time
  (:func:`post_load`) the per-head ``[q | gate]`` rows of ``qkv_proj`` are
  regrouped to ``[q | gate | k | v]`` and the q/k head dims (and the q/k norm
  weights) are permuted so the partial RoPE (64 of 256 dims) becomes a
  full-head 2x2 rotation with an identity-padded cache: no head-dim slicing on
  the device. q.k is invariant under the shared permutation and v is not
  touched, so the attention output is unchanged.

Glue follows the existing Gemma-4 recipe: config hook as ``models.py``
``force_text_backbone``, opaque op + hoisted ``LayerName`` as ``opaque.py``
``moe_forward``, load-time host prep before ``move_model_to_spyre`` as
``models.post_load``; the device RoPE row format and 2x2 rotation are
``device_ops.rope_device_cache`` / ``_rotate_neox_2x2``.

The checkpoint is served text-only: :func:`force_text_only` sets
``language_model_only`` on the ``qwen3_5`` config, so
``Qwen3_5ForConditionalGeneration`` builds no vision tower and feeds 1-D
positions (for text, interleaved mRoPE with equal t/h/w positions is the 1-D
rotation).
"""

import logging
import os
from typing import Any, Optional

import torch

from sglang_spyre_backend import qwen3_5_gdn as gdn
from sglang_spyre_backend.opaque import LayerName

logger = logging.getLogger(__name__)

QWEN3_5_MODEL_TYPES = {"qwen3_5"}
QWEN3_5_TEXT_MODEL_TYPES = {"qwen3_5_text"}

_GDN_LAYERS: dict = {}
# Row block the device-mode GDN projections run at (custom_ops.linear._PAD_ROWS).
GDN_DEVICE_MIN_ROWS = 8


# ---------------------------------------------------------------------------
# config
# ---------------------------------------------------------------------------


def force_text_only(config: Any) -> Any:
    """Serve a dense qwen3_5 checkpoint text-only (no vision tower, 1-D RoPE)."""
    if getattr(config, "model_type", None) not in QWEN3_5_MODEL_TYPES:
        return config
    try:
        config.language_model_only = True
    except Exception:  # pragma: no cover - frozen configs
        return config
    # Conv states hold raw projection outputs; fp16 (the Spyre activation dtype)
    # stores them exactly, SGLang's bf16 default would round them.
    os.environ.setdefault("SGLANG_MAMBA_CONV_DTYPE", "float16")
    logger.info("qwen3_5: serving the text backbone only (language_model_only).")
    return config


# ---------------------------------------------------------------------------
# GDN layer: projections on Spyre, state math behind an opaque host op
# ---------------------------------------------------------------------------


def _host(t: torch.Tensor) -> torch.Tensor:
    return t if t.device.type == "cpu" else t.to("cpu")


def prepare_gdn_layer(module) -> None:
    """Host copies of the layer's conv / gate / norm parameters + op registration.

    Must run while the weights are on the host (before the body moves to Spyre).
    """
    from sglang_spyre_backend.gdn_backend import GDNLayerParams

    tp = module.attn_tp_size
    module._spyre_gdn = GDNLayerParams(
        layer_id=module.layer_id,
        conv_consts=gdn.prepare_gdn_conv_constants(
            _host(module.conv1d.weight.detach()), dtype=torch.float32
        ),
        conv_bias=None
        if module.conv1d.bias is None
        else _host(module.conv1d.bias.detach()).float(),
        A_log=_host(module.A_log.detach()).float().contiguous(),
        dt_bias=_host(module.dt_bias.detach()).float().contiguous(),
        num_k_heads=module.num_k_heads // tp,
        num_v_heads=module.num_v_heads // tp,
        head_k_dim=module.head_k_dim,
        head_v_dim=module.head_v_dim,
        norm_weight=_host(module.norm.weight.detach()).float().contiguous(),
        norm_eps=float(module.norm.eps),
    )
    # The conv runs on the host from conv_consts; its ColumnParallelLinear (a
    # [C, 1, K] weight) must not be transposed and moved by move_model_to_spyre.
    module.conv1d._spyre_host_only = True
    activation = getattr(module.norm, "activation", "silu")
    if activation not in (None, "silu", "swish"):
        raise NotImplementedError(f"Spyre GDN gated norm supports silu, got {activation}")
    from sglang_spyre_backend.opaque import set_layer_name

    set_layer_name(module, f"gdn.{module.layer_id}")
    _GDN_LAYERS[module.spyre_layer_name] = module
    _prepare_gdn_device(module)
    module._spyre_gdn_dev_on = getattr(module, "_spyre_gdn_dev", None) is not None
    module._spyre_gdn_ready = True


def _prepare_gdn_device(module) -> None:
    """``SPYRE_GDN_DEVICE=1``: device-step params, and ``in_proj_ba`` padded to
    ``[b | 0 | a | 0]`` so ``b`` and ``a`` each start on a 64-element stick."""
    from sglang_spyre_backend import gdn_device

    if not gdn_device.device_mode_enabled() or getattr(module, "_spyre_gdn_dev", None) is not None:
        return
    p = module._spyre_gdn
    weight = module.in_proj_ba.weight
    if weight.device.type != "cpu":
        logger.warning("Spyre GDN %s: in_proj_ba already on %s, decode stays on the host",
                       module.spyre_layer_name, weight.device)
        return
    module._spyre_gdn_dev = gdn_device.prepare_device_params(
        conv_weight=module.conv1d.weight.detach().to("cpu"),
        A_log=p.A_log, dt_bias=p.dt_bias, norm_weight=p.norm_weight, norm_eps=p.norm_eps,
        num_k_heads=p.num_k_heads, num_v_heads=p.num_v_heads,
        head_k_dim=p.head_k_dim, head_v_dim=p.head_v_dim, conv_bias=p.conv_bias,
    )
    if getattr(module.in_proj_ba, "bias", None) is not None:
        raise NotImplementedError("Spyre GDN device mode: in_proj_ba bias")
    weight.data = gdn_device.pad_ba_weight(weight.data, p.num_v_heads).contiguous()
    module._spyre_ba_padded = True


def _gdn_core(
    projected_qkvz: torch.Tensor, projected_ba: torch.Tensor, layer_name: LayerName, out_dim: int
) -> torch.Tensor:
    """Opaque-op body: ``[N, qkvz]``, ``[N, ba]`` -> gated-normed core ``[N, HV*Dv]``."""
    from sglang_spyre_backend.gdn_backend import active_backend

    module = _GDN_LAYERS[layer_name.value]
    p = module._spyre_gdn
    device, dtype = projected_qkvz.device, projected_qkvz.dtype
    dev_params = getattr(module, "_spyre_gdn_dev", None)
    from sglang_spyre_backend import oor_timers as _oor

    _t = _oor.now() if _oor.ON else 0.0
    if dev_params is not None:
        # Card-resident decode: inputs, states and output stay on the device.
        y = active_backend().run_gdn_device(p, dev_params, projected_qkvz, projected_ba)
        if y is not None:
            if _oor.ON:
                _oor.add("gdn_card", 1e3 * (_oor.now() - _t), "gdn_card_n")
            return y
    # Read the whole device tensor back, then slice on the host.
    qkvz = _host(projected_qkvz).float()
    ba = _host(projected_ba).float()
    if _oor.ON:
        _t1 = _oor.now()
        _oor.add("gdn_wait", 1e3 * (_t1 - _t), "gdn_n")
    if getattr(module, "_spyre_ba_padded", False):
        from sglang_spyre_backend.gdn_device import unpad_ba

        ba = torch.cat(unpad_ba(ba, p.num_v_heads), dim=-1)
    mixed_qkv, z, b, a = gdn.gdn_split_projections(
        qkvz, ba, p.num_k_heads, p.num_v_heads, p.head_k_dim, p.head_v_dim
    )
    core = active_backend().run_gdn(p, mixed_qkv, b, a)  # [N, HV, Dv] fp32
    # HF / SGLang round the core output to the activation dtype before the norm.
    act_dtype = dtype if dtype in (torch.float16, torch.bfloat16) else torch.float32
    y = gdn.gdn_gated_rms_norm(core.to(act_dtype), z.to(act_dtype), p.norm_weight, p.norm_eps)
    y = y.reshape(y.shape[0], out_dim)
    if _oor.ON:
        _t2 = _oor.now()
        _oor.add("gdn_host", 1e3 * (_t2 - _t1))
    if device.type != "cpu" or y.dtype != dtype:
        y = y.to(dtype=dtype).to(device)
    if _oor.ON:
        _oor.add("gdn_h2d", 1e3 * (_oor.now() - _t2))
    return y


def _gdn_core_fake(projected_qkvz, projected_ba, layer_name, out_dim):
    return projected_qkvz.new_empty((projected_qkvz.shape[0], out_dim))


_OP_REGISTERED = False


def _register_op() -> None:
    global _OP_REGISTERED
    if _OP_REGISTERED:
        return
    from sglang_spyre_backend.custom_ops.utils import direct_register_custom_op
    from sglang_spyre_backend.model_wrapper import full_guards

    direct_register_custom_op(op_name="gdn_core", op_func=full_guards(_gdn_core), fake_impl=_gdn_core_fake)
    _OP_REGISTERED = True


def spyre_gdn_forward(self, hidden_states, forward_batch):
    """``Qwen3_5GatedDeltaNet.forward`` on Spyre."""
    if isinstance(hidden_states, tuple):  # fused AR+quant tuples: take the activation
        hidden_states = hidden_states[0]
    # Only booleans are read in the trace: a string or object attribute of the layer would be guarded per
    # layer and give every layer its own graph (opaque.SHARED_LAYER_GRAPHS).
    if not getattr(self, "_spyre_gdn_ready", False):
        prepare_gdn_layer(self)
    n_rows = hidden_states.shape[0]
    pad = 0
    if self._spyre_gdn_dev_on and n_rows < GDN_DEVICE_MIN_ROWS:
        # Device mode: the merged-column projections pad a short row block to 8
        # and return out[:rows] (SpyrePaddedRowsLinearMethod, torch-spyre#4032),
        # so the opaque op would get a 1-row VIEW of an 8-row card buffer, whose
        # on-card tiling is the buffer's. Pad here instead: the op sees whole
        # [8, W] tensors and the card graph picks its rows in-graph.
        pad = GDN_DEVICE_MIN_ROWS - n_rows
        hidden_states = torch.nn.functional.pad(hidden_states, (0, 0, 0, pad))
    qkvz, _ = self.in_proj_qkvz(hidden_states)
    ba, _ = self.in_proj_ba(hidden_states)
    out_dim = (self.num_v_heads // self.attn_tp_size) * self.head_v_dim
    from sglang_spyre_backend.opaque import layer_name_of

    core = torch.ops.sglang_spyre.gdn_core(qkvz, ba, layer_name_of(self), out_dim)
    output, _ = self.out_proj(core)
    return output[:n_rows] if pad else output


# ---------------------------------------------------------------------------
# full attention: split q/gate, permuted partial RoPE, sigmoid output gate
# ---------------------------------------------------------------------------


def rope_dim_permutation(head_dim: int, rope_dim: int) -> torch.Tensor:
    """hf-adapters ``rope_dim_permutation``: pairs (j, j + rope_dim/2) of HF's
    rotate_half become (j, j + head_dim/2) of the full-head 2x2 rotation."""
    rope_half = rope_dim // 2
    pass_half = (head_dim - rope_dim) // 2
    return torch.cat(
        [
            torch.arange(0, rope_half),
            torch.arange(rope_dim, rope_dim + pass_half),
            torch.arange(rope_half, rope_dim),
            torch.arange(rope_dim + pass_half, head_dim),
        ]
    )


def build_rotation_cache(cos_sin_cache: torch.Tensor, head_dim: int) -> torch.Tensor:
    """``[P, 4 * head_dim/2]`` ``[[cos, -sin], [sin, cos]]`` rows, identity-padded.

    ``cos_sin_cache`` is SGLang's ``[P, rotary_dim]`` ``cat(cos, sin)``. Same row
    format as ``device_ops.rope_device_cache`` (``view(P, 2, 2, head_dim/2)``).
    """
    cos_sin = cos_sin_cache.detach().to("cpu", torch.float32)
    cos, sin = cos_sin.chunk(2, dim=-1)
    pad = head_dim // 2 - cos.shape[-1]
    if pad < 0:
        raise ValueError(f"rotary dim {2 * cos.shape[-1]} exceeds head_dim {head_dim}")
    if pad:
        cos = torch.cat([cos, torch.ones(cos.shape[0], pad)], dim=-1)
        sin = torch.cat([sin, torch.zeros(sin.shape[0], pad)], dim=-1)
    rot = torch.stack([cos, -sin, sin, cos], dim=1)  # [P, 4, half]
    return rot.reshape(cos.shape[0], -1).contiguous()


def _rotate(x: torch.Tensor, rot: torch.Tensor, head_dim: int) -> torch.Tensor:
    """2x2 rotation of ``x`` ``[N, H*D]`` by ``rot`` ``[N, 2, 2, D/2]``."""
    n = x.shape[0]
    pairs = x.view(n, -1, 2, head_dim // 2)
    out = (rot.unsqueeze(1) * pairs.unsqueeze(-3)).sum(dim=-2)
    return out.reshape(x.shape)


def _gemma_rms(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """GemmaRMSNorm (``(1 + w)``), fp32, without ``pow``."""
    dtype = x.dtype
    xf = x.float()
    xf = xf * torch.rsqrt((xf * xf).mean(-1, keepdim=True) + eps)
    return (xf * (1.0 + weight.float())).to(dtype)


def prepare_attention_layer(layer, device: Optional[torch.device] = None, dtype=None) -> None:
    """Regroup ``qkv_proj`` rows and permute q/k head dims for the Spyre form.

    Runs on host weights (before ``move_model_to_spyre``). Idempotent.
    """
    if getattr(layer, "_spyre_qkv_regrouped", False):
        return
    nh, nkv, hd = layer.num_heads, layer.num_kv_heads, layer.head_dim
    rope = layer.rotary_emb
    rope_dim = int(rope.rotary_dim)
    perm = rope_dim_permutation(hd, rope_dim) if rope_dim != hd else torch.arange(hd)
    if not rope.is_neox_style:
        raise NotImplementedError("Spyre Qwen3.5 attention expects neox-style RoPE")

    weight = layer.qkv_proj.weight
    w = weight.data.to("cpu")
    gate = layer.attn_output_gate
    q_rows = layer.q_size * (2 if gate else 1)
    wq, wk, wv = w.split([q_rows, layer.kv_size, layer.kv_size], dim=0)
    if gate:
        qg = wq.reshape(nh, 2, hd, -1)
        wq, wg = qg[:, 0], qg[:, 1]
    else:
        wq, wg = wq.reshape(nh, hd, -1), None
    wq = wq.reshape(nh, hd, -1)[:, perm]
    wk = wk.reshape(nkv, hd, -1)[:, perm]
    parts = [wq.reshape(nh * hd, -1)]
    if wg is not None:
        parts.append(wg.reshape(nh * hd, -1))
    parts += [wk.reshape(nkv * hd, -1), wv]
    weight.data = torch.cat(parts, dim=0).contiguous().to(weight.device)
    for norm in (layer.q_norm, layer.k_norm):
        norm.weight.data = norm.weight.data.to("cpu")[perm].contiguous().to(norm.weight.device)
        if hasattr(norm, "refresh_gemma_weight"):
            norm.gemma_weight.data = norm.gemma_weight.data.to("cpu")[perm].contiguous().to(
                norm.gemma_weight.device
            )

    # One rotation cache per RoPE module (shared by all layers). Setting
    # `_spyre_rotation_cache` also makes bodify's `rope_device_cache` (which
    # rejects partial rotary) a no-op for this module.
    if getattr(rope, "_spyre_qwen3_5_rot", None) is None:
        cache = build_rotation_cache(rope.cos_sin_cache, hd)
        target = torch.device("cpu") if device is None else torch.device(device)
        cdtype = torch.float32 if dtype is None else dtype
        if target.type == "spyre":
            from sglang_spyre_backend.custom_ops.utils import place_row_gathered

            cache = place_row_gathered(
                cache.to(cdtype), lambda t: t.to(device=target, dtype=cdtype), "Qwen3.5 RoPE cache"
            )
        else:
            cache = cache.to(dtype=cdtype)
        rope._spyre_qwen3_5_rot = cache
        rope._spyre_rotation_cache = cache
        rope._spyre_rotate_half = None
    layer._spyre_qkv_regrouped = True


def spyre_self_attention(self, positions, hidden_states, forward_batch):
    """``Qwen3_5AttentionDecoderLayer.self_attention`` on Spyre."""
    if not getattr(self, "_spyre_qkv_regrouped", False):
        return self._sglang_self_attention(positions, hidden_states, forward_batch)
    if isinstance(hidden_states, tuple):
        hidden_states = hidden_states[0]
    qkv, _ = self.qkv_proj(hidden_states)
    n = qkv.shape[0]
    hd = self.head_dim
    if self.attn_output_gate:
        q, gate, k, v = qkv.split([self.q_size, self.q_size, self.kv_size, self.kv_size], dim=-1)
    else:
        q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)
        gate = None
    eps = self.q_norm.variance_epsilon
    q = _gemma_rms(q.reshape(n, self.num_heads, hd), self.q_norm.weight, eps).reshape(n, -1)
    k = _gemma_rms(k.reshape(n, self.num_kv_heads, hd), self.k_norm.weight, eps).reshape(n, -1)
    if positions.dim() == 2:  # mRoPE layout [3, N]: equal rows for text
        positions = positions[0]
    cache = self.rotary_emb._spyre_qwen3_5_rot
    pos = positions.flatten()
    if pos.device.type != cache.device.type:
        pos = pos.to(cache.device)
    from sglang_spyre_backend import stf_hooks  # STF-R E3 (SPYRE_STF_RESIDENT=1): device rotation rows

    stf = stf_hooks.current()
    if stf is not None and stf.rot is not None:
        if stf.rot.shape[0] != n:
            raise RuntimeError(f"STF rot rows {stf.rot.shape[0]} != {n} attention rows")
        rot = stf.rot.to(q.dtype)
    else:
        rot = cache.index_select(0, pos).view(-1, 2, 2, hd // 2).to(q.dtype)
    q = _rotate(q, rot, hd)
    k = _rotate(k, rot, hd)
    attn_output = self.attn(q, k, v, forward_batch)
    if gate is not None:
        attn_output = attn_output * torch.sigmoid(gate)
    output, _ = self.o_proj(attn_output)
    return output


# ---------------------------------------------------------------------------
# install / load-time hooks
# ---------------------------------------------------------------------------

_INSTALLED = False


def install() -> None:
    """Patch the Qwen3.5 forwards, register the op, swap the GDN backend."""
    global _INSTALLED
    if _INSTALLED:
        return
    try:
        from sglang.srt.models import qwen3_5 as qmod
    except ImportError:
        logger.debug("SGLang has no qwen3_5 model; skipping the Qwen3.5 adaptation")
        return
    # gdn_backend imports hybrid_linear_attn_backend, which imports model_runner,
    # and this runs from init_backend while model_runner is mid-import. So the
    # backend swap waits until hybrid_linear_attn_backend has finished importing
    # (post_load also calls it, idempotently).
    from sglang_spyre_backend import _install_when_imported

    _install_when_imported(
        "sglang.srt.layers.attention.hybrid_linear_attn_backend",
        "sglang_spyre_backend.gdn_backend",
        "install",
        ready_attr="MambaAttnBackendBase",
    )
    _register_op()
    qmod.Qwen3_5GatedDeltaNet._sglang_forward = qmod.Qwen3_5GatedDeltaNet.forward
    qmod.Qwen3_5GatedDeltaNet.forward = spyre_gdn_forward
    attn_cls = qmod.Qwen3_5AttentionDecoderLayer
    attn_cls._sglang_self_attention = attn_cls.self_attention
    attn_cls.self_attention = spyre_self_attention
    install_plain_decoder(qmod)
    _INSTALLED = True


def is_qwen3_5(model) -> bool:
    try:
        from sglang.srt.models import qwen3_5 as qmod
    except ImportError:
        return False
    return any(isinstance(m, qmod.Qwen3_5GatedDeltaNet) for m in model.modules())


def post_load(model, device=None, dtype=None) -> int:
    """Load-time preparation (host weights): GDN host params + attention regroup."""
    from sglang_spyre_backend import oor_timers

    oor_timers.install()
    from sglang.srt.models import qwen3_5 as qmod

    from sglang_spyre_backend import gdn_backend

    # Before the attention backends are built (model_runner.initialize builds
    # them after load_model); see install() for why not earlier.
    gdn_backend.install()
    count = 0
    for m in model.modules():
        if isinstance(m, qmod.Qwen3_5GatedDeltaNet):
            prepare_gdn_layer(m)
            count += 1
        elif isinstance(m, qmod.Qwen3_5AttentionDecoderLayer):
            prepare_attention_layer(m, device=device, dtype=dtype)
            count += 1
    if count:
        logger.info("Spyre: prepared %d Qwen3.5 layers.", count)
    return count


__all__ = [
    "build_rotation_cache",
    "force_text_only",
    "install",
    "post_load",
    "prepare_attention_layer",
    "prepare_gdn_layer",
    "rope_dim_permutation",
    "spyre_gdn_forward",
    "spyre_self_attention",
]


# ---------------------------------------------------------------------------
# Plain decoder loop. SGLang 0.5.23 carries Qwen3.5's residual stream and its TP
# all-reduce in layer_boundary msgspec Structs (Contribution, DeclaredSum,
# ExitDecision, ...), which dynamo cannot trace, so every compiled block broke
# at its boundaries. These forwards keep the same math as an explicit
# (hidden, residual) pair, the shape of hf-adapters' _run_backbone_forward, with
# the row-parallel partials (reduce_results=False upstream) reduced in-graph.
# ---------------------------------------------------------------------------
def _reduce(x):
    from sglang.srt.distributed import tensor_model_parallel_all_reduce
    from sglang.srt.runtime_context import get_parallel

    return tensor_model_parallel_all_reduce(x) if get_parallel().tp_size > 1 else x


def _layer_input(layer, hidden_states, residual):
    if residual is None:
        return layer.input_layernorm(hidden_states), hidden_states
    if getattr(layer, "_spyre_reduce_input", False):  # SPYRE_AR_ROTATE: previous layer's MLP all-reduce
        hidden_states = _reduce(hidden_states)
    return layer.input_layernorm(hidden_states, residual)


def _layer_ffn(layer, hidden_states, residual):
    hidden_states, residual = layer.post_attention_layernorm(hidden_states, residual)
    out = layer.mlp(hidden_states)
    if getattr(layer, "_spyre_defer_ffn_reduce", False):  # SPYRE_AR_ROTATE: next block reduces it first
        return out, residual
    return _reduce(out), residual


def spyre_linear_layer_forward(self, positions, hidden_states, forward_batch, residual=None, **_):
    hidden_states, residual = _layer_input(self, hidden_states, residual)
    hidden_states = _reduce(self.linear_attn(hidden_states, forward_batch))
    return _layer_ffn(self, hidden_states, residual)


def spyre_attention_layer_forward(self, positions, hidden_states, forward_batch, residual=None, **_):
    hidden_states, residual = _layer_input(self, hidden_states, residual)
    hidden_states = _reduce(
        self.self_attention(
            positions=positions, hidden_states=hidden_states, forward_batch=forward_batch
        )
    )
    return _layer_ffn(self, hidden_states, residual)


def spyre_text_model_forward(
    self,
    input_ids,
    positions,
    forward_batch,
    input_embeds=None,
    pp_proxy_tensors=None,
    input_deepstack_embeds=None,
):
    from sglang.srt.layers.aux_hidden_states import AuxHiddenStateList

    if pp_proxy_tensors is not None or (
        input_deepstack_embeds is not None and input_deepstack_embeds.numel() > 0
    ):
        raise NotImplementedError("Spyre Qwen3.5: PP and deepstack inputs are not supported")
    hidden_states = self.embed_tokens(input_ids) if input_embeds is None else input_embeds
    from sglang_spyre_backend import stf_hooks  # STF-R E3 (SPYRE_STF_RESIDENT=1): device-picked verify embeddings

    stf = stf_hooks.current()
    if stf is not None and stf.embeds is not None:
        if stf.embeds.shape[0] != hidden_states.shape[0]:
            raise RuntimeError(f"STF embeds rows {stf.embeds.shape[0]} != {hidden_states.shape[0]} input rows")
        hidden_states = stf.embeds.to(hidden_states.dtype)
    residual = None
    aux_hidden_states = AuxHiddenStateList()
    from sglang_spyre_backend import distributed as spyre_dist

    if spyre_dist.ar_rotate_enabled():
        from sglang.srt.runtime_context import get_parallel

        spyre_dist.ensure_ar_rotation(
            self, self.layers[self.start_layer : self.end_layer], get_parallel().tp_size
        )
    for layer_idx in range(self.start_layer, self.end_layer):
        layer = self.layers[layer_idx]
        if getattr(layer, "_is_layer_to_capture", False):
            # SGLang captures the residual stream entering the layer (stage.py
            # capture_gathered after the fused add): embeddings at layer 0.
            aux_hidden_states.append(
                hidden_states if residual is None else hidden_states + residual
            )
        hidden_states, residual = layer(
            positions=positions,
            hidden_states=hidden_states,
            forward_batch=forward_batch,
            residual=residual,
        )
    hidden_states, _ = self.norm(hidden_states, residual)
    if len(aux_hidden_states) == 0:
        return hidden_states
    return hidden_states, aux_hidden_states


def install_plain_decoder(qmod) -> None:
    qmod.Qwen3_5LinearDecoderLayer.forward = spyre_linear_layer_forward
    qmod.Qwen3_5AttentionDecoderLayer.forward = spyre_attention_layer_forward
    qmod.Qwen3_5ForCausalLM.forward = spyre_text_model_forward
