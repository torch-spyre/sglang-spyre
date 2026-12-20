"""Spyre-resident forms of the Qwen3.5 Gated DeltaNet core (``SPYRE_GDN_DEVICE=1``).

Same math as :mod:`sglang_spyre_backend.qwen3_5_gdn` (the fp32 host reference),
rewritten in op forms that stay inside torch-spyre's supported envelope, so the
conv, gates, l2norm, delta rule and gated RMSNorm can run as one compiled Spyre
graph per layer call with the states resident on the card.

Design rules (each one is a device constraint, not a style choice):

* No fp32 matmul. Spyre matmuls are fp16 (hf-adapters keeps its one-hot conv
  selectors "off Spyre's unsupported fp32 BMM path"). The decode step is
  therefore matmul-free except for one fp16 one-hot *expansion* whose output
  is exact (a single nonzero term per output element).
* Every tensor keeps a whole number of 64-element sticks on its last dim and is
  never re-sticked. Per-row quantities come out of last-dim ``keepdim``
  reductions (the RMSNorm statistic form) and are only ever broadcast back over
  that same row; per-column quantities are rows broadcast over the outer dim.
  A row vector is turned into a column with ``(eye * row).sum(-1, keepdim)``
  and back with ``(col * eye).sum(-2)``, both exact in fp32.
* fp16-only graph boundary: an in-graph fp16 -> fp32 cast yields a *staggered*
  fp32 element arrangement that torch-spyre cannot mix with a full fp32 graph
  input, so fp32 state / constants cross as fp16 ``(hi, lo)`` pairs
  (:func:`gdn_decode_step_hilo`, ~20-bit, measured 2.8e-6 state drift at 2048
  real tokens on a card).
* Only ``SPYRE_FP32_OPS`` (torch-spyre ``_inductor/constants.py``): softplus
  is rebuilt from relu / abs / exp / log. The card's fp32 ``exp`` is ~11-bit
  (rel 4.2e-4), so exp is Newton-refined against the fp32-accurate ``log`` and
  the decay near 1 uses ``1 + expm1`` Taylor (:func:`_exp_nonpos`), which keeps
  the slightly biased fp32 rounding from accumulating in long-memory heads.
* Static shapes; Python ints (head counts, dims) are trace-time constants and
  all per-layer values are tensor inputs, so all GDN layers share one graph.

Measured on Spyre card 0 (tests/spyre_gdn_probe.py, TP4 rank shapes, B=1):
one fused decode graph per layer call, 0.365 ms median; real Qwen3.8 layer 48
over 2048 card-resident tokens vs the fp32 host reference: state rel 2.8e-6,
conv state bit-exact, y / out_proj partial rel 7e-4 (the DL16 output rounding).
The chunk / tree form below is CPU-proven but gave WRONG numerics on the card
(rel 0.37) and is not wired in: prefill / verify stay on the host.

Layouts (per TP rank, local heads):

* ``qkvz`` ``[B, 2*HK*Dk + 2*HV*Dv]`` (SGLang order ``q|k|v|z``), fp16.
* ``ba`` ``[B, BA]``: ``in_proj_ba`` padded at load time (:func:`pad_ba_weight`)
  to ``[b | 0 | a | 0]`` with ``b`` at column 0 and ``a`` at column ``BA/2``, so
  both start on a stick (``HV`` = 12 at TP4 is a partial stick).
* conv state ``[B, K-1, C]`` (oldest first) -- the transpose of SGLang's
  ``[B, C, K-1]``: the 3-wide window would be a partial stick, ``C`` (2560 at
  TP4) is 40 sticks. Shift-in is a ``cat`` on dim 1, taps are row slices.
* ssm state ``[B, HV, Dv, Dk]`` fp32, SGLang's layout, ``Dk`` on the stick.

Chunked / tree form (:func:`gdn_chunk_device`): the WY transform with the
unit-lower-triangular inverse ``(I + A)^-1`` by recursive doubling
(:func:`unit_lower_inverse`, log2(T) levels of ``D - D (A*M_b) D``, matmuls
and constant masks only), and an *inclusive ancestor mask* in place of the
causal mask, so the same kernel serves prefill chunks (causal mask), chain
verify (causal) and EAGLE tree verify (ancestor mask, parent-first order).
The nilpotent series ``(I - A)(I + A^2)(I + A^4)...`` is algebraically exact
but overflows fp32 on real Qwen3.8 chunks (correlated keys make ``A^n`` huge
before it cancels), so it is kept only for the numerics study.

No sglang / torch_spyre imports: importable and testable card-free.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, NamedTuple, Optional

import os

import torch
import torch.nn.functional as F

STICK = 64
L2NORM_EPS = 1e-6


# ---------------------------------------------------------------------------
# load-time layouts
# ---------------------------------------------------------------------------


def ba_layout(num_v_heads: int) -> tuple[int, int]:
    """``(width, a_offset)`` of the stick-padded ``[b | 0 | a | 0]`` projection."""
    half = STICK // 2 * math.ceil(num_v_heads / (STICK // 2))
    return 2 * half, half


def pad_ba_weight(weight: torch.Tensor, num_v_heads: int) -> torch.Tensor:
    """``in_proj_ba`` rows ``[b (HV) | a (HV)]`` -> ``[b | 0 | a | 0]`` (``width`` rows)."""
    width, off = ba_layout(num_v_heads)
    if weight.shape[0] != 2 * num_v_heads:
        raise ValueError(f"in_proj_ba has {weight.shape[0]} rows, expected {2 * num_v_heads}")
    out = weight.new_zeros((width, *weight.shape[1:]))
    out[:num_v_heads] = weight[:num_v_heads]
    out[off : off + num_v_heads] = weight[num_v_heads:]
    return out


def unpad_ba(ba: torch.Tensor, num_v_heads: int) -> tuple[torch.Tensor, torch.Tensor]:
    """``(b, a)`` ``[..., HV]`` from a padded ``[..., width]`` projection."""
    _, off = ba_layout(num_v_heads)
    return ba[..., :num_v_heads], ba[..., off : off + num_v_heads]


def conv_state_to_device(conv_state: torch.Tensor) -> torch.Tensor:
    """SGLang ``[..., C, K-1]`` -> device ``[..., K-1, C]`` (host-side relayout)."""
    return conv_state.transpose(-1, -2).contiguous()


def conv_state_from_device(conv_state: torch.Tensor) -> torch.Tensor:
    return conv_state.transpose(-1, -2).contiguous()


@dataclass
class GDNDeviceParams:
    """Per-layer tensors of the device step (move with :meth:`to`)."""

    taps: torch.Tensor  # [K, C] fp32, taps[K-1] multiplies the current token
    gate_expand: torch.Tensor  # [BA, HV*Dk + HV*Dv] fp16 one-hot
    neg_a: torch.Tensor  # [HV, 1, Dk] fp32, -exp(A_log) per head, repeated
    dt_bias: torch.Tensor  # [HV, 1, Dk] fp32
    eye_v: torch.Tensor  # [Dv, Dv] fp32
    norm_weight: torch.Tensor  # [Dv] fp32
    num_k_heads: int
    num_v_heads: int
    head_k_dim: int
    head_v_dim: int
    kernel_size: int
    norm_eps: float
    conv_bias: Optional[torch.Tensor] = None  # [C] fp32

    @property
    def scale(self) -> float:
        return self.head_k_dim**-0.5

    @property
    def conv_dim(self) -> int:
        return 2 * self.num_k_heads * self.head_k_dim + self.num_v_heads * self.head_v_dim

    def tensors(self) -> tuple:
        return (self.taps, self.gate_expand, self.neg_a, self.dt_bias, self.eye_v, self.norm_weight)

    def static(self) -> dict:
        return dict(
            hk=self.num_k_heads, hv=self.num_v_heads, dk=self.head_k_dim, dv=self.head_v_dim,
            norm_eps=self.norm_eps,
        )

    def to(self, device=None, *, convert: Optional[Callable] = None) -> "GDNDeviceParams":
        move = convert or (lambda t: t.to(device))
        return GDNDeviceParams(
            *(move(t) for t in self.tensors()),
            num_k_heads=self.num_k_heads, num_v_heads=self.num_v_heads,
            head_k_dim=self.head_k_dim, head_v_dim=self.head_v_dim,
            kernel_size=self.kernel_size, norm_eps=self.norm_eps,
            conv_bias=None if self.conv_bias is None else move(self.conv_bias),
        )


def gate_expand_matrix(num_v_heads, head_k_dim, head_v_dim, dtype=torch.float16):
    """One-hot ``[BA, HV*Dk + HV*Dv]``: ``a`` column ``off+h`` -> ``a_rep[h, :Dk]``,
    ``b`` column ``h`` -> ``b_rep[h, :Dv]``. ``ba @ E`` copies fp16 values exactly."""
    width, off = ba_layout(num_v_heads)
    e = torch.zeros(width, num_v_heads * (head_k_dim + head_v_dim), dtype=dtype)
    base = num_v_heads * head_k_dim
    for h in range(num_v_heads):
        e[off + h, h * head_k_dim : (h + 1) * head_k_dim] = 1
        e[h, base + h * head_v_dim : base + (h + 1) * head_v_dim] = 1
    return e


def prepare_device_params(
    *,
    conv_weight: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    norm_weight: torch.Tensor,
    norm_eps: float,
    num_k_heads: int,
    num_v_heads: int,
    head_k_dim: int,
    head_v_dim: int,
    conv_bias: Optional[torch.Tensor] = None,
) -> GDNDeviceParams:
    """Host-side build (CPU tensors) from per-rank layer parameters."""
    w = conv_weight.detach().to("cpu", torch.float32)
    if w.dim() == 3:
        w = w[:, 0, :]
    taps = w.t().contiguous()  # [K, C]
    # Same fp32 value as the host reference's -A_log.float().exp().
    neg_a = (-A_log.detach().to("cpu", torch.float32).exp()).reshape(num_v_heads, 1, 1)
    dtb = dt_bias.detach().to("cpu", torch.float32).reshape(num_v_heads, 1, 1)
    return GDNDeviceParams(
        taps=taps,
        gate_expand=gate_expand_matrix(num_v_heads, head_k_dim, head_v_dim),
        neg_a=neg_a.expand(num_v_heads, 1, head_k_dim).contiguous(),
        dt_bias=dtb.expand(num_v_heads, 1, head_k_dim).contiguous(),
        eye_v=torch.eye(head_v_dim, dtype=torch.float32),
        norm_weight=norm_weight.detach().to("cpu", torch.float32).contiguous(),
        num_k_heads=num_k_heads,
        num_v_heads=num_v_heads,
        head_k_dim=head_k_dim,
        head_v_dim=head_v_dim,
        kernel_size=taps.shape[0],
        norm_eps=float(norm_eps),
        conv_bias=None if conv_bias is None else conv_bias.detach().to("cpu", torch.float32),
    )


# ---------------------------------------------------------------------------
# shared pieces
# ---------------------------------------------------------------------------


def _l2norm(x):
    return x * torch.rsqrt((x * x).sum(dim=-1, keepdim=True) + L2NORM_EPS)


def _repeat_heads(x, rep):
    """``[B, HK, D]`` -> ``[B, HK*rep, D]`` (repeat_interleave on an outer dim)."""
    if rep == 1:
        return x
    b, hk, d = x.shape
    return x.unsqueeze(2).expand(b, hk, rep, d).reshape(b, hk * rep, d)


# Spyre fp32 transcendental precision (measured on a card, tests/spyre_gdn_probe.py
# --part prec): mul / add / sum / log / rsqrt are fp32-accurate (rel ~1.6e-7),
# exp is not (rel 4.2e-4, ~11 bits; sigmoid / silu built on it 1e-4). The
# decay exp(g) multiplies the state every token, so exp is refined with one
# Newton step on log(y) = x, which squares its error; sigmoid / silu / softplus
# are built on it. Arguments are clamped to [-20, 20] (exp(-20) = 2e-9 stands
# in for anything smaller: absolute error < 2e-9), so log never sees 0.
EXP_CLAMP = 20.0


def _exp(x):
    """fp32-accurate ``exp`` from the card's exp + log: ``e0 (1 + x - log e0)``."""
    x = torch.clamp(x, -EXP_CLAMP, EXP_CLAMP)
    e0 = torch.exp(x)
    return e0 * (1.0 + (x - torch.log(e0)))


def _exp_nonpos(x):
    """``exp(x)`` for ``x <= 0`` with an error relative to ``1 - exp(x)``.

    The card's fp32 mul / add / log round with a small positive bias (a
    64-step multiply-add chain drifts +6e-7; the Newton exp at decay-like
    arguments -1.6e-7), and a decay near 1 multiplies the state for thousands
    of tokens, so a 1e-7 bias in it accumulates linearly (measured: 2e-4 state
    drift at 2048 tokens). Near 0, ``1 + expm1(x)`` from a degree-9 Horner
    Taylor series (|x| <= 0.5: truncation < 3e-10) has an error ~|x| * 1e-7, so
    long-memory heads stop drifting; further out the decay is < 0.61 (short
    memory) and the Newton exp is used.
    """
    t = 1.0 + x / 9.0
    for n in (8, 7, 6, 5, 4, 3, 2):
        t = 1.0 + (x / float(n)) * t
    near = 1.0 + x * t
    return torch.where(x > -0.5, near, _exp(x))


def _sigmoid(x):
    return 1.0 / (1.0 + _exp(-x))


def _silu(x):
    return x * _sigmoid(x)


def _softplus(x):
    """``F.softplus`` (threshold 20) from torch-spyre fp32 ops (``SPYRE_FP32_OPS``
    has relu / abs / exp / log, not softplus): ``relu(x) + log(1 + exp(-|x|))``."""
    return torch.relu(x) + torch.log(1.0 + _exp(-torch.abs(x)))


def _gates(ba, gate_expand, neg_a, dt_bias, hv, dk, dv, cdt):
    """``(decay [B, HV, 1, Dk], beta [B, HV, 1, Dv])`` from the padded ``ba``."""
    ab = torch.matmul(ba, gate_expand.to(ba.dtype)).to(cdt)  # exact one-hot copy
    a_rep = ab[:, : hv * dk].reshape(-1, hv, 1, dk)
    b_rep = ab[:, hv * dk :].reshape(-1, hv, 1, dv)
    g = neg_a.to(cdt) * _softplus(a_rep + dt_bias.to(cdt))
    return _exp_nonpos(g), _sigmoid(b_rep)


def _gated_norm(core, z, norm_weight, eps, act_dtype):
    """Host reference ``gdn_gated_rms_norm(core.to(act), z.to(act), w_fp32, eps)``."""
    xf = core.to(act_dtype).float()
    xf = xf * torch.rsqrt((xf * xf).mean(-1, keepdim=True) + eps)
    normalized = norm_weight.float() * xf.to(act_dtype).float()
    return (normalized * _silu(z.float())).to(act_dtype)


# ---------------------------------------------------------------------------
# decode (T = 1)
# ---------------------------------------------------------------------------


def gdn_decode_step(
    qkvz: torch.Tensor,
    ba: torch.Tensor,
    conv_state: torch.Tensor,
    ssm_state: torch.Tensor,
    taps: torch.Tensor,
    gate_expand: torch.Tensor,
    neg_a: torch.Tensor,
    dt_bias: torch.Tensor,
    eye_v: torch.Tensor,
    norm_weight: torch.Tensor,
    *,
    hk: int,
    hv: int,
    dk: int,
    dv: int,
    norm_eps: float,
    compute_dtype: torch.dtype = torch.float32,
):
    """One token of conv + gates + l2norm + delta rule + gated norm.

    Args:
        qkvz: ``[B, 2*HK*Dk + 2*HV*Dv]`` (activation dtype, fp16 on Spyre).
        ba: ``[B, BA]`` padded ``[b | 0 | a | 0]`` (same dtype as ``gate_expand``).
        conv_state: ``[B, K-1, C]`` (device layout, oldest first).
        ssm_state: ``[B, HV, Dv, Dk]``.
        compute_dtype: fp32 on Spyre; fp16 only for the numerics study.
    Returns:
        ``(y [B, HV*Dv] act dtype, new_conv [B, K-1, C], new_ssm [B, HV, Dv, Dk])``.
    """
    cdt = compute_dtype
    act_dtype = qkvz.dtype
    bsz = qkvz.shape[0]
    key_dim = hk * dk
    conv_dim = 2 * key_dim + hv * dv
    km1 = conv_state.shape[1]
    x_raw = qkvz[:, :conv_dim]
    z = qkvz[:, conv_dim:].reshape(bsz, hv, dv)

    # depthwise causal conv, host-reference tap order (current token first)
    xf = x_raw.to(cdt)
    s = conv_state.to(cdt)
    w = taps.to(cdt)
    acc = xf * w[km1]
    for lag in range(1, km1 + 1):
        acc = acc + s[:, km1 - lag] * w[km1 - lag]
    act = _silu(acc)
    new_conv = torch.cat([conv_state[:, 1:], x_raw.unsqueeze(1).to(conv_state.dtype)], dim=1)

    q = _l2norm(act[:, :key_dim].reshape(bsz, hk, dk))
    k = _l2norm(act[:, key_dim : 2 * key_dim].reshape(bsz, hk, dk))
    v = act[:, 2 * key_dim :].reshape(bsz, hv, dv)
    q = _repeat_heads(q, hv // hk) * (dk**-0.5)
    k = _repeat_heads(k, hv // hk)

    decay, beta_row = _gates(ba, gate_expand, neg_a, dt_bias, hv, dk, dv, cdt)
    eye = eye_v.to(cdt)

    h = ssm_state.to(cdt) * decay  # [B, HV, Dv, Dk] * [B, HV, 1, Dk]
    k_row = k.unsqueeze(2)  # [B, HV, 1, Dk]
    kv = (h * k_row).sum(-1, keepdim=True)  # [B, HV, Dv, 1]
    v_col = (eye * v.unsqueeze(2)).sum(-1, keepdim=True)
    beta_col = (eye * beta_row).sum(-1, keepdim=True)
    delta = (v_col - kv) * beta_col  # [B, HV, Dv, 1]
    h = h + delta * k_row
    o_col = (h * q.unsqueeze(2)).sum(-1, keepdim=True)  # [B, HV, Dv, 1]
    core = (o_col * eye).sum(-2)  # [B, HV, Dv]

    y = _gated_norm(core, z, norm_weight, norm_eps, act_dtype)
    return y.reshape(bsz, hv * dv), new_conv, h.to(ssm_state.dtype)


# ---------------------------------------------------------------------------
# fp16-only graph boundary: fp32 values as (hi, lo) fp16 pairs
# ---------------------------------------------------------------------------
#
# torch-spyre lays out the fp32 result of an in-graph fp16 -> fp32 cast in a
# *staggered* element arrangement and cannot mix a full staggered operand with a
# full STANDARD fp32 operand (a graph input placed as fp32) in one pointwise
# ("Multi-arg pointwise with mixed EA", propagate_layouts._resolve_pointwise_ea;
# the explicit EA conversion is a torch-spyre TODO). So the device graph takes
# and returns fp16 only, and every fp32 value inside it derives from fp16: the
# fp32 ssm state and fp32 constants cross the boundary as
# ``x = hi + lo * 2^-10`` with ``hi``, ``lo`` fp16 (~20 significant bits).
# A copy back of a device-cast fp32 tensor has also returned permuted lanes
# before; fp16-only outputs avoid that too.

HILO_SCALE = 1024.0


def split_hilo(x: torch.Tensor, dl16: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
    """Host split of fp32 ``x`` into fp16 ``(hi, lo)``, ``x ~= hi + lo / 1024``.

    ``dl16``: round both halves to DLFloat16 first, so the device copy (the
    runtime converts IEEE fp16 to DL16 on upload) is exactly ``hi`` / ``lo``.
    """
    x = x.float()
    rnd = round_dl16 if dl16 else (lambda t: t.half().float())
    hi = rnd(x)
    lo = rnd((x - hi) * HILO_SCALE)
    return hi.half(), lo.half()


def join_hilo(hi: torch.Tensor, lo: torch.Tensor, dtype=torch.float32) -> torch.Tensor:
    return hi.to(dtype) + lo.to(dtype) * (1.0 / HILO_SCALE)


def _split_in_graph(x: torch.Tensor):
    hi = x.to(torch.float16)
    lo = ((x - hi.to(x.dtype)) * HILO_SCALE).to(torch.float16)
    return hi, lo


def gdn_decode_step_hilo(
    qkvz, ba, conv_state, ssm_hi, ssm_lo,
    taps_hi, taps_lo, gate_expand, neg_a_hi, neg_a_lo, dtb_hi, dtb_lo, eye_v, norm_hi, norm_lo,
    *, hk: int, hv: int, dk: int, dv: int, norm_eps: float,
):
    """:func:`gdn_decode_step` with an fp16-only boundary (the Spyre graph).

    Every input and output is fp16; fp32 tensors are ``(hi, lo)`` pairs.
    Returns ``(y, new_conv, new_ssm_hi, new_ssm_lo)``.
    """
    f32 = torch.float32
    y, new_conv, h = gdn_decode_step(
        qkvz, ba, conv_state, join_hilo(ssm_hi, ssm_lo),
        join_hilo(taps_hi, taps_lo), gate_expand, join_hilo(neg_a_hi, neg_a_lo),
        join_hilo(dtb_hi, dtb_lo), eye_v.to(f32), join_hilo(norm_hi, norm_lo),
        hk=hk, hv=hv, dk=dk, dv=dv, norm_eps=norm_eps,
    )
    hi, lo = _split_in_graph(h)
    return y, new_conv, hi, lo


def hilo_params(params: "GDNDeviceParams", dl16: bool = False) -> tuple:
    """The fp16 tensor inputs of :func:`gdn_decode_step_hilo` (host tensors)."""
    taps = split_hilo(params.taps, dl16)
    neg_a = split_hilo(params.neg_a, dl16)
    dtb = split_hilo(params.dt_bias, dl16)
    norm = split_hilo(params.norm_weight, dl16)
    return (*taps, params.gate_expand.half(), *neg_a, *dtb, params.eye_v.half(), *norm)


def decode_step_from_params(qkvz, ba, conv_state, ssm_state, params: GDNDeviceParams, **kw):
    if params.conv_bias is not None:
        raise NotImplementedError("Spyre GDN device step: conv bias is not supported")
    return gdn_decode_step(qkvz, ba, conv_state, ssm_state, *params.tensors(), **params.static(), **kw)


def gdn_decode_steps(qkvz, ba, conv_state, ssm_state, params: GDNDeviceParams, **kw):
    """``T`` decode steps unrolled (chain verify form): ``qkvz`` ``[B, T, W]``.

    Returns ``(y [B, T, HV*Dv], conv_states [B, T, K-1, C], ssm_states [B, T, HV, Dv, Dk])``,
    the state after every token (verify scratch / rollback).
    """
    ys, convs, ssms = [], [], []
    for t in range(qkvz.shape[1]):
        y, conv_state, ssm_state = decode_step_from_params(
            qkvz[:, t], ba[:, t], conv_state, ssm_state, params, **kw
        )
        ys.append(y)
        convs.append(conv_state)
        ssms.append(ssm_state)
    return torch.stack(ys, 1), torch.stack(convs, 1), torch.stack(ssms, 1)


# ---------------------------------------------------------------------------
# chunk / tree form (WY transform, nilpotent inverse, ancestor mask)
# ---------------------------------------------------------------------------


def causal_mask(t: int, dtype=torch.float32) -> torch.Tensor:
    return torch.ones(t, t, dtype=dtype).tril()


def ancestor_mask(parents, dtype=torch.float32) -> torch.Tensor:
    """Inclusive ancestor mask ``M[i, j] = 1`` iff ``j`` is ``i`` or an ancestor.

    ``parents[i]`` < ``i`` (parent-first order) or -1 for a child of the
    committed state."""
    t = len(parents)
    m = torch.zeros(t, t, dtype=dtype)
    for i in range(t):
        j = i
        while j >= 0:
            if j > i:
                raise ValueError("tree rows must be parent-first")
            m[i, j] = 1
            j = parents[j]
    return m


def nilpotent_inverse_apply(a: torch.Tensor, rhs: torch.Tensor, mm=torch.matmul) -> torch.Tensor:
    """``(I + A)^-1 @ rhs`` for strictly lower-triangular ``A`` ``[.., T, T]``.

    Exact (A is nilpotent, ``A^T = 0``): ``(I + A)^-1 = sum_n (-A)^n =
    (I - A)(I + A^2)(I + A^4) ... (I + A^(2^m))`` with ``2^(m+1) >= T``; the
    factors commute, so they are applied to ``rhs`` one by one, highest first.
    """
    t = a.shape[-1]
    powers = [a]
    while 2 ** len(powers) < t:
        powers.append(mm(powers[-1], powers[-1]))
    x = rhs
    for p in reversed(powers[1:]):
        x = x + mm(p, x)
    return x - mm(a, x)


def block_inverse_masks(t: int, dtype=torch.float32, device=None) -> list:
    """``M_b`` for ``b = 1, 2, 4, ...``: ``(i, j)`` in the same ``2b`` block, ``i``
    in its lower and ``j`` in its upper ``b`` half."""
    i = torch.arange(t, device=device)[:, None]
    j = torch.arange(t, device=device)[None, :]
    masks, b = [], 1
    while b < t:
        same = (i // (2 * b)) == (j // (2 * b))
        masks.append((same & ((i // b) > (j // b))).to(dtype))
        b *= 2
    return masks


def unit_lower_inverse(a: torch.Tensor, mm=torch.matmul, masks=None, eye=None) -> torch.Tensor:
    """``(I + A)^-1`` for strictly lower-triangular ``A`` by recursive doubling.

    Level ``b`` turns the block-diagonal inverse of the ``b``-blocks, ``D``, into
    that of the ``2b``-blocks: ``[[T1, 0], [-T2 A21 T1, T2]] = D - D (A*M_b) D``.
    Same arithmetic as blocked forward substitution (stable, unlike the power
    series ``sum (-A)^n`` whose terms overflow on correlated keys); matmuls and
    constant masks only, every operand full width (no sub-stick block slices).
    """
    t = a.shape[-1]
    if masks is None:
        masks = block_inverse_masks(t, a.dtype, a.device)
    if eye is None:
        eye = torch.eye(t, dtype=a.dtype, device=a.device)
    inv = eye.expand(a.shape)
    for m in masks:
        inv = inv - mm(mm(inv, a * m), inv)
    return inv


def _mm_t(mm, a, b, ta=False, tb=False):
    """``mm(a^T?, b^T?)``. A Spyre fp16 matmul transposes after its fp16 cast:
    a fp32 transpose fused into the cast needs an fp32 re-stick torch-spyre
    cannot do ("no mechanism to resolve stick incompatibility")."""
    if getattr(mm, "casts_fp16", False):
        a16, b16 = a.to(torch.float16), b.to(torch.float16)
        if ta:
            a16 = a16.transpose(-1, -2)
        if tb:
            b16 = b16.transpose(-1, -2)
        return torch.matmul(a16, b16).to(a.dtype)
    return mm(a.transpose(-1, -2) if ta else a, b.transpose(-1, -2) if tb else b)


def _col_to_row(col, eye):
    """``[.., T, 1]`` -> ``[.., 1, T]`` exactly (no re-stick)."""
    return (col * eye).sum(-2, keepdim=True)


def gdn_chunk_device(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    state: torch.Tensor,
    mask: torch.Tensor,
    *,
    scale: Optional[float] = None,
    mm: Callable = torch.matmul,
    return_states: bool = False,
    final_row: Optional[int] = -1,
    inverse: str = "block",
    mm_inv: Optional[Callable] = None,
    eye_t: Optional[torch.Tensor] = None,
    inv_masks: Optional[list] = None,
):
    """One chunk (``T`` <= 64 tokens or tree nodes) of the gated delta rule.

    ``inverse``: ``"block"`` (recursive doubling, :func:`unit_lower_inverse`) or
    ``"nilpotent"`` (power series; overflows on real Qwen3.8 chunks -- kept for
    the numerics study only). ``mm_inv``: matmul of the inverse (default ``mm``).
    ``eye_t`` / ``inv_masks``: the ``[T, T]`` constants as inputs (on Spyre they
    must come in as fp16 and be cast in-graph, like every fp32 operand).

    Args:
        q, k: ``[B, HV, T, Dk]`` l2-normalized; v: ``[B, HV, T, Dv]``.
        g: ``[B, HV, T, 1]`` log decay; beta: ``[B, HV, T, 1]``.
        state: ``[B, HV, Dv, Dk]`` (SGLang layout) before the chunk.
        mask: ``[T, T]`` inclusive ancestor mask (``causal_mask`` for a chain).
        mm: the matmul (``torch.matmul``; the study passes an fp16 emulation).
        final_row: row whose state is returned (-1: last row, the chain end).
    Returns:
        ``(out [B, HV, T, Dv], state_after_final_row [B, HV, Dv, Dk])`` and, with
        ``return_states``, ``[B, HV, T, Dv, Dk]`` (state after every row).
    """
    t = q.shape[-2]
    scale = q.shape[-1] ** -0.5 if scale is None else scale
    if eye_t is None:
        eye_t = torch.eye(t, dtype=g.dtype, device=g.device)
    mask = mask.to(g.dtype)
    strict = mask * (1 - eye_t)
    # path-cumulative log decay: gamma_i = sum_{j anc-incl i} g_j
    g_row = _col_to_row(g, eye_t)  # [B, HV, 1, T]
    gamma = (mask * g_row).sum(-1, keepdim=True)  # [B, HV, T, 1]
    gamma_row = _col_to_row(gamma, eye_t)
    # Gamma[i, j] = exp(gamma_i - gamma_j) on ancestors (<= 0 there); clamp the rest
    decay_ij = _exp_nonpos(torch.clamp(gamma - gamma_row, max=0.0)) * mask
    k_beta = k * beta
    a = _mm_t(mm, k_beta, k, tb=True) * decay_ij * strict
    eg = _exp_nonpos(gamma)  # [B, HV, T, 1]
    rhs = torch.cat([v * beta, k_beta * eg], dim=-1)  # [B, HV, T, Dv + Dk]
    mm_inv = mm if mm_inv is None else mm_inv
    if inverse == "nilpotent":
        sol = nilpotent_inverse_apply(a, rhs, mm_inv)
    elif inverse == "block":
        sol = mm_inv(unit_lower_inverse(a, mm_inv, inv_masks, eye_t), rhs)
    else:
        raise ValueError(f"unknown inverse {inverse!r}")
    dv = v.shape[-1]
    u, w = sol[..., :dv], sol[..., dv:]
    # state is [Dv, Dk]: X @ S0^T is X @ state^T
    v_new = u - _mm_t(mm, w, state, tb=True)  # [B, HV, T, Dv]
    qs = q * scale
    out = _mm_t(mm, qs * eg, state, tb=True) + mm(_mm_t(mm, qs, k, tb=True) * decay_ij, v_new)

    def state_at(row_weights, row_gamma):
        # S = exp(gamma_i) S0 + sum_j w_ij v_new_j k_j^T   ([Dv, Dk] layout);
        # the row weights become a column with the eye trick (no re-stick)
        w_col = (row_weights * eye_t).sum(-1, keepdim=True)  # [B, HV, T, 1]
        upd = _mm_t(mm, v_new * w_col, k, ta=True)  # [B, HV, Dv, Dk]
        return _exp_nonpos(row_gamma)[..., None] * state + upd

    states = None
    if return_states:
        # [B, HV, T, Dv, Dk]: one weighted update per row
        rows = []
        for i in range(t):
            rows.append(state_at(decay_ij[..., i : i + 1, :], gamma[..., i, :]))
        states = torch.stack(rows, dim=2)
    if final_row is None:
        final = None
    elif states is not None:
        final = states[:, :, final_row]
    else:
        i = final_row % t
        final = state_at(decay_ij[..., i : i + 1, :], gamma[..., i, :])
    if return_states:
        return out, final, states
    return out, final


def gdn_prefill_device(q, k, v, g, beta, state, *, chunk_size=64, mm=torch.matmul, scale=None,
                       **chunk_kw):
    """Chunked prefill over ``[B, T, HV, D]`` inputs (``T`` padded to the chunk);
    host-reference argument order and result layout (``out [B, T, HV, Dv]``)."""
    bsz, seq, hv, dk = q.shape
    pad = (-seq) % chunk_size
    tr = lambda x: x.float().transpose(1, 2)  # noqa: E731
    qh, kh, vh = tr(q), tr(k), tr(v)
    gh, bh = tr(g.unsqueeze(-1)), tr(beta.unsqueeze(-1))
    if pad:
        qh, kh, vh, gh, bh = (F.pad(x, (0, 0, 0, pad)) for x in (qh, kh, vh, gh, bh))
    mask = causal_mask(chunk_size).to(q.device)
    s = state.float()
    outs = []
    for c in range(0, seq + pad, chunk_size):
        sl = slice(c, c + chunk_size)
        o, s = gdn_chunk_device(
            qh[:, :, sl], kh[:, :, sl], vh[:, :, sl], gh[:, :, sl], bh[:, :, sl], s, mask,
            scale=scale, mm=mm, **chunk_kw,
        )
        outs.append(o)
    out = torch.cat(outs, dim=2)[:, :, :seq].transpose(1, 2)
    return out, s


# ---------------------------------------------------------------------------
# runtime: device-resident states + the compiled decode graph
# ---------------------------------------------------------------------------


def device_mode_enabled() -> bool:
    """``SPYRE_GDN_DEVICE=1``: GDN decode runs on the card (default: host)."""
    import os

    return os.environ.get("SPYRE_GDN_DEVICE", "0") == "1"



# ---------------------------------------------------------------------------
# prefill on the card (speed_pusher): SPYRE_GDN_PREFILL_DEVICE=1
# ---------------------------------------------------------------------------


def prefill_device_enabled() -> bool:
    """``SPYRE_GDN_PREFILL_DEVICE=1`` (with ``SPYRE_GDN_DEVICE=1``): the extend (prefill) GDN core runs on the card
    instead of the fp32 host recurrence (default off). ``SPYRE_GDN_PREFILL_FORM``: ``chunk`` (default,
    :func:`_prefill_chunk_graph`, K tokens per launch) or ``node`` (agent-dyn's chain of the node graph, one launch
    per token; the exactness reference)."""
    return os.environ.get("SPYRE_GDN_PREFILL_DEVICE", "0") == "1" and device_mode_enabled()


def prefill_form() -> str:
    return os.environ.get("SPYRE_GDN_PREFILL_FORM", "chunk")


def prefill_chunk_k() -> int:
    """``SPYRE_GDN_PREFILL_K`` tokens per chunk graph (default 16)."""
    return max(1, int(os.environ.get("SPYRE_GDN_PREFILL_K", "16")))


def prefill_chunk_consts(rows: int, k: int, start: int, n: int, dtype=torch.float16) -> tuple:
    """Host constants of one prefill chunk: rows ``start .. start+n-1`` of an ``rows``-row extend (``n <= k``).

    ``selk [K, R]`` / ``selkT [R, K]``: one-hot row picks (pad rows all zero); ``lagsel [3K, 3+K]``: the chain's conv
    lags over ``[conv rows | x rows]`` (gdn_tree_delta.make_delta_plan with chain parents, the delta verify's form);
    ``convsel [3, 3+K]``: the newest 3 rows after the ``n`` valid tokens; ``mask [K, 1, 1, 1]``: 1 on valid rows
    (pad rows decay 1 and update nothing); ``eyek [K, K, 1, 1, 1]``: row ``i``'s one-hot column (accumulate)."""
    KM1 = 3  # conv state rows (kernel 4), gdn_tree_delta.KM1
    selk = torch.zeros(k, rows, dtype=dtype)
    for j in range(n):
        selk[j, start + j] = 1
    ext = KM1 + k
    # == gdn_tree_delta.make_delta_plan([chain], k).lagsel: lag L of row i is x row i-L, else conv row 3-(L-i)
    lagsel = torch.zeros(KM1 * k, ext, dtype=dtype)
    for i in range(k):
        for lag in range(1, KM1 + 1):
            lagsel[(lag - 1) * k + i, KM1 + i - lag if i - lag >= 0 else KM1 - (lag - i)] = 1
    convsel = torch.zeros(KM1, ext, dtype=dtype)
    for r in range(KM1):  # conv row r (oldest first) = ext row (n + r): the last KM1 of [conv | x[:n]]
        convsel[r, n + r] = 1
    mask = torch.zeros(k, 1, 1, 1, dtype=dtype)
    mask[:n] = 1
    eyek = torch.eye(k, dtype=dtype).reshape(k, k, 1, 1, 1)
    # oor_closer: selkT is [K, R, 1] (one [R, 1] column per chunk row, the node graph's sel form): a column slice
    # sel[:, i] of an [R, K] buffer has no feasible stick layout (restickify, spd_lower 2026-12-02).
    return selk, selk.unsqueeze(-1).contiguous(), lagsel, convsel, mask, eyek


def _prefill_chunk_graph(qkvz, ba, selk, selkT, y_acc, conv, ssm_hi, ssm_lo, lagsel, convsel, mask, eyek,
                         taps_hi, taps_lo, gate_expand, neg_a_hi, neg_a_lo, dtb_hi, dtb_lo, eye_v, norm_hi, norm_lo,
                         hk: int, hv: int, dk: int, dv: int, norm_eps: float):
    """K prefill tokens of one GDN layer in ONE graph: the decode step's math (:func:`gdn_decode_step`) with the
    per-row work (conv, gates, l2norm, silu, gated norm) done for all K rows at once and only the state recurrence
    unrolled over the K tokens, in fp32 inside the graph (the fp16 (hi, lo) boundary once per chunk, not per token).

    Op forms are the card-proven ones: one-hot fp16 matmul row picks (``selk``, ``lagsel``, ``convsel``,
    ``gate_expand``), the delta verify's conv-over-lags and ``acc + eye[i] * row`` accumulation, the decode step's
    eye-trick row/column turns and keepdim reductions; no matmul on fp32 data, no transpose.
    ``qkvz`` / ``ba``: the whole ``[R, *]`` extend projections; returns ``(y_acc + this chunk's rows, conv, hi, lo)``.
    """
    f32 = torch.float32
    act_dtype = qkvz.dtype
    k_ = selk.shape[0]
    key_dim = hk * dk
    conv_dim = 2 * key_dim + hv * dv
    cdt = conv.dtype
    xq = torch.matmul(selk.to(qkvz.dtype), qkvz)  # [K, W] exact one-hot picks
    xb = torch.matmul(selk.to(ba.dtype), ba)
    x_raw = xq[:, :conv_dim]
    z = xq[:, conv_dim:].reshape(k_, hv, dv)
    taps = join_hilo(taps_hi, taps_lo)
    x_ext = torch.cat([conv[0], x_raw.to(cdt)], dim=0)  # [3 + K, C]
    lag = torch.matmul(lagsel.to(cdt), x_ext)  # [3K, C]
    km1 = conv.shape[1]
    acc = x_raw.to(f32) * taps[km1]
    for l_ in range(1, km1 + 1):
        acc = acc + lag[(l_ - 1) * k_: l_ * k_].to(f32) * taps[km1 - l_]
    act = _silu(acc)
    new_conv = torch.matmul(convsel.to(cdt), x_ext).unsqueeze(0)  # [1, 3, C]
    q = _l2norm(act[:, :key_dim].reshape(k_, hk, dk))
    k = _l2norm(act[:, key_dim: 2 * key_dim].reshape(k_, hk, dk))
    v = act[:, 2 * key_dim:].reshape(k_, hv, dv)
    q = _repeat_heads(q, hv // hk) * (dk ** -0.5)
    k = _repeat_heads(k, hv // hk)
    decay, beta_row = _gates(xb, gate_expand, join_hilo(neg_a_hi, neg_a_lo), join_hilo(dtb_hi, dtb_lo), hv, dk, dv,
                             f32)
    m = mask.to(f32)  # [K, 1, 1, 1]
    decay = decay * m + (1.0 - m)  # pad rows: decay 1 ...
    eye = eye_v.to(f32)
    v_col = (eye * v.unsqueeze(2)).sum(-1, keepdim=True)  # [K, HV, Dv, 1]
    beta_col = (eye * beta_row).sum(-1, keepdim=True) * m  # ... and no update
    k_rows = k.unsqueeze(2)  # [K, HV, 1, Dk]
    q_rows = q.unsqueeze(2)
    ek = eyek.to(f32)
    h = join_hilo(ssm_hi, ssm_lo)  # [1, HV, Dv, Dk]
    o_acc = v_col * 0.0
    for i in range(k_):
        h = h * decay[i: i + 1]
        kr = k_rows[i: i + 1]
        kv = (h * kr).sum(-1, keepdim=True)  # [1, HV, Dv, 1]
        delta = (v_col[i: i + 1] - kv) * beta_col[i: i + 1]
        h = h + delta * kr
        o_col = (h * q_rows[i: i + 1]).sum(-1, keepdim=True)
        o_acc = o_acc + ek[i] * o_col  # [K, HV, Dv, 1]
    core = (o_acc * eye).sum(-2)  # [K, HV, Dv]
    norm_w = join_hilo(norm_hi, norm_lo)
    y = _gated_norm(core, z, norm_w, norm_eps, act_dtype).reshape(k_, hv * dv)
    hi, lo = _split_in_graph(h)
    # place row i into its extend row with the node graph's ``y_acc + sel * y`` form, one row at a time: a matmul
    # selkT @ y reads y through its [K, HV, Dv] -> [K, HV*Dv] reshape, which torch-spyre cannot canonicalize
    # ("cannot canonicalize factorized y_var", card probe 2026-11-29)
    sel = selkT.to(y.dtype)
    if _PREFILL_MATMUL_TAIL:  # the card-failing form, kept ONLY for tests/spd_lower.py's detector control
        return y_acc + torch.matmul(sel if sel.dim() == 2 else sel[..., 0].t(), y), new_conv.to(conv.dtype), hi, lo
    # oor_closer: place the rows in 3D. y is realized as a [K, HV, Dv] buffer (16 consumers); reading it through the
    # flat [K, HV*Dv] view gave the stick expression floor(d1/128) (restickify: no feasible layout, spd_lower
    # 2026-12-01). y_acc's [R, HV*Dv] -> [R, HV, Dv] read is the 2D -> 3D direction (as z above), which lowers.
    rows = y_acc.shape[0]
    y3 = y.reshape(k_, hv, dv)
    acc3 = y_acc.reshape(rows, hv, dv)
    for i in range(k_):
        col = sel[i] if sel.dim() == 3 else sel[:, i: i + 1]  # [R, 1]
        acc3 = acc3 + col.unsqueeze(-1) * y3[i: i + 1]
    return acc3.reshape(rows, hv * dv), new_conv.to(conv.dtype), hi, lo


_PREFILL_MATMUL_TAIL = False
_prefill_compiled: dict = {}


def _compiled_prefill_chunk(tag: str):
    """One compile_verified (self-test + CP-SAT seed retry + seed map) graph per (R, K) tag."""
    c = _prefill_compiled.get(tag)
    if c is None:
        from sglang_spyre_backend import spyre_selftest
        from sglang_spyre_backend.gdn_tree_levels import unique_code

        def make(seed, fx=False):
            t = tag if not seed else f"{tag}_s{seed}"
            return torch.compile(unique_code(_prefill_chunk_graph, t), dynamic=False, fullgraph=True,
                                 options={"fx_graph_cache": bool(fx)})

        c = _prefill_compiled[tag] = spyre_selftest.compile_verified(_prefill_chunk_graph, "prefill:" + tag, make)
    return c


def _decode_graph(qkvz, ba, conv, ssm_hi, ssm_lo, taps_hi, taps_lo, gate_expand, neg_a_hi,
                  neg_a_lo, dtb_hi, dtb_lo, eye_v, norm_hi, norm_lo,
                  hk: int, hv: int, dk: int, dv: int, norm_eps: float):
    """The card's decode graph: :func:`gdn_decode_step_hilo` (fp16 in / out).

    ``qkvz`` / ``ba`` are the whole ``[R, W]`` projection outputs with the token
    in row 0 (R > 1: padding rows); the row is selected and ``y`` padded back to
    ``R`` rows (zeros) in-graph, so no eager view of a card tensor enters or
    leaves the graph.
    """
    rows = qkvz.shape[0]
    y, conv, hi, lo = gdn_decode_step_hilo(
        qkvz[:1], ba[:1], conv, ssm_hi, ssm_lo, taps_hi, taps_lo, gate_expand, neg_a_hi,
        neg_a_lo, dtb_hi, dtb_lo, eye_v, norm_hi, norm_lo, hk=hk, hv=hv, dk=dk, dv=dv,
        norm_eps=norm_eps,
    )
    if rows > 1:
        y = F.pad(y, (0, 0, 0, rows - 1))
    return y, conv, hi, lo


def _layout_key(t):
    """What torch_spyre's TENSOR_MATCH guard adds beyond shape/stride/offset: the SpyreTensorLayout and the
    sharding key (torch_spyre/_monkey_patch.py). ``None`` for host tensors."""
    if not isinstance(t, torch.Tensor) or t.device.type != "spyre":
        return None
    from torch_spyre._monkey_patch import _sharding_key

    lay = t.device_tensor_layout()
    if lay is None:
        return None
    return (tuple(lay.device_size), tuple(lay.stride_map), str(lay.device_dtype),
            str(lay.element_arrangement), _sharding_key(t))


def _layout_signature(positions):
    """``model_wrapper._signature`` plus the device layout of the args at ``positions`` (the inputs whose
    producer varies: host upload, decode graph, node graph). A layout combination never seen before then runs
    fully guarded once (and compiles its entry) instead of reaching skip mode with no matching entry."""
    from sglang_spyre_backend.model_wrapper import _signature

    def sig(*args, **kwargs):
        return _signature(*args, **kwargs), tuple(_layout_key(args[i]) for i in positions if i < len(args))

    return sig


def _maybe_guard_skip(compiled, layout_positions=None):
    """``SPYRE_GUARD_SKIP=1``: the graph skips guard evaluation for input signatures it has run with full guards
    (``model_wrapper.guard_skip``; one call per node per layer makes its guards a per-round cost)."""
    import os

    # Off unless SPYRE_GUARD_SKIP_GDN=1: the node graphs' state inputs come from different producers (host
    # upload, decode graph, earlier node graphs) whose Spyre device layouts can differ for the same shape, and a
    # skipped layout guard then raised "Recompilation triggered with skip_guard_eval_unsafe" mid-serve (iter 01,
    # it01-z16ug). The shape signature cannot see the layout, so the signature here also carries the device
    # layout of the producer-varying inputs (``layout_positions``; iter 02, R8 host-side form).
    if os.environ.get("SPYRE_GUARD_SKIP_GDN", "0") != "1":
        return compiled
    from sglang_spyre_backend.model_wrapper import _signature, guard_skip

    if layout_positions is None:
        return guard_skip(compiled, _signature)
    return guard_skip(compiled, _layout_signature(layout_positions))


# Module scope, one Dynamo entry for every GDN layer (same shapes, the
# per-layer values are tensor inputs; head counts / eps are equal across layers).
_decode_compiled = None


def _compiled_decode():
    global _decode_compiled
    if _decode_compiled is None:
        from sglang_spyre_backend.canonical_dispatch import canonical_dispatch

        # SH-1 (stall_hunter): one dispatch state for gdn_core (op body) and eager callers -> one cache entry.
        from sglang_spyre_backend import spyre_selftest

        _decode_compiled = spyre_selftest.wrap(_decode_graph, canonical_dispatch(_maybe_guard_skip(
            torch.compile(_decode_graph, dynamic=False, fullgraph=True), layout_positions=(0, 1, 2, 3, 4))),
            "gdn:decode", per_shape=True)
    return _decode_compiled


def _tree_node_graph(qkvz, ba, sel, y_acc, conv, ssm_hi, ssm_lo, taps_hi, taps_lo, gate_expand,
                     neg_a_hi, neg_a_lo, dtb_hi, dtb_lo, eye_v, norm_hi, norm_lo,
                     hk: int, hv: int, dk: int, dv: int, norm_eps: float):
    """One verify-tree node on the card: the decode step of row ``i`` from its
    parent's state.

    ``qkvz`` / ``ba``: the whole ``[R, W]`` verify projections. ``sel``: ``[R, 1]``
    fp16 one-hot of the node's row -- the row is picked in-graph (an exact fp16
    masked sum, no eager view of a card tensor). ``y_acc``: ``[R, HV*Dv]`` with
    the rows of the nodes done so far; the node's ``y`` lands in its row. Same
    graph for every node, layer and tree. Returns ``(y_acc, conv, hi, lo)``.
    """
    x = (qkvz * sel).sum(0, keepdim=True)
    b = (ba * sel).sum(0, keepdim=True)
    y, conv, hi, lo = gdn_decode_step_hilo(
        x, b, conv, ssm_hi, ssm_lo, taps_hi, taps_lo, gate_expand, neg_a_hi, neg_a_lo,
        dtb_hi, dtb_lo, eye_v, norm_hi, norm_lo, hk=hk, hv=hv, dk=dk, dv=dv, norm_eps=norm_eps,
    )
    return y_acc + sel * y, conv, hi, lo


_tree_compiled = None


def _compiled_tree_node():
    global _tree_compiled
    if _tree_compiled is None:
        from sglang_spyre_backend.canonical_dispatch import canonical_dispatch

        from sglang_spyre_backend import spyre_selftest

        _tree_compiled = spyre_selftest.wrap(_tree_node_graph, canonical_dispatch(_maybe_guard_skip(
            torch.compile(_tree_node_graph, dynamic=False, fullgraph=True), layout_positions=(0, 1, 3, 4, 5, 6))),
            "gdn:tree_node", per_shape=True)
    return _tree_compiled


def tree_order(parents) -> list:
    """Node order with every parent before its children (parents[i] = -1: root)."""
    depth = []
    for i in range(len(parents)):
        d, j = 0, parents[i]
        while j >= 0:
            d, j = d + 1, parents[j]
            if d > len(parents):
                raise ValueError(f"cyclic verify tree: parents {parents}")
        depth.append(d)
    return sorted(range(len(parents)), key=lambda i: (depth[i], i))


class BatchPending(NamedTuple):
    """A batch > 1 device verify of one layer (:meth:`DeviceGDNStates.tree_verify_batch`): request ``i``'s node
    ``j`` state is ``states[offsets[i] + j]``, ``j < lens[i]``."""

    slots: tuple
    offsets: tuple
    lens: tuple
    states: list


class DeviceGDNStates:
    """Hot per-(layer, slot) GDN states on the card, backed by SGLang's MambaPool.

    The pool (host) stays the backing store that SGLang's own code reads and
    writes (slot clear / copy, verify scratch, the post-verify commit, host
    prefill). A ``(layer, slot)`` entry here means the card holds the latest
    state and the pool slot is stale; :meth:`to_host` writes it back and drops
    the entry before any host access, :meth:`load` uploads on first device use.

    An entry is ``(conv [1, K-1, C], ssm_hi, ssm_lo)``, all fp16 (the fp32
    state as an (hi, lo) pair, see :func:`gdn_decode_step_hilo`), separate
    ``[1, ...]`` tensors so the B=1 decode graph takes and returns whole
    tensors: no gather / scatter, no in-place index writes.
    """

    def __init__(self, device):
        self.device = torch.device(device)
        self.entries: dict = {}
        self.params: dict = {}  # layer_id -> (GDNDeviceParams, fp16 graph tensors on device)
        self.uploads = 0
        self.downloads = 0
        # verify on the card: layer_id -> (slot, [per-node (conv, hi, lo)]), until commit
        self.pending: dict = {}
        self._consts: dict = {}
        self.tree_verifies = 0  # layer calls verified on the card

    @property
    def _dl16(self) -> bool:
        # Spyre stores fp16 as DLFloat16: split so both halves upload exactly.
        return self.device.type != "cpu"

    def layer_params(self, layer_id: int, host_params: GDNDeviceParams):
        entry = self.params.get(layer_id)
        if entry is None:
            tensors = tuple(t.to(self.device) for t in hilo_params(host_params, self._dl16))
            entry = (host_params, tensors)
            self.params[layer_id] = entry
        return entry

    def _trace(self, what, layer_id, slot, entry=None):
        """``SPYRE_GDN_STATE_TRACE=<layers>`` (e.g. "0,1"): one line per state event of those layers -- commit, load
        (hit / upload from the pool), to_host write-back, drop -- with a host fingerprint of the state, so a run shows
        whether the committed card state is the one the next round reads (E4 bug a, 2026-11-26)."""
        spec = os.environ.get("SPYRE_GDN_STATE_TRACE")
        if not spec or int(layer_id) not in {int(x) for x in spec.split(",")}:
            return
        fp = ""
        if entry is not None:
            try:
                c, h, l = (t.to("cpu").float() for t in entry)
                fp = "conv %.6e hi %.6e lo %.6e id %x" % (c.abs().sum().item(), h.abs().sum().item(), l.abs().sum().item(),
                                                          id(entry[1]))
            except Exception as exc:  # never change the run
                fp = f"fp failed {exc!r}"
        self.__dict__.setdefault("_trace_n", [0])[0] += 1
        print(f"GDN_STATE_TRACE #{self._trace_n[0]} {what} L{layer_id} slot {slot} {fp}", flush=True)

    def load(self, layer_id: int, slot: int, conv_pool, ssm_pool):
        key = (layer_id, slot)
        entry = self.entries.get(key)
        self._trace("load-hit" if entry is not None else "load-upload", layer_id, slot, entry)
        if entry is None:
            from sglang_spyre_backend import oor_timers as _oor

            _t = _oor.now() if _oor.ON else 0.0
            # fp16 on the card; a CPU store (tests) keeps the pool dtype
            conv_dtype = torch.float16 if self._dl16 else conv_pool.dtype
            conv = conv_state_to_device(conv_pool[slot : slot + 1].to("cpu")).to(conv_dtype)
            hi, lo = split_hilo(ssm_pool[slot : slot + 1].to("cpu", torch.float32), self._dl16)
            entry = tuple(t.to(self.device) for t in (conv, hi, lo))
            self.entries[key] = entry
            self.uploads += 1
            if _oor.ON:
                _oor.add("upl", 1e3 * (_oor.now() - _t), "upl_n")
            self._trace("uploaded", layer_id, slot, entry)
        return entry

    def to_host(self, layer_id: int, slots, conv_pool, ssm_pool) -> None:
        """Write the device entries of ``slots`` back to the pool and drop them."""
        for slot in slots:
            entry = self.entries.pop((layer_id, int(slot)), None)
            if entry is None:
                continue
            self._trace("to_host", layer_id, slot, entry)
            from sglang_spyre_backend import oor_timers as _oor

            _t = _oor.now() if _oor.ON else 0.0
            conv, hi, lo = (t.to("cpu") for t in entry)  # fp16 copies; join on the host
            conv_pool[int(slot)] = conv_state_from_device(conv)[0].to(conv_pool.dtype)
            ssm_pool[int(slot)] = join_hilo(hi, lo)[0].to(ssm_pool.dtype)
            self.downloads += 1
            if _oor.ON:
                _oor.add("dl", 1e3 * (_oor.now() - _t), "dl_n")

    def alias(self, layer_id: int, src: int, dst: int) -> bool:
        """``dst`` takes ``src``'s card state of ``layer_id`` (mamba radix track / copy-on-write) without a copy:
        entries are immutable ``(conv, hi, lo)`` tuples (every graph returns new tensors and nothing writes an
        entry in place), so sharing them is a snapshot. False: ``src`` has no card state (the pool is current)."""
        entry = self.entries.get((layer_id, int(src)))
        if entry is None:
            return False
        self.entries[(layer_id, int(dst))] = entry
        self._trace(f"alias from slot {src}", layer_id, dst, entry)
        return True

    def drop(self, slots, layer_ids=None) -> None:
        slots = {int(s) for s in slots}
        for key in [k for k in self.entries if k[1] in slots]:
            if layer_ids is None or key[0] in layer_ids:
                self._trace("drop", key[0], key[1], self.entries[key])
                del self.entries[key]

    def flush_all(self, pool_for_layer) -> None:
        """Write every entry back (``pool_for_layer(layer_id) -> (conv_pool, ssm_pool)``)."""
        by_layer: dict = {}
        for layer_id, slot in list(self.entries):
            by_layer.setdefault(layer_id, []).append(slot)
        for layer_id, slots in by_layer.items():
            self.to_host(layer_id, slots, *pool_for_layer(layer_id))

    def _const(self, key, make):
        t = self._consts.get(key)
        if t is None:
            t = make().to(self.device)
            self._consts[key] = t
        return t

    def _tree_plan(self, rows: int, dt, sel_dtype, parents) -> list:
        """``[(node, parent, selector)]`` in parent-first order for one verify tree (cached per tree)."""
        plans = self.__dict__.setdefault("_plans", {})
        key = (rows, dt, sel_dtype, tuple(parents))
        plan = plans.get(key)
        if plan is None:
            if len(plans) > 256:
                plans.clear()
            plan = []
            for i in tree_order(parents):
                sel = self._const(("sel", rows, i, dt), lambda: torch.eye(rows, dtype=dt)[:, i : i + 1])
                plan.append((i, parents[i], sel.to(sel_dtype) if sel.dtype != sel_dtype else sel))
            plans[key] = plan
        return plan

    def tree_verify(self, layer_id, host_params, slot, qkvz, ba, parents, conv_pool, ssm_pool):
        """Verify rows ``0..T-1`` (a chain or an EAGLE tree, ``parents``) of one
        request on the card. Every node is one decode step from its parent's
        state (the root's parent: the committed slot state, left unchanged);
        the node states stay on the card until :meth:`commit`.
        Returns ``y [R, HV*Dv]`` (rows past ``T``: zeros)."""
        p, tensors = self.layer_params(layer_id, host_params)
        root = self.load(layer_id, slot, conv_pool, ssm_pool)
        rows = qkvz.shape[0]
        out_dim = p.num_v_heads * p.head_v_dim
        dt = qkvz.dtype
        y = self._const(("zeros", rows, out_dim, dt), lambda: torch.zeros(rows, out_dim, dtype=dt))
        if self._dl16:
            ba = ba.to(torch.float16)
        fn = _tree_node_graph if self.device.type == "cpu" else _compiled_tree_node()
        static = (p.num_k_heads, p.num_v_heads, p.head_k_dim, p.head_v_dim, p.norm_eps)
        states = [None] * len(parents)
        # The node order and selectors depend only on the tree (the same for every layer of a verify):
        # built once per (rows, dtype, tree), not per layer call.
        for i, par, sel in self._tree_plan(rows, dt, ba.dtype, parents):
            src = root if par < 0 else states[par]
            y, conv, hi, lo = fn(qkvz, ba, sel, y, *src, *tensors, *static)
            states[i] = (conv, hi, lo)
        self.pending[layer_id] = (slot, states)
        self.tree_verifies += 1
        return y

    def tree_verify_batch(self, layer_id, host_params, slots, offsets, qkvz, ba, parents_list, conv_pool,
                          ssm_pool):
        """:meth:`tree_verify` for B requests in one verify (batch > 1; iter 03, throughput_architect).

        Request ``i``'s tree is rows ``offsets[i] + j`` with parents ``parents_list[i]`` (``-1``: the committed
        state of ``slots[i]``). The B trees run as one forest through the same card-proven node graph
        (``_tree_node_graph``: one-hot row pick, ``y_acc + sel * y``), so no new graph form: only ``R`` (rows)
        differs from batch 1. Node states stay on the card until :meth:`commit_batch`."""
        p, tensors = self.layer_params(layer_id, host_params)
        roots = [self.load(layer_id, int(s), conv_pool, ssm_pool) for s in slots]
        rows = qkvz.shape[0]
        out_dim = p.num_v_heads * p.head_v_dim
        dt = qkvz.dtype
        y = self._const(("zeros", rows, out_dim, dt), lambda: torch.zeros(rows, out_dim, dtype=dt))
        if self._dl16:
            ba = ba.to(torch.float16)
        fn = _tree_node_graph if self.device.type == "cpu" else _compiled_tree_node()
        static = (p.num_k_heads, p.num_v_heads, p.head_k_dim, p.head_v_dim, p.norm_eps)
        forest, owner = [], []
        for i, (off, parents) in enumerate(zip(offsets, parents_list)):
            if off != len(forest):
                raise ValueError(f"batched verify rows are not contiguous: request {i} at {off}, expected {len(forest)}")
            forest += [off + q if q >= 0 else -1 for q in parents]
            owner += [i] * len(parents)
        states = [None] * len(forest)
        for i, par, sel in self._tree_plan(rows, dt, ba.dtype, forest):
            src = roots[owner[i]] if par < 0 else states[par]
            y, conv, hi, lo = fn(qkvz, ba, sel, y, *src, *tensors, *static)
            states[i] = (conv, hi, lo)
        self.pending[layer_id] = BatchPending(tuple(int(s) for s in slots), tuple(int(o) for o in offsets),
                                              tuple(len(q) for q in parents_list), states)
        self.tree_verifies += 1
        return y

    def commit_batch(self, slots, steps, src_rows=None, track_slots=None, track_steps=None) -> None:
        """Batch > 1 post-verify commit: ``slots[k]`` takes request ``src_rows[k]``'s (default ``k``) accepted
        node ``steps[k]`` in every layer of a :meth:`tree_verify_batch` (``scatter_mamba_states_after_mtp_verify``
        semantics: entries with a negative slot or step are skipped). ``track_slots`` / ``track_steps``: the
        same for SGLang's mamba radix track slots (``mamba_track_indices`` / ``mamba_steps_to_track``)."""
        src_rows = list(range(len(steps))) if src_rows is None else list(src_rows)
        pairs = list(zip(slots, steps, src_rows))
        if track_slots is not None:
            pairs = list(zip(track_slots, track_steps, src_rows)) + pairs
        for layer_id, pend in self.pending.items():
            if not isinstance(pend, BatchPending):
                raise RuntimeError("batch commit of a batch-1 device verify")
            for slot, step, r in pairs:
                if slot < 0 or step < 0 or not 0 <= r < len(pend.slots):
                    continue
                if not step < pend.lens[r]:
                    raise ValueError(f"accepted step {step} outside request {r}'s {pend.lens[r]} verify rows")
                self.entries[(layer_id, int(slot))] = pend.states[pend.offsets[r] + step]
        self.pending.clear()

    def decode_batch(self, layer_id, host_params, slots, qkvz, ba, conv_pool, ssm_pool):
        """B > 1 decode on the card: request ``i``'s token in row ``i``, one step from ``slots[i]``'s state through
        the node graph (the one-hot row pick of :func:`_tree_node_graph`; the batch-1 ``_decode_graph`` reads row
        0 only). Returns ``y [R, HV*Dv]``, padding rows zero."""
        p, tensors = self.layer_params(layer_id, host_params)
        rows = qkvz.shape[0]
        out_dim = p.num_v_heads * p.head_v_dim
        dt = qkvz.dtype
        y = self._const(("zeros", rows, out_dim, dt), lambda: torch.zeros(rows, out_dim, dtype=dt))
        if self._dl16:
            ba = ba.to(torch.float16)
        fn = _tree_node_graph if self.device.type == "cpu" else _compiled_tree_node()
        static = (p.num_k_heads, p.num_v_heads, p.head_k_dim, p.head_v_dim, p.norm_eps)
        for i, slot in enumerate(slots):
            sel = self._const(("sel", rows, i, dt), lambda i=i: torch.eye(rows, dtype=dt)[:, i : i + 1])
            sel = sel.to(ba.dtype) if sel.dtype != ba.dtype else sel
            src = self.load(layer_id, int(slot), conv_pool, ssm_pool)
            y, conv, hi, lo = fn(qkvz, ba, sel, y, *src, *tensors, *static)
            self.entries[(layer_id, int(slot))] = (conv, hi, lo)
        return y

    def commit(self, slot: int, step: int, track_slot: int = -1, track_step: int = -1) -> None:
        """The accepted node ``step`` becomes the committed card state of ``slot``
        in every layer verified on the card (SGLang's post-verify commit). ``track_slot >= 0`` and
        ``track_step >= 0``: SGLang's mamba radix track, node ``track_step`` (an ancestor on the accepted
        path) also becomes ``track_slot``'s state."""
        for layer_id, (vslot, states) in self.pending.items():
            if vslot != slot:
                raise RuntimeError(f"device verify of slot {vslot} committed as slot {slot}")
            if not 0 <= step < len(states):
                raise ValueError(f"accepted step {step} outside the {len(states)} verify rows")
            if track_slot >= 0 and track_step >= 0:
                if not track_step < len(states):
                    raise ValueError(f"track step {track_step} outside the {len(states)} verify rows")
                self.entries[(layer_id, int(track_slot))] = states[track_step]
                self._trace(f"track step {track_step}", layer_id, track_slot, self.entries[(layer_id, track_slot)])
            self.entries[(layer_id, slot)] = states[step]
            self._trace(f"commit step {step}", layer_id, slot, self.entries[(layer_id, slot)])
        self.pending.clear()

    def _zero_state(self, conv_pool, ssm_pool):
        """An unseeded request's root ``(conv, hi, lo)`` on the device (zeros, in the load layouts; agent-dyn)."""
        conv_dtype = torch.float16 if self._dl16 else conv_pool.dtype

        def make(which):
            if which == "conv":
                return conv_state_to_device(torch.zeros((1, *conv_pool.shape[1:]))).to(conv_dtype)
            hi, lo = split_hilo(torch.zeros((1, *ssm_pool.shape[1:])), self._dl16)
            return hi if which == "hi" else lo

        key = (tuple(conv_pool.shape[1:]), tuple(ssm_pool.shape[1:]), conv_dtype)
        return tuple(self._const(("zero_state", w, key), lambda w=w: make(w)) for w in ("conv", "hi", "lo"))

    def prefill_chain(self, layer_id, host_params, slot, qkvz, ba, start, length, seeded, conv_pool, ssm_pool,
                      snap=None):
        """agent-dyn (ts_upgrader) port, ``SPYRE_GDN_PREFILL_FORM=node``: rows ``start .. start+length-1`` as a chain
        of the card-proven node graph (one launch per token). The last state becomes the slot's resident card
        state. Returns ``y [R, HV*Dv]``, rows outside the request zero."""
        p, tensors = self.layer_params(layer_id, host_params)
        src = self.load(layer_id, slot, conv_pool, ssm_pool) if seeded else self._zero_state(conv_pool, ssm_pool)
        rows = qkvz.shape[0]
        out_dim = p.num_v_heads * p.head_v_dim
        dt = qkvz.dtype
        y = self._const(("zeros", rows, out_dim, dt), lambda: torch.zeros(rows, out_dim, dtype=dt))
        if self._dl16:
            ba = ba.to(torch.float16)
        fn = _tree_node_graph if self.device.type == "cpu" else _compiled_tree_node()
        static = (p.num_k_heads, p.num_v_heads, p.head_k_dim, p.head_v_dim, p.norm_eps)
        for i in range(start, start + length):
            sel = self._const(("sel", rows, i, dt), lambda i=i: torch.eye(rows, dtype=dt)[:, i : i + 1])
            sel = sel.to(ba.dtype) if sel.dtype != ba.dtype else sel
            y, conv, hi, lo = fn(qkvz, ba, sel, y, *src, *tensors, *static)
            src = (conv, hi, lo)
            if snap is not None and i + 1 - start == snap[0]:
                self.entries[(layer_id, int(snap[1]))] = src  # mamba radix track: the state after snap[0] tokens
        self.entries[(layer_id, int(slot))] = src
        self.prefills = getattr(self, "prefills", 0) + 1
        return y

    def prefill_chunks(self, layer_id, host_params, slot, qkvz, ba, start, length, seeded, conv_pool, ssm_pool,
                       snap=None):
        """``SPYRE_GDN_PREFILL_FORM=chunk`` (default): rows ``start .. start+length-1`` in chunks of
        ``SPYRE_GDN_PREFILL_K`` tokens, one :func:`_prefill_chunk_graph` launch per chunk (vs one per token for
        :meth:`prefill_chain`). Same contract as :meth:`prefill_chain`. The first card call of each (R, K) graph is
        self-tested against the node chain on the same tensors (card reference, ``spyre_selftest.reference``)."""
        p, tensors = self.layer_params(layer_id, host_params)
        src = self.load(layer_id, slot, conv_pool, ssm_pool) if seeded else self._zero_state(conv_pool, ssm_pool)
        rows = qkvz.shape[0]
        out_dim = p.num_v_heads * p.head_v_dim
        dt = qkvz.dtype
        k = prefill_chunk_k()
        y = self._const(("zeros", rows, out_dim, dt), lambda: torch.zeros(rows, out_dim, dtype=dt))
        if self._dl16:
            ba = ba.to(torch.float16)
        static = (p.num_k_heads, p.num_v_heads, p.head_k_dim, p.head_v_dim, p.norm_eps)
        cpu = self.device.type == "cpu"
        fn = _prefill_chunk_graph if cpu else _compiled_prefill_chunk(f"pc{rows}k{k}")
        cdt = torch.float16 if not cpu else qkvz.dtype
        # chunk starts; ``snap = (n, dst)`` (mamba radix track) also cuts a chunk at start + n, so the state after
        # n tokens is a chunk output (on SGLang's track grid n is a multiple of k: the same chunks as untracked)
        cuts = sorted({*range(start, start + length, k), *([start + snap[0]] if snap is not None else [])}
                      - {start + length})
        for c_i, s0 in enumerate(cuts):
            n = min(k, (cuts[c_i + 1] if c_i + 1 < len(cuts) else start + length) - s0)
            consts = tuple(self._const(("pfc", rows, k, s0, n, cdt, j), lambda j=j: prefill_chunk_consts(
                rows, k, s0, n, cdt)[j]) for j in range(6))
            selk, selkT, lagsel, convsel, mask, eyek = consts

            def node_ref(y=y, src=src, s0=s0, n=n):
                # the card node chain on the same rows (itself self-tested): (y_acc, conv, hi, lo)
                ref = _tree_node_graph if cpu else _compiled_tree_node()
                yy, st = y, src
                for i in range(s0, s0 + n):
                    sel = self._const(("sel", rows, i, dt), lambda i=i: torch.eye(rows, dtype=dt)[:, i: i + 1])
                    sel = sel.to(ba.dtype) if sel.dtype != ba.dtype else sel
                    yy, *st = ref(qkvz, ba, sel, yy, *st, *tensors, *static)
                return (yy, *st)

            pairs = lambda out, rd: [("y", out[0], rd[0]), ("conv", out[1], rd[1]),  # noqa: E731
                                     ("ssm", out[2], rd[2], out[3], rd[3])]
            ctx = None
            if not cpu:
                from sglang_spyre_backend import spyre_selftest

                ctx = spyre_selftest.reference(node_ref, pairs)
            if ctx is None:
                y, conv, hi, lo = fn(qkvz, ba, selk, selkT, y, *src, lagsel, convsel, mask, eyek, *tensors, *static)
            else:
                with ctx:
                    y, conv, hi, lo = fn(qkvz, ba, selk, selkT, y, *src, lagsel, convsel, mask, eyek, *tensors,
                                         *static)
            src = (conv, hi, lo)
            if snap is not None and s0 + n - start == snap[0]:
                self.entries[(layer_id, int(snap[1]))] = src  # mamba radix track: the state after snap[0] tokens
        self.entries[(layer_id, int(slot))] = src
        self.prefills = getattr(self, "prefills", 0) + 1
        return y

    def decode(self, layer_id, host_params, slot, qkvz, ba, conv_pool, ssm_pool):
        """One B=1 decode step on the card (token in row 0 of ``qkvz`` / ``ba``);
        returns ``y [R, HV*Dv]`` on the card, zero padding rows."""
        p, tensors = self.layer_params(layer_id, host_params)
        conv, hi, lo = self.load(layer_id, slot, conv_pool, ssm_pool)
        fn = _decode_graph if self.device.type == "cpu" else _compiled_decode()
        if self._dl16:
            ba = ba.to(torch.float16)  # no-op in serving (Spyre activations are fp16)
        y, conv, hi, lo = fn(qkvz, ba, conv, hi, lo, *tensors, p.num_k_heads,
                             p.num_v_heads, p.head_k_dim, p.head_v_dim, p.norm_eps)
        self.entries[(layer_id, slot)] = (conv, hi, lo)
        return y


# ---------------------------------------------------------------------------
# numerics-study helpers (device precision emulation on the host)
# ---------------------------------------------------------------------------


def round_dl16(x: torch.Tensor) -> torch.Tensor:
    """Round fp32 to Spyre's DLFloat16 (1-6-9: 9 mantissa bits), nearest-even.

    Range is not clamped (the GDN values are far inside DL16's 2^±31)."""
    xi = x.float().contiguous().view(torch.int32)
    lsb = (xi >> 14) & 1
    xi = (xi + 0x1FFF + lsb) & ~0x3FFF
    return xi.view(torch.float32)


def fp16_mm(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """In-graph fp16 matmul of fp32 operands (the Spyre matmul dtype)."""
    return torch.matmul(a.to(torch.float16), b.to(torch.float16)).to(a.dtype)


fp16_mm.casts_fp16 = True


def emulated_mm(dtype: str = "fp16") -> Callable:
    """Matmul with operands/outputs rounded to fp16 (``"fp16"``) or DL16
    (``"dl16"``) and fp32 accumulation, as a Spyre fp16 matmul."""

    def rnd(x):
        return x.half().float() if dtype == "fp16" else round_dl16(x)

    def mm(a, b):
        return rnd(torch.matmul(rnd(a), rnd(b)))

    return mm


__all__ = [
    "prefill_device_enabled",
    "prefill_chunk_consts",
    "DeviceGDNStates",
    "GDNDeviceParams",
    "device_mode_enabled",
    "ancestor_mask",
    "ba_layout",
    "causal_mask",
    "conv_state_from_device",
    "conv_state_to_device",
    "decode_step_from_params",
    "emulated_mm",
    "fp16_mm",
    "tree_order",
    "unit_lower_inverse",
    "gate_expand_matrix",
    "gdn_chunk_device",
    "gdn_decode_step",
    "gdn_decode_step_hilo",
    "hilo_params",
    "join_hilo",
    "split_hilo",
    "gdn_decode_steps",
    "gdn_prefill_device",
    "nilpotent_inverse_apply",
    "pad_ba_weight",
    "prepare_device_params",
    "round_dl16",
    "unpad_ba",
]
