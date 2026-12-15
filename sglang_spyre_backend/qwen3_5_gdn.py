"""Pure-torch Qwen3.5 Gated DeltaNet (GDN) math in SGLang's per-rank layout.

Ported from hf-adapters ``hf_adapters/hf_qwen3_5.py`` (origin/main): the
matmul-based depthwise causal conv (shift matrices for prefill, selector /
shift / append matrices for decode), the fp32 delta-rule recurrence, the
split + l2norm + head repeat, and the norm-before-gate RMSNorm. The tensors
consumed and produced here follow SGLang v0.5.23's head-sharded layout, so a
tensor-parallel run on per-rank tensors reproduces the unsharded layer:

* ``projected_qkvz``: ``[..., q_r | k_r | v_r | z_r]`` where ``q_r``/``k_r`` are
  ``num_k_heads_local * head_k_dim`` wide and ``v_r``/``z_r`` are
  ``num_v_heads_local * head_v_dim`` wide (``MergedColumnParallelLinear`` with
  ``output_sizes=[key_dim, key_dim, value_dim, value_dim]``, every output
  shard split by rank; ``models/qwen3_5.py`` ``create_qkvz_proj`` and
  ``fix_query_key_value_ordering``). Each block is head-major: head ``h``
  occupies columns ``h*D:(h+1)*D``.
* ``projected_ba``: ``[..., b_r | a_r]``, each ``num_v_heads_local`` wide.
* conv weight: ``[C_local, 1, K]`` (or ``[C_local, K]``) over the channels
  ``[q_r | k_r | v_r]`` (``mamba_v2_sharded_weight_loader`` per sub-block).
* conv state: ``[B, C_local, K-1]``, oldest token first
  (``Mamba2StateShape.create``: ``conv_state_shape = (conv_dim/tp, K-1)``).
* recurrent (ssm) state: ``[B, HV_local, head_v_dim, head_k_dim]`` -- SGLang's
  FLA kernels keep the state as ``[HV, V, K]`` (``temporal_state_shape``), the
  transpose of the HuggingFace / hf-adapters ``[HV, K, V]`` state.
* ``A_log`` / ``dt_bias``: ``[HV_local]``.
* local v-head ``j`` uses local k-head ``j // (HV_local / HK_local)``
  (``repeat_interleave``), which is consistent with the global GQA grouping
  because both q/k and v are sharded by contiguous head ranges.

No sglang or torch_spyre imports: this module is importable card-free.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import NamedTuple, Optional, Sequence

import torch
import torch.nn.functional as F

L2NORM_EPS = 1e-6
DEFAULT_CHUNK_SIZE = 64


# ---------------------------------------------------------------------------
# (a) constants prep
# ---------------------------------------------------------------------------


@dataclass
class GDNConvConstants:
    """Precomputed operands for the matmul-formulated depthwise causal conv.

    ``taps[j]`` (``[C, 1]``) multiplies the input ``K-1-j`` steps in the past,
    so ``taps[-1]`` is the current token, as in hf-adapters'
    ``_prepare_linear_attention_constants``.
    """

    kernel_size: int
    taps: tuple
    # decode: selectors[lag-1] ([K-1, 1]) picks the token ``lag`` steps back
    # from a [.., C, K-1] state; shift ([K-1, K-1]) drops the oldest column;
    # append ([1, K-1]) writes the new token into the newest column.
    decode_selectors: tuple
    decode_shift: torch.Tensor
    decode_append: torch.Tensor
    _prefill_cache: dict = field(default_factory=dict, repr=False)

    def prefill_matrices(self, seq_len: int, dtype=None, device=None):
        """Return ``(shift [K-1, K-1+T, T], tail [K-1+T, K-1])`` for ``T``.

        ``history @ shift[lag-1]`` gives the input ``lag`` steps back for
        every output token; ``history @ tail`` is the last ``K-1`` columns
        (the new conv state).
        """
        dtype = self.taps[0].dtype if dtype is None else dtype
        device = self.taps[0].device if device is None else device
        key = (int(seq_len), dtype, str(device))
        cached = self._prefill_cache.get(key)
        if cached is None:
            cached = build_conv_prefill_matrices(
                self.kernel_size, int(seq_len), dtype=dtype, device=device
            )
            self._prefill_cache[key] = cached
        return cached


def build_conv_prefill_matrices(kernel_size, seq_len, dtype=torch.float32, device=None):
    state_len = kernel_size - 1
    width = state_len + seq_len
    shift = torch.zeros(max(state_len, 1), width, seq_len, dtype=dtype, device=device)
    eye = torch.eye(seq_len, dtype=dtype, device=device)
    for lag in range(1, kernel_size):
        # output t reads history[K-1 + t - lag]
        shift[lag - 1, state_len - lag : state_len - lag + seq_len, :] = eye
    tail = torch.zeros(width, state_len, dtype=dtype, device=device)
    tail[seq_len:, :] = torch.eye(state_len, dtype=dtype, device=device)
    return shift[: kernel_size - 1], tail


def prepare_gdn_conv_constants(
    conv_weight: torch.Tensor,
    *,
    dtype: Optional[torch.dtype] = None,
    device=None,
    prefill_lengths=(),
) -> GDNConvConstants:
    """Build conv constants from a per-rank conv weight.

    ``conv_weight``: ``[C_local, 1, K]`` (SGLang ``conv1d.weight`` after its
    ``unsqueeze(1)``, same as HF ``nn.Conv1d``) or ``[C_local, K]``
    (SGLang ``RadixLinearAttention.conv_weights``).
    """
    weight = conv_weight.detach()
    if weight.dim() == 3:
        weight = weight[:, 0, :]
    if weight.dim() != 2:
        raise ValueError(f"conv weight must be [C, 1, K] or [C, K], got {tuple(conv_weight.shape)}")
    dtype = weight.dtype if dtype is None else dtype
    device = weight.device if device is None else device
    weight = weight.to(device=device, dtype=dtype)
    kernel_size = weight.shape[1]
    if kernel_size < 2:
        raise ValueError("GDN conv kernel size must be >= 2")
    state_len = kernel_size - 1
    taps = tuple(weight[:, j].reshape(-1, 1).contiguous() for j in range(kernel_size))

    selectors = []
    for lag in range(1, kernel_size):
        selector = torch.zeros(state_len, 1, dtype=dtype, device=device)
        selector[state_len - lag, 0] = 1
        selectors.append(selector)
    # (state @ shift)[..., j] = state[..., j+1]; the newest column becomes 0.
    shift = torch.zeros(state_len, state_len, dtype=dtype, device=device)
    for j in range(state_len - 1):
        shift[j + 1, j] = 1
    append = torch.zeros(1, state_len, dtype=dtype, device=device)
    append[0, -1] = 1
    consts = GDNConvConstants(
        kernel_size=kernel_size,
        taps=taps,
        decode_selectors=tuple(selectors),
        decode_shift=shift,
        decode_append=append,
    )
    for length in prefill_lengths:
        consts.prefill_matrices(length)
    return consts


# ---------------------------------------------------------------------------
# (b) prefill conv, (c) decode conv
# ---------------------------------------------------------------------------


def gdn_conv_prefill(
    x: torch.Tensor,
    conv_state: torch.Tensor,
    consts: GDNConvConstants,
    *,
    bias: Optional[torch.Tensor] = None,
    return_intermediate_states: bool = False,
):
    """Depthwise causal conv + SiLU over ``T`` tokens with an initial state.

    Args:
        x: ``[..., T, C]`` token-major ``[q|k|v]`` channels (SGLang mixed_qkv).
        conv_state: ``[..., C, K-1]`` previous inputs, oldest first (zeros for
            a fresh sequence).
    Returns:
        ``(out [..., T, C], new_conv_state [..., C, K-1])`` and, when
        ``return_intermediate_states``, also ``[..., T, C, K-1]``: the conv
        state after each token (for speculative-verify rollback).
    """
    seq_len = x.shape[-2]
    taps = consts.taps
    k = consts.kernel_size
    shift, tail = consts.prefill_matrices(seq_len, dtype=x.dtype, device=x.device)
    xc = x.transpose(-1, -2)  # [..., C, T]
    history = torch.cat((conv_state.to(xc.dtype), xc), dim=-1)  # [..., C, K-1+T]
    out = xc * taps[-1]
    for lag in range(1, k):
        out = out + torch.matmul(history, shift[lag - 1]) * taps[k - 1 - lag]
    if bias is not None:
        out = out + bias.to(out.dtype).reshape(-1, 1)
    out = F.silu(out).transpose(-1, -2)
    new_state = torch.matmul(history, tail).to(conv_state.dtype)
    if not return_intermediate_states:
        return out, new_state
    # window after token t = history[..., t+1 : t+K]
    windows = history.unfold(-1, k - 1, 1)[..., 1:, :]  # [..., C, T, K-1]
    windows = windows.movedim(-2, -3).to(conv_state.dtype)  # [..., T, C, K-1]
    return out, new_state, windows


def gdn_conv_decode(
    x: torch.Tensor,
    conv_state: torch.Tensor,
    consts: GDNConvConstants,
    *,
    bias: Optional[torch.Tensor] = None,
):
    """One-token depthwise causal conv + SiLU.

    Args:
        x: ``[B, C]`` one token per sequence.
        conv_state: ``[B, C, K-1]`` (SGLang conv-state layout, oldest first).
    Returns:
        ``(out [B, C], new_conv_state [B, C, K-1])``.
    """
    taps = consts.taps
    k = consts.kernel_size
    state = conv_state.to(x.dtype)
    xc = x.unsqueeze(-1)  # [B, C, 1]
    out = xc * taps[-1]
    for lag in range(1, k):
        out = out + torch.matmul(state, consts.decode_selectors[lag - 1]) * taps[k - 1 - lag]
    if bias is not None:
        out = out + bias.to(out.dtype).reshape(-1, 1)
    new_state = torch.matmul(state, consts.decode_shift) + torch.matmul(
        xc, consts.decode_append
    )
    return F.silu(out[..., 0]), new_state.to(conv_state.dtype)


# ---------------------------------------------------------------------------
# (d) split + l2norm + head repeat, gates
# ---------------------------------------------------------------------------


def gdn_split_projections(
    projected_qkvz: torch.Tensor,
    projected_ba: torch.Tensor,
    num_k_heads: int,
    num_v_heads: int,
    head_k_dim: int,
    head_v_dim: int,
):
    """SGLang ``fix_query_key_value_ordering`` on per-rank (local-head) sizes.

    Returns ``(mixed_qkv [..., 2*Kd+Vd], z [..., HV, Dv], b [..., HV], a [..., HV])``.
    """
    key_dim = num_k_heads * head_k_dim
    value_dim = num_v_heads * head_v_dim
    expected = 2 * key_dim + 2 * value_dim
    if projected_qkvz.shape[-1] != expected:
        raise ValueError(f"projected_qkvz width {projected_qkvz.shape[-1]} != {expected}")
    if projected_ba.shape[-1] != 2 * num_v_heads:
        raise ValueError(f"projected_ba width {projected_ba.shape[-1]} != {2 * num_v_heads}")
    mixed_qkv, z = projected_qkvz.split([2 * key_dim + value_dim, value_dim], dim=-1)
    z = z.reshape(*z.shape[:-1], num_v_heads, head_v_dim)
    b, a = projected_ba.split([num_v_heads, num_v_heads], dim=-1)
    return mixed_qkv, z, b, a


def gdn_l2norm(x: torch.Tensor, eps: float = L2NORM_EPS) -> torch.Tensor:
    """FLA / HF ``l2norm``: ``x * rsqrt(sum(x*x) + eps)`` (no ``pow``)."""
    return x * torch.rsqrt((x * x).sum(dim=-1, keepdim=True) + eps)


def gdn_split_normalize(
    mixed_qkv: torch.Tensor,
    num_k_heads: int,
    num_v_heads: int,
    head_k_dim: int,
    head_v_dim: int,
    *,
    eps: float = L2NORM_EPS,
    fp32: bool = True,
):
    """Split conv output into heads, l2-normalize q/k and repeat k-heads.

    Args:
        mixed_qkv: ``[..., q|k|v]`` conv output (local heads).
        fp32: normalize in fp32 and keep fp32 (HF normalizes inside the fp32
            kernel); otherwise return the input dtype.
    Returns:
        ``q, k [..., HV, Dk]`` and ``v [..., HV, Dv]``.
    """
    key_dim = num_k_heads * head_k_dim
    value_dim = num_v_heads * head_v_dim
    query, key, value = mixed_qkv.split([key_dim, key_dim, value_dim], dim=-1)
    lead = mixed_qkv.shape[:-1]
    query = query.reshape(*lead, num_k_heads, head_k_dim)
    key = key.reshape(*lead, num_k_heads, head_k_dim)
    value = value.reshape(*lead, num_v_heads, head_v_dim)
    out_dtype = torch.float32 if fp32 else mixed_qkv.dtype
    query = gdn_l2norm(query.float(), eps).to(out_dtype)
    key = gdn_l2norm(key.float(), eps).to(out_dtype)
    if fp32:
        value = value.float()
    repeats = num_v_heads // num_k_heads
    if num_v_heads % num_k_heads:
        raise ValueError("num_v_heads must be divisible by num_k_heads")
    if repeats > 1:
        query = query.repeat_interleave(repeats, dim=-2)
        key = key.repeat_interleave(repeats, dim=-2)
    return query, key, value


def gdn_gates(a, b, A_log, dt_bias):
    """``g = -exp(A_log) * softplus(a + dt_bias)`` (log decay), ``beta = sigmoid(b)``.

    Matches SGLang ``fused_gdn_gating`` (softplus threshold 20) and HF, in fp32.
    """
    g = -A_log.float().exp() * F.softplus(a.float() + dt_bias.float())
    beta = torch.sigmoid(b.float())
    return g, beta


# ---------------------------------------------------------------------------
# (e) delta-rule recurrence: token loop and chunked (WY / UT transform)
# ---------------------------------------------------------------------------


def gdn_recurrence(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    state: torch.Tensor,
    *,
    scale: Optional[float] = None,
    return_intermediate_states: bool = False,
):
    """Token-by-token gated delta rule in fp32 (hf-adapters ``_delta_recurrence``).

    Args:
        query, key: ``[B, T, HV, Dk]`` (l2-normalized, already head-repeated).
        value: ``[B, T, HV, Dv]``.
        g: ``[B, T, HV]`` log decay; beta: ``[B, T, HV]``.
        state: ``[B, HV, Dv, Dk]`` (SGLang layout).
        scale: query scale, default ``Dk ** -0.5``.
    Returns:
        ``(out [B, T, HV, Dv] fp32, final_state [B, HV, Dv, Dk] fp32)`` plus
        ``[B, T, HV, Dv, Dk]`` per-token states when requested.
    """
    batch, seq_len, heads, k_dim = query.shape
    scale = k_dim**-0.5 if scale is None else scale
    q = query.float() * scale
    k = key.float()
    v = value.float()
    decay = g.float().exp()
    beta = beta.float()
    s = state.float().reshape(batch, heads, v.shape[-1], k_dim)
    outputs = []
    states = [] if return_intermediate_states else None
    for t in range(seq_len):
        k_t = k[:, t].unsqueeze(-1)  # [B, HV, Dk, 1]
        s = s * decay[:, t, :, None, None]
        memory = torch.matmul(s, k_t).squeeze(-1)  # [B, HV, Dv]
        delta = (v[:, t] - memory) * beta[:, t, :, None]
        s = s + delta.unsqueeze(-1) * k[:, t].unsqueeze(-2)
        outputs.append(torch.matmul(s, q[:, t].unsqueeze(-1)).squeeze(-1))
        if states is not None:
            states.append(s)
    out = torch.stack(outputs, dim=1) if outputs else v.new_zeros(v.shape)
    if states is None:
        return out, s
    inter = torch.stack(states, dim=1) if states else s.new_zeros(batch, 0, *s.shape[1:])
    return out, s, inter


def gdn_chunked_prefill(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    state: torch.Tensor,
    *,
    scale: Optional[float] = None,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    return_intermediate_states: bool = False,
    state_at: Optional[Sequence[int]] = None,
):
    """Chunked gated delta rule (``chunk_gated_delta_rule`` / WY form), fp32.

    Same arguments and results as :func:`gdn_recurrence`; only the number of
    chunks is a Python loop. Intra-chunk updates are folded with a unit lower
    triangular solve (the UT transform).

    ``state_at``: token offsets (multiples of ``chunk_size``, or ``seq_len``) whose
    state -- after the first ``offset`` tokens, ``[B, HV, Dv, Dk]`` -- is also
    returned, as a dict appended to the results. These are the chunk-boundary
    states the loop carries anyway (FLA's ``h``, which SGLang's mamba radix
    tracking snapshots), so the outputs are unchanged.
    """
    batch, seq_len, heads, k_dim = query.shape
    v_dim = value.shape[-1]
    scale = k_dim**-0.5 if scale is None else scale
    # [B, HV, T, D] fp32
    q = query.float().transpose(1, 2) * scale
    k = key.float().transpose(1, 2)
    v = value.float().transpose(1, 2)
    b = beta.float().transpose(1, 2)
    gd = g.float().transpose(1, 2)
    pad = (chunk_size - seq_len % chunk_size) % chunk_size
    if pad:
        q, k, v = (F.pad(x, (0, 0, 0, pad)) for x in (q, k, v))
        b, gd = (F.pad(x, (0, pad)) for x in (b, gd))
    n_chunks = (seq_len + pad) // chunk_size
    c = chunk_size

    def chunked(x):
        return x.reshape(batch, heads, n_chunks, c, *x.shape[3:])

    q, k, v, b, gd = (chunked(x) for x in (q, k, v, b, gd))
    k_beta = k * b.unsqueeze(-1)
    v_beta = v * b.unsqueeze(-1)
    cum = gd.cumsum(dim=-1)  # [B, HV, N, C]
    lower = torch.ones(c, c, dtype=torch.bool, device=q.device).tril()
    pairwise = (cum.unsqueeze(-1) - cum.unsqueeze(-2)).masked_fill(~lower, float("-inf")).exp()
    strict = pairwise.masked_fill(lower & ~lower.tril(-1), 0.0)  # strictly lower part
    # (I + strict(beta k k^T * decay)) u = beta v ; same for decayed beta k
    ut = (k_beta @ k.transpose(-1, -2)) * strict
    eye = torch.eye(c, dtype=q.dtype, device=q.device)
    system = eye + ut
    new_values = torch.linalg.solve_triangular(system, v_beta, upper=False, unitriangular=True)
    k_cumdecay = torch.linalg.solve_triangular(
        system, k_beta * cum.exp().unsqueeze(-1), upper=False, unitriangular=True
    )
    intra = (q @ k.transpose(-1, -2)) * pairwise  # includes diagonal
    q_decayed = q * cum.exp().unsqueeze(-1)
    k_to_end = k * (cum[..., -1:] - cum).exp().unsqueeze(-1)
    chunk_decay = cum[..., -1].exp()[..., None, None]

    # internal state in [K, V] layout
    s = state.float().reshape(batch, heads, v_dim, k_dim).transpose(-1, -2)
    out = torch.empty(batch, heads, n_chunks, c, v_dim, dtype=q.dtype, device=q.device)
    inter = None
    if return_intermediate_states:
        inter = torch.empty(batch, heads, n_chunks, c, v_dim, k_dim, dtype=q.dtype, device=q.device)
    want = set()
    if state_at is not None:
        for off in state_at:
            off = int(off)
            if not 0 <= off <= seq_len or (off % c and off != seq_len):
                raise ValueError(f"state_at offset {off}: not a {c}-token chunk boundary of {seq_len} tokens")
            want.add(off)
    snaps = {}
    for i in range(n_chunks):
        if i * c in want:
            snaps[i * c] = s.transpose(-1, -2).clone()
        v_new = new_values[:, :, i] - k_cumdecay[:, :, i] @ s  # [B, HV, C, V]
        out[:, :, i] = q_decayed[:, :, i] @ s + intra[:, :, i] @ v_new
        if inter is not None:
            # S_t = exp(cum_t) S_0 + sum_{j<=t} exp(cum_t - cum_j) k_j v_new_j^T   ([K, V])
            st = cum[:, :, i].exp()[..., None, None] * s.unsqueeze(2) + torch.einsum(
                "bhtj,bhjk,bhjv->bhtkv", pairwise[:, :, i], k[:, :, i], v_new
            )
            inter[:, :, i] = st.transpose(-1, -2)
        s = s * chunk_decay[:, :, i] + k_to_end[:, :, i].transpose(-1, -2) @ v_new
    out = out.reshape(batch, heads, -1, v_dim)[:, :, :seq_len].transpose(1, 2)
    final = s.transpose(-1, -2)
    for off in want - snaps.keys():  # seq_len (or the padded end): the final state
        snaps[off] = final.clone()
    extra = (snaps,) if state_at is not None else ()
    if inter is None:
        return (out, final) + extra
    inter = inter.reshape(batch, heads, -1, v_dim, k_dim)[:, :, :seq_len].transpose(1, 2)
    return (out, final, inter) + extra


# ---------------------------------------------------------------------------
# (f) gated RMSNorm
# ---------------------------------------------------------------------------


def gdn_gated_rms_norm(x, gate, weight, eps):
    """Norm-before-gate RMSNorm: ``weight * rmsnorm(x) * silu(gate)``.

    Mirrors HF ``Qwen3_5RMSNormGated`` and SGLang ``RMSNormGated(norm_before_gate=True)``
    with HF's cast boundary; avoids ``pow`` like hf-adapters ``_gated_rms_norm``.
    """
    input_dtype = x.dtype
    xf = x.float()
    xf = xf * torch.rsqrt((xf * xf).mean(-1, keepdim=True) + eps)
    normalized = weight * xf.to(input_dtype)
    return (normalized * F.silu(gate.float())).to(input_dtype)


# ---------------------------------------------------------------------------
# (g) composed layer
# ---------------------------------------------------------------------------


class GDNLayerOutput(NamedTuple):
    output: torch.Tensor  # [B, T, HV*Dv] normed core output, or out_proj partial [B, T, H]
    conv_state: torch.Tensor  # [B, C, K-1]
    ssm_state: torch.Tensor  # [B, HV, Dv, Dk] fp32
    intermediate_conv_states: Optional[torch.Tensor] = None  # [B, T, C, K-1]
    intermediate_ssm_states: Optional[torch.Tensor] = None  # [B, T, HV, Dv, Dk]


def gdn_layer_forward(
    projected_qkvz: torch.Tensor,
    projected_ba: torch.Tensor,
    conv_state: torch.Tensor,
    ssm_state: torch.Tensor,
    *,
    conv_consts: GDNConvConstants,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    norm_weight: torch.Tensor,
    norm_eps: float,
    num_k_heads: int,
    num_v_heads: int,
    head_k_dim: int,
    head_v_dim: int,
    conv_bias: Optional[torch.Tensor] = None,
    recurrence: str = "auto",
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    return_intermediate_states: bool = False,
    out_proj_weight: Optional[torch.Tensor] = None,
) -> GDNLayerOutput:
    """One GDN layer (one TP rank) from the input-projection outputs.

    Args:
        projected_qkvz: ``[B, T, 2*HK*Dk + 2*HV*Dv]`` (local heads, SGLang order).
        projected_ba: ``[B, T, 2*HV]``.
        conv_state: ``[B, C, K-1]``; ssm_state: ``[B, HV, Dv, Dk]``.
        num_*_heads: LOCAL (per-rank) head counts.
        recurrence: ``"loop"``, ``"chunked"`` or ``"auto"`` (chunked when
            ``T > chunk_size // 4``).
        out_proj_weight: optional local row-parallel slice ``[H, HV*Dv]``;
            when given the result is this rank's partial (sum over ranks =
            unsharded output).
    T == 1 uses the decode conv; T > 1 (prefill, chunked prefill continuation,
    speculative verify) uses the prefill conv seeded with ``conv_state``.
    """
    batch, seq_len = projected_qkvz.shape[:2]
    mixed_qkv, z, b, a = gdn_split_projections(
        projected_qkvz, projected_ba, num_k_heads, num_v_heads, head_k_dim, head_v_dim
    )
    inter_conv = None
    if seq_len == 1 and not return_intermediate_states:
        conv_out, new_conv = gdn_conv_decode(mixed_qkv[:, 0], conv_state, conv_consts, bias=conv_bias)
        conv_out = conv_out.unsqueeze(1)
    else:
        res = gdn_conv_prefill(
            mixed_qkv,
            conv_state,
            conv_consts,
            bias=conv_bias,
            return_intermediate_states=return_intermediate_states,
        )
        conv_out, new_conv = res[0], res[1]
        if return_intermediate_states:
            inter_conv = res[2]
    q, k, v = gdn_split_normalize(conv_out, num_k_heads, num_v_heads, head_k_dim, head_v_dim)
    g, beta = gdn_gates(a, b, A_log, dt_bias)
    if recurrence == "auto":
        recurrence = "chunked" if seq_len > max(chunk_size // 4, 1) else "loop"
    if recurrence == "loop":
        res = gdn_recurrence(q, k, v, g, beta, ssm_state, return_intermediate_states=return_intermediate_states)
    elif recurrence == "chunked":
        res = gdn_chunked_prefill(
            q, k, v, g, beta, ssm_state,
            chunk_size=chunk_size,
            return_intermediate_states=return_intermediate_states,
        )
    else:
        raise ValueError(f"unknown recurrence {recurrence!r}")
    core, new_ssm = res[0], res[1]
    inter_ssm = res[2] if return_intermediate_states else None
    out_dtype = projected_qkvz.dtype
    y = gdn_gated_rms_norm(core.to(out_dtype), z, norm_weight, norm_eps)
    y = y.reshape(batch, seq_len, num_v_heads * head_v_dim)
    if out_proj_weight is not None:
        y = torch.matmul(y, out_proj_weight.to(y.dtype).t())
    return GDNLayerOutput(y, new_conv, new_ssm.to(ssm_state.dtype), inter_conv,
                          None if inter_ssm is None else inter_ssm.to(ssm_state.dtype))


# ---------------------------------------------------------------------------
# weight sharding helper (SGLang head-sharded layout)
# ---------------------------------------------------------------------------


def shard_gdn_weights(
    *,
    in_proj_qkv: torch.Tensor,
    in_proj_z: torch.Tensor,
    in_proj_b: torch.Tensor,
    in_proj_a: torch.Tensor,
    conv_weight: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    out_proj: torch.Tensor,
    num_k_heads: int,
    num_v_heads: int,
    head_k_dim: int,
    head_v_dim: int,
    tp_size: int,
    tp_rank: int,
) -> dict:
    """Slice HF-checkpoint GDN weights into SGLang's per-rank tensors.

    Mirrors ``MergedColumnParallelLinear`` (qkvz, ba), the conv1d
    ``mamba_v2_sharded_weight_loader`` over ``[q|k|v]``, the v-head sharded
    ``A_log``/``dt_bias`` and the row-parallel ``out_proj``. ``in_proj_qkv`` is
    the HF ``[q|k|v]`` row-stacked weight ``[2*Kd+Vd, H]``.
    """
    if num_k_heads % tp_size or num_v_heads % tp_size:
        raise ValueError("head counts must be divisible by tp_size")
    key_dim = num_k_heads * head_k_dim
    value_dim = num_v_heads * head_v_dim
    kr, vr, hr = key_dim // tp_size, value_dim // tp_size, num_v_heads // tp_size

    def rows(w, start, size):
        return w.narrow(0, start, size)

    wq, wk, wv = in_proj_qkv.split([key_dim, key_dim, value_dim], dim=0)
    qkvz = torch.cat(
        [rows(wq, tp_rank * kr, kr), rows(wk, tp_rank * kr, kr),
         rows(wv, tp_rank * vr, vr), rows(in_proj_z, tp_rank * vr, vr)],
        dim=0,
    )
    ba = torch.cat([rows(in_proj_b, tp_rank * hr, hr), rows(in_proj_a, tp_rank * hr, hr)], dim=0)
    cq, ck, cv = conv_weight.split([key_dim, key_dim, value_dim], dim=0)
    conv = torch.cat(
        [rows(cq, tp_rank * kr, kr), rows(ck, tp_rank * kr, kr), rows(cv, tp_rank * vr, vr)], dim=0
    )
    return {
        "in_proj_qkvz": qkvz.contiguous(),
        "in_proj_ba": ba.contiguous(),
        "conv_weight": conv.contiguous(),
        "A_log": rows(A_log, tp_rank * hr, hr).contiguous(),
        "dt_bias": rows(dt_bias, tp_rank * hr, hr).contiguous(),
        "out_proj": out_proj.narrow(1, tp_rank * vr, vr).contiguous(),
        "num_k_heads": num_k_heads // tp_size,
        "num_v_heads": hr,
    }
