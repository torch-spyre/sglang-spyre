"""DFlash2 block drafter on Spyre (port of sglang's ``DFlash2DraftModel`` + ``DFlashWorkerV2`` draft step).

Reference: sglang eagle/v0.1.3-eagle.9, ``srt/models/dflash.py`` (``DFlashDraftModel``, ``DFlashDecoderLayer``,
``DFlashGroupedConv``, ``CandidateSelector``, ``DFlash2DraftModel``) and ``srt/speculative/dflash_worker_v2.py``
(``forward_batch_generation``: block = [bonus, mask * (B - 1)] at positions ``prefix .. prefix + B - 1``; context
K/V = ``kv_proj_only`` + ``k_norm`` + RoPE of ``hidden_norm(fc(target taps))``; the draft attends to every
committed context row inside the sliding window and bidirectionally to the whole block; ``_selector_lattice`` +
``CandidateSelector.sample_path`` with ``greedy_mask``). Checkpoint: z-lab/Qwen3.8-27B-DFlash2 (5 sliding layers,
block 8, 2-tap grouped convolutions of group 16, taps at target layers 5/19/33/47/61, top-16 selector of rank 256).

The Spyre form follows hf-adapters-muse ``_muse_dflash`` (the Muse DFlash drafter proven at TP4 on the card):

- **One graph per drafter layer, each with its own code object** (``_own_code``), never fused (design §1.2: fused
  drafter graphs are slower; shared code objects scan each other's guards).
- **A draft-side K/V cache per layer**, ``[W, n_kv, capacity + 64, D]``. Context rows committed since the last
  draft are projected (``fc`` as a sum of per-tap blocks, then ``hidden_norm``) inside the layer-0 graph and every
  layer graph writes their K/V before the block attends, so committing costs no extra launch. Block rows sit in
  fixed rows after the context capacity (one index for every step). All writes use ONE row index shared by the
  batch (uniform writes, no mixed per-request + shared index_copy_ in one graph); per-request holes are masked.
- **Flattened linears**: every projection runs on ``[1, W * B, K]`` rows (``[B, W, K]`` linears are ~2x slower).
- **No head-dim slices**: RoPE is the 2x2 rotation form (``device_ops._rotate_neox_2x2``); q / k / v are separate
  matmuls; the grouped convolution's per-group coefficients are expanded to channels with a 0/1 ``[G, H]`` matmul
  (exact) and its one-row shift inside each block is a host-built 0/1 ``[N, N]`` matmul (exact), so no pad, slice or
  broadcast along the stick dimension enters a graph.
- **fp16 graph boundaries**: every graph input / output is a 16-bit tensor; norms reduce in fp32 inside the graph
  (hidden-size RMSNorms on ``x / 256``, Muse's fp16-safe form).
- **Selector without device topk / gather / full-vocabulary D2H** (design §1.5, §3.2): the head graph emits per-64-
  column chunk maxima (``chunk_argmax_stats``, proven on the card) and the selector's hidden
  projection; the host picks the 16 best chunks per row (they contain the exact top 16), the proven rescore graph
  (``candidate_rescore_graph``, int32 index_select over the row-outermost head) computes exactly
  those 1024 logits, the host takes the top 16. The rank-256 lattice and the greedy walk run on the host on these
  small tensors (codebook rows are looked up by candidate id: a gather, so not on the card).

Everything here also runs on the host (``device="cpu"``), which is how the parity tests use it.
"""

from __future__ import annotations

import math
import os
import time
import types
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Sequence

import torch
import torch.nn.functional as F

STICK = 64  # fp16 elements per Spyre stick
NORM_PRESCALE = 256.0
CHUNK = 64  # vocabulary chunk of the selector's stats (eagle_harness_port.ARGMAX_CHUNK)
STATS_ROWS = 16  # rows per stats / rescore graph (proven at 16 on the card)


# --------------------------------------------------------------------------- config


@dataclass(frozen=True)
class DFlash2Config:
    hidden: int
    heads: int
    kv_heads: int
    head_dim: int
    inter: int
    layers: int
    eps: float
    rope_theta: float
    window: Optional[int]  # HF sliding_window (includes the current token); None = full attention
    block: int
    taps: int  # target context features per row
    target_layer_ids: tuple
    conv_taps: int  # 0 = no grouped convolutions
    conv_group: int
    selector_rank: int
    selector_top_k: int
    mask_token_id: int
    vocab: int

    @classmethod
    def from_hf(cls, cfg) -> "DFlash2Config":
        """From a draft ``config.json`` dict or HF config, via sglang's own ``parse_dflash_draft_config``."""
        from sglang.srt.speculative.dflash_utils import (
            get_dflash_attention_sliding_window_size,
            parse_dflash_draft_config,
        )

        get = (lambda k, d=None: cfg.get(k, d)) if isinstance(cfg, dict) else (lambda k, d=None: getattr(cfg, k, d))
        d = parse_dflash_draft_config(draft_hf_config=cfg)
        hidden, heads = int(get("hidden_size")), int(get("num_attention_heads"))
        rope = get("rope_parameters") or get("rope_scaling") or {}
        theta = float(rope.get("rope_theta", get("rope_theta", 10000.0)))
        left = get_dflash_attention_sliding_window_size(cfg)  # window_left = sliding_window - 1
        n_target = int(d.num_target_layers or 0) or (max(d.target_layer_ids) + 1)
        ids = d.resolve_target_layer_ids(target_num_layers=n_target, draft_num_layers=int(get("num_hidden_layers")))
        if d.mask_token_id is None:
            raise ValueError("DFlash2 on Spyre needs dflash_config.mask_token_id")
        if getattr(d, "shift_label", None):  # SGLang 1.0.1: row i drafts token i + 1 (GigaChat-4 style)
            raise NotImplementedError("DFlash2 on Spyre drafts from the rows after the anchor; shift_label is not supported")
        return cls(
            hidden=hidden,
            heads=heads,
            kv_heads=int(get("num_key_value_heads", heads)),
            head_dim=int(get("head_dim", hidden // heads)),
            inter=int(get("intermediate_size")),
            layers=int(get("num_hidden_layers")),
            eps=float(get("rms_norm_eps", 1e-6)),
            rope_theta=theta,
            window=None if left is None else left + 1,
            block=int(d.resolve_block_size(default=16)),
            taps=len(ids),
            target_layer_ids=tuple(ids),
            conv_taps=int(d.conv_kernel_size),
            conv_group=int(d.conv_group_size),
            selector_rank=int(d.selector_rank),
            selector_top_k=int(d.selector_top_k),
            mask_token_id=int(d.mask_token_id),
            vocab=int(get("vocab_size")),
        )


# --------------------------------------------------------------------------- weights


def _t(w):
    return w.detach().to("cpu", torch.float32)


def weights_from_reference(model) -> dict:
    """Host fp32 weights from a constructed sglang ``DFlash2DraftModel`` (TP 1: fused qkv / gate_up unsplit)."""
    out = {"layers": [], "fc": _t(model.fc.weight), "hidden_norm": _t(model.hidden_norm.weight),
           "norm": _t(model.norm.weight)}
    for layer in model.layers:
        a, m = layer.self_attn, layer.mlp
        qkv = _t(a.qkv_proj.weight)
        gu = _t(m.gate_up_proj.weight)
        inter = gu.shape[0] // 2
        L = dict(
            ln_in=_t(layer.input_layernorm.weight), ln_post=_t(layer.post_attention_layernorm.weight),
            q=qkv[: a.q_size], k=qkv[a.q_size : a.q_size + a.kv_size], v=qkv[a.q_size + a.kv_size :],
            q_norm=_t(a.q_norm.weight), k_norm=_t(a.k_norm.weight), o=_t(a.o_proj.weight),
            gate=gu[:inter], up=gu[inter:], down=_t(m.down_proj.weight),
        )
        for side in ("attention_conv", "mlp_conv"):
            conv = getattr(layer, side)
            if conv is not None:
                L[side] = dict(base=_t(conv.base_kernel), proj=_t(conv.kernel_projection.weight))
        out["layers"].append(L)
    sel = model.candidate_selector
    out["selector"] = dict(pred=_t(sel.predecessor_codebook), succ=_t(sel.successor_codebook),
                           proj=_t(sel.hidden_projection.weight))
    return out


def weights_from_state_dict(sd: Dict[str, torch.Tensor], cfg: DFlash2Config) -> dict:
    """Host fp32 weights from checkpoint tensors (``model.`` prefix and the vendor ``encoder.`` aliases accepted,
    q/k/v and gate/up either separate or fused), the names sglang's ``DFlashDraftModel.load_weights`` resolves."""
    norm = {}
    for k, v in sd.items():
        k = k.removeprefix("model.")
        k = {"encoder.fc.weight": "fc.weight", "encoder.output_norm_enc.weight": "hidden_norm.weight"}.get(k, k)
        norm[k] = v
    g = lambda k: _t(norm[k])  # noqa: E731
    q_size, kv_size = cfg.heads * cfg.head_dim, cfg.kv_heads * cfg.head_dim
    out = {"layers": [], "fc": g("fc.weight"), "hidden_norm": g("hidden_norm.weight"), "norm": g("norm.weight")}
    for i in range(cfg.layers):
        p = f"layers.{i}."
        if p + "self_attn.qkv_proj.weight" in norm:
            qkv = g(p + "self_attn.qkv_proj.weight")
            q, k, v = qkv[:q_size], qkv[q_size : q_size + kv_size], qkv[q_size + kv_size :]
        else:
            q, k, v = (g(p + f"self_attn.{n}_proj.weight") for n in "qkv")
        if p + "mlp.gate_up_proj.weight" in norm:
            gu = g(p + "mlp.gate_up_proj.weight")
            gate, up = gu[: cfg.inter], gu[cfg.inter :]
        else:
            gate, up = g(p + "mlp.gate_proj.weight"), g(p + "mlp.up_proj.weight")
        L = dict(
            ln_in=g(p + "input_layernorm.weight"), ln_post=g(p + "post_attention_layernorm.weight"),
            q=q, k=k, v=v, q_norm=g(p + "self_attn.q_norm.weight"), k_norm=g(p + "self_attn.k_norm.weight"),
            o=g(p + "self_attn.o_proj.weight"), gate=gate, up=up, down=g(p + "mlp.down_proj.weight"),
        )
        for side in ("attention_conv", "mlp_conv"):
            if p + side + ".base_kernel" in norm:
                L[side] = dict(base=g(p + side + ".base_kernel"), proj=g(p + side + ".kernel_projection.weight"))
        out["layers"].append(L)
    out["selector"] = dict(pred=g("candidate_selector.predecessor_codebook"),
                           succ=g("candidate_selector.successor_codebook"),
                           proj=g("candidate_selector.hidden_projection.weight"))
    return out


def load_checkpoint(path: str, cfg: Optional[DFlash2Config] = None):
    """``(cfg, weights)`` from a local z-lab/Qwen3.8-27B-DFlash2 snapshot directory."""
    import json

    from safetensors.torch import load_file

    with open(os.path.join(path, "config.json")) as f:
        hf = json.load(f)
    cfg = cfg or DFlash2Config.from_hf(hf)
    sd = {}
    for name in sorted(os.listdir(path)):
        if name.endswith(".safetensors"):
            sd.update(load_file(os.path.join(path, name)))
    return cfg, weights_from_state_dict(sd, cfg)


def random_weights(cfg: DFlash2Config, seed: int = 0, scale: float = 0.02, layers=None) -> dict:
    """Random host weights of ``cfg``'s shapes (card probes and tests without the checkpoint); ``layers`` limits
    the drafter layers generated (the others are ``None``)."""
    g = torch.Generator().manual_seed(seed)
    H, D = cfg.hidden, cfg.head_dim

    def r(*shape, s=scale):
        return torch.randn(*shape, generator=g) * s

    def ones(n):
        return 1.0 + 0.1 * torch.randn(n, generator=g)

    out_layers = []
    for idx in range(cfg.layers):
        if layers is not None and idx not in layers:
            out_layers.append(None)
            continue
        L = dict(ln_in=ones(H), ln_post=ones(H), q=r(cfg.heads * D, H), k=r(cfg.kv_heads * D, H),
                 v=r(cfg.kv_heads * D, H), q_norm=ones(D), k_norm=ones(D), o=r(H, cfg.heads * D),
                 gate=r(cfg.inter, H), up=r(cfg.inter, H), down=r(H, cfg.inter))
        if cfg.conv_taps:
            G = H // cfg.conv_group
            for side in ("attention_conv", "mlp_conv"):
                base = torch.zeros(2, cfg.conv_taps, H)
                base[:, 0] = 1.0
                base += 0.05 * torch.randn(base.shape, generator=g)
                L[side] = dict(base=base, proj=r(2 * cfg.conv_taps * G, H))
        out_layers.append(L)
    return {"layers": out_layers, "fc": r(H, cfg.taps * H), "hidden_norm": ones(H), "norm": ones(H),
            "selector": dict(pred=r(cfg.vocab, cfg.selector_rank, s=0.1), succ=r(cfg.vocab, cfg.selector_rank, s=0.1),
                             proj=r(cfg.selector_rank, H))}


# --------------------------------------------------------------------------- graph bodies (pure tensor math)


def _rms(x, weight, eps, prescale=NORM_PRESCALE):
    """``weight * rmsnorm(x)`` computed on ``x / prescale`` in fp32 (Muse ``_rms``: fp16-safe)."""
    xs = (x * (1.0 / prescale)).float()
    y = xs * torch.rsqrt((xs * xs).mean(-1, keepdim=True) + eps / prescale**2)
    return y.to(x.dtype) * weight


def _rope(x, rot):
    """neox RoPE on ``[T, heads, D]`` rows with ``rot = [T, 2, 2, D/2]`` (``device_ops._rotate_neox_2x2``)."""
    t, h, d = x.shape
    pairs = x.view(t, h, 2, d // 2)
    return (rot.unsqueeze(1) * pairs.unsqueeze(-3)).sum(dim=-2).reshape(t, h, d)


def _conv(x, coef, base, shift, expand):
    """One side of ``DFlashGroupedConv``: ``sum_tap (base[tap] + delta[tap] per group) * x shifted by tap``.

    ``coef[tap]`` is ``[1, N, G]`` (this side's kernel projection), ``expand`` the 0/1 ``[G, H]`` group-to-channel
    map, ``shift[tap]`` the 0/1 ``[N, N]`` matrix moving each row ``tap`` rows down inside its block (zero rows at
    the block start). Both matmuls pick exactly one term, so they are exact.
    """
    out = None
    n, h = x.shape[-2], x.shape[-1]
    for tap in range(len(coef)):
        c = base[tap] + coef[tap] @ expand
        src = x if tap == 0 else (shift[tap] @ x.reshape(n, h)).view(x.shape)  # a 2-D [N, N] @ [N, H]
        out = c * src if out is None else out + c * src
    return out


class Fp8W:
    """SPYRE_DFLASH_FP8: a W8A8 drafter weight, custom_ops.fp8_linear's card-proven form (``[K, N]`` e4m3 codes,
    QFP8WT on the card, one fp16 scale per output column, W_MAX 4, ACT_MAX 16, scales as tensors). It REPLACES
    the fp16 weight (a resident fp16 copy beside it slows the card)."""

    __slots__ = ("q", "s")

    def __init__(self, w_kn: torch.Tensor, device):
        from sglang_spyre_backend.custom_ops import fp8_linear as f8

        codes, scale = f8.quantize_weight_kn(w_kn.t())
        dev = torch.device(device)
        self.q, self.s = f8.place_weight(codes, dev), f8.place_scale(scale, dev)


def fp8_aligned(w_kn: torch.Tensor, on_card: bool = True) -> bool:
    """scaled_mm needs K and N in whole 128-element fp8 sticks. Host runs may lower the unit
    (SPYRE_DFLASH_FP8_ALIGN, tests with tiny drafters); the card always uses 128."""
    unit = 128 if on_card else int(os.environ.get("SPYRE_DFLASH_FP8_ALIGN", "128"))
    return w_kn.shape[0] % unit == 0 and w_kn.shape[1] % unit == 0


def _mm(x, w):
    if isinstance(w, Fp8W):
        from sglang_spyre_backend.custom_ops import fp8_linear as f8

        return f8.fp8_matmul(x, w.q, w.s).to(x.dtype)
    return x @ w


class _Body:
    """The drafter's graph bodies over device weights (one instance per drafter; methods are traced)."""

    def __init__(self, cfg: DFlash2Config, n_heads: int, n_kv: int, reduce: Optional[Callable] = None,
                 res_scale: float = 1.0):
        self.cfg, self.n_heads, self.n_kv = cfg, n_heads, n_kv
        # The residual stream is carried divided by ``res_scale`` (a power of 2): RMSNorm is scale-invariant, so
        # only its eps and prescale change, and o_proj / up_proj / the block embeddings carry the 1/S (folded into
        # the weights by the drafter). Real DFlash2 residuals reach 1.3e5 > fp16's 65504 by layer 2 (measured).
        self.res_eps = cfg.eps / res_scale**2
        self.res_pre = NORM_PRESCALE / res_scale
        self.reduce = reduce or (lambda t: t)
        self.scale = cfg.head_dim**-0.5
        self.mlp_gather, self.mlp_world = None, 1  # SPYRE_DFLASH_TP_MLP (set by the drafter)
        self.mlp_reduce, self.mlp_slot = None, {}  # SPYRE_DFLASH_TP_MLP_COMM=ar: all-reduce of rank slots

    split_k = int(os.environ.get("SPYRE_DFLASH_SPLIT_K", "4"))  # DL16 partial sums: 4 x 4352 (P1 step-3 FAIL)

    def mm_split(self, x, w):
        """``x @ w`` as ``split_k`` K-slices summed in fp32 (``SPYRE_DFLASH_SPLIT_K``; 1 = one matmul). Shorter
        on-card accumulations for the long-K down projection (K = 17408); the slices are whole sticks."""
        if isinstance(w, Fp8W):  # SPYRE_DFLASH_FP8 without whole-stick K-slices: one fp8 matmul
            return _mm(x, w)
        if isinstance(w, list):  # SPYRE_DFLASH_FP8: one fp8 weight per K-slice (no in-graph slice of fp8 codes)
            c = x.shape[-1] // len(w)
            out = None
            for j, wj in enumerate(w):
                part = _mm(x[..., j * c : (j + 1) * c], wj).float()
                out = part if out is None else out + part
            return out.to(x.dtype)
        p = self.split_k
        k = w.shape[0]
        if p <= 1 or k % (p * STICK):
            return x @ w
        c = k // p
        out = None
        for j in range(p):
            part = (x[..., j * c : (j + 1) * c] @ w[j * c : (j + 1) * c]).float()
            out = part if out is None else out + part
        return out.to(x.dtype)

    def mlp_tp(self, a, down):
        """TP_MLP: this rank's split-K slice ``a [1, n, I/world] @ down [I/world, H]`` (fp16, as mm_split's
        per-slice matmul), the world slices all-gathered in rank order (``[world * n, H]``, 2-D: no leading-1
        collective), then mm_split's fp32 sum in slice order and its cast."""
        n, H = a.shape[1], (down.s.shape[0] if isinstance(down, Fp8W) else down.shape[1])
        part = _mm(a, down).reshape(n, H)
        if self.mlp_reduce is not None:
            # SPYRE_DFLASH_TP_MLP_COMM=ar (default): the target's proven in-graph ALL-REDUCE as an exact gather.
            # Rank r puts its partial in slot r of a [world, n, H] block (a 0/1 one-hot graph constant: x * 1 and
            # x * 0 are exact) and the sum over ranks is x + 0 + 0 + 0 = x per slot, exact in any order.
            slot = self.mlp_slot[(part.device.type, n)]
            parts = self.mlp_reduce(slot * part.unsqueeze(0))  # [world, n, H], rank j's partial in slot j
            pick = lambda j: parts[j]  # noqa: E731
        else:
            parts = self.mlp_gather(part)  # [world * n, H], rank r's rows at [r * n, (r + 1) * n)
            pick = lambda j: parts[j * n : (j + 1) * n]  # noqa: E731
        out = None
        for j in range(self.mlp_world):
            p = pick(j).float()
            out = p if out is None else out + p
        return out.to(a.dtype).reshape(1, n, H)

    def project(self, feats, fc, hidden_norm):
        """``hidden_norm(fc(cat(taps)))`` as a sum of per-tap ``[H, H]`` blocks (no taps*H-wide row in fp16)."""
        y = _mm(feats[0], fc[0])
        for j in range(1, len(feats)):
            y = y + _mm(feats[j], fc[j])
        return _rms(y, hidden_norm, self.cfg.eps)

    def context_kv(self, ctx, L, rot, w):
        """K / V of context rows ``ctx [1, w * m, H]`` -> ``[w, n_kv, m, D]`` each."""
        D = self.cfg.head_dim
        rows = ctx.shape[1]
        k = _mm(ctx, L["k"]).view(rows, self.n_kv, D)
        k = _rope(_rms(k, L["k_norm"], self.cfg.eps, 1.0), rot)
        v = _mm(ctx, L["v"]).view(rows, self.n_kv, D)
        m = rows // w
        return k.view(w, m, self.n_kv, D).transpose(1, 2), v.view(w, m, self.n_kv, D).transpose(1, 2)

    def conv_coef(self, x, conv):
        """The kernel projection of ``x`` per side and tap: ``[[1, N, G] * taps] * 2``."""
        return [[x @ p for p in side] for side in conv["proj"]]

    def layer(self, h, res, ctx, L, rot_ctx, rot_blk, mask, keys, values, c_idx, b_idx, shift, expand, w):
        cfg, D = self.cfg, self.cfg.head_dim
        n = h.shape[1]
        B = n // w
        res = h if res is None else h + res
        x = _rms(res, L["ln_in"], self.res_eps, self.res_pre)
        ac = L.get("attention_conv")
        if ac is not None:
            coef = self.conv_coef(x, ac)
            x = _conv(x, coef[0], ac["base"][0], shift, expand)
        q = _mm(x, L["q"]).view(n, self.n_heads, D)
        q = _rope(_rms(q, L["q_norm"], cfg.eps, 1.0), rot_blk)
        kb = _mm(x, L["k"]).view(n, self.n_kv, D)
        kb = _rope(_rms(kb, L["k_norm"], cfg.eps, 1.0), rot_blk)
        vb = _mm(x, L["v"]).view(n, self.n_kv, D)
        kc, vc = self.context_kv(ctx, L, rot_ctx, w)
        keys.index_copy_(2, c_idx, kc)
        values.index_copy_(2, c_idx, vc)
        keys.index_copy_(2, b_idx, kb.view(w, B, self.n_kv, D).transpose(1, 2))
        values.index_copy_(2, b_idx, vb.view(w, B, self.n_kv, D).transpose(1, 2))
        o = F.scaled_dot_product_attention(
            q.view(w, B, self.n_heads, D).transpose(1, 2), keys, values,
            attn_mask=mask, dropout_p=0.0, scale=self.scale, enable_gqa=True,
        )
        o = _mm(o.transpose(1, 2).reshape(1, n, self.n_heads * D), L["o"])
        o = self.reduce(o)
        if ac is not None:
            o = _conv(o, coef[1], ac["base"][1], shift, expand)
        res = o + res
        y = _rms(res, L["ln_post"], self.res_eps, self.res_pre)
        mc = L.get("mlp_conv")
        if mc is not None:
            coef = self.conv_coef(y, mc)
            y = _conv(y, coef[0], mc["base"][0], shift, expand)
        if self.mlp_gather is not None or self.mlp_reduce is not None:
            m = self.mlp_tp(F.silu(_mm(y, L["gate"])) * _mm(y, L["up"]), L["down"])
        else:
            m = self.reduce(self.mm_split(F.silu(_mm(y, L["gate"])) * _mm(y, L["up"]), L["down"]))
        if mc is not None:
            m = _conv(m, coef[1], mc["base"][1], shift, expand)
        return m, res


def _own_code(fn, name: str):
    """``fn`` with its own code object named ``name`` (dynamo caches per code object; see Muse ``_fn``)."""
    code = fn.__code__.replace(co_name=name)
    return types.FunctionType(code, fn.__globals__, name, fn.__defaults__, fn.__closure__)


# --------------------------------------------------------------------------- head graphs (proven forms)

ARGMAX_SLICE_COLS = 32768


def chunk_argmax_stats(logits: torch.Tensor, valid: int, slice_cols: int = ARGMAX_SLICE_COLS) -> torch.Tensor:
    """``eagle_harness_port.chunk_argmax_stats`` (Gemma ``_gemma4_tree.chunk_argmax_stats``, proven on the card):
    ``[R, Vp]`` -> ``[R, 2 * Vp / 64]``, each 64-column chunk's max then its first offset, columns ``>= valid``
    masked to -6e4. Only amax / compare / elementwise ops (no max / argmax: they fall back to the CPU)."""
    rows, cols = logits.shape
    positions = torch.arange(CHUNK, dtype=logits.dtype, device=logits.device)
    maxima, firsts = [], []
    for s in range(0, cols, slice_cols):
        part = logits[:, s : s + slice_cols]
        if s + part.shape[1] > valid:
            keep = (torch.arange(part.shape[1], device=logits.device) + s) < valid
            part = torch.where(keep, part, torch.full_like(part, -6e4))
        grouped = part.reshape(rows, -1, CHUNK)
        cmax = grouped.amax(dim=-1, keepdim=True)
        hit = (grouped == cmax).to(logits.dtype)
        first = hit * positions + (1 - hit) * float(CHUNK)
        maxima.append(cmax[..., 0])
        firsts.append(first.amin(dim=-1))
    return torch.cat([*maxima, *firsts], dim=-1)


def candidate_rescore_graph(x, lm_head, ids, rows: int, num_candidates: int):
    """``eagle_harness_port.candidate_rescore_graph`` (FUSED_HEAD's rescore, bit-equal to the eager card head on the
    card): ``lm_head[ids] . x[:rows]`` with ``ids`` a flat int32 index (its own offset-0 card tensor) and
    ``lm_head`` ``[V, H]`` rows outermost. Returns ``[rows, C]``."""
    x = x[:rows]
    picked = lm_head.index_select(0, ids).view(rows, num_candidates, -1)
    return torch.bmm(picked, x.unsqueeze(-1)).squeeze(-1)


# --------------------------------------------------------------------------- selector (host lattice + walk)


def selector_lattice(cand_ids, unary, hproj, anchors, pred_table, succ_table):
    """``CandidateSelector.build_lattice`` (``_score_edges``) on host tensors, fp32.

    ``cand_ids`` / ``unary`` ``[W, E, K]``, ``hproj`` ``[W, E, r]`` (the hidden projection), ``anchors`` ``[W]``.
    Returns ``score[w, e, p, c] = unary[w, e, c] + <pred[w, e, p] row * hproj[w, e], succ[cand[w, e, c]] row>``
    where ``pred[w, 0, :] = anchor`` and ``pred[w, e, :] = cand[w, e - 1, :]``.
    """
    k = cand_ids.shape[-1]
    keys = succ_table[cand_ids].float()
    pred_ids = torch.cat([anchors[:, None, None].expand(-1, 1, k), cand_ids[:, :-1]], dim=1)
    preds = pred_table[pred_ids].float()
    return unary.float()[:, :, None] + torch.einsum("blpr,blcr->blpc", preds * hproj.float()[:, :, None], keys)


def greedy_walk(cand_ids, scores):
    """``CandidateSelector.sample_path`` for all-greedy rows: slot 0 takes ``argmax scores[:, 0, 0]``, then each
    slot follows ``argmax_c scores[:, e, p, c]`` from the previous slot's pick. Returns tokens ``[W, E]``."""
    idx = scores[:, 0, 0].argmax(dim=-1)
    maps = scores[:, 1:].argmax(dim=-1)  # [W, E - 1, K]
    path = [idx]
    for e in range(maps.shape[1]):
        idx = maps[:, e].gather(-1, idx[:, None])[:, 0]
        path.append(idx)
    path = torch.stack(path, dim=1)
    return cand_ids.gather(-1, path.unsqueeze(-1))[..., 0]


def top_chunks(chunk_max: torch.Tensor, k: int) -> torch.Tensor:
    """The ``k`` chunks per row holding the row's top ``k`` values (``[R, chunks]`` maxima -> ``[R, k]`` ids).

    Every element of the top ``k`` sits in a chunk whose maximum is at least the ``k``-th value, and at most ``k``
    chunks hold one, so the ``k`` largest chunk maxima cover them (ties at the ``k``-th value aside, which
    ``torch.topk`` breaks arbitrarily too)."""
    return torch.topk(chunk_max.float(), k, dim=-1, sorted=False).indices


# --------------------------------------------------------------------------- drafter


class SpyreDFlash2Drafter:
    """Block proposals of a DFlash2 checkpoint for ``batch`` requests; ``device`` "spyre" or "cpu".

    Per request: ``reset(batch, max_rows)``; ``append(features)`` the prompt's target taps (``[m, taps * H]`` host
    rows per request, each row the concatenated hidden states after the ``target_layer_ids`` layers); then per
    round ``propose(anchors, new_features)`` with the rows committed by the previous verify (accepted drafts and
    the anchor; at most ``block`` per request), which returns ``[W, block - 1]`` draft tokens. ``embed`` is the
    target's token table (host ``[V, H]``), ``lm_head`` the target head: host ``[V, H]`` (``device="cpu"``) or, on
    the card, the row-outermost ``[V_shard, H]`` rows plus the ``[H, Vpad]`` padded shard (``head_t``).
    """

    compile_backend = "inductor"  # tests swap in a counting wrapper

    def __init__(self, cfg: DFlash2Config, weights: dict, *, embed: torch.Tensor, lm_head: torch.Tensor,
                 head_t: Optional[torch.Tensor] = None, device="cpu", dtype=torch.float16, compile: bool = False,
                 block: Optional[int] = None, vocab_start: int = 0, vocab_valid: Optional[int] = None,
                 all_gather: Optional[Callable] = None, reduce: Optional[Callable] = None,
                 shard: Optional[tuple] = None, timing: bool = False, materialize=None,
                 res_scale: Optional[float] = None, mlp_shard: Optional[tuple] = None,
                 mlp_gather: Optional[Callable] = None, mlp_agree: Optional[Callable] = None,
                 mlp_reduce: Optional[Callable] = None):
        self.cfg, self.device, self.dtype = cfg, torch.device(device), dtype
        self.block = int(block or cfg.block)
        if self.block > cfg.block and cfg.conv_taps:
            raise ValueError("a block longer than the trained one changes the convolution layout")
        self.k = cfg.selector_top_k
        self._compile = compile
        rank, world = shard or (0, 1)
        if cfg.heads % world or cfg.kv_heads % world or cfg.inter % world:
            raise ValueError(f"heads / kv heads / intermediate must divide TP {world}")
        self.n_heads, self.n_kv = cfg.heads // world, cfg.kv_heads // world
        if res_scale is None:  # fp16 / DL16: 16 (residual max 1.3e5 -> 8e3); fp32: 1
            res_scale = float(os.environ.get("SPYRE_DFLASH_RES_SCALE", "16")) if dtype == torch.float16 else 1.0
        self.res_scale = float(res_scale)
        self.body = _Body(cfg, self.n_heads, self.n_kv, reduce if world > 1 else None, self.res_scale)
        # SPYRE_DFLASH_TP_MLP (mlp_shard = (rank, world), attention replicated): rank r keeps the r-th of the
        # split-K slices of the MLP (gate / up columns, down rows); the layer graph all-gathers the world fp16
        # partial down products and sums them in fp32 in rank order, i.e. exactly mm_split's arithmetic.
        m_rank, m_world = mlp_shard or (0, 1)
        if m_world > 1:
            if world > 1:
                raise ValueError("mlp_shard is for a replicated drafter (shard=None)")
            if cfg.inter % (m_world * STICK) or self.body.split_k != m_world:
                raise ValueError(f"TP_MLP needs SPYRE_DFLASH_SPLIT_K == world ({m_world}), got {self.body.split_k}")
            if mlp_gather is None and mlp_reduce is None:
                raise ValueError("mlp_shard needs mlp_reduce (all-reduce) or mlp_gather (all-gather)")
            self.body.mlp_gather, self.body.mlp_reduce, self.body.mlp_world = mlp_gather, mlp_reduce, m_world
        self._mlp_rank = m_rank
        self._mlp_agree = mlp_agree  # host all-ok of the ranks' self-test verdicts (lockstep CP-SAT retries)
        inv = 1.0 / self.res_scale
        dev, dt = self.device, dtype
        D = cfg.head_dim

        # SPYRE_DFLASH_FP8=1: the 5 layers' q/k/v/o/gate/up/down and fc as W8A8 fp8 (fp8_linear's card form); the
        # conv kernel projections (N = 320), the norms, the selector projection and the head stay fp16. Lossy for
        # the DRAFT only (draft tokens change, the target's tokens do not).
        self.fp8 = os.environ.get("SPYRE_DFLASH_FP8", "0") == "1"
        # SPYRE_DFLASH_FP8_PARTS (comma list of attn, mlp, fc; default "mlp,fc"): which drafter linears go fp8. fp8
        # q/k/v/o in the fused layer graph hits a torch-spyre layout assert (propagate_layouts
        # _is_supported_pointwise_layout; cc_fp8_prof 2026-11-27, reproduced card-free by tests/lower_block.py: "attn"
        # alone fails, "mlp,fc" lowers); gate/up/down + fc carry ~85% of the drafter's bytes
        self.fp8_parts = frozenset(p.strip() for p in os.environ.get("SPYRE_DFLASH_FP8_PARTS", "mlp,fc").split(",")
                                   if p.strip()) if self.fp8 else frozenset()
        # SPYRE_DFLASH_SELFTEST_HOST=1 (CPU tests only): take the card's compile -> self-test path on the host
        self._selftest_host = os.environ.get("SPYRE_DFLASH_SELFTEST_HOST", "0") == "1"
        keep_host = ((m_world > 1 or self.fp8) and (dev.type == "spyre" or self._selftest_host)
                     and os.environ.get("SPYRE_GRAPH_SELFTEST", "1") == "1")  # the TP_MLP self-test reference

        def rows(w, part, size):
            return w[part * size : (part + 1) * size]

        hq, hk, inter = self.n_heads * D, self.n_kv * D, cfg.inter // world
        m_part, m_inter = (m_rank, cfg.inter // m_world) if m_world > 1 else (rank, inter)

        def place(target):
            on_card = dev.type == "spyre"  # host-weight copies of a card drafter keep the card's fp8 choices
            def put(t):
                t = t.to(dt).contiguous()
                return t if target is None else t.to(target)

            def kn(w):  # [N, K] torch Linear weight -> [K, N]
                return put(w.t())

            def kq(w, part):  # a big linear: fp8 under SPYRE_DFLASH_FP8 for its part (whole fp8 sticks), else kn
                w_kn = w.t()
                if part in self.fp8_parts and fp8_aligned(w_kn, on_card):
                    return Fp8W(w_kn.to(dt).float(), "cpu" if target is None else target)
                return put(w_kn)

            def down_w(w_kn):  # [I_part, H]: one weight, or SPYRE_DFLASH_SPLIT_K fp8 slices (mm_split's list form)
                if not ("mlp" in self.fp8_parts and fp8_aligned(w_kn, on_card)):
                    return put(w_kn)
                p = self.body.split_k if m_world == 1 else 1
                if p > 1 and fp8_aligned(w_kn[: w_kn.shape[0] // p], on_card) and w_kn.shape[0] % p == 0:
                    c = w_kn.shape[0] // p
                    return [Fp8W(w_kn[j * c : (j + 1) * c].to(dt).float(), "cpu" if target is None else target)
                            for j in range(p)]
                return Fp8W(w_kn.to(dt).float(), "cpu" if target is None else target)

            layers = []
            for idx, L in enumerate(weights["layers"]):
                if L is None or (materialize is not None and idx not in materialize):
                    layers.append(None)  # not placed (single-layer probes)
                    continue
                P = dict(ln_in=put(L["ln_in"]), ln_post=put(L["ln_post"]), q_norm=put(L["q_norm"]),
                         k_norm=put(L["k_norm"]),
                         q=kq(rows(L["q"], rank, hq), "attn"), k=kq(rows(L["k"], rank, hk), "attn"),
                         v=kq(rows(L["v"], rank, hk), "attn"),
                         o=kq(L["o"][:, rank * hq : (rank + 1) * hq] * inv, "attn"),
                         gate=kq(rows(L["gate"], m_part, m_inter), "mlp"),
                         up=kq(rows(L["up"], m_part, m_inter) * inv, "mlp"),
                         down=down_w(L["down"][:, m_part * m_inter : (m_part + 1) * m_inter].t()))
                for side in ("attention_conv", "mlp_conv"):
                    if side in L:
                        base, proj = L[side]["base"], L[side]["proj"]
                        taps = base.shape[1]
                        G = proj.shape[0] // (2 * taps)
                        # kernel_projection rows: [side, tap, group] (DFlashGroupedConv.prepare's reshape).
                        P[side] = dict(
                            base=[[put(base[s, t]) for t in range(taps)] for s in range(2)],
                            proj=[[kn(proj[(s * taps + t) * G : (s * taps + t + 1) * G]) for t in range(taps)]
                                  for s in range(2)],
                        )
                layers.append(P)
            Hh = cfg.hidden
            fc = [kq(weights["fc"][:, j * Hh : (j + 1) * Hh], "fc") for j in range(cfg.taps)]
            return dict(layers=layers, fc=fc, hidden_norm=put(weights["hidden_norm"]), norm=put(weights["norm"]))

        placed = place(dev)
        self.layers, self.fc = placed["layers"], placed["fc"]
        self.hidden_norm, self.norm = placed["hidden_norm"], placed["norm"]
        self._host_weights = place(None) if keep_host else None

        def put(t):
            return t.to(dt).contiguous().to(dev)

        def kn(w):
            return put(w.t())

        H = cfg.hidden
        sel = weights.get("selector")  # None: a selector-free DFlash backbone (xpress_spyre's XPress drafter)
        if sel is not None:
            self.pred_table, self.succ_table = sel["pred"].float(), sel["succ"].float()  # host: looked up by id
            self.sel_proj = kn(sel["proj"])  # [H, r] on the device, in the head graph
        else:
            self.pred_table = self.succ_table = self.sel_proj = None
        if cfg.conv_taps:
            G = H // cfg.conv_group
            self.expand = put(torch.repeat_interleave(torch.eye(G), cfg.conv_group, dim=1))  # [G, H] 0/1
        else:
            self.expand = None
        self.embed = embed  # host [V, H] (the target's table), or None when the caller passes ``embeds``
        self.mask_row = None if embed is None else embed[cfg.mask_token_id].to(torch.float32)
        self.lm_head = lm_head  # [V_shard, H]: host matrix or row-outermost card rows
        if head_t is None and self.device.type == "spyre":
            raise ValueError("on the card pass head_t, the [H, Vpad] padded head shard (DeviceLMHead's)")
        self.head_t = head_t
        self.vocab_start = int(vocab_start)
        self.vocab_valid = int(vocab_valid if vocab_valid is not None else lm_head.shape[0])
        self.all_gather = all_gather
        self._inv_freq = 1.0 / (cfg.rope_theta ** (torch.arange(0, D, 2, dtype=torch.float32) / D))
        self._fns: Dict[tuple, Callable] = {}
        self.capacity = 0
        self.timing = [] if timing else None
        # SPYRE_DFLASH_SYNC_TIMING=1 (diagnostic; adds device syncs): the honest split of the draft step. Without it
        # the async forward's device time lands in ``draft_candidates_ms`` (the head's D2H is the first sync).
        self.timing_detail = {} if (timing and os.environ.get("SPYRE_DFLASH_SYNC_TIMING") == "1") else None

    # -- small host-built inputs ------------------------------------------------------------------------------

    def _device_sync(self, t: Optional[torch.Tensor] = None):
        """Wait for the card's queue: a D2H (in order behind every launched graph) of ``t`` or a 64-element probe.
        ``torch.spyre.synchronize`` does not wait for the graphs here (the head probe timed a 650 MB matmul at
        0.074 ms 'device'), so a real read-back is the only honest fence."""
        if self.device.type != "spyre":
            return
        from sglang_spyre_backend.custom_ops.utils import convert

        if t is None:
            if getattr(self, "_fence", None) is None:
                self._fence = torch.zeros(STICK, dtype=self.dtype).to(self.device)
            t = self._fence
        convert(t, device="cpu")

    def _rot(self, positions):
        """``[T]`` positions -> ``[T, 2, 2, D/2]`` neox rotations (sglang's fp32 ``cos_sin_cache`` values)."""
        f = positions.to(torch.float32)[:, None] * self._inv_freq[None]
        c, s = f.cos(), f.sin()
        rot = torch.stack([torch.stack([c, -s], 1), torch.stack([s, c], 1)], 1)
        return rot.to(self.dtype).to(self.device)

    def _shift(self, w, B):
        """0/1 ``[taps][N, N]`` row shifts inside each block of ``B`` rows (tap 0 unused)."""
        n = w * B
        mats = [None]
        for tap in range(1, max(self.cfg.conv_taps, 1)):
            s = torch.zeros(n, n)
            for r in range(n):
                if r % B >= tap:
                    s[r, r - tap] = 1.0
            mats.append(s.to(self.dtype).to(self.device))
        return mats

    def _fill(self):
        return torch.finfo(torch.float16).min / 2  # finite (Spyre); exp underflows to 0

    # -- graphs ----------------------------------------------------------------------------------------------

    def _fn(self, kind, i):
        key = (kind, i, self.capacity, self.batch)
        fn = self._fns.get(key)
        if fn is not None:
            return fn
        name = f"dflash2_{kind}{i}_c{self.capacity}_w{self.batch}"
        fn = _own_code(self._body_fn(kind, i, self.layers[i], self.fc, self.hidden_norm, self.norm), name)
        if self._compile:
            host = self._host_weights
            if kind == "block" and host is not None and (self.device.type == "spyre" or self._selftest_host):
                # TP_MLP layer graphs (new card graphs, an in-graph all-gather): spyre_selftest's compile ->
                # self-test vs the same body run eagerly on the host (host weights, host gather) -> next CP-SAT
                # seed on a mismatch (torch-spyre lowers some layout plans wrongly; stf LEARNINGS 2026-11-25).
                from sglang_spyre_backend import spyre_selftest

                ref = self._body_fn(kind, i, host["layers"][i], host["fc"], host["hidden_norm"], host["norm"])
                raw, backend = fn, self.compile_backend

                def make(seed, fx=False, *, _raw=raw, _name=name):
                    # spyre_selftest calls make_compiled(seed, fx): ``fx`` = this seed may use the persistent
                    # FX/Inductor cache (the seed map's verified seed, first try); retries compile fresh.
                    f = _raw if seed is None else _own_code(_raw, f"{_name}_s{seed}")
                    opts = None if self.compile_backend != "inductor" else {"fx_graph_cache": bool(fx)}
                    return torch.compile(f, backend=backend, fullgraph=True, dynamic=False, options=opts)

                fn = spyre_selftest.compile_verified(ref, "dflash2:" + name, make, agree=self._mlp_agree)
            else:
                fn = torch.compile(fn, backend=self.compile_backend, fullgraph=True, dynamic=False)
        self._fns[key] = fn
        return fn

    def _body_fn(self, kind, i, L, fc, hn, norm):
        body, last, w = self.body, i == len(self.layers) - 1, self.batch
        if kind == "block":

            def fn(h, res, feats, ctx, rot_ctx, rot_blk, mask, keys, values, c_idx, b_idx, shift, expand):
                if i == 0:
                    ctx = body.project(feats, fc, hn)
                m, res = body.layer(h, res, ctx, L, rot_ctx, rot_blk, mask, keys, values, c_idx, b_idx, shift,
                                    expand, w)
                if last:  # [W * B, H]: the head graphs take whole 2-D rows (no eager view of a card buffer)
                    out = _rms(m + res, norm, body.res_eps, body.res_pre)
                    return out.reshape(out.shape[1], out.shape[2]), ctx
                return m, res, ctx

        else:

            def fn(feats, ctx, rot, keys, values, c_idx):
                if i == 0:
                    ctx = body.project(feats, fc, hn)
                kc, vc = body.context_kv(ctx, L, rot, w)
                keys.index_copy_(2, c_idx, kc)
                values.index_copy_(2, c_idx, vc)
                return ctx

        return fn

    def _head_fns(self):
        fns = self._fns.get(("head",))
        if fns is None:
            valid = self.vocab_valid

            def stats(x, head_t, proj):
                return chunk_argmax_stats(x @ head_t, valid), x @ proj

            def rescore(x, lm_head, ids, rows: int, num: int):
                return candidate_rescore_graph(x, lm_head, ids, rows, num)

            stats, rescore = _own_code(stats, "dflash2_head_stats"), _own_code(rescore, "dflash2_head_rescore")
            if self._compile:
                stats = torch.compile(stats, backend=self.compile_backend, fullgraph=True, dynamic=False)
                rescore = torch.compile(rescore, backend=self.compile_backend, fullgraph=True, dynamic=False)
            fns = self._fns[("head",)] = (stats, rescore)
        return fns

    # -- request state ---------------------------------------------------------------------------------------

    def _mlp_slots(self, batch: int):
        """TP_MLP all-reduce slots: the one-hot ``[world, n, H]`` block (1 in slot ``rank``) per device the layer
        body runs on (the card graphs, and the host self-test reference), made once on the host (no in-graph
        constant creation)."""
        body = self.body
        if body.mlp_reduce is None:
            return
        n, H = batch * self.block, self.cfg.hidden
        slot = torch.zeros(body.mlp_world, n, H, dtype=self.dtype)
        slot[self._mlp_rank] = 1
        body.mlp_slot[(self.device.type, n)] = slot.contiguous().to(self.device)
        if self.device.type != "cpu":
            body.mlp_slot[("cpu", n)] = slot

    def reset(self, batch: int, max_rows: int):
        """Caches for ``batch`` requests of up to ``max_rows`` context slots (holes included) plus one block."""
        cap = -(-(max_rows + self.block) // STICK) * STICK
        if cap != self.capacity or batch != getattr(self, "batch", None):
            self.capacity, self.batch = cap, int(batch)
            self._mlp_slots(int(batch))
            shape = (batch, self.n_kv, cap + STICK, self.cfg.head_dim)
            self.keys = [None if L is None else self._cache(shape) for L in self.layers]
            self.values = [None if L is None else self._cache(shape) for L in self.layers]
            self.block_index = torch.arange(cap, cap + self.block).to(self.device)
            self._shifts = self._shift(batch, self.block) if self.cfg.conv_taps else None
            if self.head_t is None:  # host: the [H, V] head padded to whole 64-column chunks (masked by valid)
                v = self.lm_head.shape[0]
                ht = torch.zeros(self.lm_head.shape[1], -(-v // CHUNK) * CHUNK, dtype=self.lm_head.dtype)
                ht[:, :v] = self.lm_head.t()
                self.head_t = ht.to(self.device)
        self.cursor = 0  # shared next free context slot
        self.n = [0] * batch  # committed context rows per request (= next anchor position)
        self.slot_pos = torch.full((batch, self.capacity), -1, dtype=torch.long)
        self.last_row = [None] * batch

    def _cache(self, shape, init: Optional[torch.Tensor] = None):
        """A zeroed (or ``init``-valued, host tensor) ``[W, n_kv, rows, D]`` cache; on the card cache position first."""
        if self.device.type == "spyre":
            return _cache_position_first(shape, self.dtype, self.device, init)
        if init is not None:
            return init.to(self.dtype).to(self.device).contiguous()
        return torch.zeros(shape, dtype=self.dtype, device=self.device)

    def _write(self, rows_per_request, width):
        """Muse ``MuseBatchedDFlashDrafter._write``: ``width`` shared slots from the cursor; request ``w``'s
        ``m_w`` rows fill its first ``m_w`` slots, the rest repeat its last row and stay masked (holes).
        Returns host ``[W, width, taps * H]`` features, ``[W, width]`` positions and the first slot."""
        start = self.cursor
        if start + width > self.capacity:
            raise RuntimeError("DFlash draft context cache full")
        counts = [0 if r is None else int(r.shape[0]) for r in rows_per_request]
        if max(counts) > width:
            raise ValueError(f"at most {width} new context rows per request")
        hidden = next((r.shape[-1] for r in rows_per_request if r is not None and r.shape[0]), None)
        if hidden is None:
            hidden = next(r.shape[-1] for r in self.last_row if r is not None)
        feats = torch.empty(self.batch, width, hidden)
        for w, rows in enumerate(rows_per_request):
            m = counts[w]
            if m:
                rows = rows.reshape(m, hidden).float()
                feats[w, :m] = rows
                self.last_row[w] = rows[-1:]
            elif self.last_row[w] is None:
                raise RuntimeError("draft before any context row")
            feats[w, m:] = self.last_row[w]  # rms(0) is 0/0: pad with a real row; the slot stays masked
        n = torch.tensor(self.n)
        c = torch.tensor(counts)
        steps = torch.arange(width)
        pos = n[:, None] + steps[None]
        span = self.slot_pos[:, start : start + width]
        span.copy_(torch.where(steps[None] < c[:, None], pos, -1))
        self.n = (n + c).tolist()
        self.cursor = start + max(counts)
        self._last_start = start
        return feats, pos

    def _split(self, feats):
        """``[W, m, taps * H]`` host rows -> per-tap ``[1, W * m, H]`` device tensors."""
        H = self.cfg.hidden
        w, m, _ = feats.shape
        return [feats[..., j * H : (j + 1) * H].reshape(1, w * m, H).to(self.dtype).contiguous().to(self.device)
                for j in range(self.cfg.taps)]

    def _mask(self):
        """Additive ``[W, 1, B, capacity + 64]`` mask: committed rows inside the window, plus the whole block."""
        cap, B = self.capacity, self.block
        cols = cap + STICK
        n = torch.tensor(self.n)[:, None, None]
        q = n + torch.arange(B)[None, :, None]
        pos = torch.full((self.batch, cols), -1, dtype=torch.long)
        pos[:, :cap] = self.slot_pos
        p = pos[:, None, :]
        ok = ((p >= 0) & (p < n)).expand(-1, B, -1)
        if self.cfg.window is not None:
            ok = ok & ((q - p) < self.cfg.window)  # sglang window_left = sliding_window - 1
        col = torch.arange(cols)[None, None, :]
        ok = ok | ((col >= cap) & (col < cap + B))
        mask = torch.zeros(self.batch, 1, B, cols, dtype=torch.float32)
        return mask.masked_fill(~ok[:, None], self._fill()).to(self.dtype).to(self.device)

    @torch.no_grad()
    def append(self, features: Sequence[Optional[torch.Tensor]], chunk: int = STICK):
        """Write each request's prompt context rows (``features[w]``: host ``[m_w, taps * H]``)."""
        longest = max(int(f.shape[0]) for f in features if f is not None)
        for s in range(0, longest, chunk):
            parts = [None if f is None or s >= f.shape[0] else f[s : s + chunk] for f in features]
            feats, pos = self._write(parts, chunk)
            c_idx = torch.arange(self._last_start, self._last_start + chunk).to(self.device)
            rot = self._rot(pos.reshape(-1))
            split, ctx = self._split(feats), None
            for i in range(len(self.layers)):
                ctx = self._fn("append", i)(split, ctx, rot, self.keys[i], self.values[i], c_idx)

    @torch.no_grad()
    def forward_block(self, anchors: Sequence[int], new_features: Sequence[Optional[torch.Tensor]], embeds=None):
        """One block forward: commit ``new_features`` (written in the layer graphs) and return the final-norm hidden
        rows ``[W * B, H]`` on the device. ``embeds`` (``[W * B, H]``, any device): the block's input embeddings
        as the serving worker already looked them up (the target's embedding of [anchor, mask, ...]); else the
        host table ``embed`` is used."""
        B, W = self.block, self.batch
        feats, ctx_pos = self._write(new_features, B)
        c_idx = torch.arange(self._last_start, self._last_start + B).to(self.device)
        rot_ctx = self._rot(ctx_pos.reshape(-1))
        n = torch.tensor(self.n)
        rot_blk = self._rot((n[:, None] + torch.arange(B)[None]).reshape(-1))
        if embeds is not None:
            emb = embeds.reshape(1, W * B, -1).to("cpu").float()
        else:
            emb = self.mask_row.expand(W, B, -1).clone()
            emb[:, 0] = self.embed[torch.tensor([int(a) for a in anchors])].float()
        h = (emb.reshape(1, W * B, -1) * (1.0 / self.res_scale)).to(self.dtype).contiguous().to(self.device)
        mask, split = self._mask(), self._split(feats)
        res = ctx = None
        shift = self._shifts
        for i in range(len(self.layers)):
            out = self._fn("block", i)(h, res, split, ctx, rot_ctx, rot_blk, mask, self.keys[i], self.values[i],
                                       c_idx, self.block_index, shift, self.expand)
            if i == len(self.layers) - 1:
                h, ctx = out
            else:
                h, res, ctx = out
        return h

    def _topk_consts(self):
        """``stf_resident.topk_local``'s per-shard constants for the ``[H, Vp]`` head (graph inputs, on the device)."""
        c = self._fns.get(("topk_consts",))
        if c is None:
            from sglang_spyre_backend import stf_resident as S

            vp, dt = int(self.head_t.shape[1]), self.dtype
            if vp % CHUNK:
                raise ValueError(f"head columns {vp} are not whole 64-column chunks")
            nc = vp // CHUNK
            unit = torch.eye(STICK, dtype=dt)
            kmask = torch.zeros(1, STICK, dtype=dt)
            kmask[0, : self.k] = 1
            c = self._fns[("topk_consts",)] = tuple(t.to(self.device) for t in (
                (torch.arange(vp) < self.vocab_valid).to(dt).reshape(1, nc, CHUNK),  # keep3
                torch.full((1, 1, STICK), S.NEG, dtype=dt),  # neg3
                torch.arange(nc, dtype=dt).reshape(1, nc, 1),  # iota_c3
                torch.arange(STICK, dtype=dt).reshape(1, 1, STICK),  # off3
                torch.arange(STICK, dtype=dt).reshape(1, STICK),  # iota64
                kmask, unit))
        return c

    def _topk_fn(self):
        fn = self._fns.get(("topk",))
        if fn is None:
            from sglang_spyre_backend import stf_resident as S

            k = self.k

            def head_topk(x, head_t, proj, keep3, neg3, iota_c3, off3, iota64, kmask, unit):
                return S.topk_local(x @ head_t, keep3, neg3, iota_c3, off3, iota64, kmask, unit, k), x @ proj

            fn = _own_code(head_topk, "dflash2_head_topk")
            if self._compile:
                fn = torch.compile(fn, backend=self.compile_backend, fullgraph=True, dynamic=False)
            self._fns[("topk",)] = fn
        return fn

    head_mode = os.environ.get("SPYRE_DFLASH_HEAD", "logits")  # "logits" (default) | "topk"

    def _logits_fn(self):
        fn = self._fns.get(("logits",))
        if fn is None:
            def head_logits(x, head_t, proj):
                return x @ head_t, x @ proj  # DeviceLMHead's own matmul form (card-proven), plus the projection

            fn = _own_code(head_logits, "dflash2_head_logits")
            if self._compile:
                fn = torch.compile(fn, backend=self.compile_backend, fullgraph=True, dynamic=False)
            self._fns[("logits",)] = fn
        return fn

    _after_head_d2h = None  # dflash_forest's commit shadow hook (None: nothing to launch)

    def _head_d2h_done(self):
        cb = self._after_head_d2h
        if cb is not None:
            cb()

    def candidates(self, hidden):
        """Top-``k`` ``(ids [R, k] global, logits [R, k] fp32)`` of the target head per row, plus the selector's
        hidden projection ``[R, r]`` fp32, from ONE head graph: ``x @ head_t`` and resident_architect's exact
        on-card top-k (``stf_resident.topk_local``: k masked lane-argmax passes, chunk axis off the stick, no
        topk / gather / index_select / argmax; lowers card-free at the TP4 shard 63488 x k 16). The rows' top-k
        (value, chunk, offset) and the projection are the only D2H; ties go to the lowest column."""
        from sglang_spyre_backend.custom_ops.utils import convert

        x = hidden
        R, k = x.shape[0], self.k
        ids_out, val_out, proj_out = [], [], []
        rf, det = torch.profiler.record_function, self.timing_detail
        if self.head_mode == "logits":
            # SPYRE_DFLASH_HEAD=logits: the shard's logits [R, Vs_pad] (fp16, ~1 MB at R = 8) to the host, exact
            # host top-k. Only matmuls on the card (the target head's proven form); one D2H of a small row block.
            ta = time.perf_counter()
            with rf("dflash.head_graph"):
                logits, proj = self._logits_fn()(x, self.head_t, self.sel_proj)
            if det is not None:
                det["head_launch_ms"] = 1e3 * (time.perf_counter() - ta)
                self._device_sync(proj)
                det["head_device_ms"] = 1e3 * (time.perf_counter() - ta)
            tb = time.perf_counter()
            with rf("dflash.head_d2h"):
                logits = convert(logits, device="cpu").float()[:, : self.vocab_valid]
                proj_h = convert(proj, device="cpu").float()
            self._head_d2h_done()  # every D2H of the head is done: the forest may launch its held commits
            tc = time.perf_counter()
            with rf("dflash.host_topk"):
                vals, ids = torch.topk(logits, k, dim=-1)
            # the rows' full-vocab partition (this shard's), for the lattice acceptance predictor's lse input
            self._lse = torch.logsumexp(logits, dim=-1) if os.environ.get("SPYRE_DFLASH_LSE", "0") == "1" else None
            if det is not None:
                det["d2h_ms"], det["topk_ms"] = 1e3 * (tc - tb), 1e3 * (time.perf_counter() - tc)
            ids_out, val_out, proj_out = [ids + self.vocab_start], [vals], [proj_h]
        fn = consts = None
        if self.head_mode == "topk":
            fn, consts = self._topk_fn(), self._topk_consts()
        for s in range(0, R if fn is not None else 0, STATS_ROWS):
            part = x[s : s + STATS_ROWS] if R > STATS_ROWS else x
            top, proj = fn(part, self.head_t, self.sel_proj, *consts)
            top = convert(top, device="cpu").float()  # [3, rows, 64]: values, chunks, offsets
            vals = top[0, :, :k]
            ids = (top[1, :, :k] * CHUNK + top[2, :, :k]).round().long() + self.vocab_start
            ids_out.append(ids)
            val_out.append(vals)
            proj_out.append(convert(proj, device="cpu").float())
        if fn is not None:
            self._head_d2h_done()
        ids, vals, proj = torch.cat(ids_out), torch.cat(val_out), torch.cat(proj_out)
        if self.all_gather is not None:  # TP: merge the ranks' top-k (merge_candidates_packed's packing)
            tg = time.perf_counter()
            with rf("dflash.cand_all_gather"):
                packed = self.all_gather(torch.cat([vals, ids.to(torch.float32)], dim=-1))
            if det is not None:
                det["gather_ms"] = 1e3 * (time.perf_counter() - tg)
            tp = packed.shape[-1] // (2 * k)
            packed = packed.view(R, tp, 2, k)
            all_v, all_i = packed[:, :, 0].reshape(R, tp * k), packed[:, :, 1].reshape(R, tp * k).long()
            vals, pick = torch.topk(all_v, k, dim=-1)
            ids = all_i.gather(1, pick)
            if self._lse is not None:  # the global partition: logsumexp over the ranks' shard partitions
                self._lse = torch.logsumexp(self.all_gather(self._lse[:, None].contiguous()), dim=-1)
        return ids, vals, proj

    @torch.no_grad()
    def propose(self, anchors: Sequence[int], new_features: Sequence[Optional[torch.Tensor]], embeds=None):
        """``[W, block - 1]`` draft tokens (the selector's greedy path), from one block forward."""
        t0 = time.perf_counter()
        det = self.timing_detail
        if det is not None:
            det.clear()
            self._device_sync()  # the previous verify's tail, so the forward's device time is its own
            det["pre_sync_ms"] = 1e3 * (time.perf_counter() - t0)
            t0 = time.perf_counter()
        with torch.profiler.record_function("dflash.forward_block"):
            h = self.forward_block(anchors, new_features, embeds)
        if det is not None:
            det["forward_launch_ms"] = 1e3 * (time.perf_counter() - t0)
            self._device_sync(h)
        t1 = time.perf_counter()
        W, B = self.batch, self.block
        ids, vals, proj = self.candidates(h)
        t2 = time.perf_counter()
        E = B - 1
        ids, vals, proj = (t.view(W, B, -1)[:, 1:] for t in (ids, vals, proj))
        scores = selector_lattice(ids, vals, proj, torch.tensor([int(a) for a in anchors]),
                                  self.pred_table, self.succ_table)
        tokens = greedy_walk(ids, scores)
        if self.timing is not None:
            self.timing.append((1e3 * (t1 - t0), 1e3 * (t2 - t1), 1e3 * (time.perf_counter() - t2)))
        self.last = dict(ids=ids, unary=vals, proj=proj, scores=scores)
        lse = getattr(self, "_lse", None)
        if lse is not None:  # SPYRE_DFLASH_LSE=1: [W, E] full-vocab logsumexp of the draft rows
            self.last["lse"] = lse.view(W, B)[:, 1:]
        assert tokens.shape == (W, E)
        return tokens


def _cache_position_first(shape, dtype, device, init=None):
    """hf_common ``allocate_kv_cache_tensor``'s Spyre layout (cache position outermost on the device)."""
    from torch_spyre._C import SpyreTensorLayout, get_device_dtype  # type: ignore[import-not-found]

    b, nkv, L, hd = shape
    eps = SpyreTensorLayout(list(shape), dtype).elems_per_stick()
    sticks = (hd + eps - 1) // eps
    from sglang_spyre_backend.ops.layout import device_layout

    stl = device_layout([L, nkv, sticks, b, eps], [hd, L * hd, eps, nkv * L * hd, 1], get_device_dtype(dtype),
                        {(0,): L, (1,): nkv, (3,): b, (2, 4): hd})
    if init is not None:
        return init.to(device, dtype=dtype, device_layout=stl)  # Tensor.to takes the layout (custom_ops.convert)
    cache = torch.empty(shape, device=device, device_layout=stl, dtype=dtype)
    cache.zero_()
    return cache


# --------------------------------------------------------------------------- round bookkeeping (dflash_utils port)


def correct_drafts_and_bonus(candidates: torch.Tensor, target_predict: torch.Tensor):
    """``dflash_utils.compute_dflash_correct_drafts_and_bonus`` (its torch branch): accept while
    ``candidates[:, 1:] == target_predict[:, :-1]``; bonus = ``target_predict[:, accept]``."""
    bs = candidates.shape[0]
    matches = candidates[:, 1:] == target_predict[:, :-1]
    accept = matches.to(torch.int32).cumprod(dim=1).sum(dim=1)
    bonus = target_predict[torch.arange(bs), accept]
    return accept.to(torch.int32), bonus.to(torch.int64)


def commit_accept(candidates: torch.Tensor, accept: torch.Tensor, bonus: torch.Tensor):
    """``dflash_worker_v2._commit_accept``: drafted tokens shifted left, the bonus at the accept boundary; returns
    ``(out_tokens [bs, B], commit_lens = accept + 1)``."""
    out = torch.empty_like(candidates, dtype=torch.int64)
    out[:, :-1].copy_(candidates[:, 1:])
    out[:, -1].fill_(0)
    out.scatter_(1, accept.to(torch.int64)[:, None], bonus[:, None])
    return out, accept.to(torch.int32) + 1
