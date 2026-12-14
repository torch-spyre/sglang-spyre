"""Opt-in W8A8 fp8 linears on Spyre (``SPYRE_FP8=1``, default off). Lossy.

Ports the fp8 form already proven on the card, not a new kernel:

- hf-adapters ``perf/gemma4-batched-spec`` ``_gemma4_fp8.py``: Gemma 4 W8A8 linears, the LM head and
  the flat expert bank, measured on Spyre at TP1/TP2, B1 and B8 (45.35 TPS TP1, 54.4 agg TP2 B8);
- spyre-inference ``custom_ops/fp8_linear_kernel.py`` (``SpyreFp8LinearKernel``): the same ops
  (``qfp8ch`` activations, a DMA'd ``QFP8WT`` ``[K, N]`` weight, ``spyre.scaled_mm``) with a
  per-channel ``[N]`` weight scale and a dynamic per-token activation scale.

Per linear, inside the caller's compiled region (no extra graph)::

    xs  = max(amax|x| / ACT_MAX, 1e-4) per row        (fp16, [R, 1])
    xq  = spyre::quantize_fp8_with_scale(x, xs)       (qfp8ch)
    raw = spyre::scaled_mm(xq, Wq [K, N])             (fp16 out, fp8 x fp8 products)
    y   = raw * xs * ws                               (ws: fp16 [N], per output column)

Constraints carried over from the Gemma work, each forced by Spyre:

- ``scaled_mm`` is only correct when ``N`` and ``K`` are multiples of 128 (one fp8 stick). Other
  widths stay fp16 (logged at install). Every Qwen3.8-27B TP4 shard qualifies except GDN
  ``in_proj_ba``, which is ~0.25 MB and stays fp16.
- The weight is ``[K, N]`` (``x @ W``, 136-145 GB/s vs ~40 for ``F.linear``), rounded to e4m3 on
  the host and DMA'd once with ``_dma_to_spyre_fp8_kernel`` (QFP8WT, checked as spyre-inference
  ``_require_qfp8wt`` does). It REPLACES the fp16 weight (resident extras cost 2.3x on decode).
- Scales are tensors, never python floats (a float is baked into each layer's graph and every
  layer misses the cache).
- Code ranges: activations ``ACT_MAX=16`` (Gemma's), weights ``W_MAX=4`` (Gemma used 64). The raw
  fp8 x fp8 sum is an fp16 output, so ``ACT_MAX * W_MAX`` must keep it far below 65504. Measured on
  real Qwen3.8-27B activations (tests/fp8_real_model_study.py, CPU): with 16 x 64 the raw sum
  reaches 90445 (attention qkv) and 83047 (GDN in_proj_qkvz), i.e. it OVERFLOWS (inf). With 16 x 4
  the worst raw sum is ~5650, 11.6x headroom. e4m3 is floating point, so the smaller weight range
  costs no relative precision above the subnormals (|w| < column amax / 256 here, which carry
  < 1e-3 of a column's magnitude). spyre-inference's 448 x 448 range overflows by far more.
- A short row block (< 8 rows: decode) is padded to 8 rows (torch-spyre#4032, as
  ``SpyrePaddedRowsLinearMethod``; Gemma needed >= 2 rows so Inductor does not inline the
  reshape into the quantize chain). The epilogue reads ``raw[:rows]``, so the output is a fresh
  pointwise result, never a view of the padded buffer.
- Row-parallel shards (o / down / GDN out) are rescaled to fp16 units on their rank before the
  all-reduce: each rank has its own activation scales, so no scale is shared.

On the host (card-free tests) the same math is emulated: the activation scale and the codes in
fp16 as the card computes them, exact fp8 x fp8 products summed in fp32, the raw sum rounded to
fp16 (an overflow shows up as inf), the epilogue in fp16.
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass

import torch
import torch.nn.functional as F

logger = logging.getLogger(__name__)

FP8 = torch.float8_e4m3fn
FP8_MAX = 448.0
FP8_STICK = 128
PAD_ROWS = 8
# torch-spyre's own fp8 tests (and the Gemma port) use this per-token scale floor.
SCALE_EPS = 1e-4
PARTS = ("attn", "gdn", "mlp", "lm_head")
# The LM head stays fp16 unless SPYRE_FP8_PARTS names it: an fp8 head lost acceptance (Muse: -0.58 AL for an fp8
# drafter head; Qwen3.8 CPU proxy: 14/17 token-exact prompts with it vs 16/17 without), and the DFlash2 selector's
# exact rescore reads the target's fp16 head rows (dflash_worker refuses an fp8 head).
DEFAULT_PARTS = ("attn", "gdn", "mlp")
# Module-name suffixes of the target linears, by part.
_SUFFIXES = {
    # SGLang's Qwen3.5 full-attention decoder layer owns qkv_proj / o_proj directly (no self_attn).
    "attn": (".qkv_proj", ".o_proj"),
    "gdn": ("linear_attn.in_proj_qkvz", "linear_attn.out_proj"),
    "mlp": ("mlp.gate_up_proj", "mlp.down_proj"),
}
_DRAFT_SUFFIXES = ("self_attn.qkv_proj", "self_attn.o_proj", "mlp.gate_up_proj", "mlp.down_proj", ".fc")


def enabled() -> bool:
    return os.getenv("SPYRE_FP8", "0") == "1"


def draft_enabled() -> bool:
    return enabled() and os.getenv("SPYRE_FP8_DRAFT", "0") == "1"


def act_max() -> float:
    return float(os.getenv("SPYRE_FP8_ACT_MAX", "16"))


def w_max() -> float:
    # 4, not Gemma's 64: see the module docstring (real Qwen3.8 activations overflow the fp16 raw sum at 64).
    return float(os.getenv("SPYRE_FP8_W_MAX", "4"))


def parts(raw: str | None = None) -> tuple[str, ...]:
    """Parts named by ``SPYRE_FP8_PARTS`` (comma list of :data:`PARTS`, default :data:`DEFAULT_PARTS`: no head)."""
    if raw is None:
        raw = os.getenv("SPYRE_FP8_PARTS", ",".join(DEFAULT_PARTS))
    out = tuple(p.strip() for p in raw.split(",") if p.strip())
    unknown = sorted(set(out) - set(PARTS))
    if unknown:
        raise ValueError(f"SPYRE_FP8_PARTS: unknown parts {unknown}; use {PARTS}")
    return out


def layers(raw: str | None = None) -> frozenset[int] | None:
    """``SPYRE_FP8_LAYERS``: comma list of decoder layer ids to convert (the card ladder's one-layer rungs);
    unset = every layer. The LM head follows ``SPYRE_FP8_PARTS`` only."""
    if raw is None:
        raw = os.getenv("SPYRE_FP8_LAYERS", "")
    ids = [v.strip() for v in raw.split(",") if v.strip()]
    return frozenset(int(v) for v in ids) if ids else None


def layer_id(name: str) -> int | None:
    parts_ = name.split(".")
    for i, p in enumerate(parts_[:-1]):
        if p == "layers" and parts_[i + 1].isdigit():
            return int(parts_[i + 1])
    return None


def part_of(name: str, is_draft: bool = False) -> str | None:
    """The fp8 part a module name belongs to, or None (stays fp16)."""
    if is_draft:
        return "draft" if name.endswith(_DRAFT_SUFFIXES) else None
    for part, suffixes in _SUFFIXES.items():
        if name.endswith(suffixes):
            return part
    return None


def aligned(n: int, k: int) -> bool:
    return n % FP8_STICK == 0 and k % FP8_STICK == 0


# ---------------------------------------------------------------------------- weights


def quantize_weight_kn(w_nk: torch.Tensor, wmax: float | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    """``[N, K]`` weight -> ``(codes [K, N] e4m3 contiguous, scale [N] fp16)``, one scale per output column.

    The codes are made with the fp16-rounded scale, so dequantizing with the same fp16 scale reproduces
    exactly what was coded. A floor keeps an all-zero column (a padded LM-head row) at a finite scale.
    """
    wmax = w_max() if wmax is None else wmax
    w = w_nk.detach().to("cpu", torch.float32)
    scale = (w.abs().amax(dim=1) / wmax).clamp_min(2.0**-14).half()
    if not bool(torch.isfinite(scale.float()).all()):
        raise ValueError("fp8 weight scale is not finite in fp16")
    codes = (w / scale.float()[:, None]).clamp(-FP8_MAX, FP8_MAX).to(FP8)
    return codes.t().contiguous(), scale


def _require_qfp8wt(weight: torch.Tensor) -> None:
    """spyre-inference ``_require_qfp8wt``: fail closed unless the DMA'd weight is QFP8WT."""
    layout = getattr(weight, "device_tensor_layout", lambda: None)()
    arr = getattr(layout, "element_arrangement", None)
    from torch_spyre._C import ElementArrangement

    if arr != ElementArrangement.QFP8WT:
        raise RuntimeError(f"fp8 weight DMA did not produce QFP8WT (got {arr})")


def place_weight(codes_kn: torch.Tensor, device: torch.device) -> torch.Tensor:
    if device.type == "spyre":
        from torch_spyre.model_utils import _dma_to_spyre_fp8_kernel

        # The QFP8WT DMA reads the host buffer as row-major [K, N] whatever its strides: compact it.
        out = _dma_to_spyre_fp8_kernel(codes_kn.contiguous())
        _require_qfp8wt(out)
        return out
    return codes_kn.to(device)


def place_scale(scale: torch.Tensor, device: torch.device) -> torch.Tensor:
    if device.type == "spyre":
        from torch_spyre.model_utils import _dma_to_spyre_default

        return _dma_to_spyre_default(scale.contiguous())
    return scale.to(device)


# ---------------------------------------------------------------------------- forward


def _on_card(x: torch.Tensor) -> bool:
    return x.device.type == "spyre"


def quantize_activation(x: torch.Tensor, amax_codes: float | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    """``x [R, K]`` fp16 -> ``(codes [R, K] e4m3, scale [R, 1] fp16)``."""
    amax_codes = act_max() if amax_codes is None else amax_codes
    if _on_card(x):
        xs = (x.abs().amax(dim=-1, keepdim=True) * (1.0 / amax_codes)).clamp(min=SCALE_EPS)
        return torch.ops.spyre.quantize_fp8_with_scale(x, xs), xs
    # Host emulation in fp16, as the card computes it. torch-spyre's quantize pipeline:
    # inv = 1/scale, x * inv, clamp, convert, each step rounded to fp16.
    xh = x.half()
    xs = (xh.abs().amax(dim=-1, keepdim=True) * (1.0 / amax_codes)).clamp(min=SCALE_EPS)
    inv = torch.reciprocal(xs.float()).half()
    scaled = (xh.float() * inv.float()).half()
    return scaled.float().clamp(-FP8_MAX, FP8_MAX).to(FP8), xs


def raw_matmul(xq: torch.Tensor, wq: torch.Tensor) -> torch.Tensor:
    if _on_card(xq):
        return torch.ops.spyre.scaled_mm(xq, wq, out_dtype=torch.float16)
    # Exact fp8 products, fp32 sums, fp16 out (inf on overflow, as the card's fp16 output would be).
    return (xq.float() @ wq.float()).half()


def fp8_matmul(x: torch.Tensor, wq: torch.Tensor, ws: torch.Tensor, bias: torch.Tensor | None = None,
               amax_codes: float | None = None) -> torch.Tensor:
    """``x [..., K]`` -> ``x @ dequant(Wq)`` ``[..., N]`` in fp16 units (the module docstring's form)."""
    k, n = wq.shape
    if x.shape[-1] != k:
        raise ValueError(f"fp8 linear: input width {x.shape[-1]} != K {k}")
    lead = x.shape[:-1]
    x2 = x.reshape(-1, k)
    rows = x2.shape[0]
    if rows < PAD_ROWS:
        x2 = F.pad(x2, (0, 0, 0, PAD_ROWS - rows))
    xq, xs = quantize_activation(x2, amax_codes)
    raw = raw_matmul(xq, wq)
    if rows < PAD_ROWS:
        raw, xs = raw[:rows], xs[:rows]
    y = raw * xs
    y = y * ws
    if bias is not None:
        y = y + bias
    if not _on_card(x):
        y = y.to(x.dtype)  # host runs of an fp32 model keep their dtype
    return y.reshape(*lead, n)


# ---------------------------------------------------------------------------- linear method


@dataclass
class Fp8Stats:
    layers: int = 0
    fp16_bytes: int = 0
    fp8_bytes: int = 0
    skipped: int = 0


STATS = Fp8Stats()


class SpyreFp8LinearMethod:
    """``quant_method`` of one SGLang ``LinearBase``: the fp16 ``weight`` Parameter is replaced by fp8 codes.

    ``layer.weight`` becomes a plain tensor attribute (``[K, N]`` e4m3, QFP8WT on the card), not a
    Parameter: a module-wide ``.half()`` / ``.to(dtype)`` would otherwise cast the codes to fp16, and
    ``bodify``'s ``model.to(spyre)`` leaves plain attributes alone. ``layer.weight_scale`` is the
    ``[N]`` fp16 per-column scale on the same device.
    """

    def __init__(self, device: torch.device):
        self.device = device

    def create_weights(self, *args, **kwargs):
        pass

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        w = layer.weight.data
        n, k = int(w.shape[0]), int(w.shape[1])
        codes, scale = quantize_weight_kn(w)
        fp16_bytes = n * k * 2
        # Free the fp16 source first: never both on the card.
        del layer._parameters["weight"]
        del w
        layer.weight = place_weight(codes, self.device)
        layer.weight_scale = place_scale(scale, self.device)
        layer.spyre_fp8 = True
        if getattr(layer, "bias", None) is not None:
            layer.bias = torch.nn.Parameter(
                layer.bias.data.to(device=self.device, dtype=torch.float16), requires_grad=False
            )
        STATS.layers += 1
        STATS.fp16_bytes += fp16_bytes
        STATS.fp8_bytes += n * k + n * 2

    def apply(self, layer: torch.nn.Module, x: torch.Tensor, bias: torch.Tensor | None = None) -> torch.Tensor:
        if self.device.type == "spyre" and (x.device.type != "spyre" or x.dtype != torch.float16):
            from sglang_spyre_backend.custom_ops.utils import convert

            x = convert(x, device=self.device, dtype=torch.float16)
        if _on_card(x) and not torch.compiler.is_compiling():
            raise RuntimeError("fp8 linears run inside compiled regions only (spyre.scaled_mm has no eager kernel)")
        return fp8_matmul(x, layer.weight, layer.weight_scale, bias)


def maybe_install(name: str, module: torch.nn.Module, device: torch.device, *, is_draft: bool = False) -> bool:
    """Install :class:`SpyreFp8LinearMethod` on ``module`` if fp8 is on and the layer qualifies."""
    if is_draft:
        if not draft_enabled():
            return False
    elif not enabled():
        return False
    part = part_of(name, is_draft)
    if part is None or (part != "draft" and part not in parts()):
        return False
    only = layers()
    if only is not None and not is_draft and layer_id(name) not in only:
        return False
    w = getattr(module, "weight", None)
    if not isinstance(w, torch.Tensor) or w.dim() != 2:
        return False
    n, k = int(w.shape[0]), int(w.shape[1])
    if not aligned(n, k):
        STATS.skipped += 1
        logger.info("Spyre fp8: %s [N=%d, K=%d] is not whole fp8 sticks, stays fp16", name, n, k)
        return False
    method = SpyreFp8LinearMethod(device)
    method.process_weights_after_loading(module)
    module.quant_method = method
    return True


# ---------------------------------------------------------------------------- LM head


def lm_head_enabled() -> bool:
    return enabled() and "lm_head" in parts()


def quantize_lm_head(layer: torch.nn.Module, padded_weight_t: torch.Tensor, device: torch.device) -> None:
    """Replace the row-padded fp16 ``padded_weight_t`` ``[K, Vs_pad]`` with fp8 codes + a per-column scale.

    The padded columns are zero (scale floor, codes 0, logits exactly 0, stripped on the host as before).
    The untied source ``weight`` (~636 MB fp16 per TP4 rank) is replaced by an empty placeholder, so only
    the fp8 head is resident.
    """
    k, n = int(padded_weight_t.shape[0]), int(padded_weight_t.shape[1])
    if not aligned(n, k):
        raise ValueError(f"fp8 LM head: [K={k}, N={n}] must be whole fp8 sticks")
    codes, scale = quantize_weight_kn(padded_weight_t.t())
    layer.padded_weight_t = place_weight(codes, device)
    layer.padded_weight_scale = place_scale(scale, device)
    layer.spyre_fp8 = True
    STATS.fp16_bytes += n * k * 2
    STATS.fp8_bytes += n * k + n * 2


__all__ = [
    "DEFAULT_PARTS",
    "FP8",
    "PARTS",
    "STATS",
    "SpyreFp8LinearMethod",
    "enabled",
    "fp8_matmul",
    "lm_head_enabled",
    "maybe_install",
    "parts",
    "quantize_activation",
    "quantize_lm_head",
    "quantize_weight_kn",
]
