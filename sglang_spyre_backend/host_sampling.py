"""Host-side token sampling for Spyre without ``torch.multinomial`` (SPYRE_HOST_SAMPLING, default on).

Spyre serves sample on the host: the LM-head logits come back to the CPU every step. spyre-inference 3e880fc
does not run the stock sampler there either: its V2 model runner replaces the full-vocab sampling kernels with
host ops (``spyre_inference/v1/worker/spyre/kernels.py`` HOST_KERNELS: ``mrv2_temperature`` /
``mrv2_gumbel_sample`` / ``mrv2_gumbel_combine`` in ``csrc/cpu/mrv2_kernels.cpp``, and the sort-free
``spyre_apply_top_k_top_p``), so its per-step sampling cost is a few hundred microseconds.

SGLang's pytorch backend samples the plain temperature case (no top-k / top-p / min-p, the parity recipe's
default) with a Gumbel-max draw over the whole vocab (SGLANG_OPT_USE_GUMBEL_SAMPLE, default on: one exponential_
per vocab entry) or ``torch.multinomial(probs, 1)``. On the pod CPU these cost ~5.0 / ~4.4 ms for 4 rows x
49159 vocab (12 threads; greedy argmax is 0.3 ms), i.e. ~8% of a 60 ms Granite TP4 decode step, on the critical
path of every step.

This module swaps ``sglang.srt.layers.sampler.sampling_from_probs_torch`` (unseeded case only) for an exact
inverse-CDF draw: one uniform per row, located in a two-level cumulative sum (256-token block sums cumulated in
float64, then the chosen block cumulated in float64), so the result is a draw from exactly ``probs`` (rows need
not be normalised, zero-probability tokens are never chosen), like ``torch.multinomial`` but ~0.25 ms. It draws
its uniforms from the same global generator, so TP ranks (which hold identical logits after the LM-head
all-gather and share SGLang's seed) still pick identical tokens without a token sync. Seeded requests
(``sampling_seeds``) and non-CPU tensors keep SGLang's own path.
"""

from __future__ import annotations

import os

import torch

_BLOCK = 256


def inverse_cdf_sample(probs: torch.Tensor, block: int = _BLOCK) -> torch.Tensor:
    """One token per row of ``probs`` ([B, V], non-negative, any row sum > 0), int32 [B]."""
    rows, vocab = probs.shape
    nblk = (vocab + block - 1) // block
    p = probs if nblk * block == vocab else torch.nn.functional.pad(probs, (0, nblk * block - vocab))
    p = p.reshape(rows, nblk, block)
    blk_sum = p.sum(-1).double()
    blk_cdf = blk_sum.cumsum(-1)
    u = torch.rand(rows, 1, dtype=torch.float64, device=probs.device) * blk_cdf[:, -1:]
    j = torch.searchsorted(blk_cdf, u, right=True).clamp_(max=nblk - 1)
    rem = u - (blk_cdf.gather(1, j) - blk_sum.gather(1, j))
    inner = p[torch.arange(rows, device=probs.device), j.view(-1)].double().cumsum(-1)
    k = torch.searchsorted(inner, rem, right=True).clamp_(max=block - 1)
    return (j * block + k).clamp_(max=vocab - 1).view(-1).to(torch.int32)


def install() -> bool:
    """Patch SGLang's unseeded plain-temperature sampler. Idempotent; returns True when active."""
    if os.environ.get("SPYRE_HOST_SAMPLING", "1") != "1":
        return False
    try:
        from sglang.srt.layers import sampler as sampler_mod
    except ImportError:
        return False
    current = sampler_mod.sampling_from_probs_torch
    if getattr(current, "_spyre_host_sampling", False):
        return True
    original = current

    # SGLang 1.0.1 renamed the seed argument sampling_seed -> sampling_seeds (per-row seeds, None = unseeded).
    def sampling_from_probs_torch(probs, sampling_seeds=None, positions=None):
        if sampling_seeds is not None or probs.device.type != "cpu" or probs.dim() != 2:
            return original(probs, sampling_seeds=sampling_seeds, positions=positions)
        return inverse_cdf_sample(probs)

    sampling_from_probs_torch._spyre_host_sampling = True
    sampling_from_probs_torch.__wrapped__ = original
    sampler_mod.sampling_from_probs_torch = sampling_from_probs_torch
    return True
