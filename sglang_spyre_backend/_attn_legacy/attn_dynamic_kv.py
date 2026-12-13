"""SPYRE_ATTN_DYNAMIC_KV: paged attention at the real KV page count, one binary per page range.

torch-spyre main (>= 4283b158 + b0e7abf3 + 66d63f1b) serves a declared size range with one compiled binary: a
tensor moved with ``.to("spyre", dynamic={0: {"min", "max", "granularity"}})`` keeps a buffer and a device layout
sized at ``max``, Dynamo sees its dim 0 as a symbol, and a ``for_each_tile`` loop over that dim is built at the
declared maximum with its trip count bound at launch. The attention kernels already walk the KV pages with
``for_each_tile`` over the page table and the mask stack (dim 0), so they are the one place in our stack that fits
the contract as is.

With the flag on (default off):
- the builder pads a sequence's page count only to ``SPYRE_ATTN_DYNAMIC_KV_MIN`` (default 2), not to the KV
  ladder's bucket;
- the step's page table and mask stack are declared on dim 0 with ``[min, ceil(max_model_len / page)]``,
  granularity 1 page;
- the kernels take the page count from the tensors (``walk_operands``): no Python int reaches the graph, so a
  ``dynamic=False`` compile does not specialize on it.

The minimum is 2, not 1: Dynamo specializes a size-1 dim (0/1 specialization), so a 1-page call would compile a
second, static graph. Page 1 is padded to 2 (one fully masked page, as the pow2 ladder does at 3 -> 4).

Off the card (CPU tests) the declaration is ``torch._dynamo.mark_dynamic`` on the host tensor: the same
one-graph property at the Dynamo level, no reservation.

Not covered (static as before): the batched multi-sequence decode kernel, the sliding-window path's own page
bound, and forwards that bring their own uploaded page tables (the EAGLE-4 draft row attention).
"""

from __future__ import annotations

import logging
import os

import torch

logger = logging.getLogger(__name__)

ENV = "SPYRE_ATTN_DYNAMIC_KV"
MIN_ENV = "SPYRE_ATTN_DYNAMIC_KV_MIN"

_min_floor_set = False


def enabled() -> bool:
    return os.environ.get(ENV, "0") == "1"


def min_pages() -> int:
    return max(2, int(os.environ.get(MIN_ENV, "2")))


def pad_pages(num_blocks: int, max_pages: int) -> int:
    """The page count a sequence walks under the flag: its real count, at least ``min_pages()``."""
    if num_blocks == 0:
        return 0
    if num_blocks > max_pages:
        raise AssertionError(f"num_blocks={num_blocks} exceeds the declared page range max {max_pages}")
    return min(max(num_blocks, min_pages()), max_pages)


def page_range(max_pages: int) -> tuple[int, int]:
    lo = min(min_pages(), max_pages)
    return lo, max_pages


def _lower_reserved_floor(lo: int) -> None:
    """torch-spyre refuses a declaration with ``min < min_reserved_dim_size`` (default 8). The floor protects code
    that branches on a small row count; the page walk takes no such branch (the docs' page-table case)."""
    global _min_floor_set
    if _min_floor_set:
        return
    import torch_spyre._inductor.config as spyre_config

    if spyre_config.min_reserved_dim_size > lo:
        logger.info("SPYRE_ATTN_DYNAMIC_KV: min_reserved_dim_size %d -> %d", spyre_config.min_reserved_dim_size, lo)
        spyre_config.min_reserved_dim_size = lo
    if getattr(spyre_config, "max_buckets", 256) < 1:
        raise RuntimeError("torch_spyre max_buckets < 1")
    _min_floor_set = True


def declare(t: torch.Tensor, device: torch.device, lo: int, hi: int, convert) -> torch.Tensor:
    """``t`` (host, dim 0 = pages) on ``device`` with dim 0 declared dynamic over ``[lo, hi]`` pages.

    ``convert`` is the caller's host->device transfer, used off the card (the CPU harness patches it)."""
    n = int(t.shape[0])
    if not lo <= n <= hi:
        raise ValueError(f"page count {n} outside the declared range [{lo}, {hi}]")
    if device.type == "spyre":
        _lower_reserved_floor(lo)
        import torch_spyre._inductor.config as spyre_config

        if hi > spyre_config.max_buckets:
            raise ValueError(
                f"declared page range max {hi} exceeds torch_spyre max_buckets {spyre_config.max_buckets} "
                "(set MAX_BUCKETS or a larger page size)"
            )
        return t.contiguous().to(device, dynamic={0: {"min": lo, "max": hi, "granularity": 1}})
    out = convert(t, device=device)
    if out is t:
        out = t.clone()  # never mark the builder's own host tensor
    torch._dynamo.mark_dynamic(out, 0)
    return out


def walk_operands(page_index_table, mask_stack, num_blocks, kv_dyn_range):
    """The page walk's tiled operands: sliced to ``num_blocks`` (static), or whole declared tensors (dynamic).

    Under the flag the walk must see the declared tensors themselves. A slice is a new tensor without the
    ``mark_dynamic`` the declaration placed, and a Python ``num_blocks`` would be a specialized constant under
    ``dynamic=False``, i.e. one graph per page count again. The range is restated with ``torch._check`` (the
    torch-spyre recipe: it is what gives the compiler a finite range in the trace)."""
    if kv_dyn_range is None:
        return page_index_table[:num_blocks], mask_stack[:num_blocks]
    lo, hi = kv_dyn_range
    pages = page_index_table.shape[0]
    torch._check(pages >= lo)
    torch._check(pages <= hi)
    torch._check(mask_stack.shape[0] == pages)
    return page_index_table, mask_stack
