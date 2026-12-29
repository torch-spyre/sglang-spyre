"""How many KV pages fit on the Spyre card.

Pure Python: imports neither torch, torch_spyre nor SGLang, so its tests run anywhere.

The rule is spyre-inference's (269552e, ``v1/worker/spyre/worker.py`` ``determine_available_memory`` and
``_region_safe_blocks``):

- the KV budget is the requested share of the card minus what loading consumed,
  ``total x fraction - (total - free_after_load)``, here also minus the attention staging buffers, which the
  backend allocates after the pool (spyre-inference allocates them inside its measurement instead);
- the page count is then capped where the KV tensors still fit the allocator's 16 GiB regions, which it never
  splits a tensor across.

A page holds ``page_size`` tokens of every layer: per layer one K and one V tensor of
``[pages, kv_heads, page_size, head_dim]``, each row padded to whole 128-byte sticks
(``ops/layout.py`` ``head_major_kv_layout``). Page 0 is SGLang's null page (padded tokens write there), so a
plan of ``pages`` pages holds ``(pages - 1) x page_size`` tokens.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Sequence

GiB = 1 << 30
# flex's MAX_REGION_SIZE: the allocator splits device memory into regions of this size (six on a 96 GiB card),
# and never splits a tensor across two.
SPYRE_REGION_BYTES = 16 << 30
# The card's innermost unit: a row's last dimension takes whole sticks.
STICK_BYTES = 128
# The fewest pages a pool can have: the null page and one page for tokens.
MIN_PAGES = 2


def _cdiv(a: int, b: int) -> int:
    return -(-a // b)


def padded_row_bytes(elements: int, itemsize: int, stick_bytes: int = STICK_BYTES) -> int:
    """Bytes one row of ``elements`` takes on the card: whole sticks (``stick_bytes`` 0: no padding)."""
    raw = elements * itemsize
    return _cdiv(raw, stick_bytes) * stick_bytes if stick_bytes else raw


@dataclass(frozen=True)
class KVLayer:
    """One attention layer's KV geometry on this rank."""

    num_kv_heads: int
    head_dim: int
    v_head_dim: int | None = None  # None: same as head_dim

    @property
    def value_dim(self) -> int:
        return self.head_dim if self.v_head_dim is None else self.v_head_dim


@dataclass(frozen=True)
class KVLayout:
    """The KV tensors of every layer that shares one page count (target and draft models together)."""

    layers: tuple[KVLayer, ...]
    page_size: int
    itemsize: int
    stick_bytes: int = STICK_BYTES

    @classmethod
    def uniform(
        cls,
        *,
        num_layers: int,
        num_kv_heads: int,
        head_dim: int,
        page_size: int,
        itemsize: int,
        v_head_dim: int | None = None,
        stick_bytes: int = STICK_BYTES,
    ) -> "KVLayout":
        layer = KVLayer(num_kv_heads=num_kv_heads, head_dim=head_dim, v_head_dim=v_head_dim)
        return cls(layers=(layer,) * num_layers, page_size=page_size, itemsize=itemsize, stick_bytes=stick_bytes)

    def tensor_bytes_per_page(self) -> list[int]:
        """Bytes per page of each tensor the pool allocates: K then V of every layer."""
        out = []
        for layer in self.layers:
            for dim in (layer.head_dim, layer.value_dim):
                out.append(layer.num_kv_heads * self.page_size * padded_row_bytes(dim, self.itemsize, self.stick_bytes))
        return out

    def bytes_per_page(self) -> int:
        return sum(self.tensor_bytes_per_page())

    def bytes_per_token(self) -> float:
        return self.bytes_per_page() / self.page_size


class KVBudgetError(ValueError):
    """The KV cache does not fit the card. The message names the card's free and total memory,
    ``mem_fraction_static``, the bytes per token, the most tokens that fit, and what to change."""

    def __init__(
        self,
        reason: str,
        *,
        free: int,
        total: int,
        fraction: float | None,
        bytes_per_token: float,
        max_tokens: int,
        hint: str = "raise --mem-fraction-static, or free card memory",
    ) -> None:
        self.reason = reason
        self.free = free
        self.total = total
        self.fraction = fraction
        self.bytes_per_token = bytes_per_token
        self.max_tokens = max(int(max_tokens), 0)
        frac = "" if fraction is None else f", mem_fraction_static={fraction:g}"
        super().__init__(
            f"Spyre KV cache: {reason}. Card memory: {free / GiB:.2f} GiB free of {total / GiB:.2f} GiB{frac}; "
            f"KV needs {bytes_per_token:,.0f} bytes per token; at most {self.max_tokens:,} tokens fit. "
            f"To start, {hint}."
        )


def requested_bytes(total: int, fraction: float) -> int:
    """The share of the card the server may use (vLLM's ``gpu_memory_utilization`` share)."""
    return int(total * fraction)


def budget_bytes(*, free: int, total: int, fraction: float, staging_bytes: int = 0) -> int:
    """The requested share minus what loading consumed and the staging buffers. Negative when loading went past
    the share."""
    return requested_bytes(total, fraction) - (total - free) - staging_bytes


def region_safe_pages(
    free: int, total: int, tensor_bytes: Sequence[int], region_bytes: int = SPYRE_REGION_BYTES
) -> int:
    """The most pages whose KV tensors fit the allocator's regions, wherever the weights sit in them.

    A tensor fails only once every region has less room than it, so it is placed while the free bytes left reach
    num_regions times its size; one largest tensor spared per other region guarantees that for the last. A deep
    model's many small tensors stay within the budget anyway; a shallow one's few large ones do not: four layers
    at an 86 GiB budget make eight 10.75 GiB tensors, one per region, of which six fit.
    (spyre-inference ``_region_safe_blocks``.)
    """
    if not tensor_bytes or free <= 0:
        return 0
    num_regions = _cdiv(total, region_bytes)
    return free // (sum(tensor_bytes) + (num_regions - 1) * max(tensor_bytes))


@dataclass(frozen=True)
class KVPlan:
    """The page count for one card, and the numbers it came from."""

    pages: int  # includes the null page
    pages_by_budget: int
    pages_by_region: int
    free: int
    total: int
    fraction: float
    staging_bytes: int
    bytes_per_page: int
    page_size: int
    num_layers: int

    @property
    def tokens(self) -> int:
        return (self.pages - 1) * self.page_size

    @property
    def kv_bytes(self) -> int:
        return self.pages * self.bytes_per_page

    def describe(self) -> str:
        if self.pages < min(self.pages_by_budget, self.pages_by_region):
            limit = "another tensor-parallel rank"  # the ranks agree on the smallest plan
        else:
            limit = "the regions" if self.pages_by_region < self.pages_by_budget else "the budget"
        return (
            f"Spyre KV budget: {self.pages:,} pages = {self.tokens:,} tokens "
            f"({self.kv_bytes / GiB:.2f} GiB, {self.bytes_per_page / (1 << 20):.2f} MiB/page, {self.num_layers} layers), "
            f"limited by {limit}: budget {self.pages_by_budget:,} pages, regions {self.pages_by_region:,} pages. "
            f"Card {self.free / GiB:.2f} GiB free of {self.total / GiB:.2f} GiB after load, "
            f"mem_fraction_static={self.fraction:g}, staging {self.staging_bytes / (1 << 20):.0f} MiB."
        )


def plan_kv_pages(
    *,
    free: int,
    total: int,
    layout: KVLayout,
    fraction: float,
    staging_bytes: int = 0,
    region_bytes: int = SPYRE_REGION_BYTES,
) -> KVPlan:
    """``min(pages_by_budget, pages_by_region)``. Raises :class:`KVBudgetError` below :data:`MIN_PAGES`."""
    if not 0 < fraction <= 1:
        raise ValueError(f"mem_fraction_static must be in (0, 1], got {fraction}")
    if not layout.layers:
        raise ValueError("a KV layout needs at least one layer")
    per_page = layout.bytes_per_page()
    budget = budget_bytes(free=free, total=total, fraction=fraction, staging_bytes=staging_bytes)
    by_budget = max(budget, 0) // per_page
    # The staging buffers come after the pool, so the regions must also leave their room.
    by_region = region_safe_pages(free - staging_bytes, total, layout.tensor_bytes_per_page(), region_bytes)
    plan = KVPlan(
        pages=min(by_budget, by_region),
        pages_by_budget=by_budget,
        pages_by_region=by_region,
        free=free,
        total=total,
        fraction=fraction,
        staging_bytes=staging_bytes,
        bytes_per_page=per_page,
        page_size=layout.page_size,
        num_layers=len(layout.layers),
    )
    if plan.pages < MIN_PAGES:
        if budget <= 0:
            reason = (
                f"loading left no room for it under mem_fraction_static={fraction:g} "
                f"(budget {budget / GiB:.2f} GiB after {staging_bytes / (1 << 20):.0f} MiB of staging buffers)"
            )
        else:
            reason = f"only {plan.pages} page(s) of {per_page:,} bytes fit; {MIN_PAGES} are the minimum"
        raise KVBudgetError(
            reason,
            free=free,
            total=total,
            fraction=fraction,
            bytes_per_token=layout.bytes_per_token(),
            max_tokens=(plan.pages - 1) * layout.page_size,
            hint=_what_to_change(free=free, total=total, layout=layout, staging_bytes=staging_bytes,
                                 region_bytes=region_bytes),
        )
    return plan


def _what_to_change(*, free: int, total: int, layout: KVLayout, staging_bytes: int, region_bytes: int) -> str:
    """The startup error's advice: the first change that makes room for :data:`MIN_PAGES` pages."""

    def pages(fraction: float, staging: int) -> int:
        by_budget = max(budget_bytes(free=free, total=total, fraction=fraction, staging_bytes=staging), 0)
        by_region = region_safe_pages(free - staging, total, layout.tensor_bytes_per_page(), region_bytes)
        return min(by_budget // layout.bytes_per_page(), by_region)

    if pages(1.0, staging_bytes) >= MIN_PAGES:
        return "raise --mem-fraction-static, or free card memory"
    if staging_bytes and pages(1.0, 0) >= MIN_PAGES:
        return (
            f"lower --chunked-prefill-size (or --context-length when chunked prefill is off): the attention staging "
            f"buffers take {staging_bytes / GiB:.2f} GiB, more than raising --mem-fraction-static can free"
        )
    return "free card memory, or spread the model over more cards (--tp-size)"


def check_pages_fit(
    *,
    pages: int,
    free: int,
    total: int,
    layout: KVLayout,
    fraction: float | None = None,
    region_bytes: int = SPYRE_REGION_BYTES,
) -> int:
    """Raise :class:`KVBudgetError` unless ``pages`` pages of ``layout`` fit ``free`` bytes under the region rule:
    the pool's check just before it allocates, which also catches memory another process or a later load
    took after the plan. Returns the most pages that fit."""
    fit = region_safe_pages(free, total, layout.tensor_bytes_per_page(), region_bytes)
    if pages > fit:
        raise KVBudgetError(
            f"{pages:,} pages ({(pages - 1) * layout.page_size:,} tokens) do not fit the card's free memory "
            f"under its {region_bytes / GiB:g} GiB regions",
            free=free,
            total=total,
            fraction=fraction,
            bytes_per_token=layout.bytes_per_token(),
            max_tokens=(fit - 1) * layout.page_size,
            hint="lower --max-total-tokens or --mem-fraction-static, or free card memory",
        )
    return fit


def staging_rows(*, chunked_prefill_size: int | None, context_len: int, max_running_requests: int | None) -> int:
    """Rows of the attention staging buffers: constant for the run so the kernels never see the graph's token
    count; +1 keeps every gather a strict subset (torch-spyre#4033). The backends and the plan both use this."""
    budget = chunked_prefill_size if chunked_prefill_size and chunked_prefill_size > 0 else context_len
    max_num_batched_tokens = min(int(budget), int(context_len))
    return max(max_num_batched_tokens, int(max_running_requests or 1)) + 1


def staging_bytes(
    *,
    layers: Iterable[tuple[int, int]],
    rows: int,
    buffers_per_layer: int,
    itemsize: int,
    stick_bytes: int = STICK_BYTES,
) -> int:
    """Bytes of the staging buffers: ``buffers_per_layer`` tensors of ``(rows, num_heads, head_dim)`` per layer,
    for ``layers`` given as ``(num_heads, head_dim)``."""
    return sum(
        buffers_per_layer * rows * num_heads * padded_row_bytes(head_dim, itemsize, stick_bytes)
        for num_heads, head_dim in layers
    )


def full_batch_pages(*, max_running_requests: int, context_len: int, page_size: int) -> int:
    """Pages a full batch at the context length needs, with the null page (spyre-inference #1401's
    ``batch_blocks``)."""
    return int(max_running_requests) * _cdiv(int(context_len), int(page_size)) + 1


__all__ = [
    "GiB",
    "KVBudgetError",
    "KVLayer",
    "KVLayout",
    "KVPlan",
    "MIN_PAGES",
    "SPYRE_REGION_BYTES",
    "STICK_BYTES",
    "budget_bytes",
    "check_pages_fit",
    "full_batch_pages",
    "padded_row_bytes",
    "plan_kv_pages",
    "region_safe_pages",
    "requested_bytes",
    "staging_bytes",
    "staging_rows",
]
