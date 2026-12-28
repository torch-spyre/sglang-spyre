"""KV cache size from the Spyre card's memory: the arithmetic.

Pure Python (no torch, no SGLang), so the rule is tested anywhere. :mod:`~sglang_spyre_backend.kv_on_card` feeds it
the card's numbers and the runners' layer geometry.

The rule follows spyre-inference (``v1/worker/spyre_worker.py`` ``determine_available_memory`` and
``_region_safe_blocks``), restated for SGLang, whose attention staging buffers are allocated after the pool:

``budget = total * mem_fraction_static - (total - free) - staging - reserved``

where ``free`` is read after every model of the server is loaded, ``staging`` is the attention backends' constant
query / output buffers and ``reserved`` is card memory that other components claim later (a DFLASH drafter). A page
holds ``page_size`` tokens of every layer of every runner that shares the token pool (target and EAGLE draft). The
page count is ``budget // bytes_per_page``, then capped so every KV tensor still fits one of the allocator's 16 GiB
regions, which it never splits a tensor across. Page 0 is SGLang's padding page, so ``pages`` pages hold
``(pages - 1) * page_size`` tokens.
"""

from __future__ import annotations

from dataclasses import dataclass, field

GiB = 1 << 30
MiB = 1 << 20
# flex's MAX_REGION_SIZE (spyre-inference _SPYRE_REGION_BYTES).
REGION_BYTES = 16 << 30
# A row's innermost dimension takes whole 128-byte sticks on the card.
STICK_BYTES = 128
# The padding page plus one page of tokens.
MIN_PAGES = 2


def cdiv(a: int, b: int) -> int:
    return -(-a // b)


def stick_row_bytes(elements: int, itemsize: int) -> int:
    """Bytes of one ``elements``-long row on the card, padded to whole sticks (``ops/layout.py``: a head-major page
    row is ``ceil(head_dim / elements_per_stick)`` sticks)."""
    return cdiv(elements * itemsize, STICK_BYTES) * STICK_BYTES


@dataclass(frozen=True)
class LayerKV:
    """One attention layer on this rank: KV heads, head size, query heads (for its staging buffers)."""

    kv_heads: int
    head_dim: int
    q_heads: int

    def page_tensor_bytes(self, page_size: int, itemsize: int) -> int:
        """Bytes per page of this layer's K tensor (V is the same size)."""
        return self.kv_heads * page_size * stick_row_bytes(self.head_dim, itemsize)


@dataclass(frozen=True)
class RunnerKV:
    """The KV pages one model runner keeps per token-pool page, plus its staging buffers."""

    name: str  # "target" or "draft", for the log
    layers: tuple[LayerKV, ...]
    staging_rows: int
    staging_buffers_per_layer: int

    def tensor_bytes(self, page_size: int, itemsize: int) -> list[int]:
        """Bytes per page of every tensor this runner's pool allocates (K and V of each layer)."""
        out = []
        for layer in self.layers:
            b = layer.page_tensor_bytes(page_size, itemsize)
            out += [b, b]
        return out

    def staging_bytes(self, itemsize: int) -> int:
        return sum(
            self.staging_buffers_per_layer * self.staging_rows * layer.q_heads * stick_row_bytes(layer.head_dim, itemsize)
            for layer in self.layers
        )


@dataclass(frozen=True)
class Reserve:
    """Card memory a component allocates after the pool (its name is logged)."""

    name: str
    nbytes: int


class CardKVError(RuntimeError):
    """The KV cache does not fit the card; the message says what does fit and what to change."""


@dataclass(frozen=True)
class CardKVPlan:
    pages: int
    page_size: int
    bytes_per_page: int
    pages_by_budget: int
    pages_by_region: int
    free: int
    total: int
    fraction: float
    staging: int
    reserves: tuple[Reserve, ...] = field(default=())
    runners: tuple[str, ...] = field(default=())

    @property
    def tokens(self) -> int:
        return max(self.pages - 1, 0) * self.page_size

    @property
    def kv_bytes(self) -> int:
        return self.pages * self.bytes_per_page

    def describe(self) -> str:
        bound = "the 16 GiB regions" if self.pages_by_region < self.pages_by_budget else "mem_fraction_static"
        reserved = ", ".join(f"{r.name} {r.nbytes / GiB:.2f} GiB" for r in self.reserves) or "none"
        return (
            f"Spyre KV cache: {self.pages:,} pages of {self.page_size} = {self.tokens:,} tokens, "
            f"{self.kv_bytes / GiB:.2f} GiB on the card ({self.bytes_per_page / MiB:.2f} MiB/page, "
            f"{'+'.join(self.runners) or 'model'}), bounded by {bound} "
            f"(budget {self.pages_by_budget:,} pages, regions {self.pages_by_region:,} pages). "
            f"Card after load: {self.free / GiB:.2f} of {self.total / GiB:.2f} GiB free; "
            f"mem_fraction_static={self.fraction:g}; staging {self.staging / MiB:.0f} MiB; reserved: {reserved}."
        )


def region_safe_pages(free: int, total: int, tensor_bytes: list[int]) -> int:
    """The most pages whose KV tensors are each placed in one region, wherever earlier allocations sit
    (spyre-inference ``_region_safe_blocks``): one largest tensor is spared per other region."""
    if not tensor_bytes or free <= 0:
        return 0
    regions = cdiv(total, REGION_BYTES)
    return free // (sum(tensor_bytes) + (regions - 1) * max(tensor_bytes))


def plan(
    *,
    free: int,
    total: int,
    fraction: float,
    page_size: int,
    itemsize: int,
    runners: list[RunnerKV],
    reserves: list[Reserve] = (),
) -> CardKVPlan:
    """The page count of one card. Raises :class:`CardKVError` when fewer than :data:`MIN_PAGES` fit."""
    if not 0.0 < fraction <= 1.0:
        raise ValueError(f"mem_fraction_static must be in (0, 1], got {fraction}")
    tensor_bytes = [b for r in runners for b in r.tensor_bytes(page_size, itemsize)]
    if not tensor_bytes:
        raise ValueError("no attention layers to size a KV cache for")
    per_page = sum(tensor_bytes)
    staging = sum(r.staging_bytes(itemsize) for r in runners)
    reserved = sum(r.nbytes for r in reserves)
    budget = int(total * fraction) - (total - free) - staging - reserved
    by_budget = max(budget, 0) // per_page
    # The staging buffers and the reserves are allocated after the pool: leave their room in the regions too.
    by_region = region_safe_pages(free - staging - reserved, total, tensor_bytes)
    result = CardKVPlan(
        pages=min(by_budget, by_region),
        page_size=page_size,
        bytes_per_page=per_page,
        pages_by_budget=by_budget,
        pages_by_region=by_region,
        free=free,
        total=total,
        fraction=fraction,
        staging=staging,
        reserves=tuple(reserves),
        runners=tuple(r.name for r in runners),
    )
    if result.pages < MIN_PAGES:
        raise CardKVError(no_room_message(result, budget))
    return result


def no_room_message(p: CardKVPlan, budget: int) -> str:
    reserved = sum(r.nbytes for r in p.reserves)
    return (
        f"Spyre KV cache: the card has no room for even {MIN_PAGES} pages of {p.page_size} tokens "
        f"({p.bytes_per_page / MiB:.2f} MiB each). After loading, {p.free / GiB:.2f} of {p.total / GiB:.2f} GiB "
        f"are free; mem_fraction_static={p.fraction:g} allows {int(p.total * p.fraction) / GiB:.2f} GiB in use, "
        f"leaving {budget / GiB:.2f} GiB for KV after {p.staging / MiB:.0f} MiB of attention staging and "
        f"{reserved / GiB:.2f} GiB reserved ({', '.join(r.name for r in p.reserves) or 'nothing'}). "
        f"Fix: raise --mem-fraction-static, lower --chunked-prefill-size / --max-running-requests (staging), "
        f"use more tensor-parallel cards, or free the card."
    )


def full_batch_pages(*, max_running_requests: int, context_len: int, page_size: int) -> int:
    """Pages that ``max_running_requests`` requests at ``context_len`` occupy, plus the padding page."""
    return int(max_running_requests) * cdiv(int(context_len), int(page_size)) + 1


__all__ = [
    "CardKVError",
    "CardKVPlan",
    "GiB",
    "LayerKV",
    "MIN_PAGES",
    "REGION_BYTES",
    "Reserve",
    "RunnerKV",
    "STICK_BYTES",
    "full_batch_pages",
    "plan",
    "region_safe_pages",
    "stick_row_bytes",
]
