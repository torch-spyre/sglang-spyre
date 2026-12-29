"""One KV cache on the card, sized from its free memory.

The flow, per worker process:

1. ``ModelRunner.load_model`` (the existing hook, ``custom_ops._spyre_load_model``) calls :func:`plan_after_load`
   once the weights are placed. It records the runner's KV geometry (one :class:`RunnerKV`, read off its
   ``RadixAttention`` layers), plans the pages for every runner recorded so far (a speculative draft shares the
   target's page count), and caps SGLang's ``max_total_tokens`` at the plan with
   ``get_context().override("spyre-kv-budget", ...)``. A smaller value the user set is kept.
2. SGLang's ``KVCacheConfigurator`` takes ``min(profiled, cap)`` (``_apply_token_constraints``) and builds
   :class:`~sglang_spyre_backend.memory_pool.SpyreMHATokenToKVPool`, which claims the runner's entry
   (:func:`claim`), checks the pages still fit the card, and allocates them: the head-major pages the spyre_paged
   attention backend reads and writes, and no host K/V buffers. SGLang's device here is the host, so its profile
   measures host memory; with a plan, :func:`_profile_from_the_plan` makes it report the plan instead, and the cap
   sets the size.

A runner the rule does not cover (another attention backend, card-free host runs, hybrid linear-attention or MLA
models, a process without the card) records nothing: its pool keeps SGLang's buffers and the backend allocates its
own pages, as before.
"""

from __future__ import annotations

import dataclasses
import logging
import os
from dataclasses import dataclass, field

import torch

from sglang_spyre_backend import card_memory
from sglang_spyre_backend.kv_budget import (
    MIN_PAGES,
    KVBudgetError,
    KVLayer,
    KVLayout,
    KVPlan,
    full_batch_pages,
    plan_kv_pages,
    staging_bytes,
    staging_rows,
)

logger = logging.getLogger(__name__)

OVERRIDE_SOURCE = "spyre-kv-budget"
# The pages' dtype: both attention paths keep the cache in the model dtype, float16 (spyre-inference's).
PAGES_DTYPE = torch.float16
# What mem_fraction_static means here when SGLang resolved none (vLLM's gpu_memory_utilization default).
DEFAULT_FRACTION = 0.9
_UNSET = object()


@dataclass
class RunnerKV:
    """One model runner's KV pages: recorded at load, claimed and allocated by its pool."""

    layers: dict[int, KVLayer]  # layer_id -> geometry on this rank
    q_heads: dict[int, int]  # layer_id -> query heads on this rank (staging buffers)
    page_size: int
    dtype: torch.dtype
    device: torch.device
    staging_rows: int
    staging_buffers_per_layer: int
    is_draft: bool = False
    claimed: bool = field(default=False, compare=False)

    def layer_ids(self) -> list[int]:
        return sorted(self.layers)

    def layout(self) -> KVLayout:
        return KVLayout(
            layers=tuple(self.layers[i] for i in self.layer_ids()),
            page_size=self.page_size,
            itemsize=torch.empty((), dtype=self.dtype).element_size(),
        )

    def staging_bytes(self) -> int:
        itemsize = torch.empty((), dtype=self.dtype).element_size()
        return staging_bytes(
            layers=[(self.q_heads[i], self.layers[i].head_dim) for i in self.layer_ids()],
            rows=self.staging_rows,
            buffers_per_layer=self.staging_buffers_per_layer,
            itemsize=itemsize,
        )


_RUNNERS: list[RunnerKV] = []
_USER_MAX_TOTAL_TOKENS = [_UNSET]
_PLANS: list[KVPlan] = []


def reset() -> None:
    """Forget every recorded runner and the user's cap (tests; one engine per process otherwise)."""
    _RUNNERS.clear()
    _USER_MAX_TOTAL_TOKENS[0] = _UNSET
    _PLANS.clear()


def register(entry: RunnerKV) -> None:
    _RUNNERS.append(entry)


def pending() -> list[RunnerKV]:
    """Recorded runners whose pool has not claimed them yet, in load order."""
    return [e for e in _RUNNERS if not e.claimed]


def claim(layer_ids, page_size: int) -> RunnerKV | None:
    """The first unclaimed runner whose layers are exactly ``layer_ids`` at ``page_size``; None when none is (the
    pool then keeps SGLang's buffers)."""
    wanted = list(layer_ids)
    for entry in _RUNNERS:
        if not entry.claimed and entry.page_size == int(page_size) and entry.layer_ids() == wanted:
            entry.claimed = True
            return entry
    if _RUNNERS:
        logger.warning(
            "Spyre KV pool for layers %s..%s (page %d) matches no recorded runner %s; it keeps SGLang's buffers "
            "and the attention backend allocates its own pages",
            wanted[0] if wanted else None,
            wanted[-1] if wanted else None,
            page_size,
            [(e.layer_ids()[:1] + e.layer_ids()[-1:], e.page_size, e.claimed) for e in _RUNNERS],
        )
    return None


def combined_layout(entries: list[RunnerKV]) -> KVLayout:
    """The tensors of several runners that share one page count (target and draft)."""
    first = entries[0].layout()
    layers = tuple(layer for e in entries for layer in e.layout().layers)
    return dataclasses.replace(first, layers=layers)


def last_plan() -> KVPlan | None:
    return _PLANS[-1] if _PLANS else None


# --- When the pool owns the pages -----------------------------------------------------------------------------


def _attention_backends(runner) -> tuple:
    """The (prefill, decode) backends ``runner`` runs, resolved as SGLang resolves them
    (``attention_backend_setup.resolve_attention_backend_strs``, which runs only after load): a draft's own
    backend when it has one, else the pair from the config bags. Not the ServerArgs record: it holds the
    operator's input, so a backend the platform defaulted (``apply_server_args_defaults``) is not on it."""
    draft = getattr(runner, "draft_attention_backend", None)
    if getattr(runner, "is_draft_worker", False) and draft:
        return (draft, draft)
    from sglang.srt.runtime_context import attention_backends

    return tuple(attention_backends())


def _uses_spyre_paged(runner) -> bool:
    return all(backend == "spyre_paged" for backend in _attention_backends(runner))


def _radix_layers(model) -> list:
    from sglang.srt.layers.radix_attention import RadixAttention

    return [m for m in model.modules() if isinstance(m, RadixAttention)]


def not_covered(runner) -> str | None:
    """Why the pool of ``runner`` keeps SGLang's buffers, or None when it owns the Spyre pages."""
    from sglang.srt.runtime_context import get_schedule

    if os.environ.get("SGLANG_SPYRE_HOST_BODY") == "1":
        return "card-free host body (SGLANG_SPYRE_HOST_BODY=1)"
    if not _uses_spyre_paged(runner):
        return "the attention backend is not spyre_paged"
    try:
        from sglang.srt.configs.hybrid_arch import mambaish_config

        if mambaish_config(runner.model_config) is not None:
            return "a hybrid linear-attention model (HybridLinearKVPool owns its full-attention pool)"
    except ImportError:
        pass
    if getattr(runner, "use_mla_backend", False):
        return "an MLA model"
    if getattr(runner.model_config, "is_hybrid_swa", False) and not get_schedule().disable_hybrid_swa_memory:
        return "SGLang's hybrid SWA pool (disable_hybrid_swa_memory is off)"
    if not card_memory.card_is_open():
        return "the card is not open in this process"
    return None


def runner_kv(runner) -> RunnerKV | None:
    """The KV geometry of ``runner``'s RadixAttention layers, or None without any."""
    from sglang_spyre_backend import attn_select

    layers, q_heads = {}, {}
    for layer in _radix_layers(runner.model):
        if layer.qk_head_dim != layer.v_head_dim:
            return None  # the backend refuses these ("Spyre requires equal QK and V head dimensions")
        geometry = KVLayer(num_kv_heads=int(layer.tp_k_head_num), head_dim=int(layer.qk_head_dim))
        if layers.setdefault(int(layer.layer_id), geometry) != geometry:
            return None  # one layer id with two geometries: not a layout this pool can describe
        q_heads[int(layer.layer_id)] = int(layer.tp_q_head_num)
    if not layers:
        return None
    from sglang.srt.runtime_context import get_schedule

    # The staging inputs are read as the backends read them (the resolved chunk size, the running-request count off
    # ``model_runner.server_args``), so the bytes reserved here are the bytes they allocate; the page size is the
    # resolved one, which the pool and the backend use.
    server_args = runner.server_args
    return RunnerKV(
        layers=layers,
        q_heads=q_heads,
        page_size=int(get_schedule().page_size),
        dtype=PAGES_DTYPE,
        device=torch.device("spyre"),
        staging_rows=staging_rows(
            chunked_prefill_size=resolved_chunked_prefill_size(server_args),
            context_len=int(runner.model_config.context_len),
            max_running_requests=getattr(server_args, "max_running_requests", None),
        ),
        # Per layer impl: q and out staging on the legacy path; q, out and the grouped-dispatch staging on the port.
        staging_buffers_per_layer=2 if attn_select.legacy() else 3,
        is_draft=bool(getattr(runner, "is_draft_worker", False)),
    )


# --- The plan and the cap -------------------------------------------------------------------------------------


def mem_fraction_static(server_args=None) -> float:
    """The resolved ``mem_fraction_static`` (SGLang's ``schedule`` config), else the server arg, else 0.9."""
    try:
        from sglang.srt.runtime_context import get_schedule

        value = get_schedule().mem_fraction_static
    except Exception:
        value = getattr(server_args, "mem_fraction_static", None)
    return float(value) if value else DEFAULT_FRACTION


def resolved_chunked_prefill_size(server_args=None) -> int | None:
    """The chunk size the scheduler runs with: SGLang's resolved ``chunked_prefill_size`` (its ``schedule`` config),
    else the server arg. The ServerArgs record holds the operator's input, so a size the platform or SGLang
    defaulted is not on it, and staging buffers sized from that ``None`` would cover the whole context."""
    try:
        from sglang.srt.runtime_context import get_schedule

        value = get_schedule().chunked_prefill_size
    except Exception:
        value = None
    return value if value is not None else getattr(server_args, "chunked_prefill_size", None)


def _min_across_ranks(pages: int) -> int:
    """Every tensor-parallel rank must build the same pool: take the smallest plan. Without a process group (one
    process, card-free tests) the plan is this process's own; with one, a missing TP group is an error."""
    if not (torch.distributed.is_available() and torch.distributed.is_initialized()):
        return pages
    from sglang.srt.distributed.parallel_state import get_tp_group

    group = get_tp_group()
    if group.world_size <= 1:
        return pages
    t = torch.tensor([pages], dtype=torch.int64)
    torch.distributed.all_reduce(t, op=torch.distributed.ReduceOp.MIN, group=group.cpu_group)
    return int(t.item())


def _user_max_total_tokens() -> int | None:
    """The user's ``max_total_tokens``, read before this module's first override in the process."""
    from sglang.srt.runtime_context import get_schedule

    if _USER_MAX_TOTAL_TOKENS[0] is _UNSET:
        _USER_MAX_TOTAL_TOKENS[0] = get_schedule().max_total_tokens
    return _USER_MAX_TOTAL_TOKENS[0]


def apply_cap(plan: KVPlan, runner) -> int:
    """Cap SGLang's token count at the plan. Returns the cap."""
    from sglang.srt.runtime_context import get_context, get_schedule

    user = _user_max_total_tokens()
    cap = plan.tokens if user is None else min(int(user), plan.tokens)
    if user is not None and int(user) > plan.tokens:
        logger.warning(
            "max_total_tokens=%d is larger than the Spyre KV budget of %d tokens; using %d.", user, plan.tokens, cap
        )
    get_context().override(OVERRIDE_SOURCE, max_total_tokens=cap)
    running = int(get_schedule().max_running_requests or 1)
    context_len = int(runner.model_config.context_len)
    needed = full_batch_pages(max_running_requests=running, context_len=context_len, page_size=plan.page_size)
    if plan.pages < needed:
        logger.warning(
            "The Spyre KV cache holds %d of the %d pages that %d requests at context_len=%d need; requests queue for "
            "pages instead. Raise --mem-fraction-static or lower --max-running-requests / --context-length to fill "
            "the batch.",
            plan.pages,
            needed,
            running,
            context_len,
        )
    return cap


def _profile_from_the_plan() -> None:
    """Make SGLang's KV profile report the plan in this process, so host memory does not limit the card's pages.

    SGLang's device is the host here, so ``KVCacheConfigurator._profile_available_bytes`` measures free host memory
    (divided across NUMA nodes) and the pool would take the smaller of that and the plan, however much the card
    holds. With a plan it returns twice the plan's bytes instead: SGLang's cost per token is the target's K and V
    (at most the plan's padded pages) plus a draft's, which is no larger, so its token count comes out at least the
    plan's and ``max_total_tokens`` (the plan) sets the size. Without a plan, SGLang's own profile runs."""
    from sglang.srt.mem_cache.kv_cache_configurator import KVCacheConfigurator

    profile = KVCacheConfigurator._profile_available_bytes
    if getattr(profile, "_spyre_kv_plan", False):
        return

    def _profile_available_bytes(self, pre_model_load_memory: int) -> int:
        plan = last_plan()
        if plan is None:
            return profile(self, pre_model_load_memory)
        return 2 * plan.kv_bytes

    _profile_available_bytes._spyre_kv_plan = True
    KVCacheConfigurator._profile_available_bytes = _profile_available_bytes


def plan_after_load(runner) -> KVPlan | None:
    """Record ``runner``'s KV pages and cap SGLang's token count at what the card holds for every runner recorded
    so far. Called by the load hook once the weights are placed; returns None when the runner is not covered."""
    reason = not_covered(runner)
    entry = None if reason else runner_kv(runner)
    if entry is None:
        logger.info("Spyre KV budget not applied to this %s model: %s", "draft" if getattr(runner, "is_draft_worker", False) else "target", reason or "no RadixAttention layers of one geometry")
        return None
    register(entry)
    entries = pending()
    layout = combined_layout(entries)
    staging = sum(e.staging_bytes() for e in entries)
    fraction = mem_fraction_static(runner.server_args)
    free, total = card_memory.card_memory_info()
    error = None
    try:
        plan = plan_kv_pages(free=free, total=total, layout=layout, fraction=fraction, staging_bytes=staging)
        pages = plan.pages
    except KVBudgetError as e:
        plan, pages, error = None, 0, e
    agreed = _min_across_ranks(pages)
    if agreed < MIN_PAGES:
        if error is not None:
            raise error
        raise KVBudgetError(
            "another tensor-parallel rank has no room for the KV cache",
            free=free,
            total=total,
            fraction=fraction,
            bytes_per_token=layout.bytes_per_token(),
            max_tokens=0,
        )
    if agreed != plan.pages:
        plan = dataclasses.replace(plan, pages=agreed)
    _PLANS.append(plan)
    logger.info("%s", plan.describe())
    apply_cap(plan, runner)
    _profile_from_the_plan()
    return plan


__all__ = [
    "DEFAULT_FRACTION",
    "OVERRIDE_SOURCE",
    "PAGES_DTYPE",
    "RunnerKV",
    "apply_cap",
    "claim",
    "combined_layout",
    "last_plan",
    "mem_fraction_static",
    "not_covered",
    "pending",
    "plan_after_load",
    "register",
    "reset",
    "resolved_chunked_prefill_size",
    "runner_kv",
]
