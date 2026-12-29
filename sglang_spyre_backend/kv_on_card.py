"""One KV cache, on the card, sized from the card.

SGLang runs its CPU device path for Spyre (the scheduler's index tensors live on the host), so on its own it sizes
the KV pool from free *host* memory and allocates host K/V buffers that the ``spyre_paged`` backend never reads,
while the backend allocates the real pages on the card at the same token count. This module replaces both halves
for the runners it covers:

- **Sizing.** ``KVCacheConfigurator._resolve_memory_pool_config`` (target runner, after every model is loaded) asks
  :func:`plan_target` for the page count the card holds (:mod:`~sglang_spyre_backend.card_kv`), agreed as the minimum
  over the ranks, and then runs SGLang's own constraint path on it: the user's ``--max-total-tokens`` cap, page
  alignment, ``max_running_requests``. The draft runner reuses that config, as in SGLang.
- **Ownership.** While a covered runner builds its pool (``ModelRunner.alloc_memory_pool``), :func:`building` tells
  :class:`~sglang_spyre_backend.memory_pool.SpyreMHATokenToKVPool` the runner's per-layer geometry; the pool then
  allocates the head-major card pages itself and no host K/V, and the attention backend reads the pool's pages.

What is covered: runners whose prefill and decode attention backends are ``spyre_paged``, with the card open, and
no hybrid linear-attention, MLA, hybrid-SWA pool, quantized KV cache, HF-adapters wrapper or encoder. Everything
else keeps SGLang's sizing and the backend's own pages, exactly as before; the log says why.
"""

from __future__ import annotations

import contextlib
import logging
import os
import weakref

from sglang_spyre_backend import card_kv

logger = logging.getLogger(__name__)

# Both attention paths keep their pages in float16 (attention.py ``model_dtype``).
PAGE_ITEMSIZE = 2
# vLLM's gpu_memory_utilization default, where SGLang resolved no mem_fraction_static.
DEFAULT_FRACTION = 0.9

_loaded: list[weakref.ref] = []  # every ModelRunner of this process, in load order
_reserves: dict[str, int] = {}  # name -> bytes allocated on the card after the pool
_building: list = []  # the runner whose pool is being built (a stack)
_plans: list[card_kv.CardKVPlan] = []
_installed = [False]


# --- Registry ---------------------------------------------------------------------------------------------------


def note_loaded(runner) -> None:
    """Called by the load hook after a runner's weights are placed."""
    _loaded.append(weakref.ref(runner))


def reserve(name: str, nbytes: int) -> None:
    """Claim card memory that ``name`` allocates after the KV pool (a drafter's weights and caches): the plan
    leaves it free. Call before the target pool is built (a speculative worker's ``__init__``)."""
    _reserves[name] = max(int(nbytes), 0)


def last_plan() -> card_kv.CardKVPlan | None:
    return _plans[-1] if _plans else None


def reset() -> None:
    """Forget runners, reserves and plans (tests)."""
    _loaded.clear()
    _reserves.clear()
    _building.clear()
    _plans.clear()


# --- Which runners are covered ----------------------------------------------------------------------------------


def runner_backends(runner) -> tuple:
    """The (prefill, decode) attention backends ``runner`` will build: a draft's own backend when it has one."""
    draft = getattr(runner, "draft_attention_backend", None)
    if getattr(runner, "is_draft_worker", False) and draft:
        return (draft, draft)
    from sglang.srt.runtime_context import attention_backends

    return tuple(attention_backends())


def card_open() -> bool:
    """Whether this process opened a card (``init_backend`` ran in a scheduler worker)."""
    import torch

    if not hasattr(torch, "spyre"):
        return False
    from sglang.srt.platforms import current_platform

    return bool(getattr(current_platform, "_spyre_backend_inited", False))


def page_device():
    """Where the pool allocates its pages: the card this rank opened."""
    import torch

    return torch.device("spyre")


def card_memory() -> tuple[int, int] | None:
    """``(free, total)`` bytes of this rank's card, or None if the runtime cannot say."""
    import torch

    try:
        device = torch.device("spyre", torch.accelerator.current_device_index())
        free, total = torch.accelerator.get_memory_info(device)
        return int(free), int(total)
    except Exception as e:  # stubbed torch_spyre (card-free tests) or an older runtime
        logger.warning("Spyre KV cache: card memory unavailable (%s)", e)
        return None


def why_not_covered(runner) -> str | None:
    """Why ``runner`` keeps SGLang's own KV sizing and buffers, or None when the card pool covers it."""
    if os.environ.get("SGLANG_SPYRE_HOST_BODY") == "1":
        return "card-free host body (SGLANG_SPYRE_HOST_BODY=1)"
    backends = runner_backends(runner)
    if any(b != "spyre_paged" for b in backends):
        return f"attention backends {backends} are not spyre_paged"
    from sglang_spyre_backend.hf_adapters import uses_hf_adapters

    if uses_hf_adapters(runner.server_args):
        return "an HF-adapters model"
    from sglang_spyre_backend import encoder

    if encoder.is_spyre_encoder(runner.model):
        return "an encoder"
    try:
        from sglang.srt.configs.hybrid_arch import mambaish_config

        if mambaish_config(runner.model_config) is not None:
            return "a hybrid linear-attention model (its pool holds the recurrent state too)"
    except ImportError:
        pass
    if getattr(runner, "use_mla_backend", False):
        return "an MLA model"
    if getattr(runner, "is_hybrid_swa", False):
        return "SGLang's hybrid sliding-window pool"
    dtype = getattr(runner, "kv_cache_dtype", None)
    if getattr(dtype, "itemsize", PAGE_ITEMSIZE) < PAGE_ITEMSIZE:
        return f"a quantized KV cache ({dtype})"
    if not card_open():
        return "no card is open in this process"
    return None


def layer_geometry(model) -> dict[int, card_kv.LayerKV] | None:
    """``layer_id -> LayerKV`` of ``model``'s RadixAttention layers on this rank, or None when there are none or
    one layer id has two geometries."""
    from sglang.srt.layers.radix_attention import RadixAttention

    layers: dict[int, card_kv.LayerKV] = {}
    for m in model.modules():
        if not isinstance(m, RadixAttention):
            continue
        if m.qk_head_dim != m.v_head_dim:
            return None  # the backend refuses these
        g = card_kv.LayerKV(kv_heads=int(m.tp_k_head_num), head_dim=int(m.qk_head_dim), q_heads=int(m.tp_q_head_num))
        if layers.setdefault(int(m.layer_id), g) != g:
            return None
    return layers or None


def staging_rows(server_args, context_len: int) -> int:
    """The attention backends' staging rows (``SpyreAttentionBackend.staging_rows``)."""
    chunk = getattr(server_args, "chunked_prefill_size", None)
    budget = chunk if chunk and chunk > 0 else context_len
    return max(int(min(budget, context_len)), int(getattr(server_args, "max_running_requests", None) or 1)) + 1


def staging_buffers_per_layer() -> int:
    """q, out and the grouped-dispatch buffer on the port; q and out on the legacy path."""
    from sglang_spyre_backend import attn_select

    return 2 if attn_select.legacy() else 3


def runner_kv(runner, layers: dict[int, card_kv.LayerKV]) -> card_kv.RunnerKV:
    return card_kv.RunnerKV(
        name="draft" if getattr(runner, "is_draft_worker", False) else "target",
        layers=tuple(layers[i] for i in sorted(layers)),
        staging_rows=staging_rows(runner.server_args, int(runner.model_config.context_len)),
        staging_buffers_per_layer=staging_buffers_per_layer(),
    )


def covered_geometry(runner) -> dict[int, card_kv.LayerKV] | None:
    """The geometry the card pool allocates for ``runner``, or None (logged) when it is not covered."""
    reason = why_not_covered(runner)
    layers = None if reason else layer_geometry(runner.model)
    if layers is None:
        logger.info(
            "Spyre KV cache: SGLang sizing for the %s model: %s",
            "draft" if getattr(runner, "is_draft_worker", False) else "target",
            reason or "no RadixAttention layers of one geometry",
        )
    return layers


# --- The plan ---------------------------------------------------------------------------------------------------


def mem_fraction_static() -> float:
    from sglang.srt.runtime_context import get_schedule

    value = get_schedule().mem_fraction_static
    return float(value) if value else DEFAULT_FRACTION


def _min_over_ranks(value: int) -> int:
    """All ranks must build the same pool (SGLang's own profile takes the minimum over the world group)."""
    import torch
    from sglang.srt.runtime_context import get_parallel

    parallel = get_parallel()
    if parallel.launch_world_size <= 1:
        return value
    t = torch.tensor([value], dtype=torch.int64)
    torch.distributed.all_reduce(t, op=torch.distributed.ReduceOp.MIN, group=parallel.world_group.cpu_group)
    return int(t.item())


def _draft_runners(target) -> list:
    out = []
    for ref in _loaded:
        r = ref()
        if r is not None and r is not target and getattr(r, "is_draft_worker", False):
            out.append(r)
    return out


def plan_target(runner, page_size: int) -> card_kv.CardKVPlan:
    """The card plan for ``runner`` (a covered target) and the covered drafts loaded beside it. Collective over
    the ranks: every rank calls it, and every rank raises when one has no room."""
    runners = [runner_kv(runner, covered_geometry(runner))]
    for draft in _draft_runners(runner):
        layers = covered_geometry(draft)
        if layers is not None:
            runners.append(runner_kv(draft, layers))
    reserves = [card_kv.Reserve(n, b) for n, b in _reserves.items()]
    info = card_memory()
    error, result = None, None
    if info is None:
        error = card_kv.CardKVError("Spyre KV cache: the card's free memory could not be read")
    else:
        try:
            result = card_kv.plan(
                free=info[0],
                total=info[1],
                fraction=mem_fraction_static(),
                page_size=int(page_size),
                itemsize=PAGE_ITEMSIZE,
                runners=runners,
                reserves=reserves,
            )
        except card_kv.CardKVError as e:
            error = e
    agreed = _min_over_ranks(result.pages if result is not None else 0)
    if error is not None:
        raise error
    if agreed < card_kv.MIN_PAGES:
        raise card_kv.CardKVError(
            "Spyre KV cache: another tensor-parallel rank's card has no room for the KV cache (see its log)"
        )
    if agreed != result.pages:
        import dataclasses

        result = dataclasses.replace(result, pages=agreed)
    _plans.append(result)
    logger.info("%s", result.describe())
    return result


# --- SGLang seams -----------------------------------------------------------------------------------------------


def building():
    """The runner whose pool is being built and its covered geometry, or None."""
    return _building[-1] if _building else None


@contextlib.contextmanager
def _building_pool(runner):
    layers = covered_geometry(runner)
    _building.append(None if layers is None else (runner, layers))
    try:
        yield
    finally:
        _building.pop()


def _resolve_from_card(kvc, runner):
    """SGLang's ``_resolve_memory_pool_config`` with the card plan in place of the host-memory profile."""
    from sglang.srt.model_executor.pool_configurator import create_memory_pool_configurator
    from sglang.srt.runtime_context import get_schedule

    p = plan_target(runner, kvc.page_size)
    user = get_schedule().max_total_tokens
    if user is not None and int(user) > p.tokens:
        logger.warning(
            "Spyre KV cache: --max-total-tokens %d is more than the card holds; using %d.", int(user), p.tokens
        )
    tokens = kvc._apply_token_constraints(p.tokens)
    configurator = create_memory_pool_configurator(kvc)
    config = configurator.calculate_pool_sizes_from_max_tokens(tokens, get_schedule().page_size)
    config.max_running_requests = kvc.resolve_max_num_reqs(config.max_total_num_tokens)
    config = configurator.finalize_with_max_running_requests(config)
    config.mem_fraction_static = get_schedule().mem_fraction_static
    need = card_kv.full_batch_pages(
        max_running_requests=config.max_running_requests,
        context_len=int(kvc.model_config.context_len),
        page_size=int(kvc.page_size),
    )
    pages = config.max_total_num_tokens // int(kvc.page_size) + 1
    if pages < need:
        logger.warning(
            "Spyre KV cache: %d pages hold fewer than the %d that %d requests at context_len=%d need; requests "
            "will queue for pages. Raise --mem-fraction-static or lower --max-running-requests / --context-length.",
            pages,
            need,
            config.max_running_requests,
            int(kvc.model_config.context_len),
        )
    return config


def returns_sparse_sizing(resolve) -> bool:
    """Whether SGLang's ``_resolve_memory_pool_config`` returns ``(config, sparse_kv_hbm_sizing)`` (SGLang 1.0)
    rather than the config alone (0.5.23)."""
    annotation = getattr(resolve, "__annotations__", {}).get("return", "")
    return str(annotation).replace(" ", "").lower().startswith("tuple[")


def install() -> None:
    """Wrap ``ModelRunner.alloc_memory_pool`` and ``KVCacheConfigurator._resolve_memory_pool_config``.
    Idempotent; called by the load hook (``custom_ops``) at the first model load of a worker."""
    if _installed[0]:
        return
    from sglang.srt.mem_cache.kv_cache_configurator import KVCacheConfigurator
    from sglang.srt.model_executor.model_runner import ModelRunner

    original_alloc = getattr(ModelRunner, "alloc_memory_pool", None)
    original_resolve = getattr(KVCacheConfigurator, "_resolve_memory_pool_config", None)
    if original_alloc is None or original_resolve is None:
        # Not SGLang's ModelRunner/KVCacheConfigurator as this module knows them (another SGLang version, or a
        # test's stand-in runner): leave SGLang's own sizing and pools in place.
        logger.warning("Spyre KV cache: SGLang's pool seams are missing, the KV pool keeps SGLang's sizing")
        return

    def alloc_memory_pool(self, *args, **kwargs):
        with _building_pool(self):
            return original_alloc(self, *args, **kwargs)

    pair = returns_sparse_sizing(original_resolve)

    def _resolve_memory_pool_config(self, pre_model_load_memory):
        current = building()
        if current is None or current[0].model is not self.model or self.is_draft_worker:
            return original_resolve(self, pre_model_load_memory)
        config = _resolve_from_card(self, current[0])
        # No fused sparse-KV allocation on the card.
        return (config, None) if pair else config

    ModelRunner.alloc_memory_pool = alloc_memory_pool
    KVCacheConfigurator._resolve_memory_pool_config = _resolve_memory_pool_config
    _installed[0] = True


__all__ = [
    "building",
    "covered_geometry",
    "install",
    "last_plan",
    "layer_geometry",
    "note_loaded",
    "plan_target",
    "reserve",
    "reset",
    "staging_rows",
    "why_not_covered",
]
