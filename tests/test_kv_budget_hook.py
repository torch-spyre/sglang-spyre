"""After load, the worker caps SGLang's token count at the card's KV budget (card-free).

``kv_plan.plan_after_load`` runs in the load hook. Here SGLang 0.5.23's own RuntimeContext is published (so the
override is the real one, the one ``/server_info`` reports), the model is a stack of real ``RadixAttention``
layers, and only the card's free memory is faked.
"""

from __future__ import annotations

import logging
from types import SimpleNamespace

import pytest
import torch

pytest.importorskip("sglang.srt.runtime_context")

from sglang.srt.layers.radix_attention import RadixAttention  # noqa: E402
from sglang.srt.runtime_context import get_context, get_schedule  # noqa: E402
from sglang.test.test_utils import published_topology  # noqa: E402

from sglang_spyre_backend import attn_select, card_memory, kv_plan  # noqa: E402
from sglang_spyre_backend import spyre_attention as sa  # noqa: E402
from sglang_spyre_backend.kv_budget import (  # noqa: E402
    GiB,
    KVBudgetError,
    KVLayout,
    plan_kv_pages,
    staging_bytes,
)

FREE, TOTAL = 100_562_034_688, 96 * GiB  # the micro model's card after load
PAGE, ROWS = 128, 513


@pytest.fixture(autouse=True)
def setup(monkeypatch):
    kv_plan.reset()
    try:
        torch.device("spyre")
    except RuntimeError:
        torch.utils.rename_privateuse1_backend("spyre")
    monkeypatch.delenv("SGLANG_SPYRE_HOST_BODY", raising=False)
    monkeypatch.setattr(card_memory, "card_is_open", lambda: True)
    monkeypatch.setattr(card_memory, "card_memory_info", lambda: (FREE, TOTAL))
    monkeypatch.setattr("sglang.srt.configs.hybrid_arch.mambaish_config", lambda model_config: None)
    # A plan replaces SGLang's KV profile: put the class attribute back after each case.
    from sglang.srt.mem_cache.kv_cache_configurator import KVCacheConfigurator

    monkeypatch.setattr(KVCacheConfigurator, "_profile_available_bytes", KVCacheConfigurator._profile_available_bytes)
    yield
    kv_plan.reset()


def _published(**fields):
    """Publish SGLang's resolved configuration for the README's engine: what the plan reads (the config bags)."""
    resolved = dict(device="cpu", attention_backend="spyre_paged", page_size=PAGE, disable_hybrid_swa_memory=True,
                    mem_fraction_static=0.9, chunked_prefill_size=512, max_running_requests=1)
    resolved.update(fields)
    return published_topology(**resolved)


def _runner(layers=4, first_layer=0, kv_heads=8, q_heads=32, head=128, is_draft=False, draft_attention_backend=None,
            hybrid_swa=False, **args):
    # The ServerArgs record holds the operator's input: the README's staging inputs (the backends read these off
    # the record), and nothing for the fields the platform defaults by declaration (attention backend, page size,
    # SWA pool), which the plan reads from the bags.
    server_args = dict(attention_backend=None, page_size=None, chunked_prefill_size=512, max_running_requests=1,
                       disable_hybrid_swa_memory=False)
    server_args.update(args)
    model = torch.nn.ModuleList(
        RadixAttention(num_heads=q_heads, head_dim=head, scaling=head**-0.5, num_kv_heads=kv_heads, layer_id=i)
        for i in range(first_layer, first_layer + layers)
    )
    return SimpleNamespace(
        server_args=SimpleNamespace(**server_args),
        model_config=SimpleNamespace(context_len=2048, is_hybrid_swa=hybrid_swa),
        model=model,
        is_draft_worker=is_draft,
        draft_attention_backend=draft_attention_backend,
    )


def _expected_plan(layer_sets, fraction=0.9, free=FREE):
    buffers = 2 if attn_select.legacy() else 3
    layout = KVLayout.uniform(num_layers=sum(n for n, _ in layer_sets), num_kv_heads=8, head_dim=128, page_size=PAGE,
                              itemsize=2)
    staging = sum(staging_bytes(layers=[(q, 128)] * n, rows=ROWS, buffers_per_layer=buffers, itemsize=2)
                  for n, q in layer_sets)
    return plan_kv_pages(free=free, total=TOTAL, layout=layout, fraction=fraction, staging_bytes=staging)


def test_with_no_user_value_the_cap_is_the_plan():
    """Without a card: SGLang's max_total_tokens becomes (pages - 1) x page_size, through the logged override."""
    with _published(mem_fraction_static=0.9):
        plan = kv_plan.plan_after_load(_runner())
        assert plan == _expected_plan([(4, 32)])
        assert plan.tokens == (plan.pages - 1) * PAGE
        assert 29_400 < plan.pages <= 29_508  # the worked example less the staging buffers
        assert get_schedule().max_total_tokens == plan.tokens
        assert get_context().overrides_log() == [("spyre-kv-budget", {"max_total_tokens": plan.tokens})]
        assert get_context().resolved_server_args_dict()["max_total_tokens"] == plan.tokens


def test_a_user_value_below_the_plan_is_kept():
    with _published(mem_fraction_static=0.9, max_total_tokens=65_536):
        kv_plan.plan_after_load(_runner())
        assert get_schedule().max_total_tokens == 65_536


def test_a_user_value_above_the_plan_is_lowered_with_a_warning(caplog):
    with _published(mem_fraction_static=0.9, max_total_tokens=10_000_000):
        with caplog.at_level(logging.WARNING, logger=kv_plan.__name__):
            plan = kv_plan.plan_after_load(_runner())
        assert get_schedule().max_total_tokens == plan.tokens
        assert f"max_total_tokens=10000000 is larger than the Spyre KV budget of {plan.tokens} tokens" in caplog.text


def test_the_resolved_mem_fraction_static_is_used():
    with _published(mem_fraction_static=0.5):
        plan = kv_plan.plan_after_load(_runner())
        assert plan.fraction == 0.5
        assert plan == _expected_plan([(4, 32)], fraction=0.5)


def test_a_card_too_full_for_two_pages_stops_startup_and_overrides_nothing():
    with _published(mem_fraction_static=0.02):
        with pytest.raises(KVBudgetError, match="mem_fraction_static=0.02"):
            kv_plan.plan_after_load(_runner())
        assert get_context().overrides_log() == []


def test_a_batch_larger_than_the_cache_warns(caplog, monkeypatch):
    monkeypatch.setattr(card_memory, "card_memory_info", lambda: (TOTAL - int(0.85 * TOTAL), TOTAL))
    with _published(mem_fraction_static=0.9, max_running_requests=4096):
        with caplog.at_level(logging.WARNING, logger=kv_plan.__name__):
            kv_plan.plan_after_load(_runner(layers=40, max_running_requests=4096))
        assert "requests queue for pages" in caplog.text


def test_the_draft_shares_the_targets_page_count():
    """Target and draft load before either pool is built: the draft's plan counts both, and the user's value is the
    one read before the first override."""
    with _published(mem_fraction_static=0.9, max_total_tokens=10_000_000):
        target = kv_plan.plan_after_load(_runner())
        draft = kv_plan.plan_after_load(_runner(layers=1, first_layer=4, is_draft=True))
        assert draft == _expected_plan([(4, 32), (1, 32)])
        assert draft.pages < target.pages
        assert get_schedule().max_total_tokens == draft.tokens
        assert [e.is_draft for e in kv_plan.pending()] == [False, True]


@pytest.mark.parametrize(
    ("published", "runner", "patch", "reason"),
    [
        ({}, {}, "host_body", "card-free host body"),
        ({"attention_backend": "torch_native"}, {}, None, "not spyre_paged"),
        ({"decode_attention_backend": "torch_native"}, {}, None, "not spyre_paged"),
        ({}, {"is_draft": True, "draft_attention_backend": "torch_native"}, None, "not spyre_paged"),
        ({}, {}, "closed", "card is not open"),
        ({}, {}, "hybrid", "hybrid linear-attention"),
        ({"disable_hybrid_swa_memory": False}, {"hybrid_swa": True}, None, "hybrid SWA pool"),
    ],
)
def test_uncovered_runners_record_nothing(monkeypatch, published, runner, patch, reason, caplog):
    if patch == "host_body":
        monkeypatch.setenv("SGLANG_SPYRE_HOST_BODY", "1")
    if patch == "closed":
        monkeypatch.setattr(card_memory, "card_is_open", lambda: False)
    if patch == "hybrid":
        monkeypatch.setattr("sglang.srt.configs.hybrid_arch.mambaish_config", lambda model_config: object())
    with _published(**published):
        with caplog.at_level(logging.INFO, logger=kv_plan.__name__):
            assert kv_plan.plan_after_load(_runner(**runner)) is None
        assert reason in caplog.text
        assert kv_plan.pending() == []
        assert get_context().overrides_log() == []


def test_the_plan_reads_what_sglang_resolved_not_the_operators_input():
    """The platform defaults the attention backend, the page size and the SWA pool by declaration, so the record
    keeps the operator's None / False. The plan reads the resolved values, so a launch that relies on those
    defaults, a sliding-window model included, still gets its KV cache sized from the card."""
    runner = _runner(hybrid_swa=True)
    assert runner.server_args.attention_backend is None and runner.server_args.page_size is None
    with _published():
        plan = kv_plan.plan_after_load(runner)
        assert plan == _expected_plan([(4, 32)])
        assert kv_plan.pending()[0].page_size == PAGE


def test_the_staging_rows_follow_the_chunk_size_sglang_resolved():
    """A defaulted chunk size is not on the record (it keeps the operator's None). The plan reserves staging for the
    resolved one, as the backends allocate it, not for the whole context."""
    with _published(chunked_prefill_size=1024):
        kv_plan.plan_after_load(_runner(chunked_prefill_size=None))
        assert kv_plan.pending()[0].staging_rows == 1025


def test_host_memory_does_not_limit_a_planned_pool(monkeypatch):
    """SGLang profiles free host memory for its CPU device. With a plan the profile reports twice the plan's bytes
    without looking at the host, so SGLang's own token count (its MHA cost per token: K and V of every layer) comes
    out at least the plan's and the cap sets the size."""
    from sglang.srt.mem_cache import kv_cache_configurator as kvc

    def host_profile(*args, **kwargs):
        raise AssertionError("the host was profiled")

    monkeypatch.setattr(kvc, "get_available_gpu_memory", host_profile)
    with _published(mem_fraction_static=0.9):
        plan = kv_plan.plan_after_load(_runner(layers=4, kv_heads=8, head=128))
        profiled = kvc.KVCacheConfigurator._profile_available_bytes(SimpleNamespace(), 0)
    sglang_cost_per_token = 4 * 8 * 128 * 2 * 2  # layers x kv heads x head dim x (K, V) x fp16
    assert profiled == 2 * plan.kv_bytes
    assert profiled // sglang_cost_per_token >= 2 * plan.tokens


def test_without_a_plan_sglangs_own_profile_runs(monkeypatch):
    from sglang.srt.mem_cache.kv_cache_configurator import KVCacheConfigurator

    monkeypatch.setattr(KVCacheConfigurator, "_profile_available_bytes", lambda self, pre: 7 * GiB)
    kv_plan._profile_from_the_plan()
    kv_plan._profile_from_the_plan()  # installed once
    assert KVCacheConfigurator._profile_available_bytes(SimpleNamespace(), 0) == 7 * GiB


def _tensor_parallel(monkeypatch, other_rank_pages=None, group_error=None):
    """A two-rank TP group whose other rank plans ``other_rank_pages``; or a TP group that fails to resolve."""
    import sglang.srt.distributed.parallel_state as ps

    def get_tp_group():
        if group_error is not None:
            raise group_error
        return SimpleNamespace(world_size=2, cpu_group=object())

    def all_reduce(tensor, op=None, group=None):
        tensor.fill_(min(int(tensor.item()), other_rank_pages))

    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(ps, "get_tp_group", get_tp_group)
    monkeypatch.setattr(torch.distributed, "all_reduce", all_reduce)


def test_the_ranks_take_the_smallest_plan_and_the_log_says_so(monkeypatch, caplog):
    own = _expected_plan([(4, 32)])
    _tensor_parallel(monkeypatch, other_rank_pages=own.pages - 100)
    with _published(mem_fraction_static=0.9):
        with caplog.at_level(logging.INFO, logger=kv_plan.__name__):
            plan = kv_plan.plan_after_load(_runner())
        assert plan.pages == own.pages - 100
        assert get_schedule().max_total_tokens == plan.tokens
    assert "limited by another tensor-parallel rank" in caplog.text


def test_a_tp_group_that_fails_to_resolve_is_an_error_not_a_lone_plan(monkeypatch):
    _tensor_parallel(monkeypatch, group_error=AssertionError("tensor model parallel group is not initialized"))
    with _published(mem_fraction_static=0.9):
        with pytest.raises(AssertionError, match="not initialized"):
            kv_plan.plan_after_load(_runner())
        assert get_context().overrides_log() == []


def test_the_pool_sglang_builds_from_the_cap_holds_exactly_the_planned_pages(monkeypatch):
    """The configurator's token count (the cap) gives a pool of plan.pages pages, on the card."""
    from sglang_spyre_backend.memory_pool import SpyreMHATokenToKVPool

    impl = sa.SpyreHeadMajorAttention if attn_select.legacy() else sa.SpyreAttentionImpl
    devices = []

    def allocate_pages(num_pages, num_kv_heads, block_size, head_size, dtype, device):
        devices.append(device)
        shape = (num_pages, num_kv_heads, block_size, head_size)
        return sa.SpyrePagedKVCache(torch.empty(shape, dtype=dtype), torch.empty(shape, dtype=dtype))

    monkeypatch.setattr(impl, "allocate_pages", staticmethod(allocate_pages))
    with _published(mem_fraction_static=0.9):
        plan = kv_plan.plan_after_load(_runner(layers=2))
        pool = SpyreMHATokenToKVPool(
            get_schedule().max_total_tokens, page_size=PAGE, dtype=torch.float16, head_num=8, head_dim=128,
            layer_num=2, device="cpu", enable_memory_saver=False, start_layer=0, end_layer=1, enable_alt_stream=False,
        )
    assert pool.owns_pages and pool.num_pages == plan.pages
    assert {torch.device(d).type for d in devices} == {"spyre"}
