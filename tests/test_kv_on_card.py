"""Card-free: the KV cache sized from and owned on the card (kv_on_card, memory_pool, both attention paths).

The card's memory, the page allocation and the rank collective are stood in for; SGLang's pool, constraint path
and RadixAttention are real.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

pytest.importorskip("sglang")

from sglang_spyre_backend import card_kv, kv_on_card  # noqa: E402
from sglang_spyre_backend.card_kv import GiB, LayerKV  # noqa: E402

PAGE = 64


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    kv_on_card.reset()
    monkeypatch.delenv("SGLANG_SPYRE_HOST_BODY", raising=False)
    yield
    kv_on_card.reset()


def _host_pages(num_pages, kv_heads, page_size, head_dim, device):
    from sglang_spyre_backend.spyre_attention import SpyrePagedKVCache

    shape = (num_pages, kv_heads, page_size, head_dim)
    return SpyrePagedKVCache(torch.zeros(shape, dtype=torch.float16), torch.zeros(shape, dtype=torch.float16))


def _radix(layer_id, q_heads=4, kv_heads=2, head_dim=64):
    from sglang.srt.layers.radix_attention import RadixAttention

    return RadixAttention(q_heads, head_dim, head_dim**-0.5, kv_heads, layer_id)


def _model(*layers):
    m = torch.nn.Module()
    m.layers = torch.nn.ModuleList(layers)
    return m


class _Runner(SimpleNamespace):
    """A ModelRunner stand-in (weak-referenceable, as ModelRunner is)."""

    __slots__ = ("__weakref__",)


def _runner(model, *, draft=False, backend=None):
    return _Runner(
        model=model,
        server_args=SimpleNamespace(chunked_prefill_size=128, max_running_requests=2, json_model_override_args=None),
        model_config=SimpleNamespace(context_len=1024, hf_config=None),
        is_draft_worker=draft,
        draft_attention_backend=backend,
        use_mla_backend=False,
        is_hybrid_swa=False,
        kv_cache_dtype=torch.float16,
    )


@pytest.fixture()
def covered(monkeypatch):
    """Every runner is covered: spyre_paged, card open, not hybrid."""
    monkeypatch.setattr("sglang.srt.runtime_context.attention_backends", lambda: ("spyre_paged", "spyre_paged"))
    monkeypatch.setattr(kv_on_card, "card_open", lambda: True)
    monkeypatch.setattr("sglang.srt.configs.hybrid_arch.mambaish_config", lambda cfg: None)
    monkeypatch.setattr(kv_on_card, "mem_fraction_static", lambda: 0.9)
    monkeypatch.setattr(kv_on_card, "_min_over_ranks", lambda v: v)


def test_geometry_per_layer_keeps_two_shapes():
    """Gemma-4-like: sliding layers and full layers of different heads / head size."""
    model = _model(_radix(0, 8, 4, 128), _radix(1, 8, 1, 256), _radix(2, 8, 4, 128))
    g = kv_on_card.layer_geometry(model)
    assert g == {0: LayerKV(4, 128, 8), 1: LayerKV(1, 256, 8), 2: LayerKV(4, 128, 8)}
    assert kv_on_card.layer_geometry(_model()) is None


def test_staging_rows_match_the_backend_rule():
    args = SimpleNamespace(chunked_prefill_size=512, max_running_requests=32)
    assert kv_on_card.staging_rows(args, 4096) == 513
    args = SimpleNamespace(chunked_prefill_size=None, max_running_requests=None)
    assert kv_on_card.staging_rows(args, 256) == 257
    args = SimpleNamespace(chunked_prefill_size=64, max_running_requests=128)
    assert kv_on_card.staging_rows(args, 4096) == 129


@pytest.mark.parametrize(
    "change, reason",
    [
        (lambda r, mp: mp.setenv("SGLANG_SPYRE_HOST_BODY", "1"), "card-free host body"),
        (lambda r, mp: mp.setattr("sglang.srt.runtime_context.attention_backends", lambda: ("torch_native",) * 2),
         "not spyre_paged"),
        (lambda r, mp: setattr(r, "use_mla_backend", True), "MLA"),
        (lambda r, mp: setattr(r, "is_hybrid_swa", True), "hybrid sliding-window"),
        (lambda r, mp: setattr(r, "kv_cache_dtype", torch.float8_e4m3fn), "quantized"),
        (lambda r, mp: mp.setattr("sglang.srt.configs.hybrid_arch.mambaish_config", lambda c: object()),
         "hybrid linear-attention"),
        (lambda r, mp: mp.setattr(kv_on_card, "card_open", lambda: False), "no card"),
        (lambda r, mp: mp.setattr("sglang_spyre_backend.hf_adapters.uses_hf_adapters", lambda a: True),
         "HF-adapters"),
    ],
)
def test_excluded_runners_keep_sglang_sizing(covered, monkeypatch, change, reason):
    runner = _runner(_model(_radix(0)))
    assert kv_on_card.why_not_covered(runner) is None
    change(runner, monkeypatch)
    assert reason in kv_on_card.why_not_covered(runner)
    assert kv_on_card.covered_geometry(runner) is None


def test_draft_backend_decides_for_the_draft(covered):
    draft = _runner(_model(_radix(4)), draft=True, backend="triton")
    assert "not spyre_paged" in kv_on_card.why_not_covered(draft)
    draft.draft_attention_backend = "spyre_paged"
    assert kv_on_card.why_not_covered(draft) is None


def test_plan_covers_target_draft_and_reserves(covered, monkeypatch):
    monkeypatch.setattr(kv_on_card, "card_memory", lambda: (60 * GiB, 80 * GiB))
    target = _runner(_model(*[_radix(i) for i in range(4)]))
    draft = _runner(_model(_radix(4)), draft=True, backend="spyre_paged")
    kv_on_card.note_loaded(target)
    kv_on_card.note_loaded(draft)
    kv_on_card.reserve("DFLASH drafter", GiB)
    p = kv_on_card.plan_target(target, PAGE)
    per_layer_page = 2 * 2 * PAGE * 128  # K+V, 2 heads, 64 tokens, 128-byte rows
    assert p.bytes_per_page == 5 * per_layer_page
    assert p.runners == ("target", "draft")
    assert [r.name for r in p.reserves] == ["DFLASH drafter"]
    staging = 5 * 3 * 129 * 4 * 128 if not _legacy() else 5 * 2 * 129 * 4 * 128
    assert p.staging == staging
    assert p.pages_by_budget == (int(80 * GiB * 0.9) - 20 * GiB - staging - GiB) // p.bytes_per_page
    # Five layers: few large tensors, so the 16 GiB regions bound it (the spyre-inference shallow-model case).
    assert p.pages == p.pages_by_region < p.pages_by_budget
    assert kv_on_card.last_plan() is p


def _legacy():
    from sglang_spyre_backend import attn_select

    return attn_select.legacy()


def test_plan_takes_the_smallest_rank(covered, monkeypatch):
    monkeypatch.setattr(kv_on_card, "card_memory", lambda: (60 * GiB, 80 * GiB))
    monkeypatch.setattr(kv_on_card, "_min_over_ranks", lambda v: 1000)
    p = kv_on_card.plan_target(_runner(_model(_radix(0))), PAGE)
    assert p.pages == 1000 and p.tokens == 999 * PAGE


def test_plan_errors_on_every_rank(covered, monkeypatch):
    monkeypatch.setattr(kv_on_card, "card_memory", lambda: (60 * GiB, 80 * GiB))
    monkeypatch.setattr(kv_on_card, "_min_over_ranks", lambda v: 0)  # another rank had no room
    with pytest.raises(card_kv.CardKVError, match="another tensor-parallel rank"):
        kv_on_card.plan_target(_runner(_model(_radix(0))), PAGE)
    monkeypatch.setattr(kv_on_card, "card_memory", lambda: (5 * GiB, 80 * GiB))  # this rank: weights past 90%
    with pytest.raises(card_kv.CardKVError, match="no room"):
        kv_on_card.plan_target(_runner(_model(_radix(0))), PAGE)


class _Constraints:
    """The configurator surface ``_resolve_from_card`` uses, with SGLang's user-cap rule."""

    page_size = PAGE
    model_config = SimpleNamespace(context_len=1024)

    def __init__(self, user):
        self.user = user

    def _apply_token_constraints(self, tokens):
        return tokens if self.user is None else min(tokens, self.user)

    def resolve_max_num_reqs(self, tokens):
        return 2


def _fake_configurator(monkeypatch, schedule):
    class _Conf:
        def __init__(self, kvc):
            pass

        def calculate_pool_sizes_from_max_tokens(self, tokens, page_size):
            return SimpleNamespace(max_total_num_tokens=tokens // page_size * page_size)

        def finalize_with_max_running_requests(self, config):
            return config

    monkeypatch.setattr("sglang.srt.model_executor.pool_configurator.create_memory_pool_configurator", _Conf)
    monkeypatch.setattr("sglang.srt.runtime_context.get_schedule", lambda: schedule)


@pytest.mark.parametrize("user", [None, 640, 10**9])
def test_max_total_tokens_caps_the_card_plan(covered, monkeypatch, user):
    monkeypatch.setattr(kv_on_card, "card_memory", lambda: (60 * GiB, 80 * GiB))
    _fake_configurator(monkeypatch, SimpleNamespace(max_total_tokens=user, page_size=PAGE, mem_fraction_static=0.9))
    runner = _runner(_model(_radix(0)))
    config = kv_on_card._resolve_from_card(_Constraints(user), runner)
    planned = kv_on_card.last_plan().tokens
    assert config.max_total_num_tokens == (planned if user is None else min(user, planned))
    assert config.max_running_requests == 2


def _pool(layer_num=3, size=8 * PAGE, start_layer=0):
    from sglang_spyre_backend.memory_pool import SpyreMHATokenToKVPool

    return SpyreMHATokenToKVPool(
        size,
        page_size=PAGE,
        dtype=torch.float16,
        head_num=2,
        head_dim=64,
        layer_num=layer_num,
        device="cpu",
        enable_memory_saver=False,
        start_layer=start_layer,
        end_layer=start_layer + layer_num - 1,
        enable_kv_cache_copy=True,
    )


@pytest.fixture()
def host_pages(monkeypatch):
    from sglang_spyre_backend import attention

    calls = []

    def alloc(*a):
        calls.append(a)
        return _host_pages(*a)

    monkeypatch.setattr(attention, "allocate_layer_pages", alloc)
    monkeypatch.setattr(kv_on_card, "page_device", lambda: torch.device("cpu"))
    monkeypatch.setattr(kv_on_card, "card_memory", lambda: (60 * GiB, 80 * GiB))
    return calls


def test_pool_owns_card_pages_without_host_buffers(covered, host_pages):
    model = _model(_radix(0, 8, 4, 128), _radix(1, 8, 1, 256), _radix(2, 8, 4, 128))
    runner = _runner(model)
    with kv_on_card._building_pool(runner):
        pool = _pool()
    assert pool.owns_card_pages
    assert pool.num_pages == 9
    # One allocation per layer at that layer's own geometry, nothing else.
    assert [a[:4] for a in host_pages] == [(9, 4, PAGE, 128), (9, 1, PAGE, 256), (9, 4, PAGE, 128)]
    assert [tuple(t.shape) for t in pool.k_buffer] == [(9, 4, PAGE, 128), (9, 1, PAGE, 256), (9, 4, PAGE, 128)]
    assert pool.k_data_ptrs is None and pool.data_ptrs is None
    k, v = pool.layer_pages(1)
    assert k is pool.k_buffer[1] and v is pool.v_buffer[1]
    with pytest.raises(NotImplementedError, match="spyre_paged"):
        pool.set_kv_buffer(None, torch.zeros(1, dtype=torch.int64), None, None)
    with pytest.raises(NotImplementedError, match="spyre_paged"):
        pool.move_kv_cache(torch.zeros(1, dtype=torch.int64), torch.zeros(1, dtype=torch.int64))


def test_pool_refuses_pages_that_no_longer_fit(covered, host_pages, monkeypatch):
    monkeypatch.setattr(kv_on_card, "card_memory", lambda: (1 << 20, 80 * GiB))
    with kv_on_card._building_pool(_runner(_model(_radix(0), _radix(1), _radix(2)))):
        with pytest.raises(card_kv.CardKVError, match="no longer fit"):
            _pool()


def test_pool_keeps_sglang_buffers_when_not_covered(covered, host_pages, monkeypatch):
    monkeypatch.setattr(kv_on_card, "card_open", lambda: False)
    with kv_on_card._building_pool(_runner(_model(_radix(0), _radix(1), _radix(2)))):
        pool = _pool()
    assert not pool.owns_card_pages and not host_pages
    assert tuple(pool.k_buffer[0].shape) == (9 * PAGE, 2, 64)
    # Outside any covered build (a test, a hybrid's sub-pool): SGLang's buffers too.
    assert not _pool().owns_card_pages


def test_pool_layer_mismatch_keeps_sglang_buffers(covered, host_pages):
    with kv_on_card._building_pool(_runner(_model(_radix(0), _radix(1)))):
        pool = _pool(layer_num=3)
    assert not pool.owns_card_pages


def test_backend_reads_the_pool_pages(covered, host_pages):
    from sglang_spyre_backend import attention

    model = _model(_radix(0, 4, 2, 64), _radix(1, 4, 2, 64))
    with kv_on_card._building_pool(_runner(model)):
        pool = _pool(layer_num=2)
    backend = attention.SpyreAttentionBackend.__new__(attention.SpyreAttentionBackend)
    backend.token_to_kv_pool = pool
    backend.num_pages, backend.block_size = pool.num_pages, PAGE
    backend.model_dtype, backend.device = torch.float16, torch.device("cpu")
    spec = SimpleNamespace(num_kv_heads=2, head_size=64)
    cache = backend._layer_pages(model.layers[1], spec)
    assert cache.k_pages is pool.k_buffer[1] and cache.v_pages is pool.v_buffer[1]
    with pytest.raises(RuntimeError, match="the backend reads"):
        backend._layer_pages(model.layers[1], SimpleNamespace(num_kv_heads=4, head_size=64))


def test_install_wraps_sglang_once(monkeypatch):
    from sglang.srt.mem_cache.kv_cache_configurator import KVCacheConfigurator
    from sglang.srt.model_executor.model_runner import ModelRunner

    monkeypatch.setattr(ModelRunner, "alloc_memory_pool", ModelRunner.alloc_memory_pool)
    monkeypatch.setattr(
        KVCacheConfigurator, "_resolve_memory_pool_config", KVCacheConfigurator._resolve_memory_pool_config
    )
    monkeypatch.setattr(kv_on_card, "_installed", [False])
    before = ModelRunner.alloc_memory_pool
    kv_on_card.install()
    wrapped = ModelRunner.alloc_memory_pool
    assert wrapped is not before
    kv_on_card.install()
    assert ModelRunner.alloc_memory_pool is wrapped


def test_card_config_has_the_shape_sglang_unpacks(covered, monkeypatch):
    """SGLang 1.0 unpacks ``config, sparse_kv_hbm_sizing``; 0.5.23 takes the config alone."""
    import inspect

    from sglang.srt.mem_cache.kv_cache_configurator import KVCacheConfigurator

    original = KVCacheConfigurator._resolve_memory_pool_config
    pair = "config, sparse_kv_hbm_sizing = self._resolve_memory_pool_config" in inspect.getsource(
        KVCacheConfigurator
    )
    assert kv_on_card.returns_sparse_sizing(original) == pair
    monkeypatch.setattr(KVCacheConfigurator, "_resolve_memory_pool_config", original)
    monkeypatch.setattr(kv_on_card, "_installed", [False])
    from sglang.srt.model_executor.model_runner import ModelRunner

    monkeypatch.setattr(ModelRunner, "alloc_memory_pool", ModelRunner.alloc_memory_pool)
    kv_on_card.install()
    config = SimpleNamespace(max_total_num_tokens=640)
    runner = _runner(_model(_radix(0)))
    monkeypatch.setattr(kv_on_card, "_resolve_from_card", lambda kvc, r: config)
    monkeypatch.setattr(kv_on_card, "_building", [(runner, {0: None})])
    kvc = SimpleNamespace(model=runner.model, is_draft_worker=False)
    out = KVCacheConfigurator._resolve_memory_pool_config(kvc, 0)
    assert out == ((config, None) if pair else config)


def test_install_leaves_a_runner_without_the_pool_seams(monkeypatch):
    import sys

    monkeypatch.setitem(sys.modules, "sglang.srt.model_executor.model_runner", SimpleNamespace(ModelRunner=object))
    monkeypatch.setattr(kv_on_card, "_installed", [False])
    kv_on_card.install()
    assert kv_on_card._installed == [False]


def test_backend_without_a_pool_allocates_its_pages(monkeypatch):
    from sglang_spyre_backend import attention

    calls = []
    monkeypatch.setattr(
        attention.SpyreAttentionImpl, "allocate_pages", staticmethod(lambda *a: calls.append(a) or "pages")
    )
    backend = attention.SpyreAttentionBackend.__new__(attention.SpyreAttentionBackend)
    backend.num_pages, backend.block_size = 3, PAGE
    backend.model_dtype, backend.device = torch.float16, torch.device("cpu")
    pages = backend._layer_pages(_radix(0, 4, 2, 64), SimpleNamespace(num_kv_heads=2, head_size=64))
    assert pages == "pages" and calls == [(3, 2, PAGE, 64, torch.float16, torch.device("cpu"))]


def test_pool_gives_no_sglang_buffer_descriptors_for_card_pages(covered, host_pages):
    """HiCache / host pools / PD staging read SGLang's NHD/HND descriptors to copy KV with its kernels: refused."""
    from sglang_spyre_backend.memory_pool import CardPagesBufferInfo

    with kv_on_card._building_pool(_runner(_model(_radix(0), _radix(1), _radix(2)))):
        pool = _pool()
    assert pool.owns_card_pages
    for read in (pool.get_device_pool_infos, pool._mha_buffers, pool.get_contiguous_buf_infos):
        with pytest.raises(NotImplementedError, match="spyre_paged"):
            read()
    info = pool._mha_buffer_info()
    assert isinstance(info, CardPagesBufferInfo) and info.scales is None
    for field in ("buffers", "validate", "device", "page_size"):
        with pytest.raises(NotImplementedError, match="spyre_paged"):
            getattr(info, field)


def test_pool_without_card_pages_keeps_sglang_buffer_descriptors(covered, host_pages, monkeypatch):
    monkeypatch.setattr(kv_on_card, "card_open", lambda: False)
    with kv_on_card._building_pool(_runner(_model(_radix(0), _radix(1), _radix(2)))):
        pool = _pool()
    assert not pool.owns_card_pages
    (info,) = pool.get_device_pool_infos()
    assert len(info.buffer_info.buffers.k) == 3


def _retraction_worker(pool):
    runner = SimpleNamespace(
        mtp_draft_device_pools=None,
        spec_algorithm=SimpleNamespace(is_dspark=lambda: False),
        model_config=SimpleNamespace(hf_config=None),
    )
    allocator = SimpleNamespace(get_kvcache=lambda: pool)
    return SimpleNamespace(
        get_memory_pool=lambda: (None, allocator, None),
        is_hybrid_swa=False,
        model_runner=runner,
        get_tokens_per_layer_info=lambda: (None, None),
    )


@pytest.mark.parametrize(("mode", "backend"), [("null", "cpu_tensor"), ("decode", "host_pool")])
def test_decode_retraction_backup_resolves_on_card_pages(covered, host_pages, monkeypatch, mode, backend):
    """SGLang 1.0 resolves the decode-retraction backup at scheduler start from the pool's KV scales.

    Card pages have none, so it resolves as for a plain MHA pool instead of failing on the card page layout. Outside
    PD decode the backup is never taken: a retracted request frees its pages and is prefilled again. A PD decode
    server's host_pool backup is refused when its host pool asks for the pages' descriptors.
    """
    static_kv_storage = pytest.importorskip(
        "sglang.srt.mem_cache.static_kv_storage",
        reason="SGLang < 1.0 resolves the retraction backup without reading the pool's buffer descriptors",
    )
    from sglang.srt.mem_cache import kv_cache_builder
    with kv_on_card._building_pool(_runner(_model(_radix(0), _radix(1), _radix(2)))):
        pool = _pool()
    assert pool.owns_card_pages
    disagg = SimpleNamespace(
        disaggregation_decode_retraction_backup=None,
        disaggregation_mode=mode,
        disaggregation_decode_enable_radix_cache=False,
        disaggregation_decode_enable_offload_kvcache=False,
    )
    memory = SimpleNamespace(enable_unified_memory=False, hicache_ratio=2.0, enable_hierarchical_cache=False)
    overrides = {}
    monkeypatch.setattr(kv_cache_builder, "get_disagg", lambda: disagg)
    monkeypatch.setattr(kv_cache_builder, "get_memory", lambda: memory)
    monkeypatch.setattr(
        kv_cache_builder,
        "get_schedule",
        lambda: SimpleNamespace(enable_priority_scheduling=False, disable_priority_preemption=False),
    )
    monkeypatch.setattr(kv_cache_builder, "get_parallel", lambda: SimpleNamespace(dcp_enabled=False))
    monkeypatch.setattr(
        kv_cache_builder, "get_context", lambda: SimpleNamespace(override=lambda src, **kw: overrides.update(kw))
    )
    monkeypatch.setattr(kv_cache_builder, "uses_ssm_state", lambda cfg: False)
    monkeypatch.setattr(kv_cache_builder, "is_hip", lambda: False)

    assert static_kv_storage.has_per_token_kv_scales(pool) is False
    assert kv_cache_builder.resolve_decode_retraction_backup(tp_worker=_retraction_worker(pool)) == backend
    assert overrides["disaggregation_decode_retraction_backup"] == backend
    if backend == "host_pool":
        with pytest.raises(NotImplementedError, match="spyre_paged"):
            pool.get_device_pool_infos()
