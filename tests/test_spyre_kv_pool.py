"""SGLang's KV pool owns the attention backend's Spyre pages (card-free).

The pool is SGLang 0.5.23's ``MHATokenToKVPool`` subclass, built as the KV cache configurator builds it, with the
runner's KV recorded the way the load hook records it (``kv_plan``). Pages go to the host: the active attention
path's ``allocate_pages`` is replaced by a host allocator that counts its calls, and the card's free memory is faked.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

pytest.importorskip("sglang.srt.mem_cache.memory_pool")

from sglang.srt.mem_cache.memory_pool import MHATokenToKVPool  # noqa: E402

from sglang_spyre_backend import attn_select, card_memory, envs, kv_plan  # noqa: E402
from sglang_spyre_backend import memory_pool as mp  # noqa: E402
from sglang_spyre_backend import spyre_attention as sa  # noqa: E402
from sglang_spyre_backend.kv_budget import GiB, KVBudgetError, KVLayer, staging_bytes  # noqa: E402

PAGE = 128
LAYERS, KV_HEADS, Q_HEADS, HEAD = 4, 8, 32, 128
PAGES = 9
SIZE = (PAGES - 1) * PAGE
IMPL = sa.SpyreHeadMajorAttention if attn_select.legacy() else sa.SpyreAttentionImpl


@pytest.fixture(autouse=True)
def fresh_plan():
    kv_plan.reset()
    yield
    kv_plan.reset()


@pytest.fixture
def host_pages(monkeypatch):
    """The active path's page allocator on the host; records each call."""
    calls = []

    def allocate_pages(num_pages, num_kv_heads, block_size, head_size, dtype, device):
        calls.append((num_pages, num_kv_heads, block_size, head_size, dtype, str(device)))
        shape = (num_pages, num_kv_heads, block_size, head_size)
        return sa.SpyrePagedKVCache(torch.zeros(shape, dtype=dtype), torch.zeros(shape, dtype=dtype))

    monkeypatch.setattr(IMPL, "allocate_pages", staticmethod(allocate_pages))
    return calls


def _entry(layer_ids=range(LAYERS), kv_heads=KV_HEADS, head=HEAD, is_draft=False, rows=513) -> kv_plan.RunnerKV:
    entry = kv_plan.RunnerKV(
        layers={i: KVLayer(num_kv_heads=kv_heads, head_dim=head) for i in layer_ids},
        q_heads={i: Q_HEADS for i in layer_ids},
        page_size=PAGE,
        dtype=torch.float16,
        device=torch.device("cpu"),
        staging_rows=rows,
        staging_buffers_per_layer=2 if attn_select.legacy() else 3,
        is_draft=is_draft,
    )
    kv_plan.register(entry)
    return entry


def _pool(size=SIZE, layer_num=LAYERS, start_layer=0, dtype=torch.float16, **kw):
    """As kv_cache_configurator._build_mha_kv_pool builds it (size positional, the rest by keyword)."""
    return mp.SpyreMHATokenToKVPool(
        size,
        page_size=PAGE,
        dtype=dtype,
        head_num=KV_HEADS,
        head_dim=HEAD,
        v_head_dim=HEAD,
        layer_num=layer_num,
        device="cpu",
        enable_memory_saver=False,
        start_layer=start_layer,
        end_layer=start_layer + layer_num - 1,
        enable_alt_stream=False,
        enable_kv_cache_copy=kw.pop("enable_kv_cache_copy", False),
        **kw,
    )


def _no_sglang_buffers(monkeypatch):
    def fail(self):
        raise AssertionError("the pool built SGLang's host K/V buffers")

    monkeypatch.setattr(MHATokenToKVPool, "_create_buffers_normal", fail)


# --- One pool --------------------------------------------------------------------------------------------------


def test_the_pool_allocates_one_k_and_one_v_page_tensor_per_layer_and_nothing_else(host_pages, monkeypatch):
    _no_sglang_buffers(monkeypatch)
    _entry()
    pool = _pool()

    assert pool.owns_pages
    assert pool.num_pages == PAGES == (pool.size + PAGE) // PAGE
    assert pool.kv_cache_layout == mp.SPYRE_KV_LAYOUT
    assert len(pool.k_buffer) == len(pool.v_buffer) == LAYERS
    for k, v in zip(pool.k_buffer, pool.v_buffer):
        assert tuple(k.shape) == tuple(v.shape) == (PAGES, KV_HEADS, PAGE, HEAD)
        assert k.dtype == v.dtype == torch.float16
        assert not k.any() and not v.any()
    assert host_pages == [(PAGES, KV_HEADS, PAGE, HEAD, torch.float16, "cpu")] * LAYERS
    k, v = pool.get_kv_buffer(2)
    assert k is pool.k_buffer[2] and v is pool.v_buffer[2]
    assert pool.spyre_layer_pages(2) == (pool.k_buffer[2], pool.v_buffer[2])
    assert pool.get_kv_size_bytes() == (LAYERS * PAGES * KV_HEADS * PAGE * HEAD * 2,) * 2
    assert [d.shape[0] for d in pool._kv_buffer_descs] == [PAGES] * (2 * LAYERS)
    assert {d.tokens_per_row for d in pool._kv_buffer_descs} == {PAGE}


def test_no_uint64_or_data_pointer_tensor_is_built(host_pages):
    """SGLang's uint64 pointer tables (Spyre has no uint64) are not built for the pages."""
    _entry()
    pool = _pool(enable_kv_cache_copy=True)
    for name in ("k_data_ptrs", "v_data_ptrs", "data_ptrs", "data_strides"):
        assert getattr(pool, name) is None
    tensors = [t for t in vars(pool).values() if isinstance(t, torch.Tensor)]
    assert not [t for t in tensors if t.dtype == torch.uint64]


def test_layers_keep_their_own_geometry(host_pages):
    """Gemma-4 style: the load hook records each layer's KV heads and head size; the pool allocates them."""
    entry = _entry()
    entry.layers[3] = KVLayer(num_kv_heads=2, head_dim=256)
    pool = _pool()
    assert tuple(pool.k_buffer[0].shape) == (PAGES, KV_HEADS, PAGE, HEAD)
    assert tuple(pool.k_buffer[3].shape) == (PAGES, 2, PAGE, 256)


def test_a_pool_whose_layers_match_no_recorded_runner_keeps_sglangs_buffers(host_pages):
    _entry(layer_ids=range(LAYERS))
    pool = _pool(layer_num=1, start_layer=LAYERS)  # e.g. a draft whose layers were not recorded
    assert not pool.owns_pages
    assert pool.kv_cache_layout == "nhd"
    assert tuple(pool.k_buffer[0].shape) == (SIZE + PAGE, KV_HEADS, HEAD)
    assert host_pages == []
    assert kv_plan.pending()  # the recorded runner is still waiting for its pool


def test_without_a_recorded_runner_the_pool_is_sglangs(host_pages):
    pool = _pool()
    assert not pool.owns_pages
    assert tuple(pool.k_buffer[0].shape) == (SIZE + PAGE, KV_HEADS, HEAD)
    assert pool.k_data_ptrs is not None  # SGLang's own setup, untouched


def test_a_pool_claims_its_runner_once(host_pages):
    _entry()
    _pool()
    assert not kv_plan.pending()
    assert not _pool().owns_pages  # a second pool over the same layers finds nothing to claim


def test_the_pages_dtype_wins_over_another_kv_cache_dtype(host_pages, caplog):
    _entry()
    pool = _pool(dtype=torch.bfloat16)
    assert pool.dtype == pool.store_dtype == torch.float16
    assert pool.k_buffer[0].dtype == torch.float16
    assert "KV cache dtype torch.bfloat16 is not used" in caplog.text


# --- SGLang's own KV access raises on the pages ----------------------------------------------------------------


def test_sglangs_writers_and_copies_refuse_the_pages(host_pages):
    _entry()
    pool = _pool()
    loc = torch.arange(4)
    with pytest.raises(NotImplementedError, match="spyre_paged"):
        pool.set_kv_buffer(SimpleNamespace(layer_id=0), loc, torch.zeros(4, KV_HEADS, HEAD), torch.zeros(4, KV_HEADS, HEAD))
    with pytest.raises(NotImplementedError, match="CPU KV offload"):
        pool.get_cpu_copy(loc)
    with pytest.raises(NotImplementedError, match="CPU KV offload"):
        pool.load_cpu_copy([], loc)
    with pytest.raises(NotImplementedError, match="PD KV transfer"):
        pool.get_contiguous_buf_infos()
    with pytest.raises(NotImplementedError, match="move_kv_cache"):
        pool.move_kv_cache(loc, loc)


def test_a_move_goes_to_the_registered_backend(host_pages):
    _entry()
    pool = _pool()
    moves = []
    pool.spyre_attention_backend = SimpleNamespace(move_kv=lambda src, dst: moves.append((src, dst)))
    pool.move_kv_cache(torch.tensor([5, 6]), torch.tensor([1, 2]))
    (src, dst), = moves
    assert src.tolist()[:2] == [1, 2] and dst.tolist()[:2] == [5, 6] and src.numel() == mp.MOVE_WIDTH


@pytest.mark.parametrize("setting", ["quantized", "post_capture"])
def test_unsupported_kv_settings_raise_with_their_name(host_pages, setting):
    _entry()
    kw = {"quant_method": object()} if setting == "quantized" else {"post_capture_active": True}
    with pytest.raises(NotImplementedError, match="--kv-cache-dtype" if setting == "quantized" else "post-capture"):
        _pool(**kw)


# --- The pool checks the card before it allocates --------------------------------------------------------------


def _card(monkeypatch, free, total=96 * GiB):
    monkeypatch.setattr(card_memory, "card_memory_info", lambda: (free, total))


def test_pages_past_the_regions_raise_before_any_allocation(host_pages, monkeypatch):
    """The message names free and total memory, mem_fraction_static, bytes per token, the most tokens that
    fit and the settings to change."""
    _entry()
    per_page = 2 * LAYERS * KV_HEADS * PAGE * HEAD * 2
    staging = _entry_staging()
    # Room for 4 pages under the region rule (one largest tensor spared per other region), not for 9.
    free = staging + 4 * (per_page + 5 * per_page // (2 * LAYERS)) + 1
    _card(monkeypatch, free)
    with pytest.raises(KVBudgetError) as err:
        _pool()
    assert host_pages == []
    message = str(err.value)
    assert err.value.max_tokens == 3 * PAGE
    for text in ("GiB free of 96.00 GiB", "mem_fraction_static=", "bytes per token", f"{3 * PAGE:,} tokens fit",
                 "--max-total-tokens", "--mem-fraction-static"):
        assert text in message


def _entry_staging():
    return staging_bytes(layers=[(Q_HEADS, HEAD)] * LAYERS, rows=513,
                         buffers_per_layer=2 if attn_select.legacy() else 3, itemsize=2)


def test_pages_that_fit_are_allocated(host_pages, monkeypatch):
    _entry()
    _card(monkeypatch, 60 * GiB)
    assert _pool().owns_pages
    assert len(host_pages) == LAYERS


def test_the_target_pool_leaves_room_for_the_draft_pool_after_it(host_pages, monkeypatch):
    """A speculative draft's pool comes after the target's with the same page count: the target's check counts
    the draft's pages too, so the draft cannot fail for want of memory the target just took."""
    per_layer_page = 2 * KV_HEADS * PAGE * HEAD * 2
    target_only = LAYERS * per_layer_page * PAGES * 6  # ample for the target alone, not with a 40-layer draft
    _entry()
    _entry(layer_ids=range(LAYERS, LAYERS + 40), is_draft=True)
    _card(monkeypatch, target_only)
    with pytest.raises(KVBudgetError):
        _pool()


# --- The backend reads the pool's pages -----------------------------------------------------------------------


def _layer(layer_id):
    return SimpleNamespace(
        layer_id=layer_id,
        tp_q_head_num=Q_HEADS,
        tp_k_head_num=KV_HEADS,
        tp_v_head_num=KV_HEADS,
        qk_head_dim=HEAD,
        v_head_dim=HEAD,
        scaling=HEAD**-0.5,
        sliding_window_size=-1,
        logit_cap=0.0,
    )


@pytest.fixture
def backend_of(monkeypatch):
    """A spyre_paged backend over a pool, on the host (the card-free tests' setup). Its metadata builder imports
    torch-spyre's compiler passes (no card)."""
    pytest.importorskip("torch_spyre")
    try:
        torch.device("spyre")
    except RuntimeError:
        torch.utils.rename_privateuse1_backend("spyre")
    from sglang_spyre_backend import attention as spyre_attn

    envs._cache.clear()
    monkeypatch.setenv("SPYRE_ATTN_RECORD", "0")
    monkeypatch.setenv("SPYRE_TRACED_KV", "0")
    try:
        monkeypatch.setattr("sglang_spyre_backend.opaque.set_attention_backend", lambda b: None, raising=False)
    except ImportError:  # a torch without opaque objects (< 2.10, laptops): the backend only registers itself there
        import sys
        import types

        import sglang_spyre_backend

        stand_in = types.ModuleType("sglang_spyre_backend.opaque")
        stand_in.set_attention_backend = lambda b: None
        monkeypatch.setitem(sys.modules, "sglang_spyre_backend.opaque", stand_in)
        monkeypatch.setattr(sglang_spyre_backend, "opaque", stand_in, raising=False)

    def make(pool, chunked_prefill_size=512):
        runner = SimpleNamespace(
            token_to_kv_pool=pool,
            req_to_token_pool=SimpleNamespace(req_to_token=torch.zeros(1, 2048, dtype=torch.int64)),
            kv_cache_dtype=torch.float16,
            model_config=SimpleNamespace(context_len=2048),
            server_args=SimpleNamespace(
                chunked_prefill_size=chunked_prefill_size, max_running_requests=1, speculative_algorithm=None
            ),
            model=None,
        )
        b = spyre_attn.SpyreAttentionBackend(runner)
        b.device = torch.device("cpu")
        return b

    yield make
    envs._cache.clear()


def test_the_backend_reads_and_writes_the_pools_tensors(host_pages, backend_of):
    """The same objects, not copies; no page allocation outside the pool."""
    _entry()
    pool = _pool()
    allocated = len(host_pages)
    b = backend_of(pool)
    assert b.num_pages == pool.num_pages
    assert pool.spyre_attention_backend is b
    for i in range(LAYERS):
        b._impl_of(_layer(i))
        k, v = b._kv_caches[i]
        assert k is pool.k_buffer[i] and v is pool.v_buffer[i]
    assert len(host_pages) == allocated == LAYERS


def test_the_backend_allocates_its_own_pages_when_the_pool_keeps_sglangs_buffers(host_pages, backend_of):
    pool = _pool()
    b = backend_of(pool)
    b._impl_of(_layer(0))
    assert len(host_pages) == 1
    assert b._kv_caches[0].k_pages is not pool.k_buffer[0]


def test_the_backend_refuses_pages_of_another_shape(host_pages, backend_of):
    entry = _entry()
    entry.layers[1] = KVLayer(num_kv_heads=2, head_dim=HEAD)
    b = backend_of(_pool())
    with pytest.raises(RuntimeError, match="layer 1: the KV pool's pages"):
        b._impl_of(_layer(1))


def test_the_reserved_staging_bytes_are_what_the_backend_allocates(host_pages, backend_of):
    """The plan subtracts exactly the staging buffers the backend's impls allocate."""
    entry = _entry()
    b = backend_of(_pool())
    for i in range(LAYERS):
        b._impl_of(_layer(i))
    allocated = 0
    for impl in b._impls.values():
        tensors = list(impl._staging) + ([impl._group_staging] if getattr(impl, "_group_staging", None) is not None else [])
        assert len(tensors) == entry.staging_buffers_per_layer
        allocated += sum(t.numel() * t.element_size() for t in tensors)
    assert b.staging_rows == entry.staging_rows
    assert allocated == entry.staging_bytes()


def test_the_backend_sizes_staging_for_the_resolved_chunk_size(host_pages, backend_of):
    """A defaulted chunk size is only in SGLang's resolved config (the record keeps None); the backend reads it there,
    as the plan does, instead of sizing its staging buffers for the whole context."""
    from sglang.test.test_utils import published_topology

    with published_topology(device="cpu", attention_backend="spyre_paged", page_size=PAGE, chunked_prefill_size=512,
                            max_running_requests=1):
        b = backend_of(_pool(), chunked_prefill_size=None)
    assert b.staging_rows == 513
    assert b.max_num_batched_tokens == 512
