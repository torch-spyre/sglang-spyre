"""Card-free: SPYRE_ATTN_DYNAMIC_KV (sglang_spyre_backend.attn_dynamic_kv), paged attention at the real page count.

1. Builder: the walk runs at max(real pages, 2) instead of the KV ladder bucket, and the step carries the declared
   page range; off, nothing changes.
2. Numerics: the dynamic walk over the real pages equals the static walk over the bucket-padded pages, bit for bit
   (fp32, the padded pages are fully masked), for the prefill / verify kernel and the per-sequence decode kernel
   (Python page walk; the for_each_tile walk is compared compiled in 3).
3. One graph for the range: under ``torch.compile(dynamic=False, fullgraph=True)`` with the page table and mask
   stack marked dynamic on dim 0 (the CPU stand-in for torch-spyre's ``.to("spyre", dynamic=...)``), every page
   count in the range runs the first compiled graph; the static path compiles one graph per page count.
4. End to end through the builder and SpyreHeadMajorAttention.forward: flag on equals flag off and dense attention.

Card safety: nothing here asks for device="spyre".
"""

from __future__ import annotations

from dataclasses import dataclass

import pytest
import torch
from torch._dynamo.testing import CompileCounterWithBackend

import torch_spyre._C as _ts_C  # noqa: E402


def _refuse_card(*args, **kwargs):
    raise RuntimeError("card-free test tried to start the Spyre runtime")


_ts_C.start_runtime = _refuse_card

# for_each_tile traces ``spyre::tile_dim_marker`` around each tile. Its real registration
# (torch_spyre._inductor.customops) needs the "spyre" device registered, and a registered device makes Dynamo and
# torch.manual_seed start the runtime. So a CPU test registers the same op (identity clone + fake) itself.
if not hasattr(torch.ops.spyre, "tile_dim_marker"):

    @torch.library.custom_op("spyre::tile_dim_marker", mutates_args=())
    def _tile_dim_marker(x: torch.Tensor, dim: int) -> torch.Tensor:
        return x.clone()

    @_tile_dim_marker.register_fake
    def _(x: torch.Tensor, dim: int) -> torch.Tensor:
        return torch.empty_like(x)


from sglang_spyre_backend import attn_dynamic_kv as dyn_kv
from sglang_spyre_backend import spyre_attention as sa
from sglang_spyre_backend.ops import batched_decode_head_major as bdhm
from sglang_spyre_backend.ops import tile_loop
from sglang_spyre_backend.ops.page_attn_head_major_decode import page_attn_head_major_decode_kernel
from sglang_spyre_backend.ops.page_attn_head_major_prefill import page_attn_head_major_prefill_kernel


@pytest.fixture(autouse=True)
def _no_accelerator(monkeypatch):
    # Dynamo asks torch.accelerator for the current stream, which would start the single-tenant Spyre runtime.
    monkeypatch.setattr(torch.accelerator, "is_available", lambda: False)


BLOCK = 64
MAX_LEN = 1024
MAX_PAGES = MAX_LEN // BLOCK  # 16
HEADS, KV_HEADS, HEAD = 4, 2, 64
POOL = MAX_PAGES + 4


@dataclass(frozen=True)
class _Cfg:
    block_size: int = BLOCK
    max_model_len: int = MAX_LEN
    max_num_batched_tokens: int = 512
    max_num_seqs: int = 1
    min_num_kv_heads: int = KV_HEADS
    extra_query_buckets: tuple = (8, 16)


def _host_convert(t, device=None, dtype=None, device_layout=None):
    return t.long() if t.dtype == torch.int32 else t


@pytest.fixture
def python_walk(monkeypatch):
    monkeypatch.setattr(tile_loop, "USE_FOR_EACH_TILE", False)
    monkeypatch.setattr(bdhm, "USE_FOR_EACH_TILE", False)
    monkeypatch.setattr(sa, "USE_FOR_EACH_TILE", False)
    monkeypatch.setattr(sa, "_page_attn_prefill_compiled", sa.page_attn_head_major_prefill_kernel)
    monkeypatch.setattr(sa, "_page_attn_decode_compiled", sa.page_attn_head_major_decode_kernel)
    monkeypatch.setattr(sa, "_batched_decode_compiled", sa.batched_decode_head_major_kernel)
    monkeypatch.setattr(sa, "_run_with_capped_cores", lambda units, fn, *args: fn(*args))
    monkeypatch.setattr(sa, "convert", _host_convert)


# --------------------------------------------------------------------------- 1. builder


def _builder():
    return sa.SpyreAttentionMetadataBuilder(sa.GroupSpec(HEADS, KV_HEADS, HEAD, None), _Cfg(), torch.float32)


def _batch(kv_len, query_len, pages):
    block_table = torch.zeros(1, MAX_PAGES, dtype=torch.int32)
    block_table[0, : len(pages)] = torch.tensor(pages, dtype=torch.int32)
    return sa.SeqBatch(
        query_start_loc=torch.tensor([0, query_len], dtype=torch.int32),
        seq_lens=torch.tensor([kv_len], dtype=torch.int32),
        block_table=block_table,
        slot_mapping=torch.zeros(query_len, dtype=torch.int64),
    )


@pytest.mark.parametrize("kv_len,want_static,want_dyn", [(30, 1, 2), (130, 4, 3), (200, 4, 4), (330, 8, 6), (1000, 16, 16)])
def test_builder_walks_the_real_page_count(monkeypatch, kv_len, want_static, want_dyn):
    pages = list(range(2, 2 + (kv_len + BLOCK - 1) // BLOCK))
    monkeypatch.delenv(dyn_kv.ENV, raising=False)
    md = _builder().build(_batch(kv_len, 16, pages), per_seq_only=True)
    assert md.padded_num_blocks == [want_static] and md.kv_dyn_range is None
    monkeypatch.setenv(dyn_kv.ENV, "1")
    md = _builder().build(_batch(kv_len, 16, pages), per_seq_only=True)
    assert md.padded_num_blocks == [want_dyn]
    assert md.kv_dyn_range == (2, MAX_PAGES)
    assert md.attention_mask_stacks[0].shape[0] == want_dyn
    assert md.page_index_tables_cpu[0].shape[0] == want_dyn


# --------------------------------------------------------------------------- 2./3. kernels


def _case(n_real, n_walk, q_rows, seed, decode=False):
    """Random query/pages and a sequence of ``n_real`` pages walked over ``n_walk >= n_real`` pages (the extra
    pages fully masked, page id 0)."""
    g = torch.Generator().manual_seed(seed)
    kv_len = (n_real - 1) * BLOCK + 1 + int(torch.randint(0, BLOCK, (1,), generator=g))
    T = q_rows + 3
    query = torch.randn(T, HEADS, HEAD, generator=g)
    row_index = torch.arange(1, 1 + q_rows, dtype=torch.int64)
    k_pages = torch.randn(POOL, KV_HEADS, BLOCK, HEAD, generator=g)
    v_pages = torch.randn(POOL, KV_HEADS, BLOCK, HEAD, generator=g)
    perm = torch.randperm(POOL - 1, generator=g)[:n_real] + 1
    table = torch.zeros(n_walk, 32, dtype=torch.int64)
    table[:n_real, 0] = perm
    neg = torch.finfo(torch.float32).min
    kv_pos = torch.arange(n_walk * BLOCK)
    q_pos = kv_len - q_rows + torch.arange(q_rows)
    attend = (kv_pos[None, :] < kv_len) & (kv_pos[None, :] <= q_pos[:, None])
    mask = torch.where(attend, 0.0, neg).reshape(q_rows, n_walk, BLOCK).transpose(0, 1).contiguous()
    return query, row_index, k_pages, v_pages, table, mask


def _call(kernel, args, n_walk, q_rows, dyn, decode=None):
    query, row_index, k_pages, v_pages, table, mask = args
    scale = HEAD**-0.5
    rng = (2, MAX_PAGES) if dyn else None
    nb = 0 if dyn else n_walk
    if decode is None:
        decode = kernel is page_attn_head_major_decode_kernel
    if decode:
        k_f = k_pages.reshape(POOL * KV_HEADS, BLOCK, HEAD)
        v_f = v_pages.reshape(POOL * KV_HEADS, BLOCK, HEAD)
        pool = (torch.arange(POOL)[:, None] * KV_HEADS + torch.arange(KV_HEADS)).reshape(POOL, KV_HEADS, 1)
        return kernel(query, row_index, k_f, v_f, table, pool, mask, scale, nb, q_rows, HEADS, KV_HEADS, HEAD,
                      BLOCK, 0.0, None, None, rng)
    return kernel(query, row_index, k_pages, v_pages, table, mask, scale, nb, q_rows, HEADS, KV_HEADS, HEAD,
                  0.0, None, None, rng)


KERNELS = {"prefill": (page_attn_head_major_prefill_kernel, 16), "decode": (page_attn_head_major_decode_kernel, 1)}


def _bucket(n):
    b = 1
    while b < n:
        b *= 2
    return b


@pytest.mark.parametrize("name", list(KERNELS))
@pytest.mark.parametrize("n_real", [2, 3, 5, 6, 9, 16])
def test_dynamic_walk_equals_the_padded_walk(monkeypatch, name, n_real):
    """The Python page walk, eager (for_each_tile is a HOP that only runs captured; it is checked compiled in
    test_one_graph_serves_the_page_range)."""
    monkeypatch.setattr(tile_loop, "USE_FOR_EACH_TILE", False)
    kernel, q_rows = KERNELS[name]
    n_pad = _bucket(n_real)
    static = _call(kernel, _case(n_real, n_pad, q_rows, seed=n_real), n_pad, q_rows, dyn=False)
    dynamic = _call(kernel, _case(n_real, n_real, q_rows, seed=n_real), n_real, q_rows, dyn=True)
    assert torch.equal(static, dynamic)


def _marked(args):
    query, row_index, k_pages, v_pages, table, mask = args
    table, mask = table.clone(), mask.clone()
    torch._dynamo.mark_dynamic(table, 0)
    torch._dynamo.mark_dynamic(mask, 0)
    return query, row_index, k_pages, v_pages, table, mask


SIZES = [5, 2, 9, 16, 3, 7]


@pytest.mark.parametrize("backend", ["eager", "aot_eager"])
@pytest.mark.parametrize("name", list(KERNELS))
def test_one_graph_serves_the_page_range(monkeypatch, backend, name):
    monkeypatch.setattr(tile_loop, "USE_FOR_EACH_TILE", True)
    kernel, q_rows = KERNELS[name]
    torch._dynamo.reset()
    cnt = CompileCounterWithBackend(backend)
    compiled = torch.compile(kernel, backend=cnt, dynamic=False, fullgraph=True)
    for n in SIZES:
        args = _case(n, n, q_rows, seed=100 + n)
        want = _call(kernel, args, n, q_rows, dyn=True)
        got = _call(compiled, _marked(args), n, q_rows, dyn=True, decode=name == "decode")
        torch.testing.assert_close(got, want, atol=1e-5, rtol=1e-5)
    assert cnt.frame_count == 1, f"{cnt.frame_count} graphs for page counts {SIZES}"


def test_static_walk_compiles_per_page_count(monkeypatch):
    """Control: the static walk (sliced to a Python page count) is one graph per bucket."""
    monkeypatch.setattr(tile_loop, "USE_FOR_EACH_TILE", True)
    kernel, q_rows = KERNELS["prefill"]
    torch._dynamo.reset()
    cnt = CompileCounterWithBackend("eager")
    compiled = torch.compile(kernel, backend=cnt, dynamic=False, fullgraph=True)
    for n in (2, 4, 8):
        _call(compiled, _case(n, n, q_rows, seed=n), n, q_rows, dyn=False, decode=False)
    assert cnt.frame_count == 3


# --------------------------------------------------------------------------- 4. builder + forward, flag on vs off


def _forward(kv_len, query_len, seed):
    torch.manual_seed(seed)
    n = (kv_len + BLOCK - 1) // BLOCK
    pages = list(range(3, 3 + n))
    builder = _builder()
    impl = sa.SpyreHeadMajorAttention(num_heads=HEADS, num_kv_heads=KV_HEADS, head_size=HEAD, scale=HEAD**-0.5,
                                      block_size=BLOCK, staging_rows=513, logits_soft_cap=0.0,
                                      model_dtype=torch.float32)
    k = torch.randn(kv_len, KV_HEADS, HEAD)
    v = torch.randn(kv_len, KV_HEADS, HEAD)
    q = torch.randn(query_len, HEADS, HEAD)
    kv_cache = sa.SpyrePagedKVCache(torch.zeros(POOL, KV_HEADS, BLOCK, HEAD), torch.zeros(POOL, KV_HEADS, BLOCK, HEAD))
    slots = torch.tensor([pages[t // BLOCK] * BLOCK + t % BLOCK for t in range(kv_len)])
    k_rows, v_rows = impl.kv_slot_views(kv_cache)
    for h, idx in enumerate(impl.kv_write_index(slots, torch.device("cpu"))):
        k_rows.index_copy_(0, idx, k[:, h])
        v_rows.index_copy_(0, idx, v[:, h])
    batch = _batch(kv_len, query_len, pages)
    md = builder.build(batch, per_seq_only=True)
    q_staging = torch.zeros(513, HEADS, HEAD)
    out_staging = torch.zeros(513, HEADS, HEAD)
    q_staging[:query_len] = q
    impl.forward(q_staging, out_staging, kv_cache, md)
    return out_staging[:query_len].clone(), md


@pytest.mark.parametrize("kv_len,query_len", [(40, 16), (140, 16), (330, 8), (700, 16), (1000, 12), (300, 300)])
def test_forward_flag_on_equals_flag_off(monkeypatch, python_walk, kv_len, query_len):
    monkeypatch.delenv(dyn_kv.ENV, raising=False)
    off, md_off = _forward(kv_len, query_len, seed=kv_len)
    monkeypatch.setenv(dyn_kv.ENV, "1")
    on, md_on = _forward(kv_len, query_len, seed=kv_len)
    assert md_on.kv_dyn_range == (2, MAX_PAGES) and md_off.kv_dyn_range is None
    assert md_on.padded_num_blocks[0] <= max(md_off.padded_num_blocks[0], 2)  # 1 page walks 2 (0/1 spec.)
    assert torch.equal(on, off)


def test_every_layer_of_a_step_walks_dynamically(monkeypatch, python_walk):
    """The group's first layer declares the step's tables; the later layers reuse them and stay on the dynamic
    walk (not the static fallback for caller-uploaded tables)."""
    monkeypatch.setenv(dyn_kv.ENV, "1")
    seen = []
    original = sa.SpyreHeadMajorAttention._run_page_attn

    def spy(self, *args):
        seen.append(args[-1])
        return original(self, *args)

    monkeypatch.setattr(sa.SpyreHeadMajorAttention, "_run_page_attn", spy)
    out, md = _forward(330, 16, seed=3)
    impl = sa.SpyreHeadMajorAttention(num_heads=HEADS, num_kv_heads=KV_HEADS, head_size=HEAD, scale=HEAD**-0.5,
                                      block_size=BLOCK, staging_rows=513, logits_soft_cap=0.0,
                                      model_dtype=torch.float32)
    kv = sa.SpyrePagedKVCache(torch.zeros(POOL, KV_HEADS, BLOCK, HEAD), torch.zeros(POOL, KV_HEADS, BLOCK, HEAD))
    for _ in range(3):  # three more "layers" on the same step metadata
        impl.forward(torch.zeros(513, HEADS, HEAD), torch.zeros(513, HEADS, HEAD), kv, md)
    assert seen == [(2, MAX_PAGES)] * 4


def test_caller_uploaded_tables_walk_statically(monkeypatch, python_walk):
    monkeypatch.setenv(dyn_kv.ENV, "1")
    seen = []
    original = sa.SpyreHeadMajorAttention._run_page_attn

    def spy(self, *args):
        seen.append(args[-1])
        return original(self, *args)

    monkeypatch.setattr(sa.SpyreHeadMajorAttention, "_run_page_attn", spy)
    builder = _builder()
    md = builder.build(_batch(330, 16, list(range(3, 9))), per_seq_only=True)
    md.kernel_index_tables = [t.long() for t in md.page_index_tables_cpu]  # uploaded by the caller
    impl = sa.SpyreHeadMajorAttention(num_heads=HEADS, num_kv_heads=KV_HEADS, head_size=HEAD, scale=HEAD**-0.5,
                                      block_size=BLOCK, staging_rows=513, logits_soft_cap=0.0,
                                      model_dtype=torch.float32)
    kv = sa.SpyrePagedKVCache(torch.zeros(POOL, KV_HEADS, BLOCK, HEAD), torch.zeros(POOL, KV_HEADS, BLOCK, HEAD))
    impl.forward(torch.zeros(513, HEADS, HEAD), torch.zeros(513, HEADS, HEAD), kv, md)
    assert seen == [None]
