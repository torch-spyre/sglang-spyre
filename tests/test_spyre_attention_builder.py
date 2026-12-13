"""Card-free: the ported metadata builder and kernels (spyre-inference 3e880fc) against dense attention.

Drives ``SpyreAttentionMetadataBuilder`` and ``SpyreAttentionImpl`` end to end on CPU, through
the Python tile walk (``_attn_helpers.use_eager_cpu_kernels``), for every dispatch the SGLang
backend reaches: prefill and chunked-prefill continuations (per-sequence page-group kernel at a
declared page range), decode of 1..N sequences on the shared-slot kernel, jagged decode batches
split into grouped calls, the per-bucket batched kernel, mixed decode + prefill batches,
speculative-verify tree masks, sliding windows, logit soft-capping and attention sinks.
"""

from __future__ import annotations

import pytest as _pytest  # noqa: E402

from sglang_spyre_backend import attn_select as _attn_select  # noqa: E402

if _attn_select.legacy():  # spyre-inference 3e880fc port tests; tests/legacy_attn/ covers the legacy path
    _pytest.skip("3e880fc attention-port test: this process runs the legacy path (attn_select)",
                 allow_module_level=True)


import pytest
import torch
from _attn_helpers import (
    CONFIG,
    dense_reference,
    make_builder,
    reset_config,
    use_eager_cpu_kernels,
    use_per_bucket_decode,
)

from sglang_spyre_backend import envs
from sglang_spyre_backend import spyre_attention as sa

BLOCK = 64
DTYPE = torch.float32


@pytest.fixture(autouse=True)
def _cpu(monkeypatch):
    envs.clear_env_cache()
    cfg = reset_config()
    cfg.block_size = BLOCK
    cfg.max_model_len = 2048
    cfg.max_num_batched_tokens = 512
    cfg.max_num_seqs = 8
    use_eager_cpu_kernels(monkeypatch)
    yield
    envs.clear_env_cache()


def _impl(heads, kv_heads, head, *, cap=0.0, sinks=None, staging_rows=513):
    return sa.SpyreAttentionImpl(
        num_heads=heads,
        num_kv_heads=kv_heads,
        head_size=head,
        scale=head**-0.5,
        block_size=BLOCK,
        staging_rows=staging_rows,
        logits_soft_cap=cap,
        model_dtype=DTYPE,
        sinks=sinks,
    )


def _run(
    seqs,
    *,
    heads=4,
    kv_heads=2,
    head=64,
    window=None,
    cap=0.0,
    trees=None,
    sinks=None,
    num_pages=None,
    seed=0,
):
    """``seqs``: list of (kv_len, query_len). Writes every sequence's whole K/V through the
    head-major store index into distinct, shuffled pages, runs one step's attention and returns
    (output rows, dense reference rows, metadata)."""
    gen = torch.Generator().manual_seed(seed)
    blocks = [(kv + BLOCK - 1) // BLOCK for kv, _ in seqs]
    num_pages = num_pages or max(sum(blocks) + 4, 200)
    perm = torch.randperm(num_pages - 1, generator=gen)[: sum(blocks)] + 1  # page 0: padding
    width = (CONFIG.max_model_len + BLOCK - 1) // BLOCK
    block_table = torch.zeros(len(seqs), width, dtype=torch.int32)
    first = 0
    for s, n in enumerate(blocks):
        block_table[s, :n] = perm[first : first + n].to(torch.int32)
        first += n
    CONFIG.kv_pages = num_pages
    builder = make_builder(heads, kv_heads, head, window, DTYPE)
    impl = _impl(heads, kv_heads, head, cap=cap, sinks=sinks)
    kv_cache = sa.SpyrePagedKVCache(
        torch.zeros(num_pages, kv_heads, BLOCK, head, dtype=DTYPE),
        torch.zeros(num_pages, kv_heads, BLOCK, head, dtype=DTYPE),
    )
    ks, vs, qs, new_slots = [], [], [], []
    for s, (kv_len, query_len) in enumerate(seqs):
        k = torch.randn(kv_len, kv_heads, head, generator=gen)
        v = torch.randn(kv_len, kv_heads, head, generator=gen)
        q = torch.randn(query_len, heads, head, generator=gen)
        slots = torch.tensor(
            [int(block_table[s, t // BLOCK]) * BLOCK + t % BLOCK for t in range(kv_len)]
        )
        impl.do_kv_cache_update(k, v, kv_cache, impl.kv_write_index(slots, torch.device("cpu")))
        ks.append(k)
        vs.append(v)
        qs.append(q)
        new_slots.append(slots[kv_len - query_len :])
    query_lens = [q for _, q in seqs]
    md = builder.build(
        sa.SeqBatch(
            query_start_loc=torch.tensor([0, *query_lens]).cumsum(0).to(torch.int32),
            seq_lens=torch.tensor([kv for kv, _ in seqs], dtype=torch.int32),
            block_table=block_table,
            slot_mapping=torch.cat(new_slots),
            tree_masks=trees,
        )
    )
    q_staging, out_staging = impl.staging_buffers(torch.device("cpu"))
    q_staging.zero_()
    out_staging.fill_(float("nan"))
    q_staging[: sum(query_lens)] = torch.cat(qs)
    impl.forward(q_staging, out_staging, kv_cache, md)
    expected = []
    for s, (kv_len, query_len) in enumerate(seqs):
        tree = None if trees is None else trees[s]
        ref = dense_reference(qs[s], ks[s], vs[s], kv_len, query_len, head**-0.5, window, cap, tree)
        if sinks is not None:
            ref = _with_sinks(qs[s], ks[s], vs[s], kv_len, query_len, head**-0.5, sinks)
        expected.append(ref)
    return out_staging[: sum(query_lens)], torch.cat(expected), md


def _with_sinks(q, k, v, kv_len, query_len, scale, sinks):
    heads, kv_heads = q.shape[1], k.shape[1]
    group = heads // kv_heads
    out = torch.empty(query_len, heads, q.shape[2])
    context = kv_len - query_len
    for i in range(query_len):
        for h in range(heads):
            sc = (q[i, h] @ k[: context + i + 1, h // group].T) * scale
            p = torch.softmax(torch.cat([sc, sinks[h : h + 1]]), dim=-1)[:-1]
            out[i, h] = p @ v[: context + i + 1, h // group]
    return out


def _close(got, expected):
    assert torch.isfinite(got).all()
    torch.testing.assert_close(got, expected, atol=2e-4, rtol=2e-4)


@pytest.mark.parametrize("kv_len,query_len", [(40, 40), (200, 200), (300, 45), (512, 512)])
def test_prefill_matches_dense(kv_len, query_len):
    got, expected, md = _run([(kv_len, query_len)])
    assert md.aligned_query_lens == [512]
    # Page-range path: the walk is a multiple of the prefill page group, at least 8 pages.
    assert md.prefill_page_range is not None
    assert md.attention_mask_stacks[0].shape[0] % 8 == 0
    _close(got, expected)


def test_chunked_prefill_continuation_matches_dense():
    """An EXTEND over a radix-cached prefix: 300 committed keys, 200 new rows."""
    got, expected, md = _run([(500, 200)])
    assert md.apply_causal_mask
    _close(got, expected)


@pytest.mark.parametrize("kv_lens", [[1], [63], [64, 65], [300, 1, 700, 64]])
def test_decode_runs_the_shared_slot_kernel(kv_lens, monkeypatch):
    calls = []
    real = sa._batched_decode_compiled
    monkeypatch.setattr(sa, "_batched_decode_compiled", lambda **kw: calls.append(kw) or real(**kw))
    got, expected, md = _run([(kv, 1) for kv in kv_lens])
    # Every decode batch, one sequence included, takes the batched kernel (#1757, #1826).
    assert md.shared_slot_seqs == 8
    assert md.padded_num_seqs == 1 and md.blocks_per_chunk == 64
    assert len(calls) == 1 and calls[0]["slot_onehot"] is not None
    _close(got, expected)


def test_jagged_decode_splits_into_grouped_calls(monkeypatch):
    """1 x 256 + 31 x 8 pages on 32 shared slots: the long sequence runs apart from the short
    ones (upstream test_decode_grouping's case), each group scattered back into its rows."""
    from sglang_spyre_backend import spyre_attn_bucketer

    CONFIG.max_model_len = 256 * BLOCK
    CONFIG.max_num_seqs = 32
    monkeypatch.setattr(spyre_attn_bucketer, "shared_block_slots", lambda *a, **k: 32)
    monkeypatch.setenv("SPYRE_ATTN_SHARED_SLOT_MAX_CHUNKS", "0")
    envs.clear_env_cache()
    seqs = [(256 * BLOCK, 1)] + [(8 * BLOCK - i, 1) for i in range(31)]
    got, expected, md = _run(seqs, heads=2, kv_heads=1)
    assert [g.rows_cpu.tolist() for g in md.decode_groups] == [[0], list(range(1, 32))]
    _close(got, expected)


def test_per_bucket_batched_decode_matches_dense(monkeypatch):
    use_per_bucket_decode(monkeypatch)
    got, expected, md = _run([(300, 1), (700, 1), (64, 1)])
    assert md.shared_slot_seqs is None and md.padded_num_seqs == 4
    assert md.chunk_range is not None
    _close(got, expected)


def test_mixed_decode_and_prefill_batch(monkeypatch):
    """Leading decodes take the batched kernel, the prefill the per-sequence loop."""
    page_calls = []
    real = sa._page_attn_prefill_compiled
    monkeypatch.setattr(
        sa, "_page_attn_prefill_compiled", lambda **kw: page_calls.append(kw) or real(**kw)
    )
    got, expected, md = _run([(300, 1), (129, 1), (400, 100)])
    assert md.num_decode_seqs == 2
    assert len(page_calls) == 1
    _close(got, expected)


def _spy(monkeypatch, name):
    calls = []
    real = getattr(sa, name)
    monkeypatch.setattr(sa, name, lambda *a, **kw: calls.append(kw) or real(*a, **kw))
    return calls


@pytest.mark.parametrize(
    "seqs",
    [
        # SGLang's mixed chunked prefill: the extend first, the running decodes after it.
        [(508, 508), (300, 1), (2000, 1), (4100, 1), (7000, 1)],
        [(40, 37), (300, 1), (2000, 1), (7000, 1)],
        # A prefill over a radix-cached prefix, then decodes.
        [(2432, 508), (300, 1), (2000, 1), (7000, 1)],
        [(130, 2), (64, 1)],
    ],
)
def test_mixed_batch_with_trailing_decodes(seqs, monkeypatch):
    """The trailing decodes take one shared-slot batched call whose outputs scatter to their own
    staging rows; the prefill before them keeps the per-sequence kernel."""
    CONFIG.max_model_len = 8192
    CONFIG.max_num_seqs = 4
    prefill_calls = _spy(monkeypatch, "_page_attn_prefill_compiled")
    decode_calls = _spy(monkeypatch, "_batched_decode_compiled")
    scatters = _spy(monkeypatch, "_scatter_rows_compiled")
    got, expected, md = _run(seqs, heads=8, kv_heads=2, head=128, num_pages=400)
    assert md.num_decode_seqs == 0 and md.num_trailing_decodes == len(seqs) - 1
    assert [g.rows_cpu.tolist() for g in md.decode_groups] == [[int(md.query_start_loc[s]) for s in range(1, len(seqs))]]
    assert md.decode_groups[0].shared_slot_seqs == 4
    assert len(prefill_calls) == 1 and len(decode_calls) == 1 and len(scatters) == 1
    _close(got, expected)


def test_mixed_batch_trailing_decodes_on_per_bucket_kernels(monkeypatch):
    use_per_bucket_decode(monkeypatch)
    CONFIG.max_model_len = 8192
    got, expected, md = _run([(600, 200), (300, 1), (2000, 1), (700, 1)])
    assert md.num_trailing_decodes == 3 and md.decode_groups[0].padded_num_seqs == 4
    _close(got, expected)


def test_mixed_batch_jagged_trailing_decodes_split(monkeypatch):
    """Upstream's jagged split applies to the trailing decodes as to a decode-only batch."""
    from sglang_spyre_backend import spyre_attn_bucketer

    CONFIG.max_model_len = 256 * BLOCK
    CONFIG.max_num_seqs = 32
    monkeypatch.setattr(spyre_attn_bucketer, "shared_block_slots", lambda *a, **k: 32)
    monkeypatch.setenv("SPYRE_ATTN_SHARED_SLOT_MAX_CHUNKS", "0")
    envs.clear_env_cache()
    seqs = [(300, 100), (256 * BLOCK, 1)] + [(8 * BLOCK - i, 1) for i in range(31)]
    got, expected, md = _run(seqs, heads=2, kv_heads=1)
    assert md.num_trailing_decodes == 32 and len(md.decode_groups) == 2
    assert sorted(r for g in md.decode_groups for r in g.rows_cpu.tolist()) == list(range(100, 132))
    _close(got, expected)


def test_a_small_cache_serves_trailing_decodes_per_sequence(monkeypatch):
    """A group whose gather would span the whole cache is declined at dispatch (torch-spyre#4033);
    the per-sequence loop then serves every sequence, the trailing decode included."""
    decode_calls = _spy(monkeypatch, "_batched_decode_compiled")
    got, expected, md = _run([(100, 50), (64, 1)], num_pages=24)
    g = md.decode_groups[0]
    assert g.padded_num_seqs * g.blocks_per_chunk >= 24 and not decode_calls
    _close(got, expected)


def test_one_token_extend_joins_the_decode_prefix():
    _, _, md = _run([(300, 1), (65, 1)])
    assert md.num_decode_seqs == 2


def test_trailing_decode_after_a_prefill_runs_the_prefill_kernel():
    """SGLang's mixed batch puts prefills first; a decode after them takes the per-sequence
    kernel at width 1 (the recorded (pages, 1) variant)."""
    got, expected, md = _run([(400, 100), (300, 1)])
    assert md.num_decode_seqs == 0
    assert md.aligned_query_lens == [512, 1]
    _close(got, expected)


def test_tree_verify_masks_match_dense():
    """TARGET_VERIFY: 4 draft rows per request under a tree over the new keys."""
    n = 4
    tree = torch.tensor(
        [[1, 0, 0, 0], [1, 1, 0, 0], [1, 0, 1, 0], [1, 1, 0, 1]], dtype=torch.bool
    )
    CONFIG.extra_query_buckets = (n,)
    got, expected, md = _run([(300, n), (77, n)], trees=[tree, None])
    assert md.aligned_query_lens == [n, n]
    _close(got, expected)


@pytest.mark.parametrize("seqs", [[(300, 300)], [(300, 1)], [(500, 40)], [(900, 1), (200, 1)]])
def test_sliding_window_matches_dense(seqs):
    got, expected, md = _run(seqs, window=128)
    assert md.active_block_indices is not None
    _close(got, expected)


def test_sliding_window_skips_blocks_outside_every_window():
    _, _, md = _run([(500, 1)], window=64)
    # Window 64 at position 499 touches blocks 6 and 7 only; padding repeats the last.
    active = md.active_block_indices[0]
    assert set(active) <= {6, 7}
    assert md.attention_mask_stacks[0].shape[0] == len(active)


@pytest.mark.parametrize("seqs", [[(200, 1)], [(200, 37)], [(200, 1), (90, 1)]])
def test_logit_soft_cap_matches_dense(seqs):
    got, expected, _ = _run(seqs, cap=3.0)
    _close(got, expected)


@pytest.mark.parametrize("seqs", [[(200, 1)], [(200, 37)]])
def test_sinks_match_dense(seqs):
    sinks = torch.tensor([0.5, -1.0, 2.0, 0.0])
    got, expected, _ = _run(seqs, sinks=sinks)
    _close(got, expected)


@pytest.mark.parametrize("heads,kv_heads,head", [(8, 1, 64), (8, 8, 64), (4, 2, 128)])
def test_head_configs(heads, kv_heads, head):
    got, expected, _ = _run([(300, 45), (200, 1)], heads=heads, kv_heads=kv_heads, head=head)
    _close(got, expected)


def test_a_small_cache_declines_the_whole_cache_gather():
    """With fewer pages than one chunk's gather the per-sequence loop serves decode
    (torch-spyre#4033)."""
    got, expected, md = _run([(64, 1)], num_pages=24)
    assert md.shared_slot_seqs is None
    _close(got, expected)


def test_move_slots_copies_token_rows():
    impl = _impl(4, 2, 64)
    kv_cache = sa.SpyrePagedKVCache(
        torch.randn(4, 2, BLOCK, 64, dtype=DTYPE), torch.randn(4, 2, BLOCK, 64, dtype=DTYPE)
    )
    before = [t.clone() for t in kv_cache]
    src, dst = torch.tensor([65, 130, 7]), torch.tensor([3, 200, 7])
    impl.move_slots(kv_cache, src, dst)
    for t, old in zip(kv_cache, before):
        for s_, d_ in zip(src.tolist(), dst.tolist()):
            torch.testing.assert_close(t[d_ // BLOCK, :, d_ % BLOCK], old[s_ // BLOCK, :, s_ % BLOCK])


def test_head_major_write_index_layout():
    impl = _impl(4, 2, 64, staging_rows=8)
    idx = impl.kv_write_index(torch.tensor([0, 1, 64, 130]), torch.device("cpu"))
    # Row (block * KV + h) * block_size + offset.
    assert idx[0].tolist() == [0, 1, 128, 258]
    assert idx[1].tolist() == [64, 65, 192, 322]


def test_builder_rejects_unaligned_block_size():
    CONFIG.block_size = 96
    with pytest.raises(ValueError, match="multiple of 64"):
        make_builder(4, 2, 64, None, DTYPE)


def test_record_graphs_covers_every_dispatch_with_few_variants(monkeypatch):
    """bs=4 / max_model_len 8192 / 512-token budget, TP4 Granite heads (8 q, 2 kv, 128): the
    recorder traces one prefill and one width-1 page-range kernel plus one shared-slot decode
    kernel, and every later dispatch reuses them (no new trace key)."""
    CONFIG.max_model_len = 8192
    CONFIG.max_num_seqs = 4
    CONFIG.kv_pages = 600
    builder = make_builder(8, 2, 128, None, DTYPE)
    kv_cache = sa.SpyrePagedKVCache(
        torch.zeros(600, 2, BLOCK, 128, dtype=DTYPE), torch.zeros(600, 2, BLOCK, 128, dtype=DTYPE)
    )
    keys = set()

    def key_of(kw, range_arg, table):
        rng = kw[range_arg]
        return (table, kw[range_arg] is not None, rng["max"] if rng else kw[table].shape[0],
                kw.get("padded_query_len"), kw.get("slot_onehot") is not None)

    real_p, real_d, real_s = sa._page_attn_prefill_compiled, sa._batched_decode_compiled, sa._scatter_rows_compiled
    monkeypatch.setattr(sa, "_scatter_rows_compiled",
                        lambda dst, rows, src: keys.add(("scatter", tuple(rows.shape))) or real_s(dst, rows, src))
    monkeypatch.setattr(sa, "_page_attn_prefill_compiled",
                        lambda **kw: keys.add(key_of(kw, "page_range", "page_index_table")) or real_p(**kw))
    monkeypatch.setattr(sa, "_batched_decode_compiled",
                        lambda **kw: keys.add(key_of(kw, "chunk_range", "chunk_page_ids")) or real_d(**kw))
    impl = _impl(8, 2, 128)
    assert impl.record_graphs(kv_cache, builder) == 3
    recorded = set(keys)
    # Three kernels plus the 4-row grouped-decode scatter.
    assert len(recorded) == 4 and ("scatter", (4,)) in recorded
    mixed = ([(2432, 508), (300, 1), (2000, 1), (7000, 1)], [(508, 508), (65, 1), (300, 1), (4100, 1), (7000, 1)],
             [(40, 37), (8000, 1)])
    for seqs in ([(5000, 1)], [(65, 1), (8000, 1), (300, 1), (1, 1)], [(700, 200)], [(64, 1), (900, 300)], *mixed):
        batch_blocks = [(kv + BLOCK - 1) // BLOCK for kv, _ in seqs]
        width = 8192 // BLOCK
        table = torch.zeros(len(seqs), width, dtype=torch.int32)
        for s, n in enumerate(batch_blocks):
            table[s, :n] = torch.arange(1, n + 1)
        qlens = [q for _, q in seqs]
        md = builder.build(sa.SeqBatch(
            query_start_loc=torch.tensor([0, *qlens]).cumsum(0).to(torch.int32),
            seq_lens=torch.tensor([kv for kv, _ in seqs], dtype=torch.int32),
            block_table=table,
            slot_mapping=torch.zeros(sum(qlens), dtype=torch.int64),
        ))
        q_staging, out_staging = impl.staging_buffers(torch.device("cpu"))
        impl.forward(q_staging, out_staging, kv_cache, md)
        if seqs in mixed:
            assert md.num_trailing_decodes == len(seqs) - 1
    assert keys == recorded


@pytest.mark.parametrize("seqs", [[(300, 45)], [(300, 1), (70, 1)]])
def test_compiled_kernels_match_dense_on_cpu(seqs, monkeypatch):
    """The real torch.compile entry points (``_compile_with_dynamic_count`` over for_each_tile)
    on CPU tensors: what the recorder traces, minus the Spyre lowering."""
    import os

    # A runtime-free registration of torch-spyre's ops (tile_dim_marker); the bad-fork flag
    # keeps the device runtime from ever starting in this process.
    os.environ.setdefault("IS_INDUCTOR_SPAWNED_SUBPROCESS", "1")
    import torch_spyre

    torch_spyre._autoload()
    monkeypatch.undo()
    monkeypatch.setattr(sa, "_run_with_capped_cores", lambda units, fn, *a, **kw: fn(*a, **kw))
    torch._dynamo.reset()
    got, expected, _ = _run(seqs)
    _close(got, expected)
