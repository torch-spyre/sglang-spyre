"""Card-free helpers for the attention tests (SGLang counterpart of spyre-inference 3e880fc
``tests/plugin/spyre_testing_plugin/attn_helpers.py``).

``CONFIG`` replaces the ``default_vllm_config`` fixture: tests set its fields (``block_size``,
``max_model_len``, ``max_num_batched_tokens``, ``max_num_seqs``, ``kv_pages`` for
vLLM's ``cache_config.num_gpu_blocks``) and ``build_metadata`` reads them. Needs torch-spyre
importable (the bucketer declares page ranges through its inductor config); no device.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from sglang_spyre_backend import spyre_attention as sa
from sglang_spyre_backend import spyre_attn_bucketer


@dataclass
class AttnConfig:
    block_size: int = 64
    max_model_len: int = 2048
    max_num_batched_tokens: int = 2048
    max_num_seqs: int = 128
    extra_query_buckets: tuple = ()
    kv_pages: int | None = None


CONFIG = AttnConfig()


def reset_config() -> AttnConfig:
    global CONFIG
    fresh = AttnConfig()
    for name in fresh.__dataclass_fields__:
        setattr(CONFIG, name, getattr(fresh, name))
    return CONFIG


def make_builder(num_query_heads, num_kv_heads, head_size, sliding_window=None, dtype=torch.float16):
    spec = sa.GroupSpec(num_query_heads, num_kv_heads, head_size, sliding_window)
    return sa.SpyreAttentionMetadataBuilder(spec, CONFIG, dtype, kv_pages=CONFIG.kv_pages)


def build_metadata(
    num_query_heads: int,
    num_kv_heads: int,
    head_size: int,
    block_size: int,
    seq_lens: torch.Tensor,
    query_start_loc: torch.Tensor,
    block_table: torch.Tensor,
    slot_mapping: torch.Tensor,
    sliding_window: int | None = None,
    dtype: torch.dtype = torch.float16,
    tree_masks=None,
):
    """Use the real SpyreAttentionMetadataBuilder to construct metadata."""
    CONFIG.block_size = block_size
    builder = make_builder(num_query_heads, num_kv_heads, head_size, sliding_window, dtype)
    return builder.build(
        sa.SeqBatch(
            query_start_loc=query_start_loc,
            seq_lens=seq_lens,
            block_table=block_table,
            slot_mapping=slot_mapping,
            tree_masks=tree_masks,
        )
    )


# Upstream's name.
_build_metadata = build_metadata


def python_for_each_tile(body, operands, *, dims, tile_size, init):
    """`for_each_tile`'s reduction form as a plain Python loop over the same tiles."""
    (extent,) = {o.shape[d] for o, d in zip(operands, dims, strict=True) if d is not None}
    assert extent % tile_size == 0, f"extent {extent} is not a multiple of {tile_size}"
    carry = init
    for start in range(0, extent, tile_size):
        tiles = tuple(
            o if d is None else o.narrow(d, start, tile_size)
            for o, d in zip(operands, dims, strict=True)
        )
        carry, _ = body(carry, tiles)
    return carry, None


def use_python_for_each_tile(monkeypatch) -> None:
    """Run the attention kernels' tile walks as `python_for_each_tile` for one test."""
    from torch_spyre._inductor import wsr

    monkeypatch.setattr(wsr, "for_each_tile", python_for_each_tile)


def split_by_chunk(chunk_page_ids, mask_by_chunk, blocks_per_chunk):
    """The builder's [C*J, B] batched-decode metadata in the kernel's per-chunk layout."""
    num_chunks, num_seqs = chunk_page_ids.shape[0] // blocks_per_chunk, chunk_page_ids.shape[1]
    return (
        chunk_page_ids.reshape(num_chunks, blocks_per_chunk * num_seqs, 1),
        mask_by_chunk.reshape(num_chunks, blocks_per_chunk, *mask_by_chunk.shape[1:]),
    )


def use_per_bucket_decode(monkeypatch) -> None:
    """Make bucketers built afterwards run batched decode on one kernel per num_seqs bucket,
    rather than on the shared-slot kernels."""
    monkeypatch.setattr(spyre_attn_bucketer, "_shared_slot_chunk_range", lambda *a, **k: None)


def use_static_pages(monkeypatch) -> None:
    """Make metadata builders pad to the num_blocks buckets rather than use a page range."""
    real = spyre_attn_bucketer.SpyreAttnBucketer
    monkeypatch.setattr(
        sa, "SpyreAttnBucketer", lambda config, **kw: real(config, **kw | {"declare_pages": False})
    )


def use_eager_cpu_kernels(monkeypatch) -> None:
    """Run the attention kernels eagerly on CPU, through the Python tile walk.

    The compiled entry points are swapped for their eager wrappers (the same functions
    torch.compile traces), the core cap is a no-op, and int32 device indices widen to
    int64 on the host (CPU ``index_copy_`` takes int64 rows, Spyre int32).
    """
    use_python_for_each_tile(monkeypatch)
    monkeypatch.setattr(sa, "_page_attn_prefill_compiled", sa.page_attn_prefill)
    monkeypatch.setattr(sa, "_batched_decode_compiled", sa.batched_decode)
    monkeypatch.setattr(sa, "_scatter_rows_compiled", sa._scatter_rows_kernel)
    monkeypatch.setattr(sa, "_reshape_compiled", sa.reshape_and_cache_kernel)
    monkeypatch.setattr(sa, "_run_with_capped_cores", lambda units, fn, *a, **kw: fn(*a, **kw))
    real_convert = sa.convert

    def convert(t, device=None, dtype=None, device_layout=None, dynamic=None):
        if t is not None and t.dtype == torch.int32 and (device is None or torch.device(device).type == "cpu"):
            return t.long()
        return real_convert(t, device=device, dtype=dtype)

    monkeypatch.setattr(sa, "convert", convert)


def dense_reference(q, k, v, kv_len, query_len, scale, window=None, cap=0.0, tree=None):
    """Causal (optionally windowed, capped, tree-masked) attention over one sequence, fp32.

    q: [query_len, H, D]; k, v: [kv_len, KV, D]. ``tree``: ``[query_len, query_len]`` bool over
    the new keys (row i sees new key j), the committed keys all visible.
    """
    heads, kv_heads = q.shape[1], k.shape[1]
    group = heads // kv_heads
    out = torch.empty(query_len, heads, q.shape[2])
    context = kv_len - query_len
    for i in range(query_len):
        pos = context + i
        lo = 0 if window is None else max(0, pos - window + 1)
        keys = torch.arange(lo, pos + 1)
        if tree is not None:
            new = torch.arange(context, kv_len)
            keys = torch.cat([torch.arange(context), new[tree[i]]])
        for h in range(heads):
            kh = k[keys, h // group].float()
            vh = v[keys, h // group].float()
            sc = (q[i, h].float() @ kh.T) * scale
            if cap:
                sc = torch.tanh(sc / cap) * cap
            out[i, h] = torch.softmax(sc, dim=-1) @ vh
    return out
