"""Card-free: one dynamo cache entry per kernel shape, whatever dispatch state the caller runs under (stalls S1/S2/S4).

Dynamo's tensor guards read each input's dispatch keys through the thread-local dispatch state, so a kernel recorded
from eager code misses for the same shape called from an opaque op body (and the reverse). That is how the it01
serve runs compiled already-recorded attention variants inside measured prompts. ``canonical_dispatch`` pins the
state, so the recorder's entries serve every caller. Uses dynamo's CompileCounter backend (trace only, no inductor).

Card safety: eagle_harness_cpu blocks ``torch_spyre._C.start_runtime``; nothing asks for ``device="spyre"``.
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import eagle_harness_cpu  # noqa: E402,F401  (sglang first, card guard: torch_spyre's runtime never starts)

from dataclasses import dataclass
from unittest.mock import patch

import pytest
import torch
from torch._dynamo.testing import CompileCounter

from sglang_spyre_backend import spyre_attention as sa
from sglang_spyre_backend.canonical_dispatch import canonical_dispatch
from sglang_spyre_backend.ops import batched_decode_head_major as bdhm
from sglang_spyre_backend.ops import tile_loop

BLOCK = 64


@pytest.fixture(autouse=True)
def _no_accelerator_probe():
    """Dynamo probes the current accelerator (torch_spyre, once another test imported it), which would open a card:
    the card guard refuses that, so compiles here see no accelerator (test_traced_kv_sglang does the same)."""
    with patch("torch.accelerator.is_available", return_value=False):
        yield


@dataclass(frozen=True)
class _Cfg:
    block_size: int = BLOCK
    max_model_len: int = 256
    max_num_batched_tokens: int = 128
    max_num_seqs: int = 1
    min_num_kv_heads: int = 2


_CALL = {}


@torch.library.custom_op("spyre_stall_test::attn_core", mutates_args=("out",))
def _attn_core(q: torch.Tensor, out: torch.Tensor) -> None:
    """Stand-in for the opaque attention op: the core runs inside a custom op body, as on the card."""
    impl, kv_cache, md = _CALL["args"]
    impl.forward(q, out, kv_cache, md)


def _probe_fn(x, o):
    o.copy_(x * 2)


@pytest.mark.parametrize("on", [False, True])
def test_one_entry_across_dispatch_states(on):
    cnt = CompileCounter()
    f = canonical_dispatch(torch.compile(_probe_fn, backend=cnt, dynamic=False), on=on)

    @torch.library.custom_op("spyre_stall_test::probe_" + ("on" if on else "off"), mutates_args=("o",))
    def body(x: torch.Tensor, o: torch.Tensor) -> None:
        f(x, o)

    x, o = torch.randn(4), torch.empty(4)
    with torch.no_grad():
        f(x, o)  # eager recorder
        body(x, o)  # opaque op body
    with torch.inference_mode():
        f(x, o)
    f(x, o)  # grad mode on
    # Off: one entry per state (eager no_grad, op body, grad on; inference mode matches the op body's keys).
    assert cnt.frame_count == 1 if on else cnt.frame_count >= 3
    torch.testing.assert_close(o, x * 2)


def test_off_is_identity(monkeypatch):
    monkeypatch.delenv("SPYRE_CANONICAL_DISPATCH", raising=False)
    fn = lambda: 1  # noqa: E731
    assert canonical_dispatch(fn) is fn
    monkeypatch.setenv("SPYRE_CANONICAL_DISPATCH", "1")
    assert canonical_dispatch(fn)._spyre_canonical


def test_noop_while_tracing():
    cnt = CompileCounter()
    inner = canonical_dispatch(lambda x: x + 1, on=True)

    @torch.compile(backend=cnt, fullgraph=True)
    def outer(x):
        return inner(x) * 2

    torch.testing.assert_close(outer(torch.ones(3)), torch.full((3,), 4.0))
    assert cnt.frame_count == 1


@pytest.fixture
def cpu_kernels(monkeypatch):
    # Entries live on the kernel's code object, across tests and backends: start each test from an empty cache
    # (and under dynamo's per-code recompile limit, past which calls silently run eager).
    torch._dynamo.reset()
    monkeypatch.setattr(tile_loop, "USE_FOR_EACH_TILE", False)
    monkeypatch.setattr(bdhm, "USE_FOR_EACH_TILE", False)
    monkeypatch.setattr(sa, "USE_FOR_EACH_TILE", False)
    monkeypatch.setattr(sa, "_page_attn_decode_compiled", sa.page_attn_head_major_decode_kernel)
    monkeypatch.setattr(sa, "_batched_decode_compiled", sa.batched_decode_head_major_kernel)
    monkeypatch.setattr(sa, "_run_with_capped_cores", lambda units, fn, *args: fn(*args))
    monkeypatch.setattr(
        sa,
        "convert",
        lambda t, device=None, dtype=None, device_layout=None: (t.long() if t.dtype == torch.int32 else t),
    )
    monkeypatch.setattr(sa.envs, "SPYRE_BATCHED_DECODE", False, raising=False)

    def use_prefill(on):
        cnt = CompileCounter()
        compiled = torch.compile(sa.page_attn_head_major_prefill_kernel, backend=cnt, dynamic=False)
        monkeypatch.setattr(sa, "_page_attn_prefill_compiled", canonical_dispatch(compiled, on=on))
        return cnt

    return use_prefill


def _impl_and_cache(heads=4, kv_heads=2, head=64, num_pages=8):
    impl = sa.SpyreHeadMajorAttention(
        num_heads=heads, num_kv_heads=kv_heads, head_size=head, scale=head**-0.5, block_size=BLOCK,
        staging_rows=129, model_dtype=torch.float32,
    )
    # A host generator: torch.manual_seed also seeds (and so lazily opens) every custom device, i.e. the card.
    g = torch.Generator().manual_seed(0)
    kv = sa.SpyrePagedKVCache(
        torch.randn(num_pages, kv_heads, BLOCK, head, generator=g),
        torch.randn(num_pages, kv_heads, BLOCK, head, generator=g),
    )
    return impl, kv


def _runtime_md(builder, kv_len, query_len):
    block_table = torch.zeros(1, _Cfg.max_model_len // BLOCK, dtype=torch.int32)
    nb = (kv_len + BLOCK - 1) // BLOCK
    block_table[0, :nb] = torch.arange(1, nb + 1, dtype=torch.int32)
    return builder.build(
        sa.SeqBatch(
            query_start_loc=torch.tensor([0, query_len], dtype=torch.int32),
            seq_lens=torch.tensor([kv_len], dtype=torch.int32),
            block_table=block_table,
            slot_mapping=torch.zeros(query_len, dtype=torch.int64),
        )
    )


@pytest.mark.parametrize("on", [False, True])
def test_recorded_variant_serves_opaque_op_caller(cpu_kernels, on):
    """S1/S4 mechanism: the recorder runs eagerly, the runtime core runs inside the opaque op."""
    cnt = cpu_kernels(on)
    impl, kv = _impl_and_cache()
    builder = sa.SpyreAttentionMetadataBuilder(sa.GroupSpec(4, 2, 64, None), _Cfg(), torch.float32)
    with torch.no_grad():
        impl.record_graphs(kv, builder)
    recorded = cnt.frame_count
    assert recorded >= 3  # num_blocks {4, 2, 1} at the 128-row query bucket
    md = _runtime_md(builder, kv_len=100, query_len=50)  # (2 blocks, q 128): recorded
    q, out = impl.staging_buffers(torch.device("cpu"))
    q.normal_()
    _CALL["args"] = (impl, kv, md)
    with torch.no_grad():
        torch.ops.spyre_stall_test.attn_core(q, out)
    assert cnt.frame_count == (recorded if on else recorded + 1)
    # And the eager caller (the draft's eager path) shares it too.
    with torch.no_grad():
        impl.forward(q, out, kv, _runtime_md(builder, kv_len=100, query_len=50))
    assert cnt.frame_count == (recorded if on else recorded + 1)


def test_fixed_variants_are_the_runtime_entries(cpu_kernels):
    """The draft row forward's static span (num_blocks outside the bucket ladder) is recorded up front."""
    cnt = cpu_kernels(True)
    impl, kv = _impl_and_cache()
    with torch.no_grad():
        assert impl.record_fixed_variants(kv, [(3, 4), (3, 16), (3, 4)]) == 2
    recorded = cnt.frame_count
    assert recorded == 2
    # A runtime forward built as SpyreDraftRowAttention._metadata builds it: real pages, a masked tail.
    md = sa.SpyreHeadMajorAttention.fixed_variant_metadata(3, 4, BLOCK, torch.float32)
    md.attention_mask_stacks[0][2:] = torch.finfo(torch.float32).min
    md.page_index_tables_cpu[0][:, 0] = torch.tensor([5, 6, 7], dtype=torch.int32)
    q, out = impl.staging_buffers(torch.device("cpu"))
    q.normal_()
    _CALL["args"] = (impl, kv, md)
    with torch.no_grad():
        torch.ops.spyre_stall_test.attn_core(q, out)
    assert cnt.frame_count == recorded
    assert torch.isfinite(out[:4]).all()


def test_fixed_variants_skip_rows_over_staging(cpu_kernels):
    cpu_kernels(True)
    impl, kv = _impl_and_cache()
    assert impl.record_fixed_variants(kv, [(2, 129), (0, 4)]) == 0
