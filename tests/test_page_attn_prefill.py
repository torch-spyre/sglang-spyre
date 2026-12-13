"""Card-free tests of the per-sequence prefill kernel's page groups (#1546).

Ported from spyre-inference 3e880fc ``tests/attention/test_spyre_attn.py``
(``test_prefill_page_group_*``). Seeds go to the CPU generator only: ``torch.manual_seed``
would also seed, and so start, the Spyre runtime.
"""

import pytest as _pytest  # noqa: E402

from sglang_spyre_backend import attn_select as _attn_select  # noqa: E402

if _attn_select.legacy():  # spyre-inference 3e880fc port tests; tests/legacy_attn/ covers the legacy path
    _pytest.skip("3e880fc attention-port test: this process runs the legacy path (attn_select)",
                 allow_module_level=True)


import pytest
import torch
from _attn_helpers import use_python_for_each_tile

from sglang_spyre_backend.ops.layout import INT32_ELEMS_PER_STICK
from sglang_spyre_backend.ops.page_attn_prefill import page_attn_prefill_kernel
from sglang_spyre_backend.spyre_attention import (
    _prefill_page_group,
    _prefill_page_group_for_range,
)


def _prefill_case(num_blocks: int, page_group: int, soft_cap: float, sinks: bool = False):
    kv, qpk, d, block, query_len = 2, 2, 16, 16, 7
    gen = torch.Generator().manual_seed(0)
    # Non-contiguous page ids: a grouped gather must follow the table, not a range.
    page_table = torch.zeros(num_blocks, INT32_ELEMS_PER_STICK, dtype=torch.int32)
    page_table[:, 0] = (torch.arange(num_blocks) * 3 + 1) % (num_blocks + 2)
    mask_stack = torch.zeros(num_blocks, query_len, block)
    mask_stack[-1, :, block // 2 :] = torch.finfo(torch.float32).min
    return dict(
        query=torch.randn(query_len + 1, kv * qpk, d, generator=gen),
        query_row_index=torch.arange(query_len, dtype=torch.int32),
        k_pages=torch.randn(num_blocks + 2, kv, block, d, generator=gen),
        v_pages=torch.randn(num_blocks + 2, kv, block, d, generator=gen),
        page_index_table=page_table,
        mask_stack=mask_stack,
        scale=d**-0.5,
        num_blocks=num_blocks,
        padded_query_len=query_len,
        num_heads=kv * qpk,
        num_kv_heads=kv,
        head_size=d,
        logits_soft_cap=soft_cap,
        sinks=torch.randn(kv, qpk, 1, generator=gen) if sinks else None,
        page_group=page_group,
    )


@pytest.mark.parametrize("page_group", [2, 4, 8])
def test_prefill_page_group_matches_one_page_per_update(monkeypatch, page_group):
    """Grouping reassociates the online softmax, so the result must not move."""
    use_python_for_each_tile(monkeypatch)
    for soft_cap, sinks in ((0.0, False), (30.0, False), (0.0, True)):
        expected = page_attn_prefill_kernel(**_prefill_case(8, 1, soft_cap, sinks))
        actual = page_attn_prefill_kernel(**_prefill_case(8, page_group, soft_cap, sinks))
        assert actual.shape == expected.shape
        torch.testing.assert_close(actual, expected, atol=2e-5, rtol=2e-5)


@pytest.mark.parametrize(
    "num_blocks,num_heads,head_size,expected",
    [
        (4, 8, 128, 1),
        (8, 8, 128, 2),
        (16, 8, 128, 4),
        (32, 8, 128, 8),
        (256, 8, 128, 8),
        (13, 8, 128, 1),
        (17, 4, 256, 1),
        (18, 8, 128, 2),
        (256, 4, 256, 8),
        (256, 16, 128, 1),
        (256, 32, 128, 1),
        (256, 4, 512, 1),
    ],
)
def test_prefill_page_group_selection(num_blocks, num_heads, head_size, expected):
    assert _prefill_page_group(num_blocks, num_heads, head_size) == expected


def test_prefill_page_group_divides_every_block_count():
    for num_blocks in range(1, 1025):
        assert num_blocks % _prefill_page_group(num_blocks, 8, 128) == 0, num_blocks


@pytest.mark.parametrize(
    "granularity, num_heads, head_size, expected",
    [(8, 8, 128, 8), (1, 8, 128, 1), (8, 16, 128, 1)],
)
def test_prefill_page_group_for_range_divides_the_granularity(
    granularity, num_heads, head_size, expected
):
    page_range = {"min": 16, "max": 256, "granularity": granularity}
    assert _prefill_page_group_for_range(page_range, num_heads, head_size) == expected


def test_prefill_page_group_must_divide_num_blocks():
    with pytest.raises(ValueError, match="positive divisor"):
        page_attn_prefill_kernel(**_prefill_case(6, 4, 0.0))


def test_prefill_page_group_keeps_the_group_as_a_batch_axis(monkeypatch):
    """No traced tensor merges the group into the token axis; one K/V gather per group."""
    from torch.fx.experimental.proxy_tensor import make_fx

    use_python_for_each_tile(monkeypatch)
    page_group, num_blocks, block_size = 4, 8, 16
    case = _prefill_case(num_blocks, page_group, 0.0)
    names = [k for k, v in case.items() if isinstance(v, torch.Tensor)]
    rest = {k: v for k, v in case.items() if k not in names}
    traced = make_fx(lambda *a: page_attn_prefill_kernel(**dict(zip(names, a)), **rest))(
        *(case[k] for k in names)
    )
    merged = page_group * block_size
    for node in traced.graph.nodes:
        value = node.meta.get("val")
        if isinstance(value, torch.Tensor):
            assert merged not in tuple(value.shape), f"{node.format_node()} merged the group axis"
    gathers = [n for n in traced.graph.nodes if "index_select" in str(n.target)]
    assert len(gathers) == 2 * (num_blocks // page_group) + 1
