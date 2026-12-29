"""The batched page table (attention.page_table) equals the per-request construction it replaces."""

from __future__ import annotations

import pytest
import torch

pytest.importorskip("sglang")

from sglang_spyre_backend import attention  # noqa: E402


def _per_request(req_to_token, req_idx, seq_lens, block, max_blocks):
    table = torch.zeros(len(seq_lens), max_blocks, dtype=torch.int32)
    for s in range(len(seq_lens)):
        n = -(-int(seq_lens[s]) // block)
        slots = req_to_token[int(req_idx[s]), : int(seq_lens[s]) : block]
        table[s, :n] = (slots[:n] // block).to(torch.int32)
    return table


@pytest.mark.parametrize("bs", [1, 3, 32])
@pytest.mark.parametrize("block", [64, 128])
def test_page_table_matches(bs, block):
    gen = torch.Generator().manual_seed(bs * block)
    ctx = 2048
    req_to_token = torch.randint(0, 1 << 20, (40, ctx), dtype=torch.int32, generator=gen)
    req_idx = torch.randperm(40, generator=gen)[:bs]
    seq_lens = torch.randint(1, ctx + 1, (bs,), dtype=torch.int32, generator=gen)
    seq_lens[0] = block  # an exact page boundary
    max_blocks = ctx // block
    assert torch.equal(
        attention.page_table(req_to_token, req_idx, seq_lens, block, max_blocks),
        _per_request(req_to_token, req_idx, seq_lens, block, max_blocks),
    )


def test_page_table_empty_and_zero_length():
    r2t = torch.arange(4 * 256, dtype=torch.int32).reshape(4, 256)
    assert attention.page_table(r2t, torch.tensor([], dtype=torch.int64), torch.tensor([], dtype=torch.int32), 64, 4).shape == (0, 4)
    t = attention.page_table(r2t, torch.tensor([1, 2]), torch.tensor([0, 65], dtype=torch.int32), 64, 4)
    assert t.tolist() == [[0, 0, 0, 0], [8, 9, 0, 0]]
