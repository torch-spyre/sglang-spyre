"""The card KV plan's arithmetic (card_kv): pure Python, no card."""

from __future__ import annotations

import pytest

from sglang_spyre_backend import card_kv
from sglang_spyre_backend.card_kv import GiB, LayerKV, Reserve, RunnerKV

# Granite 3.3 8B on one card: 40 layers, 8 KV heads of 128, 32 query heads.
GRANITE = RunnerKV(
    name="target",
    layers=(LayerKV(kv_heads=8, head_dim=128, q_heads=32),) * 40,
    staging_rows=513,
    staging_buffers_per_layer=3,
)


def test_stick_padding():
    assert card_kv.stick_row_bytes(128, 2) == 256
    assert card_kv.stick_row_bytes(64, 2) == 128
    # 80 fp16 elements are 160 bytes: two sticks.
    assert card_kv.stick_row_bytes(80, 2) == 256
    assert card_kv.stick_row_bytes(1, 2) == 128


def test_page_bytes_and_staging():
    per_page = sum(GRANITE.tensor_bytes(128, 2))
    # K and V of 40 layers, 8 heads x 128 tokens x 256 bytes each: 20 MiB per page.
    assert per_page == 40 * 2 * 8 * 128 * 256 == 20 << 20
    assert GRANITE.staging_bytes(2) == 40 * 3 * 513 * 32 * 256


def test_budget_rule():
    total, free = 80 * GiB, 64 * GiB  # 16 GiB of weights loaded
    p = card_kv.plan(free=free, total=total, fraction=0.9, page_size=128, itemsize=2, runners=[GRANITE])
    budget = int(total * 0.9) - (total - free) - GRANITE.staging_bytes(2)
    assert p.pages_by_budget == budget // (20 << 20)
    assert p.pages == min(p.pages_by_budget, p.pages_by_region)
    assert p.tokens == (p.pages - 1) * 128
    assert "Spyre KV cache:" in p.describe()


def _placeable(sizes, region_free):
    """First-fit of ``sizes`` (largest first) into regions with ``region_free`` bytes each."""
    room = list(region_free)
    for size in sorted(sizes, reverse=True):
        for i, r in enumerate(room):
            if r >= size:
                room[i] -= size
                break
        else:
            return False
    return True


def test_region_rule_shallow_model():
    """spyre-inference's example: four layers at an 86 GiB budget make eight 10.75 GiB tensors on a 96 GiB card
    (six 16 GiB regions); only six fit. The rule's page count places all eight."""
    total, free = 96 * GiB, 86 * GiB
    page = 1 << 20  # bytes per page of one tensor
    tensors = [page] * 8
    naive = free // sum(tensors)
    fit = card_kv.region_safe_pages(free, total, tensors)
    assert fit < naive
    spread = [free / 6] * 6  # the free memory spread over the regions
    assert not _placeable([naive * page] * 8, spread)
    assert _placeable([fit * page] * 8, spread)


def test_deep_model_is_budget_bound():
    p = card_kv.plan(free=90 * GiB, total=96 * GiB, fraction=0.9, page_size=128, itemsize=2, runners=[GRANITE])
    assert p.pages_by_budget <= p.pages_by_region
    assert "mem_fraction_static" in p.describe()


def test_draft_and_reserves_share_the_pages():
    draft = RunnerKV("draft", (LayerKV(8, 128, 32),), staging_rows=513, staging_buffers_per_layer=3)
    alone = card_kv.plan(free=64 * GiB, total=80 * GiB, fraction=0.9, page_size=128, itemsize=2, runners=[GRANITE])
    both = card_kv.plan(
        free=64 * GiB,
        total=80 * GiB,
        fraction=0.9,
        page_size=128,
        itemsize=2,
        runners=[GRANITE, draft],
        reserves=[Reserve("DFLASH drafter", 2 * GiB)],
    )
    assert both.bytes_per_page == alone.bytes_per_page + (1 << 19)
    assert both.pages < alone.pages
    assert both.runners == ("target", "draft")
    assert "DFLASH drafter 2.00 GiB" in both.describe()


def test_no_room_raises_with_the_numbers():
    with pytest.raises(card_kv.CardKVError) as e:
        card_kv.plan(free=7 * GiB, total=80 * GiB, fraction=0.9, page_size=128, itemsize=2, runners=[GRANITE])
    msg = str(e.value)
    assert "7.00 of 80.00 GiB are free" in msg
    assert "mem_fraction_static=0.9" in msg
    assert "--mem-fraction-static" in msg


def test_bad_fraction():
    with pytest.raises(ValueError):
        card_kv.plan(free=GiB, total=GiB, fraction=0, page_size=128, itemsize=2, runners=[GRANITE])


def test_full_batch_pages():
    assert card_kv.full_batch_pages(max_running_requests=4, context_len=8192, page_size=128) == 4 * 64 + 1
    assert card_kv.full_batch_pages(max_running_requests=1, context_len=100, page_size=128) == 2
