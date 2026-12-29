"""The KV page count from the card's free memory (``kv_budget``).

Pure arithmetic: no torch, torch_spyre or SGLang. The cases marked "spyre-inference" are ports of
``tests/runtime/test_worker_kv_memory.py`` at 269552e, with the same numbers, so both engines size a card alike.
"""

import dataclasses
import random

import pytest

from sglang_spyre_backend.kv_budget import (
    MIN_PAGES,
    SPYRE_REGION_BYTES,
    KVBudgetError,
    KVLayer,
    KVLayout,
    budget_bytes,
    check_pages_fit,
    full_batch_pages,
    padded_row_bytes,
    plan_kv_pages,
    region_safe_pages,
    requested_bytes,
    staging_bytes,
    staging_rows,
)

GiB = 1 << 30
TOTAL = 96 * GiB
# spyre-inference's test geometry: K+V, fp16, 4 KV heads, head 128, block 128, 32 layers.
BLOCK_BYTES = 2 * 2 * 4 * 128 * 128
NUM_LAYERS = 32


def _layout(num_layers=NUM_LAYERS, num_kv_heads=4, head_dim=128, itemsize=2, page_size=128):
    return KVLayout.uniform(
        num_layers=num_layers, num_kv_heads=num_kv_heads, head_dim=head_dim, page_size=page_size, itemsize=itemsize
    )


def _pack(tensor_bytes, free_regions) -> bool:
    """Place each tensor in the region with the most room, as the allocator does (spyre-inference's simulator)."""
    free_regions = list(free_regions)
    for nbytes in sorted(tensor_bytes, reverse=True):
        i = max(range(len(free_regions)), key=free_regions.__getitem__)
        if free_regions[i] < nbytes:
            return False
        free_regions[i] -= nbytes
    return True


def _regions_with_weights(free, total=TOTAL, weights_region=0):
    """The card's 16 GiB regions with what loading consumed taken from ``weights_region`` first, then onward."""
    regions = [SPYRE_REGION_BYTES] * (total // SPYRE_REGION_BYTES)
    used = total - free
    i = weights_region
    while used > 0:
        take = min(used, regions[i])
        regions[i] -= take
        used -= take
        i = (i + 1) % len(regions)
    return regions


def _tensors_at(layout, pages):
    return [pages * t for t in layout.tensor_bytes_per_page()]


# --- The worked example (the micro model's card after load) ---------------------------------------------------


def test_micro_model_on_the_card_is_capped_by_the_regions():
    layout = KVLayout.uniform(num_layers=4, num_kv_heads=8, head_dim=128, v_head_dim=128, page_size=128, itemsize=2)
    plan = plan_kv_pages(free=100_562_034_688, total=96 * GiB, layout=layout, fraction=0.9)
    assert plan.pages_by_budget == 43_036
    assert plan.pages_by_region == 29_508
    assert plan.pages == 29_508
    assert plan.tokens == 29_507 * 128 == 3_776_896
    # The budget alone makes eight 10.5 GiB tensors, of which only six fit the six regions.
    regions = _regions_with_weights(100_562_034_688)
    assert not _pack(_tensors_at(layout, plan.pages_by_budget), regions)
    assert _pack(_tensors_at(layout, plan.pages), regions)


# --- spyre-inference's cases ----------------------------------------------------------------------------------


def test_the_budget_is_the_requested_share_minus_what_loading_consumed():
    """spyre-inference: in whole pages, and well past a full batch (the prefix cache keeps the rest)."""
    plan = plan_kv_pages(free=60 * GiB, total=TOTAL, layout=_layout(), fraction=0.9)

    assert plan.pages == (requested_bytes(TOTAL, 0.9) - 36 * GiB) // (NUM_LAYERS * BLOCK_BYTES)
    assert plan.pages == plan.pages_by_budget  # a deep model never reaches the region limit
    assert plan.pages > full_batch_pages(max_running_requests=4, context_len=1024, page_size=128)


def test_loading_past_the_requested_share_leaves_nothing():
    """spyre-inference returns no budget and vLLM fails at init; here the plan raises, naming the setting."""
    with pytest.raises(KVBudgetError) as err:
        plan_kv_pages(free=5 * GiB, total=TOTAL, layout=_layout(), fraction=0.9)
    assert budget_bytes(free=5 * GiB, total=TOTAL, fraction=0.9) <= 0
    assert err.value.max_tokens == 0
    assert "mem_fraction_static=0.9" in str(err.value)
    assert "--mem-fraction-static" in str(err.value)


def test_an_fp8_cache_fits_twice_the_pages():
    """spyre-inference: the budget is bytes, so a 1-byte cache holds twice the tokens in the same memory."""
    fp16 = plan_kv_pages(free=60 * GiB, total=TOTAL, layout=_layout(itemsize=2), fraction=0.9)
    fp8 = plan_kv_pages(free=60 * GiB, total=TOTAL, layout=_layout(itemsize=1), fraction=0.9)
    assert fp8.pages == 2 * fp16.pages


@pytest.mark.parametrize("weights_region", [0, 5])
def test_a_shallow_models_kv_tensors_fit_the_16_gib_regions(weights_region):
    """spyre-inference: a tensor never spans two of the card's six 16 GiB regions. Four layers at the default budget
    would make eight 10.75 GiB K/V tensors, of which only six fit."""
    layout = _layout(num_layers=4)
    plan = plan_kv_pages(free=95 * GiB, total=TOTAL, layout=layout, fraction=0.92)
    regions = [16 * GiB] * 6
    regions[weights_region] -= 1 * GiB

    assert plan.pages * 4 * BLOCK_BYTES < requested_bytes(TOTAL, 0.92) - 1 * GiB
    assert plan.pages == plan.pages_by_region < plan.pages_by_budget
    assert _pack([plan.pages * BLOCK_BYTES // 2] * 8, regions)


# --- The planned tensors always pack --------------------------------------------------------------------------


def test_planned_tensors_fit_the_regions_for_generated_layouts():
    rng = random.Random(1)
    checked = 0
    for _ in range(600):
        layers = rng.randint(1, 80)
        heads = rng.randint(1, 16)
        head_dim = rng.choice([64, 80, 96, 128, 256])
        free = rng.randint(1 * GiB, TOTAL)
        layout = _layout(num_layers=layers, num_kv_heads=heads, head_dim=head_dim)
        try:
            plan = plan_kv_pages(free=free, total=TOTAL, layout=layout, fraction=rng.uniform(0.5, 1.0))
        except KVBudgetError:
            continue
        for weights_region in (0, rng.randrange(6)):
            regions = _regions_with_weights(free, weights_region=weights_region)
            assert _pack(_tensors_at(layout, plan.pages), regions), (layers, heads, head_dim, free, plan)
        # Any spread of the free bytes over the regions, not only weights packed from one end.
        cuts = sorted(rng.randint(0, free) for _ in range(5))
        spread = [b - a for a, b in zip([0] + cuts, cuts + [free])]
        if all(s <= SPYRE_REGION_BYTES for s in spread):
            assert _pack(_tensors_at(layout, plan.pages), spread), (layers, heads, head_dim, free, spread)
        checked += 1
    assert checked > 400


# --- Too little for a page ------------------------------------------------------------------------------------


def test_fewer_than_two_pages_raises_with_the_limits_in_the_message():
    layout = _layout(num_layers=40, num_kv_heads=8)
    per_page = layout.bytes_per_page()
    # Enough budget for one page beyond the null page's need, not two.
    free = TOTAL - (requested_bytes(TOTAL, 0.9) - per_page - per_page // 2)
    with pytest.raises(KVBudgetError) as err:
        plan_kv_pages(free=free, total=TOTAL, layout=layout, fraction=0.9)
    e = err.value
    assert MIN_PAGES == 2
    assert e.max_tokens == 0
    assert e.bytes_per_token == layout.bytes_per_token()
    message = str(e)
    for text in ("GiB free of 96.00 GiB", "mem_fraction_static=0.9", "bytes per token", "tokens fit",
                 "--mem-fraction-static"):
        assert text in message
    # The plan comes before the user's cap: lowering --max-total-tokens can't make room, so it isn't suggested.
    assert "--max-total-tokens" not in message


def test_staging_buffers_no_fraction_can_cover_point_to_the_chunk_size():
    """Granite 8B at its full 131,072-token context with no chunk size: 80 GiB of staging buffers, which even
    mem_fraction_static=1.0 cannot cover."""
    layout = _layout(num_layers=40, num_kv_heads=8)
    staging = staging_bytes(layers=[(32, 128)] * 40, rows=131_073, buffers_per_layer=2, itemsize=2)
    with pytest.raises(KVBudgetError) as err:
        plan_kv_pages(free=80 * GiB, total=TOTAL, layout=layout, fraction=0.9, staging_bytes=staging)
    assert "To start, lower --chunked-prefill-size" in str(err.value)
    assert "staging buffers take 80.00 GiB" in str(err.value)


def test_weights_that_leave_no_room_point_to_more_cards():
    layout = _layout(num_layers=40, num_kv_heads=8)
    with pytest.raises(KVBudgetError) as err:
        plan_kv_pages(free=layout.bytes_per_page(), total=TOTAL, layout=layout, fraction=0.9)
    assert "To start, free card memory, or spread the model over more cards (--tp-size)" in str(err.value)


# --- Pool re-check --------------------------------------------------------------------------------------------


def test_check_pages_fit_names_the_most_tokens_that_fit():
    layout = _layout(num_layers=4, num_kv_heads=8)
    fit = region_safe_pages(50 * GiB, TOTAL, layout.tensor_bytes_per_page())
    assert check_pages_fit(pages=fit, free=50 * GiB, total=TOTAL, layout=layout) == fit
    with pytest.raises(KVBudgetError) as err:
        check_pages_fit(pages=fit + 1, free=50 * GiB, total=TOTAL, layout=layout, fraction=0.9)
    assert err.value.max_tokens == (fit - 1) * 128
    assert f"{(fit - 1) * 128:,} tokens fit" in str(err.value)
    assert "--max-total-tokens" in str(err.value)


# --- Layout details -------------------------------------------------------------------------------------------


def test_rows_take_whole_sticks():
    assert padded_row_bytes(128, 2) == 256
    assert padded_row_bytes(64, 2) == 128
    assert padded_row_bytes(80, 2) == 256  # 160 bytes -> two sticks
    assert padded_row_bytes(128, 1) == 128
    assert padded_row_bytes(80, 2, stick_bytes=0) == 160
    assert _layout(num_layers=1, num_kv_heads=1, head_dim=80).tensor_bytes_per_page() == [128 * 256, 128 * 256]


def test_layers_with_different_geometry_add_up():
    """Gemma-4 style: sliding layers and full layers with their own KV heads and head size."""
    sliding = KVLayer(num_kv_heads=8, head_dim=256)
    full = KVLayer(num_kv_heads=2, head_dim=512)
    layout = KVLayout(layers=(sliding,) * 5 + (full,), page_size=128, itemsize=2)
    assert layout.tensor_bytes_per_page() == [8 * 128 * 512] * 10 + [2 * 128 * 1024] * 2
    assert layout.bytes_per_page() == 10 * 8 * 128 * 512 + 2 * 2 * 128 * 1024


def test_staging_is_reserved_in_the_budget_and_the_regions():
    layout = _layout(num_layers=4, num_kv_heads=8)
    base = plan_kv_pages(free=60 * GiB, total=TOTAL, layout=layout, fraction=0.9)
    staged = plan_kv_pages(free=60 * GiB, total=TOTAL, layout=layout, fraction=0.9, staging_bytes=2 * GiB)
    budget = budget_bytes(free=60 * GiB, total=TOTAL, fraction=0.9, staging_bytes=2 * GiB)
    assert budget == budget_bytes(free=60 * GiB, total=TOTAL, fraction=0.9) - 2 * GiB
    assert staged.pages_by_budget == budget // layout.bytes_per_page()
    assert staged.pages_by_region == region_safe_pages(58 * GiB, TOTAL, layout.tensor_bytes_per_page())
    assert staged.pages < base.pages


def test_staging_bytes_of_granite_8b():
    """40 layers x 32 query heads x head 128, fp16, 513 rows: two buffers per layer on the legacy path
    (q, out), three on the port (q, out, group)."""
    rows = staging_rows(chunked_prefill_size=512, context_len=2048, max_running_requests=1)
    assert rows == 513
    legacy = staging_bytes(layers=[(32, 128)] * 40, rows=rows, buffers_per_layer=2, itemsize=2)
    port = staging_bytes(layers=[(32, 128)] * 40, rows=rows, buffers_per_layer=3, itemsize=2)
    assert legacy == 40 * 2 * 513 * 32 * 128 * 2
    assert round(legacy / (1 << 20)) == 321
    assert port == legacy * 3 // 2


@pytest.mark.parametrize(
    ("chunk", "context", "running", "rows"),
    [(512, 2048, 1, 513), (None, 2048, 1, 2049), (-1, 4096, 8, 4097), (8192, 4096, 1, 4097), (512, 2048, 1024, 1025)],
)
def test_staging_rows_match_the_backend_expression(chunk, context, running, rows):
    assert staging_rows(chunked_prefill_size=chunk, context_len=context, max_running_requests=running) == rows


def test_full_batch_pages_matches_spyre_inference():
    assert full_batch_pages(max_running_requests=4, context_len=1024, page_size=128) == 4 * (1024 // 128) + 1


def test_describe_names_the_limit_and_the_numbers():
    layout = KVLayout.uniform(num_layers=4, num_kv_heads=8, head_dim=128, page_size=128, itemsize=2)
    text = plan_kv_pages(free=100_562_034_688, total=96 * GiB, layout=layout, fraction=0.9).describe()
    assert "29,508 pages = 3,776,896 tokens" in text
    assert "limited by the regions" in text
    assert "budget 43,036 pages" in text
    assert "mem_fraction_static=0.9" in text


def test_describe_names_another_rank_when_the_ranks_agreed_on_fewer_pages():
    layout = KVLayout.uniform(num_layers=4, num_kv_heads=8, head_dim=128, page_size=128, itemsize=2)
    plan = plan_kv_pages(free=100_562_034_688, total=96 * GiB, layout=layout, fraction=0.9)
    assert "limited by another tensor-parallel rank" in dataclasses.replace(plan, pages=plan.pages - 100).describe()


@pytest.mark.parametrize("fraction", [0.0, -0.1, 1.5])
def test_a_fraction_outside_zero_to_one_is_rejected(fraction):
    with pytest.raises(ValueError, match="mem_fraction_static"):
        plan_kv_pages(free=60 * GiB, total=TOTAL, layout=_layout(), fraction=fraction)
