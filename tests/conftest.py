"""Attention-path gate for the test suite (sglang_spyre_backend/attn_select.py): the 3e880fc-port tests below are
not collected when this process runs the legacy attention path (torch-spyre without dynamic for_each_tile, or
SPYRE_ATTN_IMPL=legacy); tests/legacy_attn/ holds the legacy path's versions."""

import os

PORT_ONLY = {
    "test_attention_backend_cpu.py",
    "test_batched_decode_entry_local.py",
    "test_decode_grouping.py",
    "test_page_attn_prefill.py",
    "test_spyre_attn_bucketer.py",
    "test_spyre_attention_builder.py",
    "test_canonical_dispatch.py",
    "test_reuse_structure.py",
    "test_eagle_harness_draft_attn.py",
}


def pytest_ignore_collect(collection_path, config):
    if collection_path.name not in PORT_ONLY or os.path.basename(str(collection_path.parent)) != "tests":
        return None
    from sglang_spyre_backend import attn_select

    return True if attn_select.legacy() else None
