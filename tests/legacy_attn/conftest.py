"""Tests of the legacy (spyre-inference 0ccdbf6) attention path, kept for torch-spyre builds without dynamic
for_each_tile (sglang_spyre_backend/attn_select.py). They force SPYRE_ATTN_IMPL=legacy, so run this directory in its
own pytest process: if the port was already chosen in this process, they are skipped."""

import os
import sys

import pytest

os.environ.setdefault("SPYRE_ATTN_IMPL", "legacy")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # tests/ (shared helpers)


def pytest_collection_modifyitems(config, items):
    from sglang_spyre_backend import attn_select

    if attn_select.legacy():
        return
    skip = pytest.mark.skip(reason="legacy attention tests: the port is active in this process (SPYRE_ATTN_IMPL)")
    for item in items:
        if "legacy_attn" in str(item.fspath):
            item.add_marker(skip)
