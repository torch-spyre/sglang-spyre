"""The platform's memory hooks report the card in a worker and never open it in the parent.

``card_memory`` needs only torch; the ``SpyreDeviceMixin`` cases also need SGLang and skip without it.
torch.accelerator is replaced by a fake, so no card is touched.
"""

import multiprocessing
from types import SimpleNamespace

import pytest
import torch

from sglang_spyre_backend import card_memory

GiB = 1 << 30


class _NoCard:
    """torch.accelerator in the parent: any read is a failure."""

    def __getattr__(self, name):
        raise AssertionError(f"the parent process read torch.accelerator.{name}")


@pytest.fixture
def parent(monkeypatch):
    monkeypatch.setattr(card_memory.multiprocessing, "current_process", lambda: SimpleNamespace(name="MainProcess"))
    monkeypatch.setattr(torch, "spyre", object(), raising=False)
    monkeypatch.setattr(torch, "accelerator", _NoCard())


@pytest.fixture
def worker(monkeypatch):
    """A scheduler process with torch-spyre loaded, whose card has 60 GiB free of 96 GiB."""
    seen = []
    monkeypatch.setattr(card_memory.multiprocessing, "current_process", lambda: SimpleNamespace(name="Process-1"))
    monkeypatch.setattr(torch, "spyre", object(), raising=False)
    monkeypatch.setattr(card_memory, "memory_device", lambda: "spyre:3")

    def get_memory_info(device=None):
        seen.append(device)
        return 60 * GiB, 96 * GiB

    monkeypatch.setattr(torch.accelerator, "get_memory_info", get_memory_info, raising=False)
    return seen


def test_the_parent_never_reads_the_card(parent):
    assert multiprocessing.current_process().name  # the real one is untouched
    assert card_memory.card_is_open() is False
    assert card_memory.card_memory_info() is None


def test_a_worker_reads_its_own_card(worker):
    assert card_memory.card_is_open() is True
    assert card_memory.card_memory_info() == (60 * GiB, 96 * GiB)
    assert worker == ["spyre:3"]


def test_a_worker_without_torch_spyre_does_not_read(monkeypatch):
    monkeypatch.setattr(card_memory.multiprocessing, "current_process", lambda: SimpleNamespace(name="Process-1"))
    monkeypatch.delattr(torch, "spyre", raising=False)
    monkeypatch.setattr(torch, "accelerator", _NoCard())
    assert card_memory.card_memory_info() is None


@pytest.fixture
def mixin():
    """Imported before torch.accelerator is faked: SGLang reads it at import."""
    pytest.importorskip("sglang.srt.platforms.device_mixin")
    from sglang_spyre_backend.device import SpyreDeviceMixin

    return SpyreDeviceMixin()


def test_hooks_in_the_parent_report_the_nominal_card(mixin, parent):
    assert mixin.get_device_total_memory() == 96 * GiB
    assert mixin.get_current_memory_usage() == 0.0


def test_hooks_in_a_worker_report_the_card(mixin, worker):
    assert mixin.get_device_total_memory() == 96 * GiB
    assert mixin.get_current_memory_usage() == 36 * GiB
