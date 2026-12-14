"""SPYRE_GDN_DELTA_CANON_COMMIT (gdn_tree_delta.canon_commit_inputs): commit-graph inputs whose device layout is not a
fresh upload's are copied into fresh default-layout tensors (the pf3 delta:c1x16d8sV3 candidate fix). Card-free: the
"device" is the meta device and the layout key is the stride (a stand-in for torch-spyre's SpyreTensorLayout)."""

import pytest
import torch

from sglang_spyre_backend import gdn_device as dev
from sglang_spyre_backend import gdn_tree_delta as dl


@pytest.fixture
def fake_layouts(monkeypatch):
    monkeypatch.setattr(dev, "_layout_key", lambda t: None if t.device.type == "cpu" else tuple(t.stride()))
    dl._DEFAULT_LAYOUT.clear()
    dl._LAYOUT_LOGGED.clear()


def _inputs():
    base = torch.empty(8, 32, device="meta")
    return [base[:, :16],                                 # column slice: non-default stride
            torch.empty(4, 16, device="meta"),            # fresh: default
            torch.empty(16, 4, device="meta").t(),        # transposed view: non-default
            torch.zeros(3, 3)]                            # host tensor: untouched


def test_mode_off_is_identity(fake_layouts, monkeypatch):
    monkeypatch.delenv("SPYRE_GDN_DELTA_CANON_COMMIT", raising=False)
    xs = _inputs()
    assert all(a is b for a, b in zip(dl.canon_commit_inputs(xs, "t0"), xs))


def test_mode_1_copies_only_non_upload_layouts(fake_layouts, monkeypatch, capsys):
    monkeypatch.setenv("SPYRE_GDN_DELTA_CANON_COMMIT", "1")
    xs = _inputs()
    out = dl.canon_commit_inputs(xs, "t1")
    assert out[1] is xs[1] and out[3] is xs[3]
    for i in (0, 2):
        assert out[i] is not xs[i] and out[i].shape == xs[i].shape and out[i].is_contiguous()
    log = capsys.readouterr().out
    assert "GDN_DELTA_COMMIT_LAYOUTS" in log and '"tag": "t1"' in log
    dl.canon_commit_inputs(xs, "t1")  # logged once per tag
    assert "GDN_DELTA_COMMIT_LAYOUTS" not in capsys.readouterr().out


def test_mode_all_copies_every_device_input(fake_layouts, monkeypatch):
    monkeypatch.setenv("SPYRE_GDN_DELTA_CANON_COMMIT", "all")
    xs = _inputs()
    out = dl.canon_commit_inputs(xs, None)
    assert all(out[i] is not xs[i] for i in (0, 1, 2)) and out[3] is xs[3]


def test_cpu_values_unchanged(monkeypatch):
    """On host tensors the helper is a no-op in every mode (CPU suites keep their numerics)."""
    for mode in ("0", "1", "all"):
        monkeypatch.setenv("SPYRE_GDN_DELTA_CANON_COMMIT", mode)
        xs = [torch.randn(4, 8)[:, :4], torch.randn(2)]
        assert all(a is b for a, b in zip(dl.canon_commit_inputs(xs, None), xs))
