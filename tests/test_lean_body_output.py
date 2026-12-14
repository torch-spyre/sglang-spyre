"""CPU tests for SPYRE_LEAN_BODY_OUTPUT (model_wrapper._BodyBuckets._lean_host_output); no card."""

from types import SimpleNamespace

import pytest
import torch

try:  # model_wrapper names torch.device("spyre") at import; name the backend without starting any runtime
    torch.device("spyre")
except RuntimeError:
    torch.utils.rename_privateuse1_backend("spyre")

from sglang_spyre_backend.model_wrapper import _BodyBuckets, _lean_rows_needed


class _Mode:
    def __init__(self, name):
        self.name = name


class _Capture:
    def __init__(self, need):
        self._need = need

    def need_capture(self):
        return self._need


def _fb(mode, lens=None, **kw):
    base = dict(forward_mode=_Mode(mode), extend_seq_lens_cpu=lens, spec_info=None, return_logprob=False,
                capture_hidden_mode=_Capture(False))
    base.update(kw)
    return SimpleNamespace(**base)


class _Head:
    def __init__(self, ok=True):
        self.ok = ok

    def _eligible(self, hidden, bias=None):
        return self.ok


def test_rows_needed():
    assert _lean_rows_needed(_fb("DECODE"), 4) == 4
    assert _lean_rows_needed(_fb("MIXED", [509, 1, 1, 1]), 512) == 508
    assert _lean_rows_needed(_fb("EXTEND", [100, 28]), 128) == 99
    assert _lean_rows_needed(_fb("EXTEND", [100, 27]), 128) is None  # lens do not cover the rows
    assert _lean_rows_needed(_fb("TARGET_VERIFY", [4]), 4) is None
    assert _lean_rows_needed(_fb("IDLE"), 0) is None
    assert _lean_rows_needed(_fb("MIXED", [509, 3], return_logprob=True), 512) is None
    assert _lean_rows_needed(_fb("DECODE", spec_info=object()), 4) is None
    assert _lean_rows_needed(_fb("DECODE", capture_hidden_mode=_Capture(True)), 4) is None
    assert _lean_rows_needed(None, 4) is None


@pytest.mark.parametrize("mode,lens,n,bucket", [("MIXED", [509, 1, 1, 1], 512, 512), ("EXTEND", [3, 2], 5, 512),
                                                ("DECODE", None, 3, 4)])
def test_lean_output_matches_needed_rows(mode, lens, n, bucket, monkeypatch):
    monkeypatch.setenv("SPYRE_LEAN_BODY_OUTPUT", "1")
    b = _BodyBuckets([4, 512], device=torch.device("cpu"))
    dev = torch.randn(bucket, 16, dtype=torch.float16)
    fb = _fb(mode, lens)
    host = b._lean_host_output(_Head(), dev, fb, n, allow_host=True)
    assert host is not None and host.shape == (n, 16) and host.dtype == dev.dtype
    r0 = _lean_rows_needed(fb, n)
    assert torch.equal(host[r0:n], dev[r0:n])
    assert (host[:r0] == 0).all()
    if lens:  # every row the logits processor prunes to is exact
        last = torch.cumsum(torch.tensor(lens), 0) - 1
        assert torch.equal(host[last], dev[:n][last])
    assert b.lean_steps == 1


def test_lean_output_off(monkeypatch):
    b = _BodyBuckets([4], device=torch.device("cpu"))
    dev = torch.randn(4, 8)
    fb = _fb("DECODE")
    assert b._lean_host_output(None, dev, fb, 4, allow_host=True) is None  # no device head
    assert b._lean_host_output(_Head(ok=False), dev, fb, 4, allow_host=True) is None  # head would not serve it
    assert b._lean_host_output(_Head(), dev, fb, 4) is None  # host output: nothing to save
    monkeypatch.setenv("SPYRE_LEAN_BODY_OUTPUT", "0")
    assert b._lean_host_output(_Head(), dev, fb, 4, allow_host=True) is None


def test_lean_small_bucket_keeps_full_copy(monkeypatch):
    """A slice of a small bucket costs more on the card than the full copy, so it falls back (decode still lean)."""
    monkeypatch.setenv("SPYRE_LEAN_BODY_OUTPUT", "1")
    b = _BodyBuckets([64], device=torch.device("cpu"))
    dev = torch.randn(64, 8, dtype=torch.float16)
    assert b._lean_host_output(_Head(), dev, _fb("EXTEND", [30, 7]), 37, allow_host=True) is None
    monkeypatch.setenv("SPYRE_LEAN_MIN_ROWS", "32")
    assert b._lean_host_output(_Head(), dev, _fb("EXTEND", [30, 7]), 37, allow_host=True) is not None
    monkeypatch.setenv("SPYRE_LEAN_MIN_ROWS", "192")
    host = b._lean_host_output(_Head(), dev[:4], _fb("DECODE"), 4, allow_host=True)
    assert host is not None and (host == 0).all()  # decode reads no host rows
