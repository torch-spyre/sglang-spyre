"""Card-free: the S5 stall probe (GC, compile and watchdog events per rank) and the GC policy flags.
Card safety: eagle_harness_cpu blocks ``torch_spyre._C.start_runtime``; nothing asks for ``device="spyre"``.
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import eagle_harness_cpu  # noqa: E402,F401  (sglang first, card guard: torch_spyre's runtime never starts)

import gc
import json
import time
from unittest.mock import patch

import pytest
import torch

from sglang_spyre_backend import stall_probe


@pytest.fixture(autouse=True)
def _no_accelerator_probe():
    """Dynamo probes the current accelerator (torch_spyre, once another test imported it), which would open a card:
    the card guard refuses that, so compiles here see no accelerator (test_traced_kv_sglang does the same)."""
    with patch("torch.accelerator.is_available", return_value=False):
        yield


def _events(path):
    with open(path) as f:
        return [json.loads(line) for line in f]


@pytest.fixture
def probe(tmp_path):
    p = stall_probe.StallProbe(str(tmp_path / "probe"), rank=0, watch_ms=150.0, gc_log_ms=1000.0)
    yield p
    p.close()


def _sleep_without_beats(seconds):
    time.sleep(seconds)


def test_forward_gc_compile_and_stall_events(probe):
    probe.forward("target", "EXTEND", 68)
    gc.collect()  # a gen-2 pass
    f = torch.compile(lambda x: x * 3 + 1, backend="eager")
    f(torch.ones(2))
    probe.forward("target", "TARGET_VERIFY", 16)
    _sleep_without_beats(0.5)  # no beat: the watchdog samples this thread's stack
    probe.forward("target", "TARGET_VERIFY", 16)
    probe.close()
    ev = _events(probe.path)
    kinds = [e["ev"] for e in ev]
    assert kinds[0] == "start" and kinds[-1] == "end"
    fwd = [e for e in ev if e["ev"] == "fwd"]
    assert [e["mode"] for e in fwd] == ["EXTEND", "TARGET_VERIFY", "TARGET_VERIFY"]
    assert fwd[1]["gc"][2] >= 1 and fwd[1]["comp"] >= 1 and fwd[2]["dt_ms"] >= 450
    gcs = [e for e in ev if e["ev"] == "gc"]
    assert any(e["gen"] == 2 for e in gcs)
    comps = [e for e in ev if e["ev"] == "compile"]
    assert comps and comps[0]["first"] and "<lambda>" in comps[0]["fn"]
    stalls = [e for e in ev if e["ev"] == "stall"]
    # The sleep is sampled (the compile before it may be too, when it takes over the watch threshold).
    slept = [e for e in stalls if any("_sleep_without_beats" in line for line in e["stack"])]
    assert 1 <= len(slept) <= 6 and slept[0]["held_ms"] >= 150
    assert ev[-1]["totals"]["stall_samples"] == len(stalls)


def test_beats_keep_the_watchdog_quiet(probe):
    probe.forward("draft", "DRAFT_EXTEND", 4)
    for _ in range(10):
        time.sleep(0.04)
        probe.beat()
    probe.close()
    assert not [e for e in _events(probe.path) if e["ev"] == "stall"]


def test_gen2_off_and_freeze_at_prefill(monkeypatch):
    saved = gc.get_threshold()
    monkeypatch.setenv(stall_probe.GC_GEN2_ENV, "0")
    monkeypatch.setenv(stall_probe.GC_FREEZE_ENV, "1")
    monkeypatch.setattr(stall_probe, "_FREEZE", False)
    try:
        stall_probe._apply_gc_policy()
        assert gc.get_threshold()[2] == 2**31 - 1
        assert stall_probe._FREEZE and gc.get_freeze_count() > 0
        gc.unfreeze()
        stall_probe.on_forward("draft", "EXTEND", 10)  # a draft prefill does not freeze
        assert gc.get_freeze_count() == 0
        stall_probe.on_forward("target", "TARGET_VERIFY", 16)
        assert gc.get_freeze_count() == 0
        stall_probe.on_forward("target", "EXTEND", 10)  # a new request
        assert gc.get_freeze_count() > 0
    finally:
        gc.unfreeze()
        gc.set_threshold(*saved)


def test_off_by_default(monkeypatch):
    for name in (stall_probe.ENV, stall_probe.GC_FREEZE_ENV, stall_probe.GC_GEN2_ENV):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(stall_probe, "_installed", False)
    monkeypatch.setattr(stall_probe, "PROBE", None)
    monkeypatch.setattr(stall_probe, "_FREEZE", False)
    saved = gc.get_threshold()
    assert stall_probe.install_from_env() is None
    assert gc.get_threshold() == saved and not stall_probe._FREEZE


def test_report_flags_slow_rounds_in_scored_requests(tmp_path, capsys):
    import importlib.util
    import pathlib

    spec = importlib.util.spec_from_file_location(
        "stall_probe_report", pathlib.Path(__file__).with_name("stall_probe_report.py")
    )
    rep = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rep)
    rows, t = [], 0.0
    for req in range(10):
        rows.append({"ev": "fwd", "kind": "target", "mode": "EXTEND", "t": t})
        for r in range(5):
            t += 1.5 if (req == 5 and r == 2) else 0.5
            if req == 5 and r == 2:
                rows.append({"ev": "gc", "gen": 2, "ms": 1000.0, "collected": 3, "t": t - 1.1})
            rows.append({"ev": "fwd", "kind": "target", "mode": "TARGET_VERIFY", "t": t})
        t += 1.0
    (tmp_path / "p.rank0.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    rep.report(str(tmp_path / "p"), 400.0)
    out = capsys.readouterr().out
    assert "request 5 (scored): 0 compiles (0 ms), 1 gen-2 GCs (1000 ms)" in out
    assert "SLOW round" in out and "gc gen2 1000.0 ms" in out
    assert out.count("SLOW round") == 1
