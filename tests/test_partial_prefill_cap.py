"""One sequence prefills per step by default (spyre-inference SPYRE_MAX_NUM_PARTIAL_PREFILLS=1)."""

import importlib.util

import pytest

pytestmark = pytest.mark.skipif(importlib.util.find_spec("sglang") is None, reason="sglang not importable")

# Resolve the platform first, as the server does: importing the plugin module cold re-enters
# sglang.srt.platforms through sglang.srt.utils.
from sglang.srt.platforms import current_platform  # noqa: E402,F401


def _args(**kw):
    class _Args:
        disable_cuda_graph = False
        dtype = "auto"
        attention_backend = None
        page_size = None
        tp_size = 1
        watchdog_timeout = 300
        disable_overlap_schedule = False
        disable_hybrid_swa_memory = False
        prefill_max_requests = None
        is_embedding = False
        speculative_algorithm = None

    a = _Args()
    for k, v in kw.items():
        setattr(a, k, v)
    return a


def _apply(args):
    from sglang_spyre_backend.platform import SpyreSRTPlatform

    SpyreSRTPlatform.__new__(SpyreSRTPlatform).apply_server_args_defaults(args)
    return args


def test_default_caps_partial_prefills_at_one(monkeypatch):
    monkeypatch.delenv("SPYRE_MAX_NUM_PARTIAL_PREFILLS", raising=False)
    assert _apply(_args()).prefill_max_requests == 1


@pytest.mark.parametrize("env,expected", [("2", 2), ("0", None), ("-1", None)])
def test_env_sets_or_removes_the_cap(monkeypatch, env, expected):
    monkeypatch.setenv("SPYRE_MAX_NUM_PARTIAL_PREFILLS", env)
    assert _apply(_args()).prefill_max_requests == expected


def test_explicit_flag_and_pooling_are_left_alone(monkeypatch):
    monkeypatch.delenv("SPYRE_MAX_NUM_PARTIAL_PREFILLS", raising=False)
    assert _apply(_args(prefill_max_requests=3)).prefill_max_requests == 3
    from sglang_spyre_backend import platform

    monkeypatch.setattr(platform.SpyreSRTPlatform, "_configure_tensor_parallel", staticmethod(lambda a: None))
    monkeypatch.setattr("sglang_spyre_backend.encoder.apply_encoder_server_defaults", lambda a: None)
    assert _apply(_args(is_embedding=True)).prefill_max_requests is None


def test_speculative_serving_is_left_alone(monkeypatch):
    monkeypatch.delenv("SPYRE_MAX_NUM_PARTIAL_PREFILLS", raising=False)
    assert _apply(_args(speculative_algorithm="DFLASH")).prefill_max_requests is None
