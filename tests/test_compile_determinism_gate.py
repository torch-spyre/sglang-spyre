"""Deterministic CP-SAT plans only for GDN models; everything else compiles with torch-spyre's default, as vLLM."""

import importlib.util
import json
from types import SimpleNamespace

import pytest

pytestmark = pytest.mark.skipif(importlib.util.find_spec("sglang") is None, reason="sglang not importable")

from sglang.srt.platforms import current_platform  # noqa: E402,F401

from sglang_spyre_backend import spyre_compile_guard  # noqa: E402
from sglang_spyre_backend.platform import _gdn_model  # noqa: E402


def _model(tmp_path, cfg):
    (tmp_path / "config.json").write_text(json.dumps(cfg))
    return SimpleNamespace(model_path=str(tmp_path), revision=None)


@pytest.mark.parametrize("cfg", [
    {"model_type": "qwen3_5"},
    {"model_type": "qwen3_5_moe"},
    {"model_type": "qwen3_next"},
    {"model_type": "x", "text_config": {"model_type": "qwen3_5_text"}},
    {"model_type": "x", "layer_types": ["linear_attention", "full_attention"]},
])
def test_gdn_models_are_detected(tmp_path, cfg):
    assert _gdn_model(_model(tmp_path, cfg))


@pytest.mark.parametrize("cfg", [
    {"model_type": "granite"},
    {"model_type": "gemma4", "text_config": {"model_type": "gemma4_text",
                                            "layer_types": ["sliding_attention", "full_attention"]}},
    {"model_type": "qwen3"},
])
def test_other_models_are_not(tmp_path, cfg):
    assert not _gdn_model(_model(tmp_path, cfg))


def test_unreadable_config_is_not_gdn(tmp_path):
    assert not _gdn_model(SimpleNamespace(model_path=str(tmp_path / "missing"), revision=None))


def test_deterministic_only_when_set(monkeypatch):
    monkeypatch.delenv("SPYRE_COMPILE_DETERMINISTIC", raising=False)
    assert not spyre_compile_guard.deterministic()
    monkeypatch.setenv("SPYRE_COMPILE_DETERMINISTIC", "1")
    assert spyre_compile_guard.deterministic()
    monkeypatch.setenv("SPYRE_COMPILE_DETERMINISTIC", "0")
    assert not spyre_compile_guard.deterministic()


def _apply(monkeypatch, tmp_path, cfg, env=None):
    import os

    from sglang_spyre_backend.platform import SpyreSRTPlatform

    monkeypatch.setattr(SpyreSRTPlatform, "_configure_tensor_parallel", staticmethod(lambda a: None))
    monkeypatch.setenv("SPYRE_COMPILE_DETERMINISTIC", "x")  # recorded, so the test's value is undone afterwards
    if env is None:
        monkeypatch.delenv("SPYRE_COMPILE_DETERMINISTIC")
    else:
        monkeypatch.setenv("SPYRE_COMPILE_DETERMINISTIC", env)
    tmp_path.mkdir()
    (tmp_path / "config.json").write_text(json.dumps(cfg))
    a = SimpleNamespace(model_path=str(tmp_path), revision=None, disable_cuda_graph=False, dtype="auto",
                        attention_backend=None, page_size=None, tp_size=1, watchdog_timeout=300,
                        disable_overlap_schedule=False, disable_hybrid_swa_memory=False,
                        prefill_max_requests=None, is_embedding=False, speculative_algorithm=None)
    SpyreSRTPlatform.__new__(SpyreSRTPlatform).apply_server_args_defaults(a)
    return os.environ.get("SPYRE_COMPILE_DETERMINISTIC")


def test_server_defaults_turn_it_on_for_gdn_only(monkeypatch, tmp_path):
    assert _apply(monkeypatch, tmp_path / "gdn", {"model_type": "qwen3_5"}) == "1"
    assert _apply(monkeypatch, tmp_path / "dense", {"model_type": "granite"}) is None
    assert _apply(monkeypatch, tmp_path / "optout", {"model_type": "qwen3_5"}, env="0") == "0"
    assert _apply(monkeypatch, tmp_path / "optin", {"model_type": "granite"}, env="1") == "1"


def test_planner_worker_count_leaves_the_host_budget(monkeypatch):
    import os

    from sglang_spyre_backend import envs

    monkeypatch.setenv("SPYRE_COMPILE_DETERMINISTIC", "1")
    for user in (None, "8"):
        for k in ("SPYRE_NUM_CPUS", "SPYRE_NUM_CPUS_PLANNER_ONLY"):
            monkeypatch.setenv(k, "x")  # recorded, so the test's value is undone afterwards
            monkeypatch.delenv(k)
        if user:
            monkeypatch.setenv("SPYRE_NUM_CPUS", user)
        spyre_compile_guard.set_env_defaults()
        envs._cache.pop("SPYRE_NUM_CPUS", None)
        if user is None:  # one CP-SAT worker for torch-spyre, the host split still detects its cores
            assert os.environ["SPYRE_NUM_CPUS"] == "1" and envs.SPYRE_NUM_CPUS == 0
        else:  # a user budget is both
            assert os.environ["SPYRE_NUM_CPUS"] == "8" and envs.SPYRE_NUM_CPUS == 8
        envs._cache.pop("SPYRE_NUM_CPUS", None)
