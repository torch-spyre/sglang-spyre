"""``device="spyre"`` runs the body on the card, with SGLang's index tensors on the host (card-free).

The platform's server-args defaults hand SGLang ``device="cpu"`` and mark the process for the card
(``device_mode``). Here SGLang 0.5.23's own resolution machinery records the declaration and publishes the
config bags, which is where SGLang's ``ModelRunner`` reads its device.
"""

from __future__ import annotations

import logging

import pytest

pytest.importorskip("sglang.srt.runtime_context")

from sglang.srt.arg_groups.overrides import record_foreign_defaults, resolution_result  # noqa: E402
from sglang.srt.runtime_context import get_device, publish, reset_context  # noqa: E402
from sglang.srt.server_args import ServerArgs  # noqa: E402

from sglang_spyre_backend import device_mode  # noqa: E402


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    monkeypatch.delenv(device_mode.BODY_ON_CARD_ENV, raising=False)
    monkeypatch.delenv(device_mode.LEGACY_ENV, raising=False)
    yield
    reset_context()


def _resolve(device: str) -> ServerArgs:
    """What SGLang does with a platform's defaults: hand them a stand-in, declare what they assign, publish."""
    server_args = ServerArgs(model_path="dummy", device=device)
    record_foreign_defaults(server_args, "platform:spyre", device_mode.apply_device_default)
    server_args.resolve_once()
    publish(server_args, role="scheduler")
    return server_args


@pytest.mark.parametrize("device", ["spyre", "spyre:0"])
def test_device_spyre_is_the_host_device_to_sglang_with_the_body_on_the_card(device):
    server_args = _resolve(device)
    assert get_device().device == "cpu"  # ModelRunner.device: SGLang's index tensors stay on the host
    assert resolution_result(server_args, "device") == "cpu"
    assert server_args.device == device  # the record keeps the operator's input
    assert device_mode.body_on_card()


def test_a_later_host_engine_in_the_same_process_runs_on_the_host(monkeypatch):
    monkeypatch.setenv(device_mode.BODY_ON_CARD_ENV, "1")  # left by an earlier device="spyre" engine
    _resolve("cpu")
    assert get_device().device == "cpu"
    assert not device_mode.body_on_card()


def test_a_reused_spyre_record_still_runs_on_the_card():
    """An engine that reuses a record SGLang already resolved skips the platform hook, so after a ``device="cpu"``
    engine cleared the variable only the record still says "spyre"; the load hook checks it too."""
    spyre = _resolve("spyre")
    host = _resolve("cpu")
    assert not device_mode.body_on_card()
    assert device_mode.body_on_card(spyre)
    assert not device_mode.body_on_card(host)


def test_the_old_variable_still_works_and_points_to_device_spyre(monkeypatch, caplog):
    monkeypatch.setenv(device_mode.LEGACY_ENV, "1")
    with caplog.at_level(logging.WARNING, logger=device_mode.__name__):
        _resolve("cpu")
    assert device_mode.body_on_card()
    assert "SGLANG_FORCE_DEVICE_SPYRE=1 is deprecated" in caplog.text
    assert 'device="spyre"' in caplog.text


def test_the_platform_defaults_map_the_device(monkeypatch):
    """The platform hook calls the mapping (the rest of the hook is covered in test_platform_ports)."""
    from sglang_spyre_backend import platform

    seen = []
    monkeypatch.setattr(device_mode, "apply_device_default", seen.append)
    monkeypatch.setattr(platform.SpyreSRTPlatform, "_configure_tensor_parallel", staticmethod(lambda args: None))

    class _Args:
        device = "spyre"
        disable_cuda_graph = False
        dtype = "auto"
        attention_backend = None
        page_size = None
        tp_size = 1
        watchdog_timeout = 300
        disable_overlap_schedule = False
        disable_hybrid_swa_memory = False

    args = _Args()
    platform.SpyreSRTPlatform.__new__(platform.SpyreSRTPlatform).apply_server_args_defaults(args)
    assert seen == [args]


@pytest.mark.parametrize(("given", "resolved"), [(None, 512), (2048, 2048), (-1, -1)])
def test_the_platform_defaults_the_chunk_to_spyre_inferences_prefill_bucket(monkeypatch, given, resolved):
    """SGLang would size the chunk from the host's memory; the platform declares spyre-inference's 512 instead, and
    keeps a size the operator passed."""
    from sglang_spyre_backend import platform

    monkeypatch.setattr(platform.SpyreSRTPlatform, "_configure_tensor_parallel", staticmethod(lambda args: None))
    server_args = ServerArgs(model_path="dummy", device="spyre", chunked_prefill_size=given)
    hook = platform.SpyreSRTPlatform.__new__(platform.SpyreSRTPlatform).apply_server_args_defaults
    record_foreign_defaults(server_args, "platform:spyre", hook)
    server_args.resolve_once()
    publish(server_args, role="scheduler")
    assert resolution_result(server_args, "chunked_prefill_size") == resolved
    assert server_args.chunked_prefill_size == given  # the record keeps the operator's input
