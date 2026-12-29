"""device="spyre" selection and the stock launcher's Spyre backend choices (card-free)."""

from __future__ import annotations

import logging
from types import SimpleNamespace

import pytest

from sglang_spyre_backend import device_select


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    monkeypatch.delenv(device_select.BODY_ENV, raising=False)
    monkeypatch.delenv(device_select.LEGACY_ENV, raising=False)
    monkeypatch.setattr(device_select, "_warned", [False])


@pytest.mark.parametrize("device", ["spyre", "spyre:0"])
def test_spyre_device_runs_sglang_on_the_host_and_marks_the_body(device):
    args = SimpleNamespace(device=device, sampling_backend=None)
    device_select.apply(args)
    assert args.device == "cpu"
    assert args.sampling_backend == "pytorch"  # what SGLang's CPU hook declares for device="cpu"
    assert device_select.body_on_card()


def test_user_sampling_backend_is_kept():
    args = SimpleNamespace(device="spyre", sampling_backend="flashinfer")
    device_select.apply(args)
    assert args.sampling_backend == "flashinfer"


def test_cpu_device_unmarks_a_previous_spyre_engine():
    device_select.apply(SimpleNamespace(device="spyre", sampling_backend=None))
    assert device_select.body_on_card()
    args = SimpleNamespace(device="cpu", sampling_backend=None)
    device_select.apply(args)
    assert args.device == "cpu" and args.sampling_backend is None
    assert not device_select.body_on_card()


def test_legacy_variable_still_works_and_warns_once(monkeypatch, caplog):
    monkeypatch.setenv(device_select.LEGACY_ENV, "1")
    with caplog.at_level(logging.WARNING, logger=device_select.__name__):
        device_select.apply(SimpleNamespace(device="cpu", sampling_backend=None))
        device_select.apply(SimpleNamespace(device="cpu", sampling_backend=None))
    assert device_select.body_on_card()
    assert [r.getMessage() for r in caplog.records].count(
        'SGLANG_FORCE_DEVICE_SPYRE=1 is deprecated; pass device="spyre" (--device spyre) instead.'
    ) == 1


def test_platform_defaults_apply_device_select():
    pytest.importorskip("sglang")
    from sglang_spyre_backend.platform import SpyreSRTPlatform

    platform = SpyreSRTPlatform.__new__(SpyreSRTPlatform)
    args = SimpleNamespace(
        device="spyre",
        sampling_backend=None,
        disable_cuda_graph=True,
        dtype="auto",
        attention_backend=None,
        page_size=None,
        json_model_override_args=None,
        tp_size=1,
    )
    platform.apply_server_args_defaults(args)
    assert (args.device, args.attention_backend, args.sampling_backend) == ("cpu", "spyre_paged", "pytorch")
    assert device_select.body_on_card()


def test_cli_plugin_registers_the_spyre_backends():
    pytest.importorskip("sglang")
    from sglang.srt.arg_groups.choices import ATTENTION_BACKEND_CHOICES

    from sglang_spyre_backend import launch_server

    launch_server.register_cli()
    launch_server.register_cli()  # idempotent
    for name in launch_server.SPYRE_ATTENTION_BACKENDS:
        assert ATTENTION_BACKEND_CHOICES.count(name) == 1


def test_cli_plugin_is_an_entry_point():
    import pathlib
    import tomllib

    project = tomllib.loads((pathlib.Path(__file__).parents[1] / "pyproject.toml").read_text())["project"]
    assert project["entry-points"]["sglang.srt.plugins"] == {
        "spyre_cli": "sglang_spyre_backend.launch_server:register_cli"
    }
