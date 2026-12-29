"""CPU tests for sglang_spyre_backend.scheduler_rpc (no card): a registered name reaches the
handler through the real Scheduler.handle_rpc_request on SGLang 0.5.23 and 1.0, and the
1.0 allowlist still rejects every other name."""

from types import SimpleNamespace

import pytest

from sglang.srt.managers import scheduler as scheduler_module
from sglang.srt.managers.io_struct import RpcReqInput
from sglang_spyre_backend.scheduler_rpc import register_scheduler_rpc

NAME = "spyre_test_probe"
HAS_ALLOWLIST = hasattr(scheduler_module, "RPC_METHODS")


@pytest.fixture
def scheduler(monkeypatch):
    if HAS_ALLOWLIST:
        from sglang.srt.managers.scheduler_components import weight_updater

        manager_cls = weight_updater.SchedulerWeightUpdaterManager
        # Restore both allowlist copies and the manager class after the test.
        monkeypatch.setattr(weight_updater, "RPC_METHODS", weight_updater.RPC_METHODS)
        monkeypatch.setattr(scheduler_module, "RPC_METHODS", scheduler_module.RPC_METHODS)
        monkeypatch.setattr(manager_cls, NAME, None, raising=False)
        monkeypatch.delattr(manager_cls, NAME)
        monkeypatch.setattr(
            scheduler_module, "control_request_all_gather_object", lambda obj: [obj]
        )
        sched = SimpleNamespace()
        # A bare manager: the registered method reads only its ``scheduler`` field.
        sched.weight_updater = manager_cls.__new__(manager_cls)
        sched.weight_updater.scheduler = sched
    else:
        monkeypatch.setattr(scheduler_module.Scheduler, NAME, None, raising=False)
        monkeypatch.delattr(scheduler_module.Scheduler, NAME)
        monkeypatch.setattr(scheduler_module, "barrier", lambda group=None: None)
        # A bare Scheduler: handle_rpc_request reads only the method and tp_group.
        sched = scheduler_module.Scheduler.__new__(scheduler_module.Scheduler)
        sched.tp_group = SimpleNamespace(cpu_group=None)
    return sched


def call(sched, method, **params):
    return scheduler_module.Scheduler.handle_rpc_request(
        sched, RpcReqInput(method=method, parameters=params)
    )


def test_registered_method_receives_scheduler_and_params(scheduler):
    seen = []
    register_scheduler_rpc(NAME, lambda s, *, start: seen.append((s, start)))
    out = call(scheduler, NAME, start=True)
    assert out.success, out.message
    assert seen == [(scheduler, True)]


def test_handler_error_is_reported(scheduler):
    def fail(s, *, start):
        raise AssertionError("not called")

    register_scheduler_rpc(NAME, fail)
    out = call(scheduler, NAME, start=False)
    assert not out.success and "not called" in out.message


def test_registration_is_idempotent(scheduler):
    fn = lambda s: None  # noqa: E731
    register_scheduler_rpc(NAME, fn)
    register_scheduler_rpc(NAME, fn)
    if HAS_ALLOWLIST:
        from sglang.srt.managers.scheduler_components import weight_updater

        assert scheduler_module.RPC_METHODS.count(NAME) == 1
        assert weight_updater.RPC_METHODS.count(NAME) == 1


@pytest.mark.skipif(not HAS_ALLOWLIST, reason="SGLang 0.5.23 has no RPC allowlist")
def test_allowlist_still_rejects_other_names(scheduler):
    register_scheduler_rpc(NAME, lambda s: None)
    out = call(scheduler, "flush_cache")
    assert not out.success and "is not an RPC method" in out.message


@pytest.mark.skipif(not HAS_ALLOWLIST, reason="SGLang 0.5.23 has no RPC allowlist")
def test_refuses_to_shadow_upstream_method(scheduler):
    with pytest.raises(ValueError, match="already"):
        register_scheduler_rpc("save_remote_model", lambda s: None)
