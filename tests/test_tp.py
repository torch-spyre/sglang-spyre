"""CPU tests for the TP port: per-rank spawn env, config validation, collectives.

The collective tests run the Spyre code paths on a 2-rank gloo group with CPU
tensors standing in for Spyre ones; the device gate is a real TP2 run.
"""

import multiprocessing as mp
import os
import pickle
import socket
from types import SimpleNamespace

import pytest
import torch

# SGLang first, as in the server: importing the backend first re-enters it
# mid-import through platform discovery.
import sglang.srt.utils.common  # noqa: F401
import _tp_helpers  # noqa: E402
from sglang_spyre_backend.device import TP_SIZE_ENV, SpyreDeviceMixin, comms_env_for_rank

_ENV = ("RANK", "WORLD_SIZE", "LOCAL_RANK", "LOCAL_WORLD_SIZE")




def test_reindex_device_id_sets_child_env_and_restores(monkeypatch):
    monkeypatch.setenv(TP_SIZE_ENV, "4")
    for k in _ENV:
        monkeypatch.setenv(k, "0" if "RANK" in k else "1")
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    with SpyreDeviceMixin().reindex_device_id(2) as dev:
        assert dev == 2
        p = ctx.Process(target=_tp_helpers.report_env, args=(q,))
        p.start()
    child = q.get(timeout=60)
    p.join(60)
    assert child == {"RANK": "2", "LOCAL_RANK": "2", "WORLD_SIZE": "4", "LOCAL_WORLD_SIZE": "4"}
    assert os.environ["RANK"] == "0" and os.environ["WORLD_SIZE"] == "1"


def test_comms_env_removes_unset_vars(monkeypatch):
    for k in _ENV:
        monkeypatch.delenv(k, raising=False)
    with comms_env_for_rank(1, 2):
        assert os.environ["LOCAL_RANK"] == "1"
    assert all(k not in os.environ for k in _ENV)


def _args(**kw):
    base = dict(tp_size=2, dp_size=1, pp_size=1, nnodes=1, attn_cp_size=1, ep_size=1,
                moe_dp_size=1, base_gpu_id=0, gpu_id_step=1, attn_dp_size=1,
                enable_dp_lm_head=False, enable_symm_mem=False, dtype="float16")
    base.update(kw)
    return SimpleNamespace(**base)


def test_tp_config_accepts_tp_world(monkeypatch):
    from sglang_spyre_backend.platform import SpyreSRTPlatform

    monkeypatch.delenv("SGLANG_ONE_VISIBLE_DEVICE_PER_PROCESS", raising=False)
    # The TP4 host defaults would bind this process and set spyre-comms envs (test_tp4_host_defaults.py).
    monkeypatch.setenv("SPYRE_NUMA_BIND", "0")
    monkeypatch.setenv("SPYRE_TP4_AR_RANGES", "0")
    SpyreSRTPlatform._configure_tensor_parallel(_args(tp_size=4))
    assert os.environ[TP_SIZE_ENV] == "4"
    assert os.environ["SGLANG_ONE_VISIBLE_DEVICE_PER_PROCESS"] == "1"


@pytest.mark.parametrize(
    "bad", [dict(dp_size=2), dict(pp_size=2), dict(dtype="bfloat16"), dict(base_gpu_id=1),
            dict(attn_dp_size=2)]
)
def test_tp_config_rejects(bad):
    from sglang_spyre_backend.platform import SpyreSRTPlatform

    with pytest.raises(ValueError):
        SpyreSRTPlatform._configure_tensor_parallel(_args(**bad))


def test_tp1_keeps_bf16_allowed():
    from sglang_spyre_backend.platform import SpyreSRTPlatform

    SpyreSRTPlatform._configure_tensor_parallel(_args(tp_size=1, dtype="bfloat16"))


def _free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def test_spyre_collectives_on_gloo():
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    port = _free_port()
    procs = [ctx.Process(target=_tp_helpers.collective_worker, args=(r, port, q)) for r in range(2)]
    for p in procs:
        p.start()
    results = {r: pickle.loads(o) for r, o in (q.get(timeout=180) for _ in procs)}
    for p in procs:
        p.join(60)
    base = torch.arange(6, dtype=torch.float32).reshape(2, 3)
    for r in range(2):
        o = results[r]
        torch.testing.assert_close(o["ar"], 2 * base + 10)
        torch.testing.assert_close(o["ar_compiled"], 2 * base + 10)
        exp = torch.cat([torch.zeros(2, 64), torch.ones(2, 64)], dim=-1)
        torch.testing.assert_close(o["ag"], exp)
        torch.testing.assert_close(o["ag_compiled"], exp)
        exp_pad = torch.cat([torch.ones(3, 5), 2 * torch.ones(3, 5)], -1)
        torch.testing.assert_close(o["ag_pad"], exp_pad)
        torch.testing.assert_close(o["ag_pad_compiled"], exp_pad)
        assert o["unaligned_compiled_raised"]
