"""TP4 host defaults: the server binds to the cards' NUMA node and ranges spyre-comms' all-reduce selection."""

import importlib.util

import pytest

pytestmark = pytest.mark.skipif(importlib.util.find_spec("sglang") is None, reason="sglang not importable")

from sglang.srt.platforms import current_platform  # noqa: E402,F401

from sglang_spyre_backend.platform import (  # noqa: E402
    _TP4_ALLREDUCE_RANGES,
    _apply_allreduce_ranges,
    _bind_to_card_numa_node,
    _model_key,
)


def test_ranges_default_at_tp4():
    env = {}
    assert _apply_allreduce_ranges(4, env)
    assert env == _TP4_ALLREDUCE_RANGES
    assert env["COLL_ALLREDUCE_REDUCESCATTERALLGATHER_RANGE"] == "4194304,inf"
    assert env["COLL_ALLREDUCE_PAIRWISEPOW2_RANGE"] == "0,4194303"
    assert "COLL_ALLREDUCE_ALGO" not in env  # a forced algorithm would bypass its range


@pytest.mark.parametrize(
    "env",
    [{"SPYRE_TP4_AR_RANGES": "0"}, {"COLL_ALLREDUCE_ALGO": "AllReduce_PairwisePow2"},
     {"COLL_ALLREDUCE_BITREEBCAST_RANGE": "0,inf"}],
)
def test_ranges_left_to_the_user(env):
    before = dict(env)
    assert not _apply_allreduce_ranges(4, env)
    assert env == before


@pytest.mark.parametrize("tp", [1, 2, 8])
def test_ranges_only_at_tp4(tp):
    env = {}
    assert not _apply_allreduce_ranges(tp, env) and env == {}


def test_gemma4_26b_split_from_its_microbench():
    env = {}
    assert _apply_allreduce_ranges(4, env, model=("gemma4", 2816))
    assert env["COLL_ALLREDUCE_REDUCESCATTERALLGATHER_RANGE"] == "2162688,inf"  # 384 x 2816 fp16 rows
    for algo in ("PAIRWISEPOW2", "SELFLESS_ALLGATHERSUM", "BITREEBCAST", "LINEARBCAST", "GATHERSUMBCAST", "ALLGATHERSUM"):
        assert env[f"COLL_ALLREDUCE_{algo}_RANGE"] == "0,2162687"
    assert "COLL_ALLREDUCE_ALGO" not in env


@pytest.mark.parametrize("model", [None, ("granite", 4096), ("gemma4", 2560)])
def test_other_models_keep_the_4mib_split(model):
    env = {}
    assert _apply_allreduce_ranges(4, env, model=model)
    assert env == _TP4_ALLREDUCE_RANGES


def test_model_key_reads_the_text_config(monkeypatch):
    import types

    import transformers

    cfg = types.SimpleNamespace(model_type="gemma4", text_config=types.SimpleNamespace(hidden_size=2816))
    monkeypatch.setattr(transformers.AutoConfig, "from_pretrained", lambda *a, **k: cfg)
    assert _model_key(types.SimpleNamespace(model_path="m", revision=None)) == ("gemma4", 2816)
    flat = types.SimpleNamespace(model_type="granite", hidden_size=4096, text_config=None)
    monkeypatch.setattr(transformers.AutoConfig, "from_pretrained", lambda *a, **k: flat)
    assert _model_key(types.SimpleNamespace(model_path="m")) == ("granite", 4096)


def test_model_key_unreadable_config_is_none(monkeypatch):
    import types

    import transformers

    def boom(*a, **k):
        raise OSError("no config")

    monkeypatch.setattr(transformers.AutoConfig, "from_pretrained", boom)
    assert _model_key(types.SimpleNamespace(model_path="m")) is None


def _sysfs(tmp_path, card_nodes):
    # Two nodes of 4 cores x 2 threads: node0 = 0-3,8-11, node1 = 4-7,12-15 (siblings c, c+8).
    for n, cl in enumerate(("0-3,8-11", "4-7,12-15")):
        d = tmp_path / "devices/system/node" / f"node{n}"
        d.mkdir(parents=True)
        (d / "cpulist").write_text(cl + "\n")
    for c in range(16):
        d = tmp_path / "devices/system/cpu" / f"cpu{c}/topology"
        d.mkdir(parents=True)
        (d / "thread_siblings_list").write_text(f"{c % 8},{c % 8 + 8}\n")
    env = {}
    for i, n in enumerate(card_nodes):
        addr = f"0000:{0x71 + i:02x}:00.0"
        d = tmp_path / "bus/pci/devices" / addr
        d.mkdir(parents=True)
        (d / "numa_node").write_text(f"{n}\n")
        env[f"AIU_WORLD_RANK_{i}"] = addr
    return env


def _bind(tmp_path, env, tp=4):
    calls = []
    node = _bind_to_card_numa_node(tp, env, sysfs=str(tmp_path), affinity=set(range(16)),
                                   setaffinity=lambda pid, cpus: calls.append(set(cpus)))
    return node, calls


def test_binds_to_the_cards_node(tmp_path):
    env = _sysfs(tmp_path, [0, 0, 0, 0])
    bound, calls = _bind(tmp_path, env)
    assert bound == (0, 4)  # node 0, 4 physical cores
    assert calls == [{0, 1, 2, 3, 8, 9, 10, 11}]


def test_pinned_cards_pick_their_node(tmp_path):
    env = _sysfs(tmp_path, [0, 0, 0, 0, 1, 1, 1, 1])
    env["SPYRE_DEVICES"] = "4,5,6,7"
    bound, calls = _bind(tmp_path, env)
    assert bound == (1, 4) and calls == [{4, 5, 6, 7, 12, 13, 14, 15}]


def test_split_cards_or_opt_out_bind_nothing(tmp_path):
    env = _sysfs(tmp_path, [0, 0, 1, 1])
    assert _bind(tmp_path, env) == (None, [])
    env = _sysfs(tmp_path / "b", [0, 0, 0, 0])
    env["SPYRE_NUMA_BIND"] = "0"
    assert _bind(tmp_path / "b", env) == (None, [])
    assert _bind(tmp_path / "b", {}, tp=4) == (None, [])  # no card addresses


def test_already_bound_is_not_rebound(tmp_path):
    env = _sysfs(tmp_path, [0, 0, 0, 0])
    calls = []
    bound = _bind_to_card_numa_node(4, env, sysfs=str(tmp_path), affinity={0, 1, 8, 9},
                                    setaffinity=lambda pid, cpus: calls.append(cpus))
    assert bound == (0, 2) and calls == []


def test_thread_split_uses_the_bound_cores(monkeypatch):
    from sglang_spyre_backend import envs
    from sglang_spyre_backend.threading_config import configure_threading

    monkeypatch.delenv("SPYRE_NUM_CPUS", raising=False)
    monkeypatch.setenv("SPYRE_UPDATE_THREAD_CONFIG", "1")
    monkeypatch.delenv("OMP_WAIT_POLICY", raising=False)
    for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        monkeypatch.setenv(k, "96")
    envs.clear_env_cache()
    configure_threading(worker_count=4, cpu_count=24)
    assert __import__("os").environ["OMP_NUM_THREADS"] == "6"
    monkeypatch.setenv("SPYRE_NUM_CPUS", "8")  # the user's count wins
    envs.clear_env_cache()
    configure_threading(worker_count=4, cpu_count=24)
    assert __import__("os").environ["OMP_NUM_THREADS"] == "2"
    envs.clear_env_cache()
