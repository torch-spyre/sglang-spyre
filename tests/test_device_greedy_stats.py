"""Card-free: H6 ``SPYRE_DEVICE_GREEDY_STATS`` (eagle_harness_port.DeviceGreedyStats), the Gemma two-stage device
argmax on the DeviceLMHead graph, equals the logits path's greedy ids.

1. chunk stats + the host combination == ``torch.max`` of the gathered, unpadded logits (first max, lowest rank on
   ties): TP 1 / 2 / 4, an unaligned shard, pad columns that would win unmasked, forced in-chunk / cross-chunk /
   cross-rank ties, rows 1..16;
2. ``head_greedy_stats`` compiled by inductor (fullgraph, dynamic=False) at TP 1 is bit-equal to eager and has no
   ``max`` / ``argmax`` node (they fall back to the CPU on torch-spyre);
3. through the in-process scheduler (tiny Qwen3.5, the head on "the device" = host, same code): spec-free greedy
   and EAGLE-4 static (TARGET_VERIFY w16, greedy_tokens_only) give the same tokens as the logits path, the stats
   path served the rows, and the check mode saw no mismatch.

Card safety: eagle_harness_cpu blocks ``torch_spyre._C.start_runtime``; nothing asks for ``device="spyre"``.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import eagle_harness_cpu as cpu  # noqa: E402  (sglang first, card guard)

from unittest.mock import patch  # noqa: E402

import pytest  # noqa: E402
import torch  # noqa: E402

from sglang_spyre_backend import eagle_harness_port as port  # noqa: E402
from sglang_spyre_backend.custom_ops import weight_placement as wp  # noqa: E402


def _gathered(world, rows, shard, pad_width, vocab, g, ties=True):
    """Per-rank padded fp16 logits ``[world * rows, pad_width]`` and the reference ``[rows, vocab]`` view."""
    full = (torch.randn(rows, world * shard, generator=g) * 4).half()
    if ties:
        full[:, 5] = full.max()  # an in-chunk tie with column 7 below
        full[0, 7] = full[0, 5]
        if rows > 1:
            full[1, 70] = full[1].max()  # cross-chunk tie
            full[1, 3] = full[1, 70]
        if world > 1 and rows > 2:
            full[2, shard + 1] = full[2].max() + 1  # cross-rank tie: rank 0 col 9 == rank 1 col 1
            full[2, 9] = full[2, shard + 1]
    parts = []
    for r in range(world):
        p = torch.full((rows, pad_width), 60000.0, dtype=torch.float16)  # pad columns would win unmasked
        p[:, :shard] = full[:, r * shard : (r + 1) * shard]
        cut = vocab - r * shard
        if cut < shard:
            p[:, max(cut, 0) : shard] = 60000.0  # vocabulary padding in the last shard
        parts.append(p)
    return torch.cat(parts), full[:, :vocab]


@pytest.mark.parametrize("world,shard,vocab,rows", [(1, 300, 300, 1), (1, 300, 251, 16), (2, 130, 251, 5),
                                                    (4, 62, 241, 16), (4, 62, 248, 3)])
def test_stats_combination_is_the_first_max(world, shard, vocab, rows):
    g = torch.Generator().manual_seed(world * 100 + rows)
    pad_width = ((shard + 63) // 64) * 64 + 64
    for trial in range(4):
        logits, ref = _gathered(world, rows, shard, pad_width, vocab, g, ties=trial % 2 == 0)

        def valid(r):
            return max(0, min(shard, vocab - r * shard))

        stats = torch.cat([
            port.chunk_argmax_stats(logits[r * rows : (r + 1) * rows], valid(r), slice_cols=128)
            for r in range(world)
        ])
        ids = port.combine_rank_stats(stats, world, rows, shard, valid)
        assert torch.equal(ids, ref.float().max(dim=-1)[1]), (trial, ids, ref.float().max(dim=-1))
        assert torch.equal(ids, ref.max(dim=-1)[1])


def test_head_graph_compiles_without_a_max_node():
    """Inductor CPU, fullgraph: the TP 1 head graph equals eager bit for bit; the FX graph reduces with amax /
    amin only (torch-spyre's max / argmax are CPU fallbacks)."""
    g = torch.Generator().manual_seed(7)
    hidden, shard, pad_width, rows = 256, 4000, 4096, 16
    x = torch.randn(rows, hidden, generator=g).half()
    w = (torch.randn(hidden, pad_width, generator=g) * 0.05).half()
    eager = port.head_greedy_stats(x, w, None, 1, shard)
    seen = []

    def backend(gm, inputs):
        seen.append({str(n.target) for n in gm.graph.nodes if n.op in ("call_function", "call_method")})
        from torch._inductor.compile_fx import compile_fx

        return compile_fx(gm, inputs)

    with patch("torch.accelerator.is_available", return_value=False):
        fn = torch.compile(port.head_greedy_stats, backend=backend, fullgraph=True, dynamic=False)
        out = fn(x, w, None, 1, shard)
    assert torch.equal(out, eager)
    assert len(seen) == 1
    assert {"amax", "amin"} <= seen[0], seen[0]
    assert not any(t in ("max", "argmax") or "aten.max" in t or "argmax" in t for t in seen[0]), seen[0]
    ids = port.combine_rank_stats(out, 1, rows, shard, lambda r: shard)
    assert torch.equal(ids, (x @ w)[:, :shard].max(dim=-1)[1])


# --------------------------------------------------------------------------- through the sglang scheduler


@pytest.fixture(scope="module")
def setup(tmp_path_factory):
    root = tmp_path_factory.mktemp("greedy-stats")
    cpu.load_plugins()
    prompt = torch.randint(3, cpu.VOCAB, (37,), generator=torch.Generator().manual_seed(5)).tolist()
    yield dict(qwen=cpu.write_target(str(root / "qwen")), draft=cpu.write_draft(str(root / "draft")), prompt=prompt)
    cpu.teardown_scheduler()


def _run(setup, *, stats, draft=False, new=64, oracle=None):
    from test_device_lm_head import host_spyre_head

    env = {port.GREEDY_STATS_ENV: "1", port.GREEDY_CHECK_ENV: "1000"} if stats else {}
    installed_stats = []
    with patch.dict(os.environ, env), cpu.host_spyre_kernels(), torch.no_grad(), \
            host_spyre_head(True, False) as installed:
        ctx = cpu.oracle_draft(oracle, lambda _r: 0.9) if oracle is not None else _null()
        with ctx:
            args = cpu.server_args(setup["qwen"], setup["draft"] if draft else None,
                                   **({"harness_config": {"mode": "static"}} if draft else {}))
            sched = cpu.build_scheduler(args)
            model = sched.tp_worker.model_runner.model
            s = port.install_device_greedy_stats(model)  # spec-free runs: the harness worker never installs
            installed_stats.append(s)
            out = cpu.generate(sched, setup["prompt"], new)
    return out, installed[0], installed_stats[0]


class _null:
    def __enter__(self):
        return None

    def __exit__(self, *a):
        return False


def test_spec_free_decode_keeps_the_logits_path(setup):
    """Spec-free greedy decode samples from the logits (``get_logits``), never ``_get_greedy_tokens``: the stats
    form is installed but serves nothing there, so a spec-free reference is unchanged by the flag."""
    ref, _, none = _run(setup, stats=False, new=40)
    assert none is None
    out, head, st = _run(setup, stats=True, new=40)
    assert out == ref
    assert st is not None and st.stats == {"device": 0, "fallback": 0, "checked": 0, "mismatch": 0}, st.stats


def test_eagle_static_lossless_with_greedy_stats(setup):
    ref, _, _ = _run(setup, stats=False, new=120)
    full = setup["prompt"] + ref
    out, head, st = _run(setup, stats=True, draft=True, new=64, oracle=full)
    assert len(out) >= 64 and out == ref[: len(out)]
    assert st is not None and st.stats["mismatch"] == 0, st.stats
    # The verify rows (greedy_tokens_only, w16 = 16-row bucket) go through the stats graph, every one checked.
    assert st.stats["device"] > 0 and st.stats["checked"] >= st.stats["device"], st.stats


def test_flag_off_installs_nothing(setup):
    with patch.dict(os.environ, {port.GREEDY_STATS_ENV: "0"}):
        assert port.install_device_greedy_stats(object()) is None


def test_prefill_split_log_is_lossless(setup, tmp_path):
    """H8 diagnostic (``SPYRE_EAGLE_PREFILL_SPLIT=1``): every prefill batch writes one ``<round log>.prefill`` row
    with its wall time and the host GDN extend time (one call per GDN layer), and the tokens are unchanged."""
    ref, _, _ = _run(setup, stats=False, new=120)
    full = setup["prompt"] + ref
    log = str(tmp_path / "rounds.jsonl")
    with patch.dict(os.environ, {"SPYRE_EAGLE_ROUND_LOG": log, port.PREFILL_SPLIT_ENV: "1"}):
        out, _, _ = _run(setup, stats=False, draft=True, new=48, oracle=full)
    assert out == ref[: len(out)]
    import json

    rows = [json.loads(line) for line in open(log + ".prefill")]
    assert rows and all(r["gdn_calls"] > 0 and 0 < r["gdn_host_ms"] <= r["ms"] for r in rows), rows
    assert rows[0]["tokens"] == [len(setup["prompt"])], rows
