"""Card-free: graph_diff #3 (``SPYRE_DEVICE_LM_HEAD``, ``custom_ops.weight_placement.DeviceLMHead``) and #4
(``SPYRE_DEVICE_EMBED``, ``DeviceEmbedding``) are equivalent to the host head / host embedding.

1. ``ungather_logits`` turns the dim-0 gather of row-padded shards into SGLang's all-gather layout;
2. the on-card greedy argmax's host combination (pad columns masked, best rank, lowest id on ties) equals the
   argmax of the gathered logits, at TP 2 with an unaligned shard;
3. the vocab-parallel embedding's reindex / keep tables: TP 2 ranks summed == the full table lookup;
4. through a real in-process sglang scheduler (host pages, ``eagle_harness_cpu``): a tiny Granite (logit scale)
   and the tiny Qwen3.5 target with the head on "the device" (here the host, same code) give the same greedy
   tokens as the fp16 ``SpyreLMHead`` host path, the decode rows come from the body's own output (no upload),
   and EAGLE-4 static (TARGET_VERIFY width 16, the greedy-token path) stays lossless.

Card safety: eagle_harness_cpu blocks ``torch_spyre._C.start_runtime``; nothing asks for ``device="spyre"``.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import eagle_harness_cpu as cpu  # noqa: E402  (sglang first, card guard)

from contextlib import contextmanager  # noqa: E402
from types import SimpleNamespace  # noqa: E402
from unittest.mock import patch  # noqa: E402

import pytest  # noqa: E402
import torch  # noqa: E402

from sglang_spyre_backend.custom_ops import weight_placement as wp  # noqa: E402

HOST = torch.device("cpu")


def test_ungather_matches_concat_of_unpadded_shards():
    g = torch.Generator().manual_seed(3)
    world, rows, shard, pad_width = 4, 3, 50, 64
    shards = [torch.randn(rows, shard, generator=g) for _ in range(world)]
    padded = torch.cat([torch.nn.functional.pad(s, (0, pad_width - shard)) for s in shards])
    # Bucket-padded rows on every rank (rows 3..4 are the body's padding): dropped too.
    padded_rows = torch.cat(
        [torch.nn.functional.pad(p, (0, 0, 0, 2)) for p in padded.split(rows)]
    )
    assert torch.equal(wp.ungather_logits(padded, world, rows, shard), torch.cat(shards, dim=-1))
    assert torch.equal(wp.ungather_logits(padded_rows, world, rows, shard), torch.cat(shards, dim=-1))


def test_device_argmax_host_combination_tp2():
    """``DeviceLMHead._device_argmax`` with the per-rank graph emulated on the host: 2 ranks, shard 50 of a
    vocab of 97 (rank 1 holds 47 real columns), row-padded to 64; negative logits so a pad column would win."""
    g = torch.Generator().manual_seed(4)
    world, shard, pad_width, vocab, hidden, rows = 2, 50, 64, 97, 16, 5
    w_full = torch.randn(world * shard, hidden, generator=g)
    w_full[vocab:] = 0.0
    x = torch.randn(rows, hidden, generator=g).half()
    # Force a cross-rank tie on row 0 (ids 7 and 57) and make every real logit negative.
    w_full[57] = w_full[7]
    rank_wt = [
        torch.nn.functional.pad(w_full[r * shard : (r + 1) * shard], (0, 0, 0, pad_width - shard)).t().half()
        for r in range(world)
    ]
    shift = 50.0
    col = torch.arange(pad_width)

    def fake_argmax(x_dev, w, col_bias, coord, world_):
        # Real ids sit 50 below zero; pad columns (and rank 1's columns past the vocab) stay at 0, so they would
        # win without the mask.
        logits = torch.stack(
            [torch.where(r * shard + col < vocab, (x_dev @ wt) - shift, x_dev @ wt) for r, wt in enumerate(rank_wt)]
        )
        values, cols = torch.max(logits + col_bias, dim=-1)
        return values, cols

    head = object.__new__(wp.DeviceLMHead)
    head.world, head.shard, head.vocab, head.device = world, shard, vocab, HOST
    head.lm_head = SimpleNamespace(padded_weight_t=rank_wt[0], org_vocab_size=vocab)
    head.coord = None
    head._col_bias = None
    head._argmax_fn = fake_argmax
    head._rows_on_device = lambda hidden: (hidden, rows)
    with patch.object(wp, "convert", lambda t, device=None, dtype=None, device_layout=None: t):
        ids = head._device_argmax(x)
    full = torch.cat([(x @ wt - shift)[:, :shard] for wt in rank_wt], dim=-1)[:, :vocab]
    assert torch.equal(ids, full.max(dim=-1)[1])
    if full[0, 7] == full[0].max():
        assert ids[0] == 7  # the cross-rank tie resolves to the lowest id


@contextmanager
def sglang_rank(tp_size=1, rank=0):
    from sglang.srt.layers.dp_attention import initialize_dp_attention_flags
    from sglang.srt.runtime_context import SpawnRanks, reset_context
    from sglang.srt.server_args import ServerArgs
    from sglang.test.parallel_groups import publish

    reset_context()
    server = ServerArgs(model_path="dummy", device="cpu", tp_size=tp_size)
    publish(server, role="test", ranks=SpawnRanks(world_rank=rank))
    initialize_dp_attention_flags(server)
    try:
        yield server
    finally:
        reset_context()


@pytest.mark.parametrize("tp", [1, 2])
def test_embedding_ranks_sum_to_the_full_lookup(tp):
    from sglang.srt.layers.vocab_parallel_embedding import VocabParallelEmbedding

    g = torch.Generator().manual_seed(6)
    vocab, dim = 97, 64
    full = torch.randn(vocab, dim, generator=g)
    ids = torch.randint(0, vocab, (13,), generator=g)
    total = torch.zeros(13, dim)
    for rank in range(tp):
        with sglang_rank(tp, rank):
            with patch("torch.get_device_module", return_value=SimpleNamespace(current_device=lambda: "cpu")):
                embed = VocabParallelEmbedding(vocab, dim, params_dtype=torch.float32)
            embed.weight_loader(embed.weight, full)
            dev = wp.DeviceEmbedding(embed, HOST)
            dev.coord = None
            with (
                patch("sglang_spyre_backend.distributed.spyre_all_reduce", lambda coord, t: t),
                patch("torch.accelerator.is_available", return_value=False),
            ):
                total += embed(ids)
    assert torch.equal(total, full[ids])


# --------------------------------------------------------------------------- through the sglang scheduler


@contextmanager
def host_spyre_head(device_head: bool, device_embed: bool = False):
    """After each scheduler builds: the target's LM head becomes the fp16 ``SpyreLMHead`` (on the host), and with
    ``device_head`` its logits processor goes through ``DeviceLMHead`` on the host."""
    from sglang_spyre_backend.custom_ops.utils import convert as real_convert

    installed = []
    build = cpu.build_scheduler

    def build_scheduler(args):
        sched = build(args)
        model = sched.tp_worker.model_runner.model
        head = wp.SpyreLMHead(getattr(model.lm_head, "quant_method", None))
        head.process_weights_after_loading(model.lm_head)
        model.lm_head.quant_method = head
        if device_head:
            installed.append(wp.install_device_lm_head(model, device=HOST))
        if device_embed:
            installed.append(wp.install_device_embedding(model, device=HOST))
        return sched

    with (
        patch.object(wp, "_SPYRE", HOST),
        patch.object(wp, "convert", real_convert),
        patch.object(cpu, "build_scheduler", build_scheduler),
    ):
        yield installed


@pytest.fixture(scope="module")
def setup(tmp_path_factory):
    from test_traced_kv_sglang import write_granite

    root = tmp_path_factory.mktemp("device-head")
    cpu.load_plugins()
    prompt = torch.randint(3, cpu.VOCAB, (37,), generator=torch.Generator().manual_seed(5)).tolist()
    yield dict(
        root=root,
        granite=write_granite(str(root / "granite")),
        qwen=cpu.write_target(str(root / "qwen")),
        draft=cpu.write_draft(str(root / "draft")),
        prompt=prompt,
    )
    cpu.teardown_scheduler()


def _greedy(path, prompt, new_tokens, *, device_head, device_embed=False):
    with cpu.host_spyre_kernels(), torch.no_grad(), host_spyre_head(device_head, device_embed) as installed:
        sched = cpu.build_scheduler(cpu.server_args(path, None))
        out = cpu.generate(sched, prompt, new_tokens)
    return out, installed


@pytest.mark.parametrize("model", ["granite", "qwen"])
def test_device_head_and_embedding_match_the_host_head(setup, model):
    ref, _ = _greedy(setup[model], setup["prompt"], 40, device_head=False)
    out, installed = _greedy(setup[model], setup["prompt"], 40, device_head=True, device_embed=True)
    assert out == ref
    head, embed = installed
    assert head is not None and embed is not None
    # Prefill selects the last row (uploaded); every decode reads the body's own output.
    assert head.stats["uploaded_rows"] >= 1 and head.stats["device_rows"] >= 39, head.stats
    assert embed._tables is not None


def test_eagle_static_lossless_with_device_head(setup):
    ref, _ = _greedy(setup["qwen"], setup["prompt"], 120, device_head=False)
    full = setup["prompt"] + ref
    calls = {"greedy": 0, "logits": 0}
    greedy, logits = wp.DeviceLMHead.get_greedy_tokens, wp.DeviceLMHead.get_logits

    def count_greedy(self, *a, **k):
        calls["greedy"] += 1
        return greedy(self, *a, **k)

    def count_logits(self, *a, **k):
        calls["logits"] += 1
        return logits(self, *a, **k)

    with (
        cpu.host_spyre_kernels(),
        torch.no_grad(),
        host_spyre_head(True, True) as installed,
        cpu.oracle_draft(full, lambda _r: 0.9),
        cpu.kv_move_spy() as moved,
        patch.object(wp.DeviceLMHead, "get_greedy_tokens", count_greedy),
        patch.object(wp.DeviceLMHead, "get_logits", count_logits),
    ):
        # Instance attributes were bound at install: re-bind through the counting class methods.
        sched = cpu.build_scheduler(cpu.server_args(setup["qwen"], setup["draft"], harness_config={"mode": "static"}))
        head = installed[0]
        head.lp._get_logits = head.get_logits
        head.lp._get_greedy_tokens = head.get_greedy_tokens
        out = cpu.generate(sched, setup["prompt"], 64)
    assert len(out) >= 64 and out == ref[: len(out)]
    assert moved[0] > 0
    assert calls["greedy"] + calls["logits"] > 0, calls
    assert head.stats["device_rows"] > 0, head.stats
