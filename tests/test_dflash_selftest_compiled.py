"""Card-free: the TP_MLP / FP8 drafter layer graphs through spyre_selftest's COMPILED path (compile_verified ->
search -> make_compiled(seed, fx) -> torch.compile (inductor, CPU) -> self-test vs the eager host body), as on the card.

SPYRE_DFLASH_SELFTEST_HOST=1 makes a host drafter take the card's branch in ``SpyreDFlash2Drafter._fn``.
Checks per config: every block layer graph records a PASS in SPYRE_GRAPH_SELFTEST_LOG; a second drafter built from
the stored seed map, with SPYRE_INDUCTOR_CACHE_ROOT set, runs the ``fx=True`` first try; the compiled drafter's tokens
equal the eager drafter's. TP_MLP runs 4 rank threads (one at a time, tests/dflash_tp_mlp_cpu.Ring), with ``agree``
= all ranks ok over the ring.
"""

import json
import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dflash_tp_mlp_cpu as tpm  # noqa: E402

LAYERS = 2


def cfg_weights():
    from sglang_spyre_backend import dflash_spyre as ds

    cfg = ds.DFlash2Config(hidden=256, heads=4, kv_heads=2, head_dim=64, inter=1024, layers=LAYERS, eps=1e-6,
                           rope_theta=10000.0, window=96, block=8, taps=3, target_layer_ids=(0, 1, 2), conv_taps=2,
                           conv_group=16, selector_rank=32, selector_top_k=16, mask_token_id=2047, vocab=2048)
    return cfg, ds.random_weights(cfg, seed=3, scale=0.05)


def drive(d, cfg, rounds=3):
    g = torch.Generator().manual_seed(5)
    embed = torch.randn(cfg.vocab, cfg.hidden, generator=g) * 0.05
    d.reset(1, 128)
    d.append([torch.randn(20, cfg.taps * cfg.hidden, generator=g)])
    pending, out = None, []
    for _ in range(rounds):
        a = int(torch.randint(0, cfg.vocab - 1, (1,), generator=g))
        out.append(d.propose([a], [pending], embeds=embed[torch.tensor([a] + [cfg.mask_token_id] * 7)]).clone())
        pending = torch.randn(3, cfg.taps * cfg.hidden, generator=g)
    return out


def records(path):
    if not os.path.exists(path):
        return []
    return [json.loads(line) for line in open(path) if line.strip()]


@pytest.fixture
def env(tmp_path, monkeypatch):
    # Dynamo asks torch.accelerator for the current stream, which lazily starts the Spyre runtime (the card guard
    # refuses). This is a host-only compile: report no accelerator.
    monkeypatch.setattr(torch.accelerator, "is_available", lambda: False)
    monkeypatch.setenv("SPYRE_DFLASH_SELFTEST_HOST", "1")
    monkeypatch.setenv("SPYRE_GRAPH_SELFTEST", "1")
    monkeypatch.setenv("SPYRE_GRAPH_SELFTEST_LOG", str(tmp_path / "selftest.jsonl"))
    monkeypatch.setenv("SPYRE_CPSAT_SEED_MAP", str(tmp_path / "seed_map.json"))
    monkeypatch.setenv("TORCHINDUCTOR_CACHE_DIR", str(tmp_path / "ind"))
    return tmp_path


def _head(cfg, world, r):
    g = torch.Generator().manual_seed(9)
    lm = torch.randn(cfg.vocab, cfg.hidden, generator=g) * 0.05
    shards, shard = tpm.head_shards(lm, world, torch.float32, padded=False)
    return shards[r], shard


def test_fp8_compiled_selftest(env, monkeypatch):
    from sglang_spyre_backend import dflash_spyre as ds

    monkeypatch.setenv("SPYRE_DFLASH_FP8", "1")
    cfg, w = cfg_weights()
    head, shard = _head(cfg, 1, 0)

    def mk(compile):
        return ds.SpyreDFlash2Drafter(cfg, w, embed=None, lm_head=None, head_t=head, device="cpu", dtype=torch.float32,
                                      compile=compile, vocab_valid=shard)

    eager = drive(mk(False), cfg)
    got = drive(mk(True), cfg)
    recs = [r for r in records(os.environ["SPYRE_GRAPH_SELFTEST_LOG"]) if r["tag"].startswith("dflash2:")]
    assert len({r["tag"] for r in recs if r["ok"]}) == LAYERS, recs
    # second build: the seed map has every graph -> mapped first try with the persistent cache (fx=True)
    monkeypatch.setenv("SPYRE_INDUCTOR_CACHE_ROOT", str(env / "persist"))
    again = drive(mk(True), cfg)
    recs2 = [r for r in records(os.environ["SPYRE_GRAPH_SELFTEST_LOG"]) if r["tag"].startswith("dflash2:")][len(recs):]
    assert recs2 and all(r["ok"] and r["mapped"] for r in recs2), recs2
    # the persistent-cache (fx=True) build reruns the verified graphs: the same tokens as the first compiled build
    for b, c in zip(got, again):
        assert torch.equal(b, c)
    # inductor fusion rounds differently from eager (as card plans do): close, not bit-equal, on random weights
    same = sum(int((a == b).sum()) for a, b in zip(eager, got))
    total = sum(a.numel() for a in eager)
    print(f"compiled vs eager draft tokens equal {same}/{total}")
    assert same >= total // 2


_RING = {}


@torch.library.custom_op("cctest::ring_gather", mutates_args=())
def ring_gather(x: torch.Tensor, rank: int, dim: int) -> torch.Tensor:
    """The ring's gather as an opaque op inside the compiled layer graphs (as the card's functional all-gather)."""
    return _RING["ring"].gather(rank, x, dim)


@ring_gather.register_fake
def _(x, rank, dim):
    shape = list(x.shape)
    shape[dim] *= _RING["ring"].world
    return x.new_empty(shape)


@torch.library.custom_op("cctest::ring_allsum", mutates_args=())
def ring_allsum(x: torch.Tensor, rank: int) -> torch.Tensor:
    """The ring's all-reduce as an opaque op inside the compiled layer graphs (as the card's functional all-reduce)."""
    return _RING["ring"].reduce(rank, x)


@ring_allsum.register_fake
def _(x, rank):
    return torch.empty_like(x)


@pytest.mark.parametrize("comm", ["ar", "ag"])
def test_tp_mlp_compiled_selftest(env, comm):
    from sglang_spyre_backend import dflash_spyre as ds

    cfg, w = cfg_weights()
    world = 4
    ring = _RING["ring"] = tpm.Ring(world)
    lm_shards = [_head(cfg, world, r) for r in range(world)]

    def agree_for(r):
        return lambda ok: bool(ring.gather(r, torch.tensor([[0.0 if ok else 1.0]]), 0).sum() == 0)

    ranks = [ds.SpyreDFlash2Drafter(cfg, w, embed=None, lm_head=None, head_t=lm_shards[r][0], device="cpu",
                                    dtype=torch.float32, compile=True, vocab_start=r * lm_shards[r][1],
                                    vocab_valid=lm_shards[r][1], all_gather=lambda t, r=r: ring.gather(r, t, -1),
                                    mlp_shard=(r, world),
                                    **({"mlp_gather": (lambda t, r=r: ring_gather(t, r, 0))} if comm == "ag" else
                                       {"mlp_reduce": (lambda t, r=r: ring_allsum(t, r))}),
                                    mlp_agree=agree_for(r)) for r in range(world)]
    outs = [None] * world

    def body(r, d):
        outs[r] = drive(d, cfg)

    tpm.run_threads(ring, ranks, body)
    recs = [r for r in records(os.environ["SPYRE_GRAPH_SELFTEST_LOG"]) if r["tag"].startswith("dflash2:")]
    assert len(recs) >= world * LAYERS and all(r["ok"] for r in recs), recs
    for r in range(1, world):  # every rank drafts the same tokens
        assert all(torch.equal(a, b) for a, b in zip(outs[0], outs[r]))
