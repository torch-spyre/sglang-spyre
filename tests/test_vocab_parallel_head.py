"""Card-free: a replicated tied LM head (SGLang 0.5.23 Gemma-3/4: ``lm_head = embed_tokens``, a plain
``nn.Embedding``) made vocab-parallel by ``weight_placement.vocab_parallel_tied_shard`` gives the same logits
as the full head, through both paths that serve it:

1. the host fallback: each rank's ``SpyreLMHead`` shard logits ``[R, shard]`` all-gathered along the vocab
   (SGLang's ``_logits_gatherer``) then cut at the vocab size (``_copy_logits_to_buffer``);
2. ``DeviceLMHead``: the row-padded per-rank ``Wᵀ`` projected and gathered along dim 0, then
   ``ungather_logits``;

with a vocab that is not a multiple of 64 * world (zero rows past the vocab), and that the shard is a no-op
when the head is already vocab-parallel, at TP 1, without a TP gather, or with SPYRE_VOCAB_PARALLEL_HEAD=0.

Card safety: eagle_harness_cpu blocks ``torch_spyre._C.start_runtime``; nothing asks for ``device="spyre"``.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import eagle_harness_cpu as cpu  # noqa: E402,F401  (sglang first, card guard)

from types import SimpleNamespace  # noqa: E402

import pytest  # noqa: E402
import torch  # noqa: E402

from sglang_spyre_backend.custom_ops import weight_placement as wp  # noqa: E402
from sglang_spyre_backend.custom_ops.linear import SpyreLMHeadMethod  # noqa: E402


def _model(gather=True):
    return SimpleNamespace(
        logits_processor=SimpleNamespace(
            do_tensor_parallel_all_gather=gather, use_attn_tp_group=False, do_tensor_parallel_all_gather_dp_attn=False
        )
    )


def _heads(vocab, hidden, world, seed=0):
    g = torch.Generator().manual_seed(seed)
    full = torch.randn(vocab, hidden, generator=g).half()
    heads, shards = [], []
    for r in range(world):
        emb = torch.nn.Embedding(vocab, hidden)
        emb.weight.data.copy_(full)
        shards.append(wp.vocab_parallel_tied_shard(_model(), emb, world=world, rank=r))
        heads.append(emb)
    return full, heads, shards


@pytest.mark.parametrize("vocab,world", [(197, 4), (256, 4), (300, 2)])
def test_shards_cover_the_vocab(vocab, world):
    hidden = 16
    full, heads, shards = _heads(vocab, hidden, world)
    shard = heads[0].num_embeddings_per_partition
    assert shard == -(-(-(-vocab // 64) * 64) // world)
    assert all(h.tp_size == world and h.org_vocab_size == vocab and h.num_added_embeddings == 0 for h in heads)
    stacked = torch.cat(shards)
    assert torch.equal(stacked[:vocab], full)
    assert not stacked[vocab:].any()
    assert all(torch.equal(h.weight.data, full) for h in heads)  # the embedding gather keeps the whole table


@pytest.mark.parametrize("vocab,world", [(197, 4), (300, 2)])
def test_host_fallback_and_device_gather_match_full_head(vocab, world):
    hidden, rows = 16, 5
    full, heads, shards = _heads(vocab, hidden, world, seed=1)
    x = torch.randn(rows, hidden, generator=torch.Generator().manual_seed(2)).half()
    ref = (x.float() @ full.float().t())
    method = SpyreLMHeadMethod()
    per_rank, padded = [], []
    for h, s in zip(heads, shards):
        method.build_weight_t(h, s)  # row-padded Wᵀ on the host (the card copy's layout)
        wt = h.padded_weight_t.data.float()
        out = x.float() @ wt  # [rows, Vs_pad]
        padded.append(out)
        per_rank.append(out[:, : h.num_embeddings_per_partition])
    shard = heads[0].num_embeddings_per_partition
    # 1. host fallback: all-gather along the vocab, cut at the vocab size
    host = torch.cat(per_rank, dim=-1)[:, :vocab]
    torch.testing.assert_close(host, ref, rtol=0, atol=1e-3)
    # 2. DeviceLMHead: dim-0 gather of the padded shards, then ungather
    dev = wp.ungather_logits(torch.cat(padded), world, rows, shard)[:, :vocab]
    torch.testing.assert_close(dev, ref, rtol=0, atol=1e-3)


def test_no_shard_when_not_applicable(monkeypatch):
    emb = torch.nn.Embedding(128, 8)
    assert wp.vocab_parallel_tied_shard(_model(), emb, world=1, rank=0) is None
    assert wp.vocab_parallel_tied_shard(_model(gather=False), emb, world=4, rank=0) is None
    already = torch.nn.Embedding(128, 8)
    already.num_embeddings_per_partition = 32
    assert wp.vocab_parallel_tied_shard(_model(), already, world=4, rank=0) is None
    monkeypatch.setenv("SPYRE_VOCAB_PARALLEL_HEAD", "0")
    assert wp.vocab_parallel_tied_shard(_model(), emb, world=4, rank=0) is None
    assert not hasattr(emb, "num_embeddings_per_partition")



@pytest.mark.parametrize("rank", range(4))
def test_rank_from_sglang_parallel_context(rank):
    """The serving path passes no world/rank: they come from SGLang 0.5.23's runtime context (the old
    ``sglang.srt.distributed.get_tensor_model_parallel_*`` imports do not exist there and killed the v2 server)."""
    from sglang.srt import runtime_context

    full, _, shards = _heads(300, 16, 4)
    emb = torch.nn.Embedding(300, 16)
    emb.weight.data.copy_(full)
    with runtime_context.get_parallel().override(tp_size=4, tp_rank=rank):
        got = wp.vocab_parallel_tied_shard(_model(), emb)
    assert got is not None and torch.equal(got, shards[rank])
