"""Card-free checks of the Spyre encoder port (``sglang_spyre_backend/encoder.py``).

Shape tables against the values spyre-inference documents
(docs/user_guide/configuration.md, "Encoder / pooling compile buckets"), the grid
layout, and the layer / prologue math against stock HF RoBERTa modules in fp32.
"""

import pytest
import torch

from sglang_spyre_backend import encoder as enc


def test_shape_tables_match_upstream_example():
    # --max-model-len 512 --max-num-seqs 32 --max-num-batched-tokens 2048: one body, four rectangles.
    t = enc.encoder_shape_tables(512, 2048, 32)
    assert t.budgets == (2048,)
    assert t.rectangles == ((64, 32), (128, 16), (256, 8), (512, 4))
    assert enc.pooling_default_max_num_seqs(512) == 4


def test_shape_tables_serve_defaults():
    # Upstream serve-tests.yaml defaults: max-num-seqs 4, max-num-batched-tokens 512.
    t = enc.encoder_shape_tables(512, 512, 4)
    assert t.budgets == (512,)
    assert t.rectangles == ((64, 8), (128, 4), (256, 2), (512, 1))
    assert enc.encoder_rectangle_for_batch(1, 300, t.rectangles) == (512, 1)
    assert enc.encoder_rectangle_for_batch(2, 300, t.rectangles) is None


def test_long_context_tiers():
    t = enc.encoder_shape_tables(8192, 8192, 1)
    assert t.budgets == (2048, 4096, 8192)
    assert t.rectangles[-2:] == ((4096, 1), (8192, 1))


def test_plan_splits_wide_batches():
    class Fake:
        tables = enc.encoder_shape_tables(512, 512, 4)

    plan = enc.SpyreEncoder.plan(Fake(), [100, 150, 200])
    covered = [i for r0, r1, _, _ in plan for i in range(r0, r1)]
    assert covered == [0, 1, 2]
    for r0, r1, extent, width in plan:
        assert r1 - r0 <= width and extent * width == 512


def test_grid_expansion_and_mask():
    ids, pos = enc.expand_packed_to_encoder_grid(
        [5, 6, 7, 8, 9], [0, 1, 2, 0, 1], [3, 2], 4, 64, pad_token_id=1, position_offset=2
    )
    assert ids.shape == (256,) and pos.shape == (256,)
    assert ids[:3].tolist() == [5, 6, 7] and ids[64:66].tolist() == [8, 9] and ids[3].item() == 1
    assert pos[:4].tolist() == [2, 3, 4, 5] and pos[128:130].tolist() == [2, 3]
    m = enc.encoder_key_pad_mask(64, [3, 2, 1, 1], torch.float16)
    assert m.shape == (4, 1, 1, 64)
    assert (m[0, 0, 0, :3] == 0).all() and (m[0, 0, 0, 3:] < -1e4).all()


@pytest.fixture(scope="module")
def roberta():
    from transformers import RobertaConfig, RobertaModel

    torch.manual_seed(0)
    cfg = RobertaConfig(
        vocab_size=320, hidden_size=128, num_hidden_layers=2, num_attention_heads=2,
        intermediate_size=256, max_position_embeddings=130, type_vocab_size=1,
        pad_token_id=1, layer_norm_eps=1e-5,
    )
    return RobertaModel(cfg, add_pooling_layer=False).eval(), cfg


def test_layer_and_prologue_match_hf(roberta):
    model, cfg = roberta
    lens, extent, width = [40, 17], 64, 2
    torch.manual_seed(1)
    seqs = [torch.randint(3, cfg.vocab_size, (n,)) for n in lens]
    ids, pos = enc.expand_packed_to_encoder_grid(
        torch.cat(seqs).tolist(), [p for n in lens for p in range(n)], lens, width, extent,
        cfg.pad_token_id, cfg.pad_token_id + 1,
    )
    assert enc.roberta_position_delta(type("C", (), {"architectures": ["RobertaModel"], "pad_token_id": 1})()) == 2
    emb = model.embeddings
    h = enc._embed_prologue(
        ids, pos, torch.zeros_like(ids), emb.word_embeddings.weight, emb.position_embeddings.weight,
        emb.token_type_embeddings.weight, emb.LayerNorm.weight, emb.LayerNorm.bias, cfg.layer_norm_eps,
    )
    mask = enc.encoder_key_pad_mask(extent, lens, torch.float32)
    heads, d = cfg.num_attention_heads, cfg.hidden_size // cfg.num_attention_heads
    for layer in model.encoder.layer:
        sa, so, it, out = layer.attention.self, layer.attention.output, layer.intermediate, layer.output
        w = (
            sa.query.weight.t(), sa.query.bias, sa.key.weight.t(), sa.key.bias, sa.value.weight.t(), sa.value.bias,
            so.dense.weight.t(), so.dense.bias, so.LayerNorm.weight, so.LayerNorm.bias,
            it.dense.weight.t(), it.dense.bias, out.dense.weight.t(), out.dense.bias,
            out.LayerNorm.weight, out.LayerNorm.bias,
        )
        h = enc._encoder_layer(h, mask, w, heads, d, d**-0.5, cfg.layer_norm_eps, "gelu")
    with torch.no_grad():
        for i, s in enumerate(seqs):
            ref = model(s[None]).last_hidden_state[0]
            got = h.detach()[i * extent : i * extent + lens[i]]
            torch.testing.assert_close(got, ref, atol=2e-5, rtol=2e-5)


def test_grouped_layer_matches_ungrouped():
    torch.manual_seed(2)
    hidden, heads, inter, extent, width = 128, 2, 256, 64, 2
    d = hidden // heads
    t = lambda *s: torch.randn(*s) * 0.05  # noqa: E731
    w = (t(hidden, hidden), t(hidden), t(hidden, hidden), t(hidden), t(hidden, hidden), t(hidden),
         t(hidden, hidden), t(hidden), 1 + t(hidden), t(hidden), t(hidden, inter), t(inter),
         t(inter, hidden), t(hidden), 1 + t(hidden), t(hidden))
    half = hidden // 2
    wg = []
    for g in range(2):
        sl = slice(g * half, (g + 1) * half)
        for i in range(3):
            wg += [w[2 * i][:, sl], w[2 * i + 1][sl]]
        wg.append(w[6][sl, :])
    h = torch.randn(width * extent, hidden)
    mask = enc.encoder_key_pad_mask(extent, [extent, 30], torch.float32)
    ref = enc._encoder_layer(h, mask, w, heads, d, d**-0.5, 1e-5, "gelu")
    got = enc._encoder_layer_grouped(h, mask, w, tuple(wg), heads, d, d**-0.5, 1e-5, "gelu")
    torch.testing.assert_close(got, ref, atol=1e-5, rtol=1e-5)



def test_cls_head_kernel_matches_hf_roberta_head():
    from transformers import RobertaConfig
    from transformers.models.roberta.modeling_roberta import RobertaClassificationHead

    torch.manual_seed(3)
    cfg = RobertaConfig(hidden_size=64, num_labels=1, classifier_dropout=0.0)
    head = RobertaClassificationHead(cfg).eval()
    for rows in (1, 2, 4, 8):
        x = torch.randn(rows, 64)
        got = enc._cls_head_kernel(
            x, head.dense.weight.t(), head.dense.bias, head.out_proj.weight.t(), head.out_proj.bias
        )
        ref = head(x[:, None, :])  # takes features[:, 0, :]
        torch.testing.assert_close(got, ref, atol=1e-5, rtol=1e-5)


def test_deferred_embeddings_through_overlap_result():
    from sglang.srt.managers.utils import EmbeddingBatchResult

    enc.install_overlap_result()
    rows = torch.randn(4, 8)
    d = enc._DeferredEmbeddings([(rows, 3)], lambda x: torch.nn.functional.normalize(x, dim=-1))
    result = EmbeddingBatchResult(embeddings=d)
    result.copy_to_cpu()
    assert result.copy_done is d and result.embeddings is d
    result.copy_done.synchronize()
    torch.testing.assert_close(result.embeddings, torch.nn.functional.normalize(rows[:3], dim=-1))
