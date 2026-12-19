"""Card-free: SGLang's ``device == "cpu"`` config adjust (``adjust_config_with_unaligned_cpu_tp``, which Spyre
runs through ``ModelRunner``) pads KV heads that do not divide the TP size. gemma-4 at TP4 has 2
full-attention KV heads, so SGLang turned them into 4 (and 16 query heads into 32), which only its ``_is_cpu``
loader branch can fill. On Spyre rank 3 then narrowed the 1024-row checkpoint k_proj at offset 1536 and the
server died in weight loading. ``models._patch_unaligned_cpu_tp`` keeps replicable heads unpadded, so
``QKVParallelLinear`` replicates each KV head over tp/kv ranks, as vLLM does.

Covered: the replicable predicate; the patch restoring the counts after a padding adjust and leaving
non-replicable or aligned configs alone; the real gemma-4 full-attention ``QKVParallelLinear`` at TP4 loading
the checkpoint-shaped q/k (+ k_eq_v "v") on every rank with the restored counts, and failing exactly like the
server with the padded counts; and, when the checkpoint config is cached, SGLang's real adjust on the real
config.

Card safety: eagle_harness_cpu blocks ``torch_spyre._C.start_runtime``; nothing asks for ``device="spyre"``.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import eagle_harness_cpu as cpu  # noqa: E402,F401  (sglang first, card guard)

from types import SimpleNamespace  # noqa: E402

import pytest  # noqa: E402
import torch  # noqa: E402

from sglang_spyre_backend import models  # noqa: E402

GEMMA4 = "google/gemma-4-26B-A4B-it"
GEMMA4_REV = "4d7ae4984b7db7de8f8457170b3f1a419ee76d52"


@pytest.mark.parametrize(
    "heads,kv,tp,ok",
    [(16, 2, 4, True), (16, 2, 2, True), (16, 8, 4, True), (32, 8, 8, True), (16, 2, 1, False),
     (16, 4, 8, True), (6, 2, 4, False), (16, 3, 4, False), (16, 8, 16, True)],
)
def test_replicable_heads(heads, kv, tp, ok):
    assert models._replicable_heads(heads, kv, tp) is ok


class _Cfg:
    def __init__(self, heads, kv):
        self.num_attention_heads = heads
        self.num_key_value_heads = kv


class _ModelConfig:
    def __init__(self, heads, kv):
        self.num_attention_heads = heads
        self.hf_config = self.hf_text_config = _Cfg(heads, kv)

    def get_total_num_kv_heads(self):
        return self.hf_text_config.num_key_value_heads


def _padding_adjust(model_config, load_config, tp_size):
    """The head part of SGLang's adjust: pad KV heads to a multiple of tp, scale query heads, stamp."""
    kv = model_config.get_total_num_kv_heads()
    q_per_kv = model_config.num_attention_heads // kv
    for c in (model_config.hf_config, model_config.hf_text_config):
        c.original_total_num_kv_heads = kv
    if model_config.num_attention_heads % tp_size or kv % tp_size:
        padded = -(-kv // tp_size) * tp_size
        for c in (model_config, model_config.hf_config, model_config.hf_text_config):
            c.num_key_value_heads = padded
            c.num_attention_heads = padded * q_per_kv
    model_config.hf_text_config.moe_intermediate_size = 768  # the rest of the adjust must survive
    return model_config


@pytest.fixture
def patched(monkeypatch):
    from sglang.srt.model_executor import model_runner

    monkeypatch.setattr(model_runner, "adjust_config_with_unaligned_cpu_tp", _padding_adjust)
    models._patch_unaligned_cpu_tp()
    return model_runner.adjust_config_with_unaligned_cpu_tp


@pytest.mark.parametrize(
    "heads,kv,tp,expect",
    [(16, 2, 4, (16, 2)), (16, 8, 4, (16, 8)), (6, 2, 4, (12, 4)), (16, 3, 4, (20, 4))],
)
def test_patch_restores_replicable_heads(patched, heads, kv, tp, expect):
    mc = patched(_ModelConfig(heads, kv), None, tp)
    c = mc.hf_text_config
    assert (c.num_attention_heads, c.num_key_value_heads) == expect
    assert mc.num_attention_heads == expect[0]
    assert c.original_total_num_kv_heads == kv and c.moe_intermediate_size == 768
    # ModelConfig had no num_key_value_heads of its own; a restored config must not keep the padded one.
    if expect == (heads, kv):
        assert "num_key_value_heads" not in vars(mc)


def test_patch_is_idempotent(patched):
    from sglang.srt.model_executor import model_runner

    models._patch_unaligned_cpu_tp()
    assert model_runner.adjust_config_with_unaligned_cpu_tp is patched


def _gemma4_full_attention_qkv(rank, heads, kv):
    """SGLang's Gemma4Attention qkv_proj for a full-attention layer (hidden 2816, head 512) at TP4, `rank`."""
    import sglang.srt.layers.linear as linear

    orig = linear._resolve_linear_group
    linear._resolve_linear_group = lambda group: linear._LogicalGroup(rank, 4)
    try:
        return linear.QKVParallelLinear(2816, 512, heads, kv, bias=False, params_dtype=torch.float16)
    finally:
        linear._resolve_linear_group = orig


def _rows(n, offset=0):
    return (torch.arange(n, dtype=torch.float32) + offset).view(-1, 1).expand(-1, 2816).to(torch.float16)


@pytest.mark.parametrize("rank", range(4))
def test_gemma4_tp4_full_attention_loads_replicated(rank):
    qkv = _gemma4_full_attention_qkv(rank, 16, 2)
    assert (qkv.num_heads, qkv.num_kv_heads, qkv.num_kv_head_replicas) == (4, 1, 2)
    q, k = _rows(16 * 512), _rows(2 * 512, offset=100000)
    qkv.weight_loader(qkv.weight, q, "q")
    qkv.weight_loader(qkv.weight, k, "k")
    qkv.weight_loader(qkv.weight, k, "v")  # attention_k_eq_v: v is a copy of k
    w = qkv.weight.data.float()
    kv_head = rank // 2  # ranks 0,1 hold KV head 0; ranks 2,3 head 1
    assert torch.equal(w[:2048, 0], q[rank * 2048:(rank + 1) * 2048, 0].float())
    assert torch.equal(w[2048:2560, 0], k[kv_head * 512:(kv_head + 1) * 512, 0].float())
    assert torch.equal(w[2560:3072, 0], k[kv_head * 512:(kv_head + 1) * 512, 0].float())


def test_gemma4_tp4_padded_heads_fail_like_the_server():
    qkv = _gemma4_full_attention_qkv(3, 32, 4)
    with pytest.raises(IndexError, match="1536"):
        qkv.weight_loader(qkv.weight, _rows(2 * 512), "k")


def _cached_gemma4():
    home = os.environ.get("HF_HOME", os.path.expanduser("~/.cache/huggingface"))
    path = os.path.join(home, "hub", "models--google--gemma-4-26B-A4B-it", "snapshots", GEMMA4_REV, "config.json")
    return os.path.exists(path)


@pytest.mark.skipif(not _cached_gemma4(), reason="gemma-4-26B-A4B-it config not cached")
def test_real_sglang_adjust_on_gemma4_config():
    from sglang.srt.configs.load_config import LoadConfig
    from sglang.srt.configs.model_config import ModelConfig
    from sglang.srt.configs.update_config import adjust_config_with_unaligned_cpu_tp as stock
    from sglang.srt.model_executor import model_runner
    from sglang.srt.server_args import prepare_server_args

    models.install()

    def config():
        argv = (f"--model-path {GEMMA4} --revision {GEMMA4_REV} --tp-size 4 --dtype float16 --device cpu "
                "--attention-backend triton --max-total-tokens 131072").split()
        return ModelConfig.from_server_args(prepare_server_args(argv))

    padded = stock(config(), LoadConfig(), 4).hf_text_config
    assert (padded.num_attention_heads, padded.num_key_value_heads) == (32, 4)
    kept = model_runner.adjust_config_with_unaligned_cpu_tp(config(), LoadConfig(), 4)
    c = kept.hf_text_config
    assert (c.num_attention_heads, c.num_key_value_heads, c.swa_num_key_value_heads) == (16, 2, 8)
    assert kept.get_total_num_kv_heads() == 2 and kept.get_num_kv_heads(4) == 1


def test_gemma4_tp4_replicated_kv_attention_matches_full():
    """TP4 emulation of a gemma-4 full-attention layer (16 q / 2 kv heads, head 512 scaled down to 64,
    k_eq_v): each rank's QKV slice from the real ``QKVParallelLinear`` loader, GQA with its 1 local KV
    head, then the ranks' head outputs concatenated == the unsharded GQA attention."""
    import torch.nn.functional as F
    import sglang.srt.layers.linear as linear

    g = torch.Generator().manual_seed(0)  # not torch.manual_seed: it seeds (and opens) the Spyre device too
    hidden, head, nq, nkv, tokens = 128, 64, 16, 2, 7
    wq = torch.randn(nq * head, hidden, generator=g) / hidden ** 0.5
    wk = torch.randn(nkv * head, hidden, generator=g) / hidden ** 0.5
    x = torch.randn(tokens, hidden, generator=g)

    def attn(q, k, v, hq, hkv):
        q = q.view(tokens, hq, head).transpose(0, 1)
        k = k.view(tokens, hkv, head).transpose(0, 1).repeat_interleave(hq // hkv, dim=0)
        v = v.view(tokens, hkv, head).transpose(0, 1).repeat_interleave(hq // hkv, dim=0)
        return F.scaled_dot_product_attention(q, k, v, is_causal=True).transpose(0, 1)  # [T, hq, head]

    ref = attn(x @ wq.T, x @ wk.T, x @ wk.T, nq, nkv)
    outs = []
    for rank in range(4):
        orig = linear._resolve_linear_group
        linear._resolve_linear_group = lambda group, r=rank: linear._LogicalGroup(r, 4)
        try:
            qkv = linear.QKVParallelLinear(hidden, head, nq, nkv, bias=False, params_dtype=torch.float32)
        finally:
            linear._resolve_linear_group = orig
        for sid, w in (("q", wq), ("k", wk), ("v", wk)):
            qkv.weight_loader(qkv.weight, w, sid)
        y = x @ qkv.weight.data.T
        q, k, v = y.split([qkv.num_heads * head, head, head], dim=-1)
        outs.append(attn(q, k, v, qkv.num_heads, qkv.num_kv_heads))
    torch.testing.assert_close(torch.cat(outs, dim=1), ref, rtol=1e-5, atol=1e-5)
