"""Card-free: the opt-in W8A8 fp8 linears (``SPYRE_FP8=1``, ``custom_ops/fp8_linear.py``).

1. fp8 vs fp16/fp32 at every Qwen3.8-27B TP4 shard shape (GDN in/out, attention qkv/o, MLP gate_up/down, the
   row-padded LM-head shard) at 1 / 8 / 16 / 32 rows (decode, padded decode, verify) plus a prefill chunk;
   the raw fp8 x fp8 sums keep >= 8x headroom below the fp16 maximum, even with outlier channels;
2. a short block (rows < 8) is padded and its rows equal the same rows of the 8-row block bit for bit;
3. row-parallel shards: the 4 ranks' fp16-unit partials sum to the full product;
4. install: the fp16 Parameter is REPLACED by the fp8 codes (no fp16 weight left), unaligned widths stay fp16,
   parts and the draft switch filter, off by default;
5. graphs: with the card ops (``spyre.quantize_fp8_with_scale``, ``spyre.scaled_mm``) traced through their
   fake kernels, one linear and a two-layer block are ONE dynamo graph with 0 breaks, and two layers with
   different scale tensors share one compiled graph (scales are graph inputs, not constants);
6. inductor CPU (emulate_precision_casts) of the host emulation equals eager.

Card safety: nothing asks for ``device="spyre"``; torch_spyre's runtime start is refused.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import eagle_harness_cpu  # noqa: E402,F401  (sglang first, card guard)

from unittest.mock import patch  # noqa: E402

import pytest  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402

from sglang_spyre_backend.custom_ops import fp8_linear as f8  # noqa: E402

# (name, N, K) per TP4 rank, Qwen3.8-27B (hidden 5120, inter 17408, GDN key 2048 / value 6144,
# 24 q heads x 256 (+ gate), 4 kv heads, vocab 248320 -> shard 62080 padded to 63488).
SHAPES = [
    ("gdn.in_proj_qkvz", 4096, 5120),
    ("gdn.out_proj", 5120, 1536),
    ("attn.qkv_proj", 3584, 5120),
    ("attn.o_proj", 5120, 1536),
    ("mlp.gate_up_proj", 8704, 5120),
    ("mlp.down_proj", 5120, 4352),
]
LM_HEAD = ("lm_head", 63488, 5120)
ROWS = [1, 8, 16, 32]


def _weight(n, k, seed):
    g = torch.Generator().manual_seed(seed)
    return (torch.randn(n, k, generator=g) / k**0.5).half()


def _x(rows, k, seed, outliers=True):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(rows, k, generator=g)
    if outliers:  # a few massive-activation channels, as LLM residual streams have
        x[:, torch.randperm(k, generator=g)[:4]] *= 60.0
    return x.half()


def _rel(a, b):
    return float((a.float() - b.float()).norm() / b.float().norm())


def _raw_max(x, codes):
    xq, _ = f8.quantize_activation(x)
    return float((xq.float() @ codes.float()).abs().max())


@pytest.mark.parametrize("name,n,k", SHAPES)
def test_real_shard_shapes_vs_fp16(name, n, k):
    w = _weight(n, k, 1)
    codes, scale = f8.quantize_weight_kn(w)
    assert codes.shape == (k, n) and codes.dtype is f8.FP8 and codes.is_contiguous()
    assert scale.shape == (n,) and scale.dtype is torch.float16
    for rows in ROWS:
        x = _x(rows, k, 10 + rows)
        y = f8.fp8_matmul(x, codes, scale)
        ref32 = x.float() @ w.float().t()
        ref16 = (x.float() @ w.float().t()).half()
        assert y.shape == (rows, n) and y.dtype is torch.float16
        assert torch.isfinite(y.float()).all(), (name, rows)
        rel = _rel(y, ref32)
        assert rel < 0.06, (name, rows, rel)
        assert _rel(ref16, ref32) < 1e-3
        assert _raw_max(x, codes) < 65504 / 8, (name, rows)
        print(f"[fp8] {name} N={n} K={k} rows={rows}: rel vs fp32 {rel:.4f}")


def test_prefill_chunk_and_lm_head_shard():
    name, n, k = LM_HEAD
    w = _weight(n, k, 2)
    w[62080:] = 0  # the row-padded tail of the shard
    codes, scale = f8.quantize_weight_kn(w)
    for rows in (1, 8):
        x = _x(rows, k, 3)
        y = f8.fp8_matmul(x, codes, scale)
        ref = x.float() @ w.float().t()
        assert torch.equal(y[:, 62080:].float(), torch.zeros(rows, n - 62080))
        rel = _rel(y[:, :62080], ref[:, :62080])
        assert rel < 0.06, rel
        # Argmax agreement on random logits is a weak check; the margin of a real head is what matters.
        print(f"[fp8] lm_head shard rows={rows}: rel {rel:.4f}")
    _, n, k = SHAPES[4]
    w = _weight(n, k, 4)
    codes, scale = f8.quantize_weight_kn(w)
    x = _x(512, k, 5)
    assert _rel(f8.fp8_matmul(x, codes, scale), x.float() @ w.float().t()) < 0.06


def test_short_block_rows_equal_the_padded_block():
    _, n, k = SHAPES[0]
    codes, scale = f8.quantize_weight_kn(_weight(n, k, 6))
    x8 = _x(8, k, 7)
    y8 = f8.fp8_matmul(x8, codes, scale)
    for rows in (1, 2, 5, 7):
        assert torch.equal(f8.fp8_matmul(x8[:rows], codes, scale), y8[:rows])
    # Higher-rank input keeps its leading dims.
    assert torch.equal(f8.fp8_matmul(x8.view(2, 4, k), codes, scale), y8.view(2, 4, n))


def test_row_parallel_partials_sum_to_the_full_product():
    n, k_full, world = 5120, 4 * 1536, 4
    w = _weight(n, k_full, 8)
    x = _x(8, k_full, 9)
    partial = []
    for r in range(world):
        sl = slice(r * 1536, (r + 1) * 1536)
        codes, scale = f8.quantize_weight_kn(w[:, sl])
        partial.append(f8.fp8_matmul(x[:, sl], codes, scale).float())
    total = sum(partial)
    assert _rel(total, x.float() @ w.float().t()) < 0.06


def test_activation_quant_matches_the_card_pipeline_definition():
    x = _x(8, 512, 11)
    xq, xs = f8.quantize_activation(x)
    assert xs.dtype is torch.float16 and xs.shape == (8, 1)
    assert torch.equal(xs, (x.abs().amax(-1, keepdim=True) * (1 / 16.0)).clamp(min=1e-4))
    assert float(xq.float().abs().max()) <= 16.0
    # Zero (padding) rows: floor scale, zero codes.
    xq0, xs0 = f8.quantize_activation(torch.zeros(2, 512, dtype=torch.float16))
    assert torch.equal(xq0.float(), torch.zeros(2, 512)) and torch.all(xs0 == torch.tensor(1e-4).half())


def test_weight_codes_round_trip():
    w = _weight(256, 512, 12)
    codes, scale = f8.quantize_weight_kn(w)
    deq = codes.float().t() * scale.float()[:, None]
    assert _rel(deq, w) < 0.04
    assert float(codes.float().abs().max()) <= f8.w_max()


# --------------------------------------------------------------------------- install


class _Lin(nn.Module):
    def __init__(self, n, k, seed=0):
        super().__init__()
        self.weight = nn.Parameter(_weight(n, k, seed), requires_grad=False)
        self.bias = None


def test_install_replaces_the_fp16_weight(monkeypatch):
    monkeypatch.setenv("SPYRE_FP8", "1")
    monkeypatch.delenv("SPYRE_FP8_PARTS", raising=False)
    host = torch.device("cpu")
    lin = _Lin(256, 512)
    w = lin.weight.data.clone()
    assert f8.maybe_install("model.layers.0.mlp.down_proj", lin, host)
    assert "weight" not in lin._parameters and not any(p.dtype is torch.float16 for p in lin.parameters())
    assert lin.weight.dtype is f8.FP8 and lin.weight.shape == (512, 256)
    x = _x(3, 512, 13)
    y = lin.quant_method.apply(lin, x)
    assert _rel(y, x.float() @ w.float().t()) < 0.06
    # Module-wide casts leave the codes alone (plain attribute, not a Parameter).
    lin.half()
    assert lin.weight.dtype is f8.FP8


def test_install_filters(monkeypatch):
    host = torch.device("cpu")
    monkeypatch.delenv("SPYRE_FP8", raising=False)
    assert not f8.maybe_install("model.layers.0.mlp.down_proj", _Lin(256, 512), host)  # default off
    monkeypatch.setenv("SPYRE_FP8", "1")
    assert not f8.maybe_install("model.layers.0.linear_attn.in_proj_ba", _Lin(128, 512), host)  # not a target
    assert not f8.maybe_install("model.layers.0.mlp.down_proj", _Lin(96, 512), host)  # unaligned N
    monkeypatch.delenv("SPYRE_FP8_PARTS", raising=False)
    assert f8.parts() == ("attn", "gdn", "mlp") and not f8.lm_head_enabled()  # the head stays fp16 by default
    monkeypatch.setenv("SPYRE_FP8_PARTS", "attn,gdn,mlp,lm_head")
    assert f8.lm_head_enabled()  # opt-in only
    monkeypatch.setenv("SPYRE_FP8_PARTS", "attn,gdn")
    assert not f8.maybe_install("model.layers.0.mlp.gate_up_proj", _Lin(256, 512), host)
    assert f8.maybe_install("model.layers.3.self_attn.qkv_proj", _Lin(256, 512), host)
    assert f8.maybe_install("model.layers.0.linear_attn.out_proj", _Lin(256, 512), host)
    # The draft converts only with SPYRE_FP8_DRAFT=1.
    assert not f8.maybe_install("model.layers.0.mlp.down_proj", _Lin(256, 512), host, is_draft=True)
    monkeypatch.setenv("SPYRE_FP8_DRAFT", "1")
    assert f8.maybe_install("model.fc", _Lin(256, 512), host, is_draft=True)
    with pytest.raises(ValueError, match="unknown"):
        f8.parts("attn,experts")
    monkeypatch.setenv("SPYRE_FP8_PARTS", "attn,gdn,mlp")
    monkeypatch.setenv("SPYRE_FP8_LAYERS", "0,3")
    assert not f8.maybe_install("model.layers.1.mlp.down_proj", _Lin(256, 512), host)
    assert f8.maybe_install("model.layers.3.o_proj", _Lin(256, 512), host)
    assert f8.layer_id("model.layers.12.linear_attn.out_proj") == 12 and f8.layer_id("lm_head") is None


# --------------------------------------------------------------------------- graphs


@pytest.fixture(autouse=True)
def _no_accelerator_probe():
    """Dynamo probes torch.accelerator, which would start torch_spyre's runtime (refused here)."""
    with patch("torch.accelerator.is_available", return_value=False):
        yield


def _fake_backend(graphs):
    """A dynamo backend that records the graph and returns zeros of its outputs' shapes (the spyre ops have no
    CPU kernel; tracing ran them through their fake kernels)."""

    def backend(gm, example_inputs):
        graphs.append(gm)
        outs = [n for n in gm.graph.nodes if n.op == "output"][0].args[0]
        vals = [o.meta["example_value"] for o in outs]
        return lambda *a: tuple(torch.zeros(v.shape, dtype=v.dtype) for v in vals)

    return backend


def _card_trace(fn, *args):
    """``fn`` compiled with the card branch forced on: the captured graphs (fullgraph: a break raises), and
    dynamo's explain of the host-emulation branch."""
    import torch_spyre._inductor.customops  # noqa: F401  (registers spyre::quantize_fp8_with_scale / scaled_mm)

    torch._dynamo.reset()
    explain = torch._dynamo.explain(fn)(*args)
    torch._dynamo.reset()
    graphs = []
    with patch.object(f8, "_on_card", lambda t: True):
        torch.compile(fn, backend=_fake_backend(graphs), fullgraph=True, dynamic=False)(*args)
    return graphs, explain


def _targets(gm):
    return [str(n.target) for n in gm.graph.nodes if n.op == "call_function"]


def test_card_form_is_one_graph_no_breaks():
    _, n, k = SHAPES[0]
    codes, scale = f8.quantize_weight_kn(_weight(n, k, 14))
    for rows in (1, 8, 16):
        graphs, explain = _card_trace(lambda x, w, s: f8.fp8_matmul(x, w, s), _x(rows, k, 15), codes, scale)
        assert explain.graph_count == 1 and explain.graph_break_count == 0, explain
        assert len(graphs) == 1
        ops = " ".join(_targets(graphs[0]))
        assert "spyre.quantize_fp8_with_scale" in ops and "spyre.scaled_mm" in ops, ops


def test_block_with_two_fp8_linears_shares_one_graph_across_layers():
    """A gate_up -> silu*mul -> down block: one graph, 0 breaks; a second layer (other weights, other scale
    tensors) reuses it."""
    host = torch.device("cpu")
    os.environ["SPYRE_FP8"] = "1"
    try:
        layers = []
        for seed in (20, 30):
            gu, dn = _Lin(512, 256, seed), _Lin(256, 256, seed + 1)
            assert f8.maybe_install("m.mlp.gate_up_proj", gu, host)
            assert f8.maybe_install("m.mlp.down_proj", dn, host)
            layers.append((gu, dn))
    finally:
        os.environ.pop("SPYRE_FP8")

    class Block(nn.Module):
        def __init__(self, gu, dn):
            super().__init__()
            self.gu, self.dn = gu, dn

        def forward(self, x):
            h = self.gu.quant_method.apply(self.gu, x)
            g, u = h.chunk(2, dim=-1)
            return self.dn.quant_method.apply(self.dn, torch.nn.functional.silu(g) * u)

    blocks = [Block(*p) for p in layers]
    x = _x(8, 256, 16)
    import torch_spyre._inductor.customops  # noqa: F401

    torch._dynamo.reset()
    explain = torch._dynamo.explain(Block.forward)(blocks[0], x)
    assert explain.graph_count == 1 and explain.graph_break_count == 0
    torch._dynamo.reset()
    n_graphs = []
    with patch.object(f8, "_on_card", lambda t: True):
        fwd = torch.compile(Block.forward, backend=_fake_backend(n_graphs), fullgraph=True, dynamic=False)
        fwd(blocks[0], x)
        fwd(blocks[1], x)
    assert len(n_graphs) == 1, f"{len(n_graphs)} graphs: scales or weights were baked in per layer"
    assert sum("spyre.scaled_mm" in t for t in _targets(n_graphs[0])) == 2


def test_inductor_cpu_emulation_equals_eager():
    import torch._inductor.config as icfg

    _, n, k = SHAPES[2]
    codes, scale = f8.quantize_weight_kn(_weight(n, k, 17))
    torch._dynamo.reset()
    with patch.object(icfg, "emulate_precision_casts", True):
        fn = torch.compile(lambda x, w, s: f8.fp8_matmul(x, w, s), backend="inductor", fullgraph=True, dynamic=False)
        for rows in (1, 8, 16):
            x = _x(rows, k, 18 + rows)
            eager = f8.fp8_matmul(x, codes, scale)
            comp = fn(x, codes, scale)
            # Same codes; inductor may sum the fp32 products in another order (fp16-rounded raw).
            assert _rel(comp, eager) < 2e-3, rows
            xq_e, xs_e = f8.quantize_activation(x)
            q = torch.compile(f8.quantize_activation, backend="inductor", fullgraph=True, dynamic=False)
            xq_c, xs_c = q(x)
            assert torch.equal(xs_c, xs_e)
            assert torch.equal(xq_c.float(), xq_e.float()), "activation codes differ under inductor"
