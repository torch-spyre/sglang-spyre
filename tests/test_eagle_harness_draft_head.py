"""Card-free: the draft-step cost cuts in eagle_harness_port (static Qwen TP4 profile, iter 01).

- ``merge_candidates_packed``: one all-gather of ``[logits | ids]`` gives exactly the harness's two-gather
  ``merge_candidates`` (field for field, ties included), at TP 2 and 4;
- ``candidate_head_graph`` (``SPYRE_EAGLE4_FUSED_HEAD=1``, one graph per row count): the harness's
  ``shard_candidates`` candidates, eagerly and compiled (inductor on host), from a whole padded buffer;
- the draft-row attention with ``SPYRE_EAGLE_ROW_CACHE=1`` (page table once per round, query rows once) and
  ``SPYRE_EAGLE_ROW_WIDX=1`` (one write-index upload, heads derived): bit-equal outputs to the plain path, the
  same write indices, one upload reused across a round's steps;
- end to end (in-process scheduler, host pages): serve with every new flag on is lossless.
"""

import os
import sys
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import eagle_harness_cpu as cpu  # noqa: E402  (sglang first, card guard)

import pytest  # noqa: E402


pytestmark = pytest.mark.skipif(
    (reason := cpu.harness_unusable_reason()) is not None, reason=reason or ""
)
import torch  # noqa: E402

cpu.load_plugins()


def _guard_card() -> None:
    ts = sys.modules.get("torch_spyre")
    c = None if ts is None else vars(ts).get("_C")
    if c is not None:
        c.start_runtime = cpu._refuse_card


_guard_card()

from sglang_spyre_backend import eagle_harness_port as port  # noqa: E402

_guard_card()

i64 = torch.int64
FLAGS = (port.ROW_CACHE_ENV, port.ROW_WIDX_ENV, port.FUSED_HEAD_ENV, port.COMPILE_NORM_ENV, port.PACKED_MERGE_ENV)


@pytest.fixture(autouse=True)
def _clean_flags(monkeypatch):
    for name in FLAGS:
        monkeypatch.delenv(name, raising=False)


# --------------------------------------------------------------------------- packed candidate merge


def _rank_candidates(tp, rows, c, vocab_per_rank, gen, ties):
    from eagle_harness.sglang.candidate_logits import Candidates

    out = []
    for r in range(tp):
        logits = torch.randn(rows, c, generator=gen)
        if ties:
            logits = (logits * 2).round() / 2  # many equal logits across and within ranks
        local = torch.stack([torch.randperm(vocab_per_rank, generator=gen)[:c] for _ in range(rows)])
        out.append(Candidates(logits, local.to(i64) + r * vocab_per_rank))
    return out


def _fake_gather(ranks, calls):
    """Rank-major last-dim all-gather over the simulated ranks, for whichever tensor this rank passes."""

    def gather(t):
        calls.append(tuple(t.shape))
        c = ranks[0].logits.shape[1]
        if t.dtype == i64:
            parts = [r.token_ids for r in ranks]
        elif t.shape[-1] == 2 * c:
            parts = [torch.cat([r.logits.float(), r.token_ids.to(torch.float32)], -1) for r in ranks]
        else:
            parts = [r.logits for r in ranks]
        return torch.cat(parts, -1)

    return gather


@pytest.mark.parametrize("tp,ties", [(2, False), (4, False), (4, True)])
def test_packed_merge_is_the_harness_merge_with_one_gather(tp, ties):
    from eagle_harness.sglang.candidate_logits import merge_candidates

    gen = torch.Generator().manual_seed(tp + 10 * ties)
    ranks = _rank_candidates(tp, rows=16, c=128, vocab_per_rank=62080, gen=gen, ties=ties)
    calls_ref, calls = [], []
    want = merge_candidates(ranks[1], 128, _fake_gather(ranks, calls_ref))
    got = port.merge_candidates_packed(ranks[1], 128, _fake_gather(ranks, calls))
    assert len(calls_ref) == 2 and calls == [(16, 256)]
    assert got.logits.dtype == want.logits.dtype == torch.float32 and got.token_ids.dtype == want.token_ids.dtype
    assert torch.equal(got.logits, want.logits) and torch.equal(got.token_ids, want.token_ids)


def test_packed_merge_off_and_single_rank(monkeypatch):
    from eagle_harness.sglang.candidate_logits import merge_candidates
    from eagle_harness.sglang.models import llama_eagle4

    assert llama_eagle4.merge_candidates is port.merge_candidates_packed
    gen = torch.Generator().manual_seed(3)
    ranks = _rank_candidates(2, 4, 8, 100, gen, False)
    one = port.merge_candidates_packed(ranks[0], 8, None)
    assert torch.equal(one.token_ids, ranks[0].token_ids)
    monkeypatch.setenv(port.PACKED_MERGE_ENV, "0")
    calls = []
    port.merge_candidates_packed(ranks[0], 8, _fake_gather(ranks, calls))
    assert len(calls) == 2
    del merge_candidates


# --------------------------------------------------------------------------- fused candidate head


def _head_weights(gen, h=128, r=32, v=640):
    down = torch.randn(r, h, generator=gen) / h ** 0.5
    score = torch.randn(v, r, generator=gen)
    lm = torch.randn(v, h, generator=gen) / h ** 0.5
    return down, score, lm


@pytest.mark.parametrize("rows", [1, 4, 8, 16, 32])
def test_fused_head_graph_matches_shard_candidates(rows):
    from eagle_harness.sglang.candidate_logits import shard_candidates

    gen = torch.Generator().manual_seed(rows)
    down, score, lm = _head_weights(gen)
    vocab_rows, c = 600, 32  # the last 40 shard rows are padding
    bucket = rows + 3  # a body-bucket buffer: rows past ``rows`` are padding
    whole = torch.randn(bucket, down.shape[1], generator=gen)
    hidden = whole[:rows]
    want = shard_candidates(hidden, down, score, lm, num_candidates=c, vocab_start=1000, vocab_rows=vocab_rows)
    base, n = port.whole_rows(hidden)
    assert base is whole and n == rows
    logits, ids = port.candidate_head_graph(base, down.t().contiguous(), score.t().contiguous(), lm, n, vocab_rows, c)
    assert logits.shape == ids.shape == (rows, c) and ids.dtype == i64
    for r in range(rows):
        w_ids, order = torch.sort(want.token_ids[r] - 1000)
        g_ids, g_order = torch.sort(ids[r])
        assert torch.equal(w_ids, g_ids), r
        torch.testing.assert_close(logits[r][g_order], want.logits[r][order].to(logits.dtype), rtol=1e-4, atol=1e-4)


COMPILED_HEAD_CHECK = r"""
import sys, torch
ns = {"torch": torch}
exec(open(sys.argv[1]).read(), ns)
g = torch.Generator().manual_seed(0)
h, r, v, c = 256, 64, 1280, 128
for dtype in (torch.float32, torch.float16):  # fp16: the card's storage dtype (DL16 inputs round to fp16 first)
    torch._dynamo.reset()  # one dtype per cache: 5 row counts each, as served (fullgraph: no silent eager)
    scores_g, rescore_g = (torch.compile(ns[n], backend="inductor", fullgraph=True, dynamic=False)
                           for n in ("candidate_scores_graph", "candidate_rescore_graph"))
    down_t = (torch.randn(h, r, generator=g) / h ** 0.5).to(dtype)
    score_t = torch.randn(r, v, generator=g).to(dtype)
    lm = (torch.randn(v, h, generator=g) / h ** 0.5).to(dtype)
    for rows in (1, 4, 8, 16, 32):
        whole = torch.randn(rows + 3, h, generator=g).to(dtype)
        sc = scores_g(whole, down_t, score_t, rows)
        assert sc.shape == (rows, v) and sc.dtype == dtype
        ref = (whole[:rows].float() @ down_t.float()) @ score_t.float()
        torch.testing.assert_close(sc.float(), ref, rtol=2e-2, atol=2e-2 if dtype == torch.float16 else 1e-4)
        _, ids = torch.topk(sc[:, :1200].float(), c, dim=-1, sorted=False)
        lg = rescore_g(whole, lm, ids.reshape(-1).to(torch.int32), rows, c)
        want = torch.einsum("rch,rh->rc", lm.float()[ids], whole[:rows].float())
        assert lg.shape == (rows, c) and lg.dtype == dtype
        torch.testing.assert_close(lg.float(), want, rtol=2e-2, atol=2e-2 if dtype == torch.float16 else 1e-4)
        # the reference wrapper (both graphs, host top-C) agrees with the compiled pair
        le, ie = ns["candidate_head_graph"](whole, down_t, score_t, lm, rows, 1200, c)
        for k in range(rows):
            assert torch.equal(torch.sort(ie[k])[0], torch.sort(ids[k])[0]) or dtype == torch.float16, (rows, k)
print("COMPILED_HEAD_OK")
"""


def test_fused_head_graphs_compiled_match_eager(tmp_path):
    """Both head graphs compiled by inductor (one per row count, padded whole input, int32 gather index), fp32 and
    fp16, against fp32 references. In a fresh interpreter without torch_spyre: dynamo in this process would query
    the Spyre device."""
    import inspect
    import subprocess

    src = tmp_path / "graph.py"
    src.write_text("\n\n".join(inspect.getsource(f) for f in (
        port.candidate_scores_graph, port.candidate_rescore_graph, port.candidate_head_graph)))
    script = tmp_path / "check.py"
    script.write_text(COMPILED_HEAD_CHECK)
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"} | {"TORCH_DEVICE_BACKEND_AUTOLOAD": "0"}
    out = subprocess.run([sys.executable, "-I", str(script), str(src)], capture_output=True, text=True, env=env,
                         timeout=900, cwd=str(tmp_path))
    assert "COMPILED_HEAD_OK" in out.stdout, out.stdout[-2000:] + out.stderr[-4000:]


def test_device_topk_is_refused_for_a_large_vocab_shard(monkeypatch, caplog):
    assert port.DEVICE_TOPK_EXACT_ROWS == 2048
    port._DEVICE_TOPK_WARNED[0] = False
    with caplog.at_level("WARNING"):
        port._warn_device_topk(62080)
        port._warn_device_topk(62080)
    assert sum("DEVICE_TOPK=1 ignored" in r.message for r in caplog.records) == 1


def test_whole_rows_passes_other_views_as_they_are():
    t = torch.randn(8, 4)
    assert port.whole_rows(t) == (t, 8)
    for view in (t[2:5], t[:, :2], t.t()):
        base, n = port.whole_rows(view)
        assert base is view and n == view.shape[0]


# --------------------------------------------------------------------------- draft-row attention uploads


def _row_setup(seed=0):
    from test_eagle_harness_port import _paged_backend, _tp1

    gen = torch.Generator().manual_seed(seed)
    block, window, heads, kv_heads, head, k_top, max_depth = 64, 100, 2, 2, 64, 4, 6
    seq_len, num_pages = 230, 16
    backend, layer = _paged_backend(num_pages, block, window, heads, kv_heads, head)
    r2t = torch.zeros(2, 8 * block, dtype=torch.int32)
    r2t[1] = torch.arange(8 * block, dtype=torch.int32) + 3 * block
    runner = SimpleNamespace(
        token_to_kv_pool=None, req_to_token_pool=SimpleNamespace(req_to_token=r2t), attn_backend=backend,
        model_config=SimpleNamespace(num_attention_heads=heads, head_dim=head),
    )
    with _tp1():
        att = port.spyre_draft_row_attention_cls()(runner, max_bs=1, max_rows_per_request=16, window=window)
    impl = backend._impl_of(layer)
    total = seq_len + max_depth * k_top
    keys = torch.randn(total, kv_heads, head, generator=gen)
    vals = torch.randn(total, kv_heads, head, generator=gen)
    impl.do_kv_cache_update(keys, vals, backend._kv_caches[0], impl.kv_write_index(r2t[1, :total].to(i64), torch.device("cpu")))
    qs = [torch.randn(k_top, heads * head, generator=gen) for _ in range(max_depth)]
    kvs = [(torch.randn(k_top, kv_heads * head, generator=gen), torch.randn(k_top, kv_heads * head, generator=gen))
           for _ in range(max_depth)]
    return dict(att=att, impl=impl, layer=layer, seq=torch.tensor([seq_len]), k_top=k_top, max_depth=max_depth,
                qs=qs, kvs=kvs, backend=backend)


def _round(s, steps):
    """One draft round of ``steps`` tree steps (each writes its rows' KV, then attends); per-step outputs."""
    att, k_top = s["att"], s["k_top"]
    anc = torch.zeros(1, k_top, s["max_depth"], dtype=torch.int32)
    slots, positions = torch.zeros(k_top, dtype=i64), torch.zeros(k_top, dtype=i64)
    outs, mds = [], []
    for step in range(1, steps + 1):
        att.build_tree_rows(anc, s["seq"], torch.tensor([1]), slots, positions, bs=1, step=step)
        k, v = s["kvs"][step - 1]
        outs.append(att._forward_impl(s["qs"][step - 1], k, v, s["layer"], True))
        mds.append(att._md_cache)
    return outs, mds


def test_row_cache_and_derived_write_index_are_bit_equal(monkeypatch):
    with cpu.host_spyre_kernels():
        plain, _ = _round(_row_setup(), 5)
        monkeypatch.setenv(port.ROW_CACHE_ENV, "1")
        monkeypatch.setenv(port.ROW_WIDX_ENV, "1")
        s = _row_setup()
        cached, mds = _round(s, 5)
        again, mds2 = _round(s, 2)  # a second round over the same request rows
    for a, b in zip(plain, cached):
        assert torch.equal(a, b)
    # One page-table upload for the round's every step, one query-row upload ever.
    pages = {id(md.kernel_index_tables[0]) for md in mds + mds2}
    rows = {id(md.query_row_tables[0]) for md in mds + mds2}
    assert len(pages) == 1 and len(rows) == 1
    assert mds[0].query_row_tables[0].tolist() == list(range(s["k_top"]))


def test_derived_write_index_equals_kv_write_index(monkeypatch):
    with cpu.host_spyre_kernels():
        s = _row_setup()
        impl = s["impl"]
        slots = torch.tensor([200, 513, 640, 0, 77], dtype=i64)
        want = impl.kv_write_index(slots, torch.device("cpu"))
        monkeypatch.setenv(port.ROW_WIDX_ENV, "1")
        got = s["att"]._write_index(impl, slots, torch.device("cpu"))
    assert len(got) == len(want) == impl.num_kv_heads
    for g, w in zip(got, want):
        assert torch.equal(g, w) and g.storage_offset() == 0
    assert len({g.untyped_storage().data_ptr() for g in got}) == len(got)  # each head its own tensor


def test_upload_cache_reuploads_changed_content():
    with cpu.host_spyre_kernels():
        att = _row_setup()["att"]
        a = att._upload("k", torch.arange(4), torch.device("cpu"))
        assert att._upload("k", torch.arange(4), torch.device("cpu")) is a
        b = att._upload("k", torch.arange(4) + 1, torch.device("cpu"))
        assert b is not a and b.tolist() == [1, 2, 3, 4]


# --------------------------------------------------------------------------- end to end


@pytest.fixture(scope="module")
def setup(tmp_path_factory):
    root = tmp_path_factory.mktemp("eagle-draft-head")
    target = cpu.write_target(str(root / "target"))
    draft = cpu.write_draft(str(root / "draft"))
    prompt = torch.randint(3, cpu.VOCAB, (37,), generator=torch.Generator().manual_seed(5)).tolist()
    with cpu.host_spyre_kernels(), torch.no_grad():
        sched = cpu.build_scheduler(cpu.server_args(target, None))
        reference = cpu.generate(sched, prompt, 200)
    yield dict(root=root, target=target, draft=draft, prompt=prompt, reference=reference)
    cpu.teardown_scheduler()


@pytest.mark.parametrize("mode", ["static", "serve"])
def test_e2e_new_flags_stay_lossless(setup, mode, monkeypatch):
    for name in (port.ROW_CACHE_ENV, port.ROW_WIDX_ENV, port.COMPILE_NORM_ENV, port.FUSED_HEAD_ENV):
        monkeypatch.setenv(name, "1")
    pattern = [0.001] * 6 + [0.6] * 5 + [0.97] * 3
    log = str(setup["root"] / f"{mode}.rounds.jsonl")
    os.environ["SPYRE_EAGLE_ROUND_LOG"] = log
    full = setup["prompt"] + setup["reference"]
    cfg = {"mode": mode} if mode == "static" else {"mode": "serve", "cost_cache": str(setup["root"] / "cache")}
    uploads = []
    cls = port.spyre_draft_row_attention_cls()
    original = cls._upload

    def counted(self, key, host, device):
        out = original(self, key, host, device)
        uploads.append((key, id(out)))
        return out

    try:
        with cpu.host_spyre_kernels(), torch.no_grad(), cpu.oracle_draft(full, lambda r: pattern[r % len(pattern)]), \
                patch.object(cls, "_upload", counted):
            sched = cpu.build_scheduler(cpu.server_args(setup["target"], setup["draft"], harness_config=cfg))
            out = cpu.generate(sched, setup["prompt"], 96)
    finally:
        os.environ.pop("SPYRE_EAGLE_ROUND_LOG", None)
    assert len(out) >= 96 and out == setup["reference"][: len(out)]
    rounds = cpu.read_rounds(log)
    assert len(rounds) > 4
    page_keys = [u for u in uploads if u[0][0] == "pages"]
    assert page_keys and len({i for _, i in page_keys}) < len(page_keys)  # the page table was reused
