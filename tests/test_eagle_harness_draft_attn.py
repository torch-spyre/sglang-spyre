"""Card-free: the draft row attention cuts of iter 02 (draft_attn_porter) in eagle_harness_port.

- R2 ``SPYRE_EAGLE_TRACED_DRAFT_KV=1``: the draft layer's KV write (index derived in the graph from one int32 head-0
  row index, or the uploaded per-head form), its query staging copy and its output read run in the draft-layer
  graph (``draft_traced_attention``), the core is the opaque op routed to the rows' metadata
  (``_DraftCoreRouter``). Bit-equal to the eager ``SpyreDraftRowAttention._forward_impl`` (outputs and pages, a
  bucket-padded call included); the write compiles (inductor, int32 index, one ``index_copy_`` per KV head and K/V,
  no graph break); end to end the prompt pass and every row forward run traced, with the same rounds as eager.
- R9 ``SPYRE_EAGLE_DRAFT_SPAN_TRIM=1``: the rows walk the bucketed visible page span; same outputs.
- R11 ``SPYRE_EAGLE_DRAFT_HOST_FAST=1``: the round-cached committed mask is the per-step mask, value for value; the
  tree/step host rebinds keep the harness's tree state byte-equal.
"""

import pytest as _pytest  # noqa: E402

from sglang_spyre_backend import attn_select as _attn_select  # noqa: E402

if _attn_select.legacy():  # spyre-inference 3e880fc port tests; tests/legacy_attn/ covers the legacy path
    _pytest.skip("3e880fc attention-port test: this process runs the legacy path (attn_select)",
                 allow_module_level=True)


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
FLAGS = (port.ROW_CACHE_ENV, port.ROW_WIDX_ENV, port.TRACED_DRAFT_KV_ENV, port.TRACED_DRAFT_WIDX_ENV,
         port.DRAFT_SPAN_TRIM_ENV, port.DRAFT_HOST_FAST_ENV, port.FUSED_HEAD_ENV, port.COMPILE_NORM_ENV)


@pytest.fixture(autouse=True)
def _clean_flags(monkeypatch):
    for name in FLAGS:
        monkeypatch.delenv(name, raising=False)


# --------------------------------------------------------------------------- unit setup


def _traced_paged(backend, mode: str, bucket=None):
    """``backend`` (a host SpyreAttentionBackend shell from test_eagle_harness_port._paged_backend) as the traced
    draft paged backend, prepared."""
    cls = port.spyre_draft_paged_backend_cls()
    b = object.__new__(cls)
    vars(b).update(vars(backend))
    b._traced_kv, b._traced_prepared, b._spyre_rows, b._draft_slots, b._widx_mode = True, True, None, {}, mode
    b._bucket_of = bucket or (lambda n: n)
    return b


def _prepare_layer(paged, layer, name):
    """What SpyreDraftPagedBackend.prepare_traced_layers gives a draft RadixAttention (on a stand-in layer)."""
    from sglang_spyre_backend import opaque

    impl = paged._impl_of(layer)
    spec = paged._layer_groups[layer.layer_id]
    opaque.set_layer_name(layer, name)
    opaque._ATTN_LAYERS[name] = layer
    layer._spyre_kv_owner = id(paged)
    layer.spyre_kv_rows = tuple(impl.kv_slot_views(paged._kv_caches[layer.layer_id]))
    layer.spyre_staging = impl.staging_buffers(paged.device)
    layer.spyre_draft_slots = paged._draft_slots.setdefault(spec, port.DraftSlots())
    layer.spyre_block = paged.block_size
    layer._spyre_kv_backend = port._DraftCoreRouter(paged)
    return impl


def _setup(*, traced: str = "", seed=0, window=100, seq_len=230, bucket=None, tag="a"):
    from test_eagle_harness_port import _paged_backend, _tp1

    gen = torch.Generator().manual_seed(seed)
    block, heads, kv_heads, head, k_top, max_depth = 64, 2, 2, 64, 4, 6
    num_pages = 16
    backend, layer = _paged_backend(num_pages, block, window, heads, kv_heads, head)
    if traced:
        backend = _traced_paged(backend, traced, bucket)
    r2t = torch.zeros(2, 8 * block, dtype=torch.int32)
    r2t[1] = torch.arange(8 * block, dtype=torch.int32) + 3 * block
    runner = SimpleNamespace(
        token_to_kv_pool=None, req_to_token_pool=SimpleNamespace(req_to_token=r2t), attn_backend=backend,
        model_config=SimpleNamespace(num_attention_heads=heads, head_dim=head),
    )
    with _tp1():
        att = port.spyre_draft_row_attention_cls()(runner, max_bs=1, max_rows_per_request=16, window=window)
    impl = _prepare_layer(backend, layer, f"draft-attn-test.{tag}.{traced or 'eager'}") if traced else backend._impl_of(layer)
    assert att._traced == bool(traced)
    total = seq_len + max_depth * k_top
    keys = torch.randn(total, kv_heads, head, generator=gen)
    vals = torch.randn(total, kv_heads, head, generator=gen)
    impl.do_kv_cache_update(keys, vals, backend._kv_caches[0], impl.kv_write_index(r2t[1, :total].to(i64), torch.device("cpu")))
    qs = [torch.randn(16, heads * head, generator=gen) for _ in range(max_depth + 1)]
    kvs = [(torch.randn(16, kv_heads * head, generator=gen), torch.randn(16, kv_heads * head, generator=gen))
           for _ in range(max_depth + 1)]
    perms = [torch.randperm(k_top, generator=gen) for _ in range(max_depth)]
    return dict(att=att, impl=impl, layer=layer, seq=torch.tensor([seq_len]), k_top=k_top, max_depth=max_depth,
                qs=qs, kvs=kvs, perms=perms, backend=backend, bucket=bucket)


def _call(s, rows, q, k, v):
    """One row forward of ``rows`` real rows (padded to the setup's bucket)."""
    att, layer = s["att"], s["layer"]
    padded = s["bucket"](rows) if s["bucket"] else rows
    q, k, v = q[:padded], k[:padded], v[:padded]
    if not att._traced:
        return att._forward_impl(q, k, v, layer, True)[:rows]
    from sglang.srt.model_executor.forward_context import ForwardContext, forward_context

    with forward_context(ForwardContext(attn_backend=att)):
        return port.draft_traced_attention(layer, q, k, v)[:rows]


def _round(s, steps, extend_width=8):
    """A decode draft extend (``extend_width`` causal rows) then ``steps`` tree steps of a round; per-call outputs
    and metadata."""
    att, k_top = s["att"], s["k_top"]
    outs, mds = [], []
    slots, positions, last = torch.zeros(16, dtype=i64), torch.zeros(16, dtype=i64), torch.zeros(1, dtype=i64)
    att.build_extend_rows(s["seq"], torch.tensor([1]), torch.tensor([3]), slots, positions, last, bs=1, width=extend_width)
    k, v = s["kvs"][0]
    outs.append(_call(s, extend_width, s["qs"][0], k, v))
    mds.append(att._md_cache)
    anc = torch.zeros(1, k_top, s["max_depth"], dtype=torch.int32)
    slots, positions = torch.zeros(k_top, dtype=i64), torch.zeros(k_top, dtype=i64)
    for step in range(1, steps + 1):
        att.build_tree_rows(anc, s["seq"], torch.tensor([1]), slots, positions, bs=1, step=step)
        k, v = s["kvs"][step]
        outs.append(_call(s, k_top, s["qs"][step], k, v))
        mds.append(att._md_cache)
        anc[0] = anc[0][s["perms"][step - 1]]  # the tree step's frontier pick permutes the lanes
    return outs, mds


def _pages(s):
    cache = s["backend"]._kv_caches[0]
    return cache.k_pages.clone(), cache.v_pages.clone()


# --------------------------------------------------------------------------- R2


@pytest.mark.parametrize("mode", ["graph", "upload"])
@pytest.mark.parametrize("padded", [False, True])
def test_traced_draft_rows_equal_eager_rows(mode, padded):
    bucket = (lambda n: 16) if padded else None
    with cpu.host_spyre_kernels():
        ref = _setup(bucket=bucket)
        want, _ = _round(ref, 5)
        got_s = _setup(traced=mode, bucket=bucket, tag=f"p{int(padded)}")
        got, mds = _round(got_s, 5)
    for a, b in zip(want, got):
        assert torch.equal(a, b)
    for a, b in zip(_pages(ref), _pages(got_s)):
        assert torch.equal(a, b)
    holder = got_s["layer"].spyre_draft_slots
    rows = 16 if padded else got_s["k_top"]
    if mode == "graph":
        assert holder.heads is None and holder.base.shape == (rows,) and holder.base.storage_offset() == 0
    else:
        assert holder.base is None and len(holder.heads) == got_s["impl"].num_kv_heads
    # The traced rows imply the table cache: one page table per round, one query-row table ever.
    tree = mds[1:]
    assert len({id(md.kernel_index_tables[0]) for md in tree}) == 1
    assert len({id(md.query_row_tables[0]) for md in tree}) == 1


def test_router_sends_the_core_to_the_forward_owner():
    from sglang.srt.model_executor.forward_context import ForwardContext, forward_context

    with cpu.host_spyre_kernels():
        s = _setup(traced="graph", tag="router")
        att, paged, layer = s["att"], s["backend"], s["layer"]
        seen = []
        with patch.object(type(att), "_forward_core", lambda self, q, o, l: seen.append("rows")), \
                patch.object(type(paged), "_forward_core", lambda self, q, o, l: seen.append("paged")):
            router = layer._spyre_kv_backend
            with forward_context(ForwardContext(attn_backend=att)):
                router._forward_core(None, None, layer)
            with forward_context(ForwardContext(attn_backend=paged)):
                router._forward_core(None, None, layer)
    assert seen == ["rows", "paged"]
    assert paged._spyre_rows is att


def test_draft_write_index_equals_kv_write_index():
    with cpu.host_spyre_kernels():
        s = _setup()
        impl = s["impl"]
        slots = torch.tensor([200, 513, 640, 0, 77, 1023], dtype=i64)
        want = impl.kv_write_index(slots, torch.device("cpu"))
        holder = port.DraftSlots()
        holder.publish(slots, impl, torch.device("cpu"), "graph")
        got = port.draft_write_index(holder.base, impl.num_kv_heads, impl.block_size)
        up = port.DraftSlots()
        up.publish(slots, impl, torch.device("cpu"), "upload")
    assert len(got) == len(want) == len(up.heads) == impl.num_kv_heads
    for g, w, u in zip(got, want, up.heads):
        assert torch.equal(g.long(), w) and torch.equal(u, w) and g.storage_offset() == 0
    assert len({g.untyped_storage().data_ptr() for g in got}) == len(got)


COMPILED_WRITE_CHECK = r"""
import sys, torch
src = open(sys.argv[1]).read()
ns = {"torch": torch}
exec(src, ns)
widx, write = ns["draft_write_index"], ns["reshape_and_cache_kernel"]
graphs = []
def backend(gm, example_inputs):
    graphs.append(gm)
    from torch._inductor.compile_fx import compile_fx
    return compile_fx(gm, example_inputs)
def block(q, k, v, k_rows, v_rows, base, q_in, kv_heads: int, block_size: int):
    rows = q.shape[0]
    write(k, v, k_rows, v_rows, widx(base, kv_heads, block_size))
    q_in[:rows] = q
    return q_in[:rows] * 1.0
for kv, bsz, rows, pages in ((10, 128, 4, 12), (10, 128, 16, 12), (2, 64, 1, 8)):
    torch._dynamo.reset(); graphs.clear()
    g = torch.Generator().manual_seed(rows)
    compiled = torch.compile(block, backend=backend, fullgraph=True, dynamic=False)
    for dtype in (torch.float32, torch.float16):
        k_rows = torch.zeros(pages * kv * bsz, 128, dtype=dtype); v_rows = torch.zeros_like(k_rows)
        ek, ev = k_rows.clone(), v_rows.clone()
        slots = torch.randperm((pages - 1) * bsz, generator=g)[:rows] + bsz
        slots[-1] = 0 if rows > 2 else slots[-1]
        base = (torch.div(slots, bsz, rounding_mode="floor") * (kv * bsz) + slots % bsz).to(torch.int32)
        qkv = torch.randn(rows, 3 * kv * 128, generator=g).to(dtype)
        k = qkv[:, kv * 128 : 2 * kv * 128].reshape(rows, kv, 128)
        v = qkv[:, 2 * kv * 128 :].reshape(rows, kv, 128)
        q = qkv[:, : kv * 128].reshape(rows, kv, 128)
        q_in = torch.zeros(rows + 5, kv, 128, dtype=dtype)
        out = compiled(q, k, v, k_rows, v_rows, base, q_in, kv, bsz)
        write(k, v, ek, ev, [base.long() + h * bsz for h in range(kv)])
        assert torch.equal(k_rows, ek) and torch.equal(v_rows, ev), (kv, rows, dtype)
        assert torch.equal(out, q)
    assert len(graphs) >= 1
    for gm in graphs:
        t = [str(n.target) for n in gm.graph.nodes if n.op in ("call_function", "call_method")]
        assert sum("index_copy" in x for x in t) == 2 * kv, t
        assert not any("stack" in x or "cat" in x for x in t), t
print("COMPILED_WRITE_OK")
"""


def test_traced_draft_write_compiles_with_an_in_graph_int32_index(tmp_path):
    """The traced write with the index derived in the graph from an int32 head-0 index (draft TP4 shapes: 10 KV
    heads, block 128, rows 4 / 16; and a 2-head 1-row case), inductor, fullgraph, fp32 and fp16: pages equal the
    eager write's, one index_copy_ per KV head for K and V, no stacked index. Fresh interpreter, no torch_spyre."""
    import inspect
    import subprocess

    from sglang_spyre_backend.ops.reshape_and_cache import quantize_kv, reshape_and_cache_kernel

    src = tmp_path / "write.py"
    src.write_text("\n\n".join(inspect.getsource(f) for f in (
        quantize_kv, reshape_and_cache_kernel, port.draft_write_index)))
    script = tmp_path / "check.py"
    script.write_text(COMPILED_WRITE_CHECK)
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"} | {"TORCH_DEVICE_BACKEND_AUTOLOAD": "0"}
    out = subprocess.run([sys.executable, "-I", str(script), str(src)], capture_output=True, text=True, env=env,
                         timeout=1200, cwd=str(tmp_path))
    assert "COMPILED_WRITE_OK" in out.stdout, out.stdout[-2000:] + out.stderr[-4000:]


# --------------------------------------------------------------------------- R9 / R11


@pytest.mark.parametrize("window", [100, 400])
def test_span_trim_walks_fewer_pages_with_the_same_outputs(window, monkeypatch):
    with cpu.host_spyre_kernels():
        ref = _setup(window=window)
        want, ref_mds = _round(ref, 5)
        monkeypatch.setenv(port.DRAFT_SPAN_TRIM_ENV, "1")
        s = _setup(window=window)
        got, mds = _round(s, 5)
    # The pages each row forward walks (its mask stack; spyre-inference 3e880fc counts the walk
    # off active_block_indices, so padded_num_blocks is unset on these metadata).
    fixed = [md.attention_mask_stacks[0].shape[0] for md in ref_mds]
    trimmed = [md.attention_mask_stacks[0].shape[0] for md in mds]
    assert all(t <= f for t, f in zip(trimmed, fixed))
    if window == 400:  # the context is shorter than the window: the static span is mostly masked pages
        assert max(trimmed) < min(fixed), (trimmed, fixed)
    for a, b in zip(want, got):
        torch.testing.assert_close(a, b, rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize("trim", [False, True])
def test_round_cached_mask_is_the_per_step_mask(trim, monkeypatch):
    if trim:
        monkeypatch.setenv(port.DRAFT_SPAN_TRIM_ENV, "1")
    with cpu.host_spyre_kernels():
        ref = _setup(window=400)
        want, ref_mds = _round(ref, 5)
        monkeypatch.setenv(port.DRAFT_HOST_FAST_ENV, "1")
        s = _setup(window=400)
        got, mds = _round(s, 5)
    for a, b in zip(ref_mds, mds):
        assert len(a.attention_mask_stacks) == len(b.attention_mask_stacks) == 1
        x, y = a.attention_mask_stacks[0], b.attention_mask_stacks[0]
        assert x.shape == y.shape and x.dtype == y.dtype and torch.equal(x, y)
        assert torch.equal(a.page_index_tables_cpu[0], b.page_index_tables_cpu[0])
    for a, b in zip(want, got):
        assert torch.equal(a, b)
    assert s["att"]._round_see  # the committed window was cached


TREE_BUFFERS = ("scores", "tokens", "parents", "front_scores", "front_tokens", "front_hidden", "ancestors", "best",
                "best_prev", "layer_top", "deltas")


def _grow_tree(cls, seed, bs, ties, steps=12, hidden_dtype=torch.float16):
    from eagle_harness.core.draft_tree import TreeShape

    g = torch.Generator().manual_seed(seed)
    k, depth = 4, 13
    tree = cls(TreeShape(k, depth), bs, 64, torch.float16, torch.device("cpu"), max_verify=32)
    tree.stage_root(bs, torch.rand(bs, k, generator=g), torch.randint(0, 1000, (bs, k), generator=g),
                    torch.randn(bs, 64, generator=g).half())
    tree.begin(bs)
    for step in range(1, steps + 1):
        p = torch.rand(bs * k, k, generator=g)
        p = (p * 4).round() / 4 if ties else p.softmax(-1)  # ties: many equal children and scores
        tree.step(bs, step, p, torch.randint(0, 1000, (bs * k, k), generator=g),
                  torch.randn(bs * k, 64, generator=g).to(hidden_dtype))
    return tree


@pytest.mark.parametrize("bs", [1, 3])
@pytest.mark.parametrize("ties", [False, True])
@pytest.mark.parametrize("hidden_dtype", [torch.float16, torch.float32])
def test_fast_draft_tree_is_byte_equal(bs, ties, hidden_dtype, monkeypatch):
    from eagle_harness.core.draft_tree import DraftTree
    from eagle_harness.sglang import worker

    monkeypatch.setenv(port.DRAFT_HOST_FAST_ENV, "1")
    cls = port.spyre_draft_tree_cls()
    assert worker.DraftTree is cls  # rebound by install()
    for seed in range(12):
        ref = _grow_tree(DraftTree, seed, bs, ties, hidden_dtype=hidden_dtype)
        got = _grow_tree(cls, seed, bs, ties, hidden_dtype=hidden_dtype)
        assert got._fast
        for name in TREE_BUFFERS:
            assert torch.equal(getattr(ref, name), getattr(got, name)), (seed, name)
        for depth in (3, 8, 13):
            a, b = ref.rank_reference(bs, depth, 15), got.rank_reference(bs, depth, 15)
            assert all(torch.equal(x, y) for x, y in zip(a, b))
    monkeypatch.delenv(port.DRAFT_HOST_FAST_ENV)
    assert not cls(*_tree_args(), max_verify=8)._fast


def _tree_args():
    from eagle_harness.core.draft_tree import TreeShape

    return (TreeShape(4, 6), 1, 8, torch.float16, torch.device("cpu"))


def test_fast_tree_rows_tables_equal_the_general_form(monkeypatch):
    r2t = torch.randint(1, 4000, (3, 300), dtype=torch.int32)
    for step in (1, 2, 7):
        outs = []
        for fast in (False, True):
            if fast:
                monkeypatch.setenv(port.DRAFT_HOST_FAST_ENV, "1")
            anc = torch.zeros(1, 4, 8, dtype=torch.int32)
            slots, positions = torch.zeros(4, dtype=i64), torch.zeros(4, dtype=i64)
            port.tree_rows_tables(r2t, torch.tensor([2]), torch.tensor([171]), anc, slots, positions, bs=1, step=step)
            outs.append((anc, slots, positions))
        monkeypatch.delenv(port.DRAFT_HOST_FAST_ENV)
        for a, b in zip(*outs):
            assert torch.equal(a, b) and a.dtype == b.dtype


# --------------------------------------------------------------------------- end to end


@pytest.fixture(scope="module")
def e2e(tmp_path_factory):
    root = tmp_path_factory.mktemp("eagle-draft-attn")
    target = cpu.write_target(str(root / "target"))
    draft = cpu.write_draft(str(root / "draft"))
    prompt = torch.randint(3, cpu.VOCAB, (37,), generator=torch.Generator().manual_seed(5)).tolist()
    with cpu.host_spyre_kernels(), torch.no_grad():
        sched = cpu.build_scheduler(cpu.server_args(target, None))
        reference = cpu.generate(sched, prompt, 200)
    yield dict(root=root, target=target, draft=draft, prompt=prompt, reference=reference)
    cpu.teardown_scheduler()


def _counting():
    """Patches counting the draft attention paths: rows core / rows eager, draft paged core / eager."""
    from sglang_spyre_backend import attention as spyre_attn

    calls = {"rows_core": 0, "rows_eager": 0, "paged_core": 0, "paged_eager": 0, "recorded": []}
    rows_cls = port.spyre_draft_row_attention_cls()
    rc, re_ = rows_cls._forward_core, rows_cls._forward_impl
    pc, pe = spyre_attn.SpyreAttentionBackend._forward_core, spyre_attn.SpyreAttentionBackend._forward_impl
    rec = spyre_attn.SpyreAttentionBackend.record_fixed_variants

    def record(self, layer, pairs):
        calls["recorded"].append(list(pairs))
        return rec(self, layer, pairs)

    def wrap(fn, key, draft_only=False):
        def run(self, *a, **k):
            if not draft_only or getattr(self.model_runner, "is_draft_worker", False):
                calls[key] += 1
            return fn(self, *a, **k)

        return run

    patches = [
        patch.object(rows_cls, "_forward_core", wrap(rc, "rows_core")),
        patch.object(rows_cls, "_forward_impl", wrap(re_, "rows_eager")),
        patch.object(spyre_attn.SpyreAttentionBackend, "_forward_core", wrap(pc, "paged_core", True)),
        patch.object(spyre_attn.SpyreAttentionBackend, "_forward_impl", wrap(pe, "paged_eager", True)),
        patch.object(spyre_attn.SpyreAttentionBackend, "record_fixed_variants", record),
    ]
    return calls, patches


def _spec_run(e2e, mode, tag, flags, monkeypatch, *, new_tokens=64, compile_draft=None):
    for name in FLAGS:
        monkeypatch.delenv(name, raising=False)
    for name, value in flags.items():
        monkeypatch.setenv(name, value)
    pattern = [0.001] * 6 + [0.6] * 5 + [0.97] * 3
    log = str(e2e["root"] / f"{tag}.rounds.jsonl")
    os.environ["SPYRE_EAGLE_ROUND_LOG"] = log
    full = e2e["prompt"] + e2e["reference"]
    cfg = {"mode": mode} if mode == "static" else {"mode": "serve", "cost_cache": str(e2e["root"] / f"cache-{tag}")}
    calls, patches = _counting()
    for p in patches:
        p.start()
    try:
        with cpu.host_spyre_kernels(), torch.no_grad(), cpu.oracle_draft(full, lambda r: pattern[r % len(pattern)]):
            sched = cpu.build_scheduler(cpu.server_args(e2e["target"], e2e["draft"], harness_config=cfg))
            if compile_draft is not None:
                compile_draft(sched.draft_worker._draft_worker.draft_runner.model)
            out = cpu.generate(sched, e2e["prompt"], new_tokens)
            backend = sched.draft_worker._draft_worker.draft_runner.attn_backend
    finally:
        for p in reversed(patches):
            p.stop()
        os.environ.pop("SPYRE_EAGLE_ROUND_LOG", None)
    return out, cpu.read_rounds(log), calls, backend


ALL_ON = {port.TRACED_DRAFT_KV_ENV: "1", port.DRAFT_SPAN_TRIM_ENV: "1", port.DRAFT_HOST_FAST_ENV: "1"}


def _shape(rounds):
    return [(r.get("width"), r.get("depth"), r.get("accept")) for r in rounds]


@pytest.mark.parametrize("widx", ["graph", "upload"])
def test_e2e_static_traced_draft_is_the_eager_draft(e2e, widx, monkeypatch):
    """Static rounds with every new flag on: lossless, the draft ran traced (the prompt pass through the paged
    backend's core, every row forward through the rows' core, no eager draft attention), and the rounds (widths,
    depths, accepts) are those of the eager draft."""
    ref_out, ref_rounds, ref_calls, _ = _spec_run(e2e, "static", f"eager-{widx}", {}, monkeypatch)
    out, rounds, calls, backend = _spec_run(
        e2e, "static", f"traced-{widx}", ALL_ON | {port.TRACED_DRAFT_WIDX_ENV: widx}, monkeypatch
    )
    assert len(out) >= 64 and out == e2e["reference"][: len(out)]
    assert ref_out == out
    assert ref_calls["rows_core"] == 0 and ref_calls["rows_eager"] > 0
    assert calls["rows_core"] > 0 and calls["rows_eager"] == 0, calls
    assert calls["paged_core"] > 0 and calls["paged_eager"] == 0, calls
    assert type(backend).__name__ == "SpyreDraftPagedBackend" and backend._spyre_rows is not None
    assert len(rounds) > 4 and _shape(rounds) == _shape(ref_rounds)
    # stall_hunter SH-3: the row forwards' fixed variants recorded once per run, eager and traced: the static span
    # (window 24 + tree span 11 * 4 = 68 keys over 64-key pages, +1: 3 pages) x every row count (1, K 4, 8, 16).
    for c in (ref_calls, calls):
        assert len(c["recorded"]) == 1, c["recorded"]
        assert {(3, 1), (3, 4), (3, 8), (3, 16)} <= set(c["recorded"][0]), c["recorded"]
    # SH-4: every round row carries its wall-clock end time.
    ts = [r["t"] for r in rounds]
    assert all(isinstance(t, float) for t in ts) and ts == sorted(ts)


def test_e2e_serve_traced_draft_lossless(e2e, monkeypatch):
    out, rounds, calls, _ = _spec_run(e2e, "serve", "serve-traced", ALL_ON | {port.ROW_CACHE_ENV: "1"}, monkeypatch,
                                      new_tokens=96)
    assert len(out) >= 96 and out == e2e["reference"][: len(out)]
    assert len(rounds) > 4
    assert calls["rows_core"] > 0 and calls["rows_eager"] == 0, calls


def test_e2e_traced_draft_layer_compiles_into_one_graph(e2e, monkeypatch):
    """The draft decoder layer compiled by inductor (fullgraph, as the card's compile_blocks with dynamic=False):
    every graph holds the per-KV-head index_copy_ write and exactly one opaque core, no eager attention op; the
    run is lossless and drafts as the eager-layer traced run does."""
    graphs = []

    def backend(gm, example_inputs):
        graphs.append(gm)
        from torch._inductor.compile_fx import compile_fx

        return compile_fx(gm, example_inputs)

    def compile_draft(model):
        for layer in model.model.layers:
            layer.compile(backend=backend, fullgraph=True, dynamic=False)

    ref_out, ref_rounds, _, _ = _spec_run(e2e, "static", "layer-eager", ALL_ON, monkeypatch, new_tokens=40)
    torch._dynamo.reset()
    try:
        with patch("torch.accelerator.is_available", return_value=False):
            out, rounds, calls, _ = _spec_run(e2e, "static", "layer-compiled", ALL_ON, monkeypatch, new_tokens=40,
                                              compile_draft=compile_draft)
    finally:
        torch._dynamo.reset()
    assert out == ref_out == e2e["reference"][: len(out)]
    assert calls["rows_core"] > 0 and calls["rows_eager"] == 0 and calls["paged_eager"] == 0, calls
    assert graphs, "the draft layer was not compiled"
    # One graph per draft body bucket (prompt pass, the 4 tree rows, the extend width), not one per step: the
    # per-forward DraftSlots tensor is a graph input, not a constant (a recompile per step would hit dynamo's
    # cache limit and silently fall back to eager).
    assert len(graphs) <= 6, len(graphs)
    rounds_n = len(rounds)
    assert rounds_n > 4
    core = (torch.ops.sglang_spyre.unified_attention_with_output, torch.ops.sglang_spyre.unified_attention_with_output.default)
    eager = (torch.ops.sglang_spyre.unified_attention, torch.ops.sglang_spyre.unified_attention.default)
    kv_heads = cpu.draft_config()["num_key_value_heads"]
    for gm in graphs:
        targets = [n.target for n in gm.graph.nodes if n.op in ("call_function", "call_method")]
        assert sum(t in core for t in targets) == 1, targets
        assert not any(t in eager for t in targets)
        assert sum("index_copy" in str(t) for t in targets) == 2 * kv_heads, targets
    assert _shape(rounds) == _shape(ref_rounds)
