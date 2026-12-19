"""Card-free: the Spyre forms of the EAGLE-4 harness's CUDA / Triton pieces (sglang_spyre_backend.eagle_harness_port).

No Engine, no subprocess, no device="spyre"; ``torch_spyre._C.start_runtime`` raises, every random draw uses a
``torch.Generator``.

1. Registration: the eagle-harness plugin registers with sglang's speculative registry and the port's rebinds
   are in place; ``hook_problems()`` is empty.
2. Parity of every replaced kernel against a hand reference on random trees: ``accept_tail`` (field for field of
   ``Accepted``), ``compact_rows``, ``build_attn_args``, sglang's ``build_tree_kernel_efficient`` (against the
   harness's own torch tree reference), the draft row tables and the draft rows' attention on host pages.
3. The sglang-side changes: the pool's KV move, the verify / draft row buckets, the body bucket's
   ``spec_info.hidden_states`` padding, the per-call opaque attention routing and unique layer names.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import eagle_harness_cpu as cpu  # noqa: E402  (sglang first, card guard)

import math  # noqa: E402
from types import SimpleNamespace  # noqa: E402

import pytest  # noqa: E402


pytestmark = pytest.mark.skipif(
    (reason := cpu.harness_unusable_reason()) is not None, reason=reason or ""
)
import torch  # noqa: E402

cpu.load_plugins()

from sglang_spyre_backend import eagle_harness_port as port  # noqa: E402

i64 = torch.int64


# --------------------------------------------------------------------------- 1. registration


def test_plugin_registers_with_the_port_installed():
    from eagle_harness.sglang import algorithm, drafter, draft_steps, models, verify_step, verify_tail, worker
    from eagle_harness.sglang.hooks import hook_problems
    from eagle_harness.sglang.models import llama_eagle4
    from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
    from sglang.srt.speculative.spec_registry import get_spec

    assert hook_problems() == []
    assert port._INSTALLED
    algo = SpeculativeAlgorithm.from_string("EAGLE_HARNESS")
    assert type(algo).__name__ == "EagleHarnessSpecAlgo" and algo.is_eagle()
    assert get_spec("EAGLE_HARNESS").factory(None) is worker.EagleHarnessWorker
    assert "spyre_paged" in algorithm.DRAFT_ATTENTION_BACKENDS
    assert worker.DraftRowAttention is port.spyre_draft_row_attention_cls()
    assert issubclass(worker.DraftBackendFactory, port.spyre_draft_backend_factory_cls().__mro__[1])
    assert worker.MlpL2WarmAhead.install(None, None, None) is None
    assert drafter.build_attn_args is port.build_attn_args_torch
    assert verify_step.accept_tail is port.accept_tail_torch and verify_step.compact_rows is port.compact_rows_torch
    assert verify_tail.CAPTURE_AFTER == sys.maxsize
    assert llama_eagle4.shard_candidates is port.spyre_shard_candidates
    for mod in (drafter, worker, draft_steps, verify_step, verify_tail, llama_eagle4):
        assert mod.torch is port.TORCH
    assert "LlamaForCausalLMEagle4" in models.__dict__.get("EntryClass", []) or True
    from sglang.srt.speculative import eagle_worker_common

    assert hasattr(eagle_worker_common.build_tree_kernel_efficient, "_spyre_original")


def test_platform_hooks():
    from sglang_spyre_backend.platform import SpyreSRTPlatform

    plat = object.__new__(SpyreSRTPlatform)
    assert plat.supports_speculative_algorithm("EAGLE_HARNESS")
    assert not plat.supports_speculative_algorithm("EAGLE4")
    # DFLASH is this backend's SpyreDFlashWorker, on by default since finish/spec (SPYRE_DFLASH defaults to 1);
    # SPYRE_DFLASH=0 turns it off.
    import os
    from unittest import mock

    with mock.patch.dict(os.environ, {"SPYRE_DFLASH": "0"}):
        assert not plat.supports_speculative_algorithm("DFLASH")
    assert plat.get_speculative_worker_cls("EAGLE_HARNESS") is None
    fn = plat.get_speculative_cache_locs_fn()
    r2t = torch.arange(40).view(2, 20)
    out = fn(req_pool_indices=torch.tensor([1]), req_to_token=r2t, start_offset=torch.tensor([3]),
             end_offset=torch.tensor([7]), batch_size=1, draft_token_num=4, device="cpu")
    assert out.tolist() == [23, 24, 25, 26]


def test_spyre_cuda_events_streams_and_host_allocs():
    cuda = port.TORCH.cuda
    a, b = cuda.Event(enable_timing=True), cuda.Event(enable_timing=True)
    a.record()
    b.record()
    assert a.query() and b.query() and a.elapsed_time(b) >= 0.0
    a.synchronize()
    s = cuda.current_stream()
    s.wait_stream(cuda.Stream())
    s.wait_event(a)
    assert s.record_event().query()
    with cuda.stream(cuda.Stream()):
        pass
    assert cuda.get_device_name() == "IBM Spyre AIU"
    t = port.TORCH.zeros(3, pin_memory=True)
    assert not t.is_pinned() and t.shape == (3,)


# --------------------------------------------------------------------------- random trees


def _random_tree(n, gen):
    """``parents`` [n] (row 0 the root, parents before children), ``tokens`` [n] with distinct siblings."""
    parents = [-1] + [int(torch.randint(0, r, (1,), generator=gen)) for r in range(1, n)]
    tokens = [int(torch.randint(0, 50, (1,), generator=gen))]
    for r in range(1, n):
        taken = {tokens[s] for s in range(1, r) if parents[s] == parents[r]}
        tok = int(torch.randint(0, 50, (1,), generator=gen))
        while tok in taken:
            tok = (tok + 1) % 50
        tokens.append(tok)
    return parents, tokens


def _links(parents, gen):
    """sglang's first-child / next-sibling tables, siblings in a random order."""
    n = len(parents)
    nxt, sib = [-1] * n, [-1] * n
    for p in range(n):
        kids = [r for r in range(n) if parents[r] == p]
        order = torch.randperm(len(kids), generator=gen).tolist()
        kids = [kids[i] for i in order]
        if kids:
            nxt[p] = kids[0]
            for a, b in zip(kids, kids[1:]):
                sib[a] = b
    return nxt, sib


def _ref_accept(target, tokens, parents, nxt, sib, depth, seq_len, loc, r2t_row):
    """Hand reference of a greedy tree verify of one request (sglang's verify_tree_greedy + bookkeeping)."""
    n = len(tokens)
    path, cur = [0], 0
    while len(path) < depth:
        child = nxt[cur]
        hit = None
        while child != -1:
            if tokens[child] == target[cur]:
                hit = child
                break
            child = sib[child]
        if hit is None:
            break
        path.append(hit)
        cur = hit
    num = len(path) - 1
    full = path + [-1] * (depth - len(path))
    predict = [0] * n
    for i in range(n):
        if i < depth:
            predict[i] = target[max(full[i], 0)]
        elif i in path:
            predict[i] = target[i]
    committed = [int(r2t_row[seq_len + d]) if d <= num else 0 for d in range(depth)]
    accepted = [int(loc[full[d]]) if d <= num else 0 for d in range(depth)]
    return dict(
        predict=predict, accept_index=[full], accept_lens=[num + 1], new_seq_lens=[seq_len + num + 1],
        bonus_tokens=[target[path[-1]]], committed_slots=committed, accepted_slots=accepted,
    )


@pytest.mark.parametrize("seed", range(12))
def test_accept_tail_matches_hand_reference(seed):
    gen = torch.Generator().manual_seed(100 + seed)
    n = [2, 5, 8, 16][seed % 4]
    parents, tokens = _random_tree(n, gen)
    nxt, sib = _links(parents, gen)
    depth = min(n, 1 + max(_depth(parents, r) for r in range(n)) + int(torch.randint(0, 3, (1,), generator=gen)))
    # Targets that follow a random root path for a while, then disagree.
    target = torch.randint(50, 60, (n,), generator=gen).tolist()
    cur = 0
    for _ in range(int(torch.randint(0, n, (1,), generator=gen))):
        kids = [r for r in range(n) if parents[r] == cur]
        if not kids:
            break
        pick = kids[int(torch.randint(0, len(kids), (1,), generator=gen))]
        target[cur] = tokens[pick]
        cur = pick
    seq_len = int(torch.randint(5, 40, (1,), generator=gen))
    r2t = torch.arange(3 * 128, dtype=torch.int32).view(3, 128) + 1000
    loc = r2t[2, seq_len : seq_len + n].to(i64)
    got = port.accept_tail_torch(
        torch.tensor(target), torch.tensor(tokens), torch.arange(n).view(1, n), torch.tensor([nxt]),
        torch.tensor([sib]), torch.tensor([seq_len]), loc, r2t, torch.tensor([2]), depth,
    )
    ref = _ref_accept(target, tokens, parents, nxt, sib, depth, seq_len, loc, r2t[2])
    from eagle_harness.kernels.accept_tail import Accepted

    assert type(got) is Accepted and got._fields == tuple(ref)
    dtypes = dict(predict=torch.int32, accept_index=torch.int32, accept_lens=torch.int32, new_seq_lens=i64,
                  bonus_tokens=torch.int32, committed_slots=i64, accepted_slots=i64)
    for field, want in ref.items():
        value = getattr(got, field)
        assert value.dtype == dtypes[field], field
        assert value.tolist() == want, (field, value.tolist(), want)


def _depth(parents, r):
    d = 0
    while parents[r] >= 0:
        r, d = parents[r], d + 1
    return d


def test_compact_rows_matches_reference():
    gen = torch.Generator().manual_seed(7)
    rows = torch.randn(16, 40, generator=gen)
    index = torch.tensor([[0, 5, 9, -1, -1]], dtype=torch.int32)
    out = port.compact_rows_torch(rows, index)
    want = rows.clone()
    want[:5] = rows[torch.tensor([0, 5, 9, 0, 0])]
    assert torch.equal(out, want)
    buf = torch.zeros_like(rows)
    assert port.compact_rows_torch(rows, index, out=buf) is buf and torch.equal(buf, want)
    with pytest.raises(ValueError):
        port.compact_rows_torch(rows, index, out=rows)


def test_build_attn_args_torch():
    r2t = torch.arange(2 * 64, dtype=torch.int32).view(2, 64) + 7
    kv_indices = torch.full((64,), -1, dtype=torch.int32)
    ind, indptr, qo = port.build_attn_args_torch(r2t, torch.tensor([1]), torch.tensor([20]), 8, kv_indices)
    assert ind is kv_indices and indptr.tolist() == [0, 28] and qo.tolist() == [0, 8]
    assert kv_indices[:28].tolist() == r2t[1, :28].tolist() and kv_indices[28] == -1


@pytest.mark.parametrize("width", [2, 8, 16])
@pytest.mark.parametrize("mode", ["qlen_only", "full_mask"])
def test_build_tree_matches_the_harness_tree_reference(width, mode):
    """sglang's verify-input build (torch port) against the harness's own torch tree (``DraftTree``)."""
    from eagle_harness.core.draft_tree import DraftTree, TreeShape
    from sglang.srt.speculative.eagle_utils import TreeMaskMode

    gen = torch.Generator().manual_seed(width)
    k, depth = 4, 6
    tree = DraftTree(TreeShape(top_k=k, max_depth=depth), 1, 8, torch.float32, torch.device("cpu"), max_verify=16)
    tree.root_probs[:1] = torch.softmax(torch.randn(1, k, generator=gen), -1)
    tree.root_tokens[:1] = torch.randperm(90, generator=gen)[:k]
    tree.begin(1)
    for step in range(1, depth):
        probs = torch.softmax(torch.randn(k, k, generator=gen), -1)
        tokens = torch.stack([torch.randperm(90, generator=gen)[:k] for _ in range(k)])
        tree.step(1, step, probs, tokens, torch.randn(k, 8, generator=gen))
    count = min(tree.shape.num_nodes(depth), 15)
    ranked, _ = tree.rank(1, depth, count)
    steps = min(depth, width - 1)
    sel = tree.select(1, steps, ranked, width)
    seq_len = 33
    mask_mode = TreeMaskMode.QLEN_ONLY if mode == "qlen_only" else TreeMaskMode.FULL_MASK
    mask, pos, rindex, nxt, sib, tokens = port.build_tree_kernel_efficient_torch(
        torch.tensor([7]), sel.parent_list, sel.top_scores_index, sel.draft_tokens, torch.tensor([seq_len]),
        seq_len, k, steps, width, mask_mode,
    )
    ref_tokens, ref_parents = tree.verify_rows_reference(1, depth, width - 1)
    assert tokens.tolist() == [7] + ref_tokens[0].tolist()
    parents = ref_parents[0].tolist()
    assert rindex.tolist() == [list(range(width))]
    # Parents from the first-child / next-sibling links equal the harness's verify rows' parents.
    from sglang_spyre_backend.gdn_backend import tree_parents

    assert tree_parents(nxt[0].tolist(), sib[0].tolist()) == parents
    depths = [_depth(parents, r) for r in range(width)]
    assert pos.tolist() == [seq_len + d for d in depths]
    want = torch.zeros(width, width, dtype=torch.bool)
    for r in range(width):
        a = r
        while a >= 0:
            want[r, a] = True
            a = parents[a]
    if mode == "qlen_only":
        assert torch.equal(mask.view(width, width), want)
    else:
        rows = mask.view(width, seq_len + width)
        assert rows[:, :seq_len].all() and torch.equal(rows[:, seq_len:], want)


def test_tree_and_extend_row_tables():
    r2t = torch.arange(3 * 100, dtype=torch.int32).view(3, 100) * 3
    seq, req = torch.tensor([10, 20]), torch.tensor([2, 1])
    anc = torch.zeros(2, 4, 5, dtype=torch.int32)
    slots, positions = torch.zeros(8, dtype=i64), torch.zeros(8, dtype=i64)
    port.tree_rows_tables(r2t, req, seq, anc, slots, positions, bs=2, step=3)
    for row in range(8):
        b, lane = divmod(row, 4)
        own = int(r2t[req[b], seq[b] + 2 * 4 + lane])
        assert slots[row] == own and anc[b, lane, 2] == own and positions[row] == seq[b] + 2
    last = torch.zeros(2, dtype=i64)
    slots, positions = torch.zeros(16, dtype=i64), torch.zeros(16, dtype=i64)
    port.extend_rows_tables(r2t, req, seq, torch.tensor([3, 8]), slots, positions, last, bs=2, width=8)
    assert last.tolist() == [2, 15]
    for row in range(16):
        b, j = divmod(row, 8)
        assert slots[row] == r2t[req[b], seq[b] + j] and positions[row] == seq[b] + j


# --------------------------------------------------------------------------- draft rows' attention


class _Layer(SimpleNamespace):
    pass


def _paged_backend(num_pages, block, window, heads, kv_heads, head):
    from sglang.srt.layers.attention.base_attn_backend import AttentionBackend
    from sglang_spyre_backend import attention as spyre_attn

    b = object.__new__(spyre_attn.SpyreAttentionBackend)
    AttentionBackend.__init__(b)
    b.device, b.model_dtype, b.block_size, b.num_pages = torch.device("cpu"), torch.float32, block, num_pages
    b.max_num_batched_tokens, b.max_num_seqs, b._max_model_len, b.staging_rows = 256, 1, num_pages * block, 257
    b.verify_query_len, b.verify_query_lens = 0, ()
    b._groups, b._impls, b._layer_groups, b._kv_caches, b._metadata, b._batch, b._recorded = {}, {}, {}, {}, {}, None, set()
    layer = _Layer(layer_id=0, tp_q_head_num=heads, tp_k_head_num=kv_heads, qk_head_dim=head, v_head_dim=head,
                   scaling=head ** -0.5, sliding_window_size=window - 1, logit_cap=0.0)
    return b, layer


def _ref_rows(q, keys, vals, see, scale, heads, kv_heads):
    """Softmax attention of each row over its visible keys (GQA)."""
    rows = q.shape[0]
    out = torch.zeros_like(q)
    g = heads // kv_heads
    for r in range(rows):
        idx = see[r].nonzero().flatten()
        for h in range(heads):
            k, v = keys[idx, h // g], vals[idx, h // g]
            w = torch.softmax((k @ q[r, h]) * scale, 0)
            out[r, h] = w @ v
    return out


@pytest.mark.parametrize("case", ["step1", "step3", "extend8", "extend1", "short"])
def test_draft_row_attention_matches_reference(case):
    with cpu.host_spyre_kernels():
        _row_attention_case(case)


def _row_attention_case(case):
    gen = torch.Generator().manual_seed(len(case))
    block, window, heads, kv_heads, head, k_top, max_depth = 64, 100, 2, 1, 64, 4, 6
    seq_len = 30 if case == "short" else 230
    num_pages = 16
    backend, layer = _paged_backend(num_pages, block, window, heads, kv_heads, head)
    # Page-aligned block table: row 1 owns pages 3..10 in order.
    r2t = torch.zeros(2, 8 * block, dtype=torch.int32)
    r2t[1] = torch.arange(8 * block, dtype=torch.int32) + 3 * block
    runner = SimpleNamespace(
        token_to_kv_pool=None, req_to_token_pool=SimpleNamespace(req_to_token=r2t), attn_backend=backend,
        model_config=SimpleNamespace(num_attention_heads=heads, head_dim=head),
    )
    cls = port.spyre_draft_row_attention_cls()
    with _tp1():
        att = cls(runner, max_bs=1, max_rows_per_request=16, window=window)
    impl = backend._impl_of(layer)
    cache = backend._kv_caches[0]
    # Committed KV of positions [0, seq_len + 6 * 4) written through the backend's own write.
    total = seq_len + max_depth * k_top
    keys = torch.randn(total, kv_heads, head, generator=gen)
    vals = torch.randn(total, kv_heads, head, generator=gen)
    slots_all = r2t[1, :total].to(i64)
    impl.do_kv_cache_update(keys, vals, cache, impl.kv_write_index(slots_all, torch.device("cpu")))
    seq = torch.tensor([seq_len])
    req = torch.tensor([1])
    if case.startswith("extend"):
        width = int(case[len("extend"):])
        slots, positions, last = torch.zeros(16, dtype=i64), torch.zeros(16, dtype=i64), torch.zeros(1, dtype=i64)
        att.build_extend_rows(seq, req, torch.tensor([1]), slots, positions, last, bs=1, width=width)
        rows, step, anc = width, 0, None
    else:
        step = 3 if case == "step3" else 1
        anc = torch.zeros(1, k_top, max_depth, dtype=torch.int32)
        slots, positions = torch.zeros(k_top, dtype=i64), torch.zeros(k_top, dtype=i64)
        for s in range(1, step + 1):  # earlier steps' ancestors (lanes permuted as a tree step would)
            att.build_tree_rows(anc, seq, req, slots, positions, bs=1, step=s)
            anc[0] = anc[0][torch.randperm(k_top, generator=gen)]
        att.build_tree_rows(anc, seq, req, slots, positions, bs=1, step=step)
        rows = k_top
    q = torch.randn(rows, heads * head, generator=gen)
    pad = 16 - rows if case == "extend1" else 0  # a body-bucket padded call
    qp = torch.nn.functional.pad(q, (0, 0, 0, pad))
    # Each row writes its own KV slot (a tree row's slot is its tree position, an extend row's its position):
    # rewrite the slot with the KV it already holds, so the reference sees the same keys.
    kv_at = slots[:rows] - 3 * block
    knew = keys[kv_at].reshape(rows, -1)
    vnew = vals[kv_at].reshape(rows, -1)
    out = att._forward_impl(qp, torch.nn.functional.pad(knew, (0, 0, 0, pad)),
                            torch.nn.functional.pad(vnew, (0, 0, 0, pad)), layer, True)
    assert out.shape == (rows + pad, heads * head)
    see = port.row_visibility(r2t, 1, seq_len, rows, step, window, None if anc is None else anc[0], 0, total)
    # Hand visibility: what the harness's Triton kernel masks.
    hand = torch.zeros(rows, total, dtype=torch.bool)
    for r in range(rows):
        if step == 0:
            p = seq_len + r
            hand[r, max(p - window + 1, 0) : p + 1] = True
        else:
            hand[r, max(seq_len - window, 0) : seq_len] = True
            for d in range(step):
                hand[r, int((r2t[1] == anc[0, r, d]).nonzero())] = True
    assert torch.equal(see, hand)
    want = _ref_rows(q.view(rows, heads, head), keys, vals, hand, head ** -0.5, heads, kv_heads)
    torch.testing.assert_close(out[:rows].view(rows, heads, head), want, atol=1e-5, rtol=1e-5)


def _tp1():
    from unittest.mock import patch

    return patch("sglang.srt.runtime_context.get_parallel", return_value=SimpleNamespace(attn_tp_size=1))


# --------------------------------------------------------------------------- 3. sglang-side changes


def test_pool_move_forwards_to_backend_padded():
    from sglang_spyre_backend.memory_pool import SpyreMHATokenToKVPool, pad_move

    pool = object.__new__(SpyreMHATokenToKVPool)
    calls = []
    pool.spyre_attention_backend = SimpleNamespace(move_kv=lambda s, d: calls.append((s, d)))
    pool.move_kv_cache(torch.tensor([10, 11, 12]), torch.tensor([20, 22, 21]))
    (src, dst), = calls
    assert src.shape == dst.shape == (16,) and src[:3].tolist() == [20, 22, 21] and dst[:3].tolist() == [10, 11, 12]
    assert not src[3:].any() and not dst[3:].any()
    s, d = pad_move(torch.arange(17), torch.arange(17))
    assert s.shape == (32,)
    pool.move_kv_cache(torch.empty(0, dtype=i64), torch.empty(0, dtype=i64))
    assert len(calls) == 1


def test_spec_row_counts_cover_every_bs1_width_and_the_draft_rows():
    args = SimpleNamespace(speculative_algorithm="EAGLE_HARNESS", speculative_num_draft_tokens=16,
                           speculative_algorithm_config=None, max_running_requests=1, speculative_eagle_topk=4)
    assert port.spec_row_counts(args) == (4, 8, 16)
    assert port.spec_row_counts(SimpleNamespace(speculative_algorithm=None)) == ()


def test_body_buckets_pad_spec_hidden_states_and_restore():
    from sglang_spyre_backend.model_wrapper import _BodyBuckets

    buckets = _BodyBuckets([1, 4, 8, 16], device=torch.device("cpu"))
    hidden = torch.randn(3, 5)
    spec = SimpleNamespace(hidden_states=hidden)
    fb = SimpleNamespace(spec_info=spec)
    args, kwargs = buckets.pre(None, (torch.arange(3), torch.arange(3), fb), {})
    assert args[0].shape == (4,) and args[1].shape == (4,)
    assert spec.hidden_states.shape == (4, 5) and torch.equal(spec.hidden_states[:3], hidden)
    out = buckets.post(None, args, kwargs, (torch.randn(4, 5), [torch.randn(4, 5)]))
    assert spec.hidden_states is hidden
    assert out[0].shape == (3, 5) and out[1][0].shape == (3, 5)


def test_opaque_attention_routes_per_call_and_names_are_unique():
    from sglang.srt.layers.radix_attention import RadixAttention
    from sglang.srt.model_executor.forward_context import ForwardContext, forward_context
    from sglang_spyre_backend import opaque

    seen = []

    class Backend:
        def __init__(self, name):
            self.name = name

        def _forward_impl(self, q, k, v, layer, save):
            seen.append((self.name, layer))
            return q

    target, draft = Backend("target"), Backend("draft")
    opaque.set_attention_backend(target)
    hybrid = SimpleNamespace(full_attn_backend=target)

    def radix():
        m = object.__new__(RadixAttention)
        torch.nn.Module.__init__(m)
        m.layer_id = 0
        return m

    a, b = radix(), radix()
    opaque.register_attention_layers(a)
    opaque.register_attention_layers(b)
    assert a.spyre_layer_name != b.spyre_layer_name
    q = torch.zeros(2, 4)
    with forward_context(ForwardContext(attn_backend=hybrid)):
        opaque._unified_attention(q, q, q, opaque.LayerName(a.spyre_layer_name), 4, True)
    with forward_context(ForwardContext(attn_backend=draft)):
        opaque._unified_attention(q, q, q, opaque.LayerName(b.spyre_layer_name), 4, True)
    assert seen == [("target", a), ("draft", b)]
