"""Card-free: ``SpyreAttentionBackend`` from SGLang ``ForwardBatch`` stubs to dense attention.

Covers the SGLang-facing adapter over the spyre-inference 3e880fc stack: ``build_seq_batch`` for
an EXTEND over a radix-cached prefix (chunked-prefill continuation), a DECODE batch of four
requests (shared-slot batched decode) and a TARGET_VERIFY batch with a tree mask, all through
``forward_extend`` / ``forward_decode`` with the eager KV write, on host pages (fp32).
"""

from __future__ import annotations

import pytest as _pytest  # noqa: E402

from sglang_spyre_backend import attn_select as _attn_select  # noqa: E402

if _attn_select.legacy():  # spyre-inference 3e880fc port tests; tests/legacy_attn/ covers the legacy path
    _pytest.skip("3e880fc attention-port test: this process runs the legacy path (attn_select)",
                 allow_module_level=True)


from types import SimpleNamespace

import pytest
import torch
from _attn_helpers import dense_reference, use_eager_cpu_kernels

pytest.importorskip("sglang")

from sglang_spyre_backend import attention as spyre_attn  # noqa: E402
from sglang_spyre_backend import envs  # noqa: E402
from sglang_spyre_backend import spyre_attention as sa  # noqa: E402

PAGE = 64
CTX = 2048
HEADS, KV_HEADS, HEAD = 4, 2, 64
POOL = 64 * PAGE


def _host_pages(num_pages, num_kv_heads, block_size, head_size, dtype, device):
    shape = (num_pages, num_kv_heads, block_size, head_size)
    return sa.SpyrePagedKVCache(torch.zeros(shape, dtype=dtype), torch.zeros(shape, dtype=dtype))


class _Mode:
    def __init__(self, name):
        self.name = name

    def is_target_verify(self):
        return self.name == "TARGET_VERIFY"

    def is_decode(self):
        return self.name == "DECODE"

    def is_extend(self):
        return self.name == "EXTEND"


@pytest.fixture()
def backend(monkeypatch):
    envs.clear_env_cache()
    monkeypatch.setenv("SPYRE_ATTN_RECORD", "0")
    monkeypatch.setenv("SPYRE_TRACED_KV", "0")
    use_eager_cpu_kernels(monkeypatch)
    monkeypatch.setattr(spyre_attn, "convert", lambda t, device=None, dtype=None, **kw: t if dtype is None else t.to(dtype))
    monkeypatch.setattr(sa.SpyreAttentionImpl, "allocate_pages", staticmethod(_host_pages))
    monkeypatch.setattr(
        "sglang_spyre_backend.opaque.set_attention_backend", lambda b: None, raising=False
    )
    gen = torch.Generator().manual_seed(0)
    # Request r owns a shuffled run of pages; page 0 is the padding page.
    perm = torch.randperm(POOL // PAGE - 1, generator=gen) + 1
    req_to_token = torch.zeros(4, CTX, dtype=torch.int64)
    per_req = (POOL // PAGE - 1) // 4
    for r in range(4):
        pages = perm[r * per_req : (r + 1) * per_req]
        slots = (pages[:, None] * PAGE + torch.arange(PAGE)).reshape(-1)
        req_to_token[r, : slots.numel()] = slots
    runner = SimpleNamespace(
        token_to_kv_pool=SimpleNamespace(size=POOL - PAGE, page_size=PAGE),
        req_to_token_pool=SimpleNamespace(req_to_token=req_to_token),
        kv_cache_dtype=torch.float32,
        model_config=SimpleNamespace(context_len=CTX),
        server_args=SimpleNamespace(chunked_prefill_size=512, max_running_requests=4, speculative_algorithm=None),
        model=None,
    )
    b = spyre_attn.SpyreAttentionBackend(runner)
    b.device = torch.device("cpu")
    b.model_dtype = torch.float32
    # The speculative verify width, recorded as its own query bucket.
    b.verify_query_len = 4
    yield b, req_to_token, gen
    envs.clear_env_cache()


def _layer():
    return SimpleNamespace(
        layer_id=0,
        tp_q_head_num=HEADS,
        tp_k_head_num=KV_HEADS,
        tp_v_head_num=KV_HEADS,
        qk_head_dim=HEAD,
        v_head_dim=HEAD,
        scaling=HEAD**-0.5,
        sliding_window_size=-1,
        logit_cap=0.0,
    )


def _batch(mode, req_to_token, reqs, seq_lens, extend_lens, spec_info=None):
    bs = len(seq_lens)
    if mode == "TARGET_VERIFY":
        n = spec_info.draft_token_num
        out = torch.cat([req_to_token[r, s : s + n] for r, s in zip(reqs, seq_lens)])
    else:
        out = torch.cat([req_to_token[r, s - e : s] for r, s, e in zip(reqs, seq_lens, extend_lens)])
    return SimpleNamespace(
        forward_mode=_Mode(mode),
        batch_size=bs,
        seq_lens_cpu=torch.tensor(seq_lens),
        seq_lens=torch.tensor(seq_lens),
        req_pool_indices=torch.tensor(reqs),
        extend_seq_lens_cpu=list(extend_lens),
        extend_seq_lens=torch.tensor(extend_lens),
        out_cache_loc=out,
        input_ids=torch.zeros(out.numel(), dtype=torch.int64),
        spec_info=spec_info,
    )


def _step(backend, mode, req_to_token, reqs, seq_lens, extend_lens, k, v, q, spec_info=None):
    fb = _batch(mode, req_to_token, reqs, seq_lens, extend_lens, spec_info)
    backend.init_forward_metadata(fb)
    rows = q.shape[0]
    fwd = backend.forward_decode if mode == "DECODE" else backend.forward_extend
    return fwd(q.reshape(rows, -1), k.reshape(rows, -1), v.reshape(rows, -1), _layer(), fb).reshape(rows, HEADS, HEAD)


def test_prefix_extend_then_decode_batch(backend):
    b, req_to_token, gen = backend
    lens = [300, 129, 700, 64]
    ks = [torch.randn(n + 1, KV_HEADS, HEAD, generator=gen) for n in lens]
    vs = [torch.randn(n + 1, KV_HEADS, HEAD, generator=gen) for n in lens]
    # Prefill the first 200/100/500/64 tokens per request, then extend over that radix prefix.
    first = [200, 100, 500, 64]
    for r, n in enumerate(first):
        q = torch.randn(n, HEADS, HEAD, generator=gen)
        out = _step(b, "EXTEND", req_to_token, [r], [n], [n], ks[r][:n], vs[r][:n], q)
        torch.testing.assert_close(out, dense_reference(q, ks[r][:n], vs[r][:n], n, n, HEAD**-0.5), atol=2e-4, rtol=2e-4)
    rest = [n - f for n, f in zip(lens, first)]
    for r in range(3):
        q = torch.randn(rest[r], HEADS, HEAD, generator=gen)
        out = _step(b, "EXTEND", req_to_token, [r], [lens[r]], [rest[r]],
                    ks[r][first[r]:lens[r]], vs[r][first[r]:lens[r]], q)
        ref = dense_reference(q, ks[r][: lens[r]], vs[r][: lens[r]], lens[r], rest[r], HEAD**-0.5)
        torch.testing.assert_close(out, ref, atol=2e-4, rtol=2e-4)
    # One decode step of all four requests: the shared-slot batched kernel.
    q = torch.randn(4, HEADS, HEAD, generator=gen)
    k = torch.stack([ks[r][lens[r]] for r in range(4)])
    v = torch.stack([vs[r][lens[r]] for r in range(4)])
    out = _step(b, "DECODE", req_to_token, [0, 1, 2, 3], [n + 1 for n in lens], [1] * 4, k, v, q)
    md = next(iter(b._metadata.values()))
    assert md.shared_slot_seqs == 4 and md.num_decode_seqs == 4
    for r in range(4):
        ref = dense_reference(q[r : r + 1], ks[r], vs[r], lens[r] + 1, 1, HEAD**-0.5)
        torch.testing.assert_close(out[r : r + 1], ref, atol=2e-4, rtol=2e-4)


def test_target_verify_tree_mask(backend):
    b, req_to_token, gen = backend
    n, ctx = 4, [150, 70]
    tree = torch.tensor([[1, 0, 0, 0], [1, 1, 0, 0], [1, 0, 1, 0], [1, 1, 0, 1]], dtype=torch.bool)
    ks = [torch.randn(c + n, KV_HEADS, HEAD, generator=gen) for c in ctx]
    vs = [torch.randn(c + n, KV_HEADS, HEAD, generator=gen) for c in ctx]
    for r, c in enumerate(ctx):
        q = torch.randn(c, HEADS, HEAD, generator=gen)
        _step(b, "EXTEND", req_to_token, [r], [c], [c], ks[r][:c], vs[r][:c], q)
    # QLEN_ONLY custom mask: n * n per request.
    spec = SimpleNamespace(draft_token_num=n, custom_mask=torch.cat([tree.reshape(-1)] * 2))
    q = torch.randn(2 * n, HEADS, HEAD, generator=gen)
    k = torch.cat([ks[r][c:] for r, c in enumerate(ctx)])
    v = torch.cat([vs[r][c:] for r, c in enumerate(ctx)])
    out = _step(b, "TARGET_VERIFY", req_to_token, [0, 1], ctx, [n, n], k, v, q, spec)
    md = next(iter(b._metadata.values()))
    assert md.aligned_query_lens == [n, n]
    for r, c in enumerate(ctx):
        ref = dense_reference(q[r * n : (r + 1) * n], ks[r], vs[r], c + n, n, HEAD**-0.5, tree=tree)
        torch.testing.assert_close(out[r * n : (r + 1) * n], ref, atol=2e-4, rtol=2e-4)
