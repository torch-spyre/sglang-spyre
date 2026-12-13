"""Single-card probe of the spyre-inference 3e880fc attention kernels at Granite-3.3-8B TP4 per-rank shapes.

8 query heads, 2 KV heads, head 128, page 128, max-model-len 8192 (64 pages), max_num_seqs 4, a 512-token
budget. The real ``SpyreAttentionBackend`` / builder / impl path serving takes: the backend is built from an
SGLang model-runner stub, ``SPYRE_ATTN_RECORD`` (``--record all``, the serving default) records every variant at
the layer group's first use, then the case dispatches through ``forward_extend`` / ``forward_decode`` (or, for
``width1_*``, the builder's per-sequence path the recorder and mixed batches take). KV pages are written by
``SpyreAttentionImpl.do_kv_cache_update`` (the backend's eager KV write, ``SPYRE_TRACED_KV=0``; it compiles the
same ``reshape_and_cache_kernel`` the traced write traces into the block graph), in 512-row chunks padded with the
null slot as the body bucket pads them.

Kernels a case reaches (spyre-inference 3e880fc ``spyre_attn.py``):
- ``prefill512_*`` / ``prefix_cont``: ``page_attn_prefill`` at 512 query rows over the prefill page range
  (8..64 pages, step 8, page group 8).
- ``width1_*``: ``page_attn_prefill`` at 1 query row over the decode page range (1..64 pages, page group 1, core
  cap 8).
- ``mixed``: one 508-row prefill over a 1920-token cached prefix (``page_attn_prefill``, 24 pages) and three
  trailing decodes on the shared-slot ``batched_decode`` as a grouped call, its 4-row output scattered
  (``_scatter_rows_kernel``) into the decodes' staging rows 508..510.
- ``decode_*``: ``batched_decode`` on 64 shared block slots, 4 output rows, chunk count 1..4. (At bs <= 4 and 64
  pages a shared-slot call needs at most 4 chunks, and build() only splits a jagged batch past 4 chunks, so the
  grouped-decode scatter is recorded but never dispatched at this config: there is no jagged case.)

Reference: fp32 dense causal attention on the host from the same fp16 Q/K/V; on Spyre the inputs first take the
DL16 round trip (``x.to("spyre").cpu()``). Pass: every output finite and ``max|out - ref| / max|ref| <= --tol``
(default 5e-3). fp16 has a unit roundoff of 2^-11 = 4.9e-4; the kernels keep the online-softmax state (max, exp
sum, P @ V) in fp16 over up to 64 pages, about ten roundings deep, so ~10 ulp of the output scale, 5e-3, bounds a
correct kernel while a wrong page / mask / slot (O(1) normalized error) fails by orders of magnitude.

Card safety: one card. ``--device spyre`` sets the device index 0 (within ``SPYRE_DEVICES``, default "0") before
the first upload and, at the end, lists this process's ``/dev/vfio/<N>`` fds and exits 3 if there is more than
one. No ``torch.manual_seed`` (``torch.Generator`` only). ``--device cpu`` never starts the runtime
(``IS_INDUCTOR_SPAWNED_SUBPROCESS=1``) and compiles the same kernels for CPU.

Usage: ``python tests/spyre_attn_port_probe.py --device cpu|spyre --case <name> [--record all|none]``;
``--list`` prints the cases in increasing-risk order.
"""

from __future__ import annotations

import argparse
import os
import sys
import time

CASES = {
    # name: (kind, spec) -- spec: list of (cached_tokens, new_tokens) per request
    "prefill512_p8": ("extend", [(0, 512)]),  # 4 real pages, walks the range minimum of 8
    "prefill512_p16": ("extend", [(1536, 512)]),
    "prefix_cont": ("extend", [(1920, 512)]),  # 19 pages, walks 24
    "prefill512_p64": ("extend", [(7680, 512)]),
    "width1_p1": ("width1", [(99, 1)]),
    "width1_p2": ("width1", [(199, 1)]),
    "width1_p64": ("width1", [(8099, 1)]),
    "decode_bs1_p1": ("decode", [(99, 1)]),
    "decode_bs1_p64": ("decode", [(8099, 1)]),
    "decode_bs4_mixed": ("decode", [(299, 1), (1999, 1), (4099, 1), (6999, 1)]),
    # SGLang --enable-mixed-chunk: the extend first, the running decodes after it (mix_with_running).
    "mixed": ("extend", [(1920, 508), (299, 1), (1999, 1), (6999, 1)]),
}

HEADS, KV_HEADS, HEAD, PAGE, CTX, BUDGET, MAX_SEQS = 8, 2, 128, 128, 8192, 512, 4
POOL_PAGES = 4 * (CTX // PAGE) + 8


def _parse():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--device", choices=("cpu", "spyre"), default="cpu")
    p.add_argument("--case", choices=sorted(CASES))
    p.add_argument("--record", choices=("all", "none"), default="all",
                   help="all: record every variant first, as serving does; none: compile only what the case uses")
    p.add_argument("--tol", type=float, default=5e-3)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--list", action="store_true")
    args = p.parse_args()
    if not args.list and args.case is None:
        p.error("--case is required (or --list)")
    return args


def _setup_env(args) -> None:
    os.environ["SPYRE_ATTN_RECORD"] = "1" if args.record == "all" else "0"
    os.environ["SPYRE_TRACED_KV"] = "0"
    os.environ.setdefault("TORCH_DEVICE_BACKEND_AUTOLOAD", "0")
    for k, v in dict(RANK="0", WORLD_SIZE="1", LOCAL_RANK="0", LOCAL_WORLD_SIZE="1").items():
        os.environ.setdefault(k, v)
    if args.device == "cpu":
        # torch-spyre's ops get registered (tile_dim_marker) but the device runtime never starts.
        os.environ["IS_INDUCTOR_SPAWNED_SUBPROCESS"] = "1"
    else:
        os.environ.setdefault("SPYRE_DEVICES", "0")


def _vfio_nodes() -> list[str]:
    out = set()
    for fd in os.listdir("/proc/self/fd"):
        try:
            target = os.readlink(f"/proc/self/fd/{fd}")
        except OSError:
            continue
        if target.startswith("/dev/vfio/") and target != "/dev/vfio/vfio":
            out.add(target)
    return sorted(out)


def _reference(q, k, v, ctx):
    """fp32 causal attention of one request: q [Q, H, D] at positions ctx.., k/v [ctx + Q, KV, D]."""
    import torch

    q, k, v = q.float(), k.float(), v.float()
    group = HEADS // KV_HEADS
    k = k.repeat_interleave(group, dim=1)
    v = v.repeat_interleave(group, dim=1)
    scores = torch.einsum("qhd,khd->hqk", q, k) * HEAD**-0.5
    pos = ctx + torch.arange(q.shape[0])
    keys = torch.arange(k.shape[0])
    scores = scores.masked_fill(keys[None, None, :] > pos[None, :, None], float("-inf"))
    return torch.einsum("hqk,khd->qhd", torch.softmax(scores, dim=-1), v)


class _Mode:
    def __init__(self, name):
        self.name = name

    def is_target_verify(self):
        return False

    def is_decode(self):
        return self.name == "DECODE"

    def is_extend(self):
        return self.name == "EXTEND"


def main() -> int:
    args = _parse()
    if args.list:
        for name in CASES:
            print(name)
        return 0
    _setup_env(args)
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from types import SimpleNamespace

    import torch
    import torch_spyre

    torch_spyre._autoload()
    from sglang_spyre_backend import attention as spyre_attn
    from sglang_spyre_backend import spyre_attention as sa
    from sglang_spyre_backend.custom_ops.utils import convert

    spyre = args.device == "spyre"
    if spyre:
        torch.spyre.set_device(0)
        device = torch.device("spyre")
        # The runtime context starts at the first transfer (serving: the weight load); a layout-ed
        # torch.empty as the first device op fails with "RuntimeContext not created".
        torch.zeros(64, dtype=torch.float16).to(device).cpu()
    else:
        device = torch.device("cpu")

        def host_pages(num_pages, num_kv_heads, block_size, head_size, dtype, dev):
            shape = (num_pages, num_kv_heads, block_size, head_size)
            return sa.SpyrePagedKVCache(torch.zeros(shape, dtype=dtype), torch.zeros(shape, dtype=dtype))

        sa.SpyreAttentionImpl.allocate_pages = staticmethod(host_pages)

    kind, spec = CASES[args.case]
    gen = torch.Generator().manual_seed(args.seed)
    nreq = len(spec)

    # Request r owns a shuffled run of 64 pages; page 0 is the null page.
    perm = torch.randperm(POOL_PAGES - 1, generator=gen) + 1
    req_to_token = torch.zeros(MAX_SEQS, CTX, dtype=torch.int64)
    for r in range(MAX_SEQS):
        pages = perm[r * (CTX // PAGE) : (r + 1) * (CTX // PAGE)]
        req_to_token[r] = (pages[:, None] * PAGE + torch.arange(PAGE)).reshape(-1)
    runner = SimpleNamespace(
        token_to_kv_pool=SimpleNamespace(size=(POOL_PAGES - 1) * PAGE, page_size=PAGE),
        req_to_token_pool=SimpleNamespace(req_to_token=req_to_token),
        kv_cache_dtype=torch.float16,
        model_config=SimpleNamespace(context_len=CTX),
        server_args=SimpleNamespace(chunked_prefill_size=BUDGET, max_running_requests=MAX_SEQS,
                                    speculative_algorithm=None),
        model=None,
    )
    backend = spyre_attn.SpyreAttentionBackend(runner)
    backend.device = device
    layer = SimpleNamespace(layer_id=0, tp_q_head_num=HEADS, tp_k_head_num=KV_HEADS, tp_v_head_num=KV_HEADS,
                            qk_head_dim=HEAD, v_head_dim=HEAD, scaling=HEAD**-0.5, sliding_window_size=-1,
                            logit_cap=0.0)

    t0 = time.time()
    impl = backend._impl_of(layer)  # records every variant here under --record all
    kv_cache = backend._kv_caches[0]
    print(f"[probe] backend ready ({'recorded' if args.record == 'all' else 'no recording'}) "
          f"in {time.time() - t0:.1f}s; pages={kv_cache[0].shape[0]} device={device}", flush=True)

    def rt(x):  # the DL16 round trip the card applies to the inputs
        return x.to("spyre").cpu() if spyre else x

    def write_kv(r, k, v, start):
        """The real KV write in 512-row chunks, padded with the null slot."""
        n = k.shape[0]
        for lo in range(0, n, BUDGET):
            hi = min(lo + BUDGET, n)
            rows = hi - lo
            slots = torch.zeros(BUDGET, dtype=torch.int64)
            slots[:rows] = req_to_token[r, start + lo : start + hi]
            kc = torch.zeros(BUDGET, KV_HEADS, HEAD, dtype=torch.float16)
            vc = torch.zeros_like(kc)
            kc[:rows], vc[:rows] = k[lo:hi], v[lo:hi]
            impl.do_kv_cache_update(convert(kc, device=device), convert(vc, device=device), kv_cache,
                                    impl.kv_write_index(slots, device))

    qs, ks, vs = [], [], []
    for r, (cached, new) in enumerate(spec):
        k = torch.randn(cached + new, KV_HEADS, HEAD, generator=gen).to(torch.float16)
        v = torch.randn(cached + new, KV_HEADS, HEAD, generator=gen).to(torch.float16)
        qs.append(torch.randn(new, HEADS, HEAD, generator=gen).to(torch.float16))
        ks.append(k)
        vs.append(v)
        # The cache before this step: the cached prefix (width1 cases: the whole context incl. the new token).
        upto = cached + new if kind == "width1" else cached
        if upto:
            write_kv(r, k[:upto], v[:upto], 0)

    t0 = time.time()
    if kind == "width1":
        (cached, new), r = spec[0], 0
        builder = backend._groups[backend._layer_groups[0]]
        md = builder.build(
            sa.SeqBatch(
                query_start_loc=torch.tensor([0, 1], dtype=torch.int32),
                seq_lens=torch.tensor([cached + 1], dtype=torch.int32),
                block_table=spyre_attn.build_seq_batch(
                    SimpleNamespace(forward_mode=_Mode("DECODE"), batch_size=1,
                                    seq_lens_cpu=torch.tensor([cached + 1]), req_pool_indices=torch.tensor([0]),
                                    out_cache_loc=req_to_token[0, cached : cached + 1], spec_info=None),
                    req_to_token, PAGE, CTX,
                ).block_table,
                slot_mapping=req_to_token[0, cached : cached + 1],
            ),
            per_seq_only=True,
        )
        assert md.aligned_query_lens == [1] and md.padded_num_seqs is None
        q_staging, out_staging = impl.staging_buffers(device)
        q_staging[:1] = convert(qs[0], device=device)
        impl.forward(q_staging, out_staging, kv_cache, md)
        out = out_staging[:1].clone().cpu().float()
    else:
        mode = "DECODE" if kind == "decode" else "EXTEND"
        seq_lens = [c + n for c, n in spec]
        ext = [n for _, n in spec]
        fb = SimpleNamespace(
            forward_mode=_Mode(mode), batch_size=nreq, seq_lens_cpu=torch.tensor(seq_lens),
            seq_lens=torch.tensor(seq_lens), req_pool_indices=torch.arange(nreq), extend_seq_lens_cpu=ext,
            extend_seq_lens=torch.tensor(ext),
            out_cache_loc=torch.cat([req_to_token[r, c : c + n] for r, (c, n) in enumerate(spec)]),
            input_ids=torch.zeros(sum(ext), dtype=torch.int64), spec_info=None,
        )
        backend.init_forward_metadata(fb)
        q = torch.cat(qs)
        k_new = torch.cat([ks[r][c:] for r, (c, _) in enumerate(spec)])
        v_new = torch.cat([vs[r][c:] for r, (c, _) in enumerate(spec)])
        fwd = backend.forward_decode if mode == "DECODE" else backend.forward_extend
        out = fwd(q.reshape(q.shape[0], -1), k_new.reshape(q.shape[0], -1), v_new.reshape(q.shape[0], -1), layer, fb)
        out = out.reshape(-1, HEADS, HEAD).cpu().float()
        md = next(iter(backend._metadata.values()))
    elapsed = time.time() - t0

    if md.shared_slot_seqs:
        path = f"shared_slot(rows={md.shared_slot_seqs}, chunks={md.padded_batch_blocks // md.blocks_per_chunk})"
    else:
        n_per_seq = md.num_seqs - md.num_trailing_decodes
        path = (f"per_seq(q={md.aligned_query_lens[:n_per_seq]}, "
                f"pages={[int(s.shape[0]) for s in md.attention_mask_stacks[:n_per_seq]]})")
        if md.num_trailing_decodes:
            path += " + trailing_decodes(" + ", ".join(
                f"rows={g.rows_cpu.tolist()} shared_slot={g.shared_slot_seqs} "
                f"chunks={g.padded_batch_blocks // g.blocks_per_chunk}" for g in md.decode_groups) + ")"
    ok = True
    row = 0
    for r, (cached, new) in enumerate(spec):
        ref = _reference(rt(qs[r]), rt(ks[r]), rt(vs[r]), cached)
        got = out[row : row + new]
        row += new
        err = (got - ref).abs()
        scale = ref.abs().max().item()
        finite = bool(torch.isfinite(got).all())
        norm = err.max().item() / scale
        rel = (err / ref.abs().clamp(min=1e-2 * scale)).max().item()
        passed = finite and norm <= args.tol
        ok &= passed
        print(f"[probe] {args.case} req{r} ctx={cached} new={new}: max_abs={err.max().item():.3e} "
              f"max_abs/max|ref|={norm:.3e} max_rel(floor 1%)={rel:.3e} finite={finite} "
              f"-> {'PASS' if passed else 'FAIL'}", flush=True)
    print(f"[probe] {args.case}: path={path} step={elapsed:.2f}s tol={args.tol:g} -> {'PASS' if ok else 'FAIL'}")
    if spyre:
        nodes = _vfio_nodes()
        print(f"[probe] vfio nodes held by this process: {nodes}")
        if len(nodes) > 1:
            print("[probe] ERROR: more than one card open", flush=True)
            return 3
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
