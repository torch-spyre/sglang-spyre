"""Card-free proof of SPYRE_DFLASH_TP_MLP: the drafter's MLP split over the TP ranks (mm_split's K-slices, one
all-gather of the fp16 partial down products per layer, fp32 sum in slice order) gives the replicated drafter's
candidates BIT FOR BIT.

The TP ranks are threads of ONE process that compute one at a time (a run lock, released only while a rank waits in
a collective), so the CPU budget stays at torch's own threads (pf2: OMP_NUM_THREADS=2, nice 19). Collectives are a
barrier ring: ``mlp_gather`` (dim 0) and the head's top-k merge ``all_gather`` (dim -1), in rank order.

* ``--part random``: random weights, a small config (inter 1024 = 4 x 256), fp32 and fp16, ``--rounds`` rounds of
  random features; per round the tokens, candidate ids, unary logits, projections and lattice scores of every rank
  vs the replicated drafter (reference: the same head shards merged by its own ``all_gather``).
* ``--part real``: the real z-lab/Qwen3.8-27B-DFlash2 weights and recorded Qwen3.8 taps (tests/dflash_accept_cpu.py
  data), the card form (fp16, res_scale 16, TP4 padded head shards), teacher-forced rounds of ``--prompts`` requests.

Prints ``TPMLP {json}`` per part with ``bit_equal`` (every field, every round, every rank). Card safety: nothing asks
for ``device="spyre"``; torch_spyre's runtime start is refused.
"""

import sglang.srt.utils.common  # noqa: F401  isort: skip

import argparse
import copy
import json
import os
import sys
import threading
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
_ts_c = vars(sys.modules["torch_spyre"]).get("_C") if "torch_spyre" in sys.modules else None
if _ts_c is not None:
    def _refuse(*a, **k):
        raise RuntimeError("card-free script tried to open a Spyre card")

    _ts_c.start_runtime = _refuse

FIELDS = ("ids", "unary", "proj", "scores")


class Ring:
    """In-process collectives for ``world`` rank threads that compute one at a time."""

    def __init__(self, world):
        self.world, self.slots = world, [None] * world
        self.bar = threading.Barrier(world)
        self.run = threading.Lock()

    def reduce(self, rank, t):
        """all-reduce (sum) over the ranks, as the card's in-graph all-reduce (here rank order; the TP_MLP slots are
        x + 0 + 0 + 0, exact in any order)."""
        g = self.gather(rank, t.unsqueeze(0), 0)
        return g.sum(0)

    def gather(self, rank, t, dim):
        self.slots[rank] = t.clone()
        self.run.release()
        self.bar.wait()
        self.run.acquire()
        out = torch.cat(list(self.slots), dim=dim)
        self.run.release()
        self.bar.wait()  # nobody overwrites a slot before every rank has read
        self.run.acquire()
        return out


def head_shards(lm_head, world, dtype, padded):
    import torch.nn.functional as F

    V = lm_head.shape[0]
    shard = V // world
    out = []
    for r in range(world):
        w = lm_head[r * shard : (r + 1) * shard].to(dtype)
        if padded:
            from sglang_spyre_backend.custom_ops.linear import LM_HEAD_ROW_ALIGN

            w = F.pad(w, (0, 0, 0, (-w.shape[0]) % LM_HEAD_ROW_ALIGN))
        else:
            w = F.pad(w, (0, 0, 0, (-w.shape[0]) % 64))
        out.append(w.t().contiguous())
    return out, shard


def reference(cfg, weights, shards, shard, dtype, res_scale=None):
    """The replicated drafter (today's serving form): rank 0 drafts; ranks 1.. only contribute their head shard."""
    from sglang_spyre_backend import dflash_spyre as ds

    hold = {}
    d = ds.SpyreDFlash2Drafter(cfg, weights, embed=None, lm_head=None, head_t=shards[0], device="cpu", dtype=dtype,
                               compile=False, block=cfg.block, vocab_start=0, vocab_valid=shard,
                               all_gather=lambda t: all_gather(t), res_scale=res_scale)
    peers = []
    for r in range(1, len(shards)):
        p = copy.copy(d)
        p.head_t, p.vocab_start, p.all_gather = shards[r], r * shard, None
        peers.append(p)
    orig = d.candidates

    def candidates(hidden):
        hold["h"] = hidden
        return orig(hidden)

    def all_gather(t):
        parts = [t]
        for p in peers:
            ids, vals, _ = p.candidates(hold["h"])
            parts.append(torch.cat([vals, ids.to(torch.float32)], dim=-1))
        return torch.cat(parts, dim=-1)

    d.candidates = candidates
    return d


def tp_ranks(cfg, weights, shards, shard, dtype, ring, res_scale=None):
    from sglang_spyre_backend import dflash_spyre as ds

    world = len(shards)
    out = []
    for r in range(world):
        out.append(ds.SpyreDFlash2Drafter(
            cfg, weights, embed=None, lm_head=None, head_t=shards[r], device="cpu", dtype=dtype, compile=False,
            block=cfg.block, vocab_start=r * shard, vocab_valid=shard, res_scale=res_scale,
            all_gather=lambda t, r=r: ring.gather(r, t, -1),
            mlp_shard=(r, world),
            **({"mlp_gather": (lambda t, r=r: ring.gather(r, t, 0))} if os.environ.get("SPYRE_DFLASH_TP_MLP_COMM", "ar") == "ag"
               else {"mlp_reduce": (lambda t, r=r: ring.reduce(r, t))})))
    return out


def record(d):
    """Wrap ``d.propose`` to keep (tokens, last fields) per round."""
    log, orig = [], d.propose

    def propose(*a, **k):
        tok = orig(*a, **k)
        log.append((tok.clone(), {f: d.last[f].clone() for f in FIELDS}))
        return tok

    d.propose = propose
    return log


def run_threads(ring, drafters, fn):
    errs = []

    def body(r):
        ring.run.acquire()
        try:
            fn(r, drafters[r])
        except BaseException as e:  # noqa: BLE001
            errs.append((r, repr(e)))
            ring.bar.abort()
        finally:
            ring.run.release()

    ts = [threading.Thread(target=body, args=(r,)) for r in range(len(drafters))]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    if errs:
        raise RuntimeError(f"rank thread failed: {errs}")


def in_thread(fn):
    """Run ``fn`` in a worker thread, as the TP ranks run (a main-thread reference picked a different CPU GEMM
    reduction than the worker threads in some process setups: ULP-level drift unrelated to TP_MLP)."""
    out, err = [], []

    def body():
        try:
            out.append(fn())
        except BaseException as e:  # noqa: BLE001
            err.append(e)

    t = threading.Thread(target=body)
    t.start()
    t.join()
    if err:
        raise err[0]
    return out[0]


def compare(ref_log, rank_logs):
    rounds = len(ref_log)
    bad, maxdiff = [], {f: 0.0 for f in FIELDS}
    for r, log in enumerate(rank_logs):
        assert len(log) == rounds, (r, len(log), rounds)
        for i, ((t0, f0), (t1, f1)) in enumerate(zip(ref_log, log)):
            if not torch.equal(t0, t1):
                bad.append((r, i, "tokens"))
            for f in FIELDS:
                if not torch.equal(f0[f], f1[f]):
                    bad.append((r, i, f))
                    if f0[f].dtype.is_floating_point and f0[f].shape == f1[f].shape:
                        maxdiff[f] = max(maxdiff[f], float((f0[f] - f1[f]).abs().max()))
    return dict(rounds=rounds, ranks=len(rank_logs), bit_equal=not bad, mismatches=bad[:20], n_mismatch=len(bad),
                max_abs=maxdiff)


def part_random(args):
    from sglang_spyre_backend import dflash_spyre as ds

    res = []
    for dtype in (torch.float32, torch.float16):
        cfg = ds.DFlash2Config(hidden=256, heads=4, kv_heads=2, head_dim=64, inter=1024, layers=3, eps=1e-6,
                               rope_theta=10000.0, window=96, block=8, taps=3, target_layer_ids=(0, 1, 2),
                               conv_taps=2, conv_group=16, selector_rank=32, selector_top_k=16,
                               mask_token_id=2047, vocab=2048)
        weights = ds.random_weights(cfg, seed=3, scale=0.05)
        g = torch.Generator().manual_seed(5)
        lm_head = torch.randn(cfg.vocab, cfg.hidden, generator=g) * 0.05
        embed = torch.randn(cfg.vocab, cfg.hidden, generator=g) * 0.05
        shards, shard = head_shards(lm_head, args.world, dtype, padded=False)
        prompt = torch.randn(40, cfg.taps * cfg.hidden, generator=g)
        steps = [(int(torch.randint(0, cfg.vocab - 1, (1,), generator=g)),
                  torch.randn(int(torch.randint(1, cfg.block + 1, (1,), generator=g)), cfg.taps * cfg.hidden,
                              generator=g)) for _ in range(args.rounds)]

        def drive(d):
            d.reset(1, 256)
            d.append([prompt])
            pending = None
            for anchor, feats in steps:
                emb = embed[torch.tensor([anchor] + [cfg.mask_token_id] * (cfg.block - 1))]
                d.propose([anchor], [pending], embeds=emb)
                pending = feats

        ref = reference(cfg, weights, shards, shard, dtype)
        ref_log = record(ref)
        in_thread(lambda: drive(ref))
        ring = Ring(args.world)
        ranks = tp_ranks(cfg, weights, shards, shard, dtype, ring)
        logs = [record(d) for d in ranks]
        run_threads(ring, ranks, lambda r, d: drive(d))
        rec = dict(part="random", dtype=str(dtype), fp8=bool(ranks[0].fp8), **compare(ref_log, logs))
        print("TPMLP " + json.dumps(rec), flush=True)
        res.append(rec)
    return res


def part_real(args):
    import dflash_accept_cpu as acc

    from sglang_spyre_backend import dflash_spyre as ds

    t = time.time()
    data = torch.load(args.data, mmap=True)
    embed, lm_head = data["embed"], data["lm_head"]
    cfg, weights = ds.load_checkpoint(acc.DRAFT)
    reqs = data["requests"][: args.prompts]
    shards, shard = head_shards(lm_head, args.world, torch.float16, padded=True)
    print(f"loaded {time.time() - t:.0f}s; {len(reqs)} requests, head shard {tuple(shards[0].shape)}", flush=True)
    t = time.time()
    ref = reference(cfg, weights, shards, shard, torch.float16)
    ref_log = record(ref)
    ref_rounds = in_thread(lambda: [acc.run_request(q, cfg, embed, drafter=ref, max_rounds=args.rounds)[0] for q in reqs])
    t_ref = time.time() - t
    t = time.time()
    ring = Ring(args.world)
    ranks = tp_ranks(cfg, weights, shards, shard, torch.float16, ring)
    logs = [record(d) for d in ranks]
    tp_rounds = [None] * args.world

    def drive(r, d):
        tp_rounds[r] = [acc.run_request(q, cfg, embed, drafter=d, max_rounds=args.rounds)[0] for q in reqs]

    run_threads(ring, ranks, drive)
    t_tp = time.time() - t
    al = [round(sum(a + 1 for a in rr) / max(len(rr), 1), 3) for rr in ref_rounds]
    rec = dict(part="real", dtype="float16 card form", fp8=bool(ranks[0].fp8), requests=len(reqs), al_per_request=al,
               accepts_equal=all(x == ref_rounds for x in tp_rounds), secs_ref=round(t_ref), secs_tp=round(t_tp),
               **compare(ref_log, logs))
    print("TPMLP " + json.dumps(rec), flush=True)
    return [rec]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=["random", "real", "all"], default="random")
    ap.add_argument("--world", type=int, default=4)
    ap.add_argument("--rounds", type=int, default=12)
    ap.add_argument("--prompts", type=int, default=2)
    ap.add_argument("--data", default="/home/galbloch/sgl-tp/stf-data/dflash_taps.pt")
    ap.add_argument("--out", default="")
    ap.add_argument("--fp8", action="store_true", help="SPYRE_DFLASH_FP8=1 on both sides (TP_MLP vs replicated fp8)")
    args = ap.parse_args()
    if args.fp8:
        os.environ["SPYRE_DFLASH_FP8"] = "1"
    # Threads come from OMP_NUM_THREADS only. A main-thread torch.set_num_threads() made the main thread's CPU GEMMs
    # reduce differently from the rank threads' (measured: ULP drift on real weights with the call, bit-equal
    # without it), which is a harness artifact, not TP_MLP arithmetic.
    os.environ.setdefault("SPYRE_DFLASH_SPLIT_K", str(args.world))
    out = []
    if args.part in ("random", "all"):
        out += part_random(args)
    if args.part in ("real", "all"):
        out += part_real(args)
    if args.out:
        with open(args.out, "w") as f:
            json.dump(out, f, indent=1)
    ok = all(r["bit_equal"] for r in out)
    print(f"TPMLP_DONE bit_equal={ok}", flush=True)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
