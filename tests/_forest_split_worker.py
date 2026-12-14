"""Helpers of test_dflash_forest.py's split-drafting test: a tiny random DFlash2 drafter on the host, and one
gloo rank of :func:`sglang_spyre_backend.dflash_forest.split_draft` (no sglang import; card-free)."""

import os

import torch

VOCAB, HIDDEN, BLOCK, TAPS = 1024, 64, 8, 3


def make_drafter(batch: int, seed: int = 7):
    from sglang_spyre_backend import dflash_spyre as ds

    cfg = ds.DFlash2Config(hidden=HIDDEN, heads=2, kv_heads=1, head_dim=64, inter=128, layers=2, eps=1e-6,
                           rope_theta=1e4, window=None, block=BLOCK, taps=TAPS, target_layer_ids=(0, 1, 2),
                           conv_taps=2, conv_group=16, selector_rank=16, selector_top_k=16, mask_token_id=VOCAB - 1,
                           vocab=VOCAB)
    w = ds.random_weights(cfg, seed=seed, scale=0.2)
    g = torch.Generator().manual_seed(seed + 1)
    embed = torch.randn(VOCAB, HIDDEN, generator=g)
    lm_head = torch.randn(VOCAB, HIDDEN, generator=g) * 0.5
    d = ds.SpyreDFlash2Drafter(cfg, w, embed=embed, lm_head=lm_head, dtype=torch.float32, block=BLOCK)
    return d, embed


def requests(bs: int, seed: int = 11):
    """Per request: prompt features ``[m, TAPS * H]``, two rounds of committed rows, and anchors."""
    g = torch.Generator().manual_seed(seed)
    out = []
    for b in range(bs):
        m = 9 + 5 * b
        prompt = torch.randn(m, TAPS * HIDDEN, generator=g)
        commits = [torch.randn(1 + (b + r) % BLOCK, TAPS * HIDDEN, generator=g) for r in range(2)]
        anchors = [int(torch.randint(0, VOCAB - 1, (1,), generator=g)) for _ in range(3)]
        out.append((prompt, commits, anchors))
    return out


def run_rounds(rank: int, world: int, bs: int, gather=None):
    """Three split-drafting rounds of ``bs`` requests on ``rank``; returns the trees of every round."""
    from sglang_spyre_backend import dflash_forest as F

    reqs = requests(bs)
    lo, hi = F.split_ranges(bs, world)[rank]
    d, embed = make_drafter(max(1, hi - lo))
    if hi > lo:
        d.reset(hi - lo, 256)
        d.append([reqs[b][0] for b in range(lo, hi)])
    trees = []
    for r in range(3):
        anchors = [reqs[b][2][r] for b in range(bs)]
        pending = [None if r == 0 else reqs[b][1][r - 1] for b in range(lo, hi)]
        blocks = torch.full((bs, BLOCK), VOCAB - 1, dtype=torch.long)
        blocks[:, 0] = torch.tensor(anchors)
        embeds = embed[blocks].reshape(bs * BLOCK, HIDDEN)
        tokens, parents, depth = F.split_draft(d, rank, world, anchors, pending, embeds, n=8, k_use=4,
                                               gather_float=gather, gather_int=gather)
        trees.append((tokens, parents, depth))
    return trees


def run_rounds_slots(rank: int, world: int, dead=(3, 9), gather=None):
    """Serving layout: 16 requests seated at cap = 16 / world slots per rank, then ``dead`` finish (dead slots, no
    re-seat). Three rounds of the 14 live ones through ``slot_rows``; returns the trees."""
    from sglang_spyre_backend import dflash_forest as F

    reqs = requests(16)
    cap = -(-16 // world)
    all_rids = [f"q{i}" for i in range(16)]
    slots, _, _ = F.assign_slots([[] for _ in range(world)], all_rids, cap)
    live = [i for i in range(16) if i not in dead]
    slots, changed, slot_rows = F.assign_slots(slots, [f"q{i}" for i in live], cap)
    assert not changed
    local = [None if x is None else int(x[1:]) for x in slots[rank]]
    d, embed = make_drafter(len(local))
    first = next(i for i in local if i is not None)
    d.reset(len(local), 256)
    d.append([reqs[i][0] if i is not None else reqs[first][0][:1] for i in local])
    bs = len(live)
    trees = []
    for r in range(3):
        anchors = [reqs[i][2][r] for i in live]
        pending = [None if (r == 0 or i is None) else reqs[i][1][r - 1] for i in local]
        blocks = torch.full((bs, BLOCK), VOCAB - 1, dtype=torch.long)
        blocks[:, 0] = torch.tensor(anchors)
        embeds = embed[blocks].reshape(bs * BLOCK, HIDDEN)
        tokens, parents, depth = F.split_draft(d, rank, world, anchors, pending, embeds, n=8, k_use=4,
                                               slot_rows=slot_rows, gather_float=gather, gather_int=gather)
        trees.append((tokens, parents, depth))
    return trees


def gloo_rank(rank: int, world: int, bs: int, init: str, out_dir: str):
    torch.set_num_threads(1)  # 4 ranks x 1 thread (quiet pod)
    torch.distributed.init_process_group("gloo", init_method=init, rank=rank, world_size=world)

    def gather(t):
        parts = [torch.empty_like(t) for _ in range(world)]
        torch.distributed.all_gather(parts, t.contiguous())
        return parts

    try:
        trees = run_rounds_slots(rank, world, gather=gather) if bs < 0 else run_rounds(rank, world, bs, gather)
        torch.save(trees, os.path.join(out_dir, f"rank{rank}.pt"))
    finally:
        torch.distributed.destroy_process_group()


def freeze_rank(rank: int, world: int, init: str, out_dir: str):
    """agreed_freeze over 4 gloo ranks: only rank 0 sees the flag file; every rank must answer True, and False
    after it is removed."""
    torch.set_num_threads(1)
    torch.distributed.init_process_group("gloo", init_method=init, rank=rank, world_size=world)
    from sglang_spyre_backend import dflash_forest as F

    try:
        flag = os.path.join(out_dir, f"flag{rank}")
        if rank == 0:
            open(flag, "w").close()
        torch.distributed.barrier()
        on = F.agreed_freeze(flag, torch.distributed.group.WORLD)
        torch.distributed.barrier()
        if rank == 0:
            os.remove(flag)
        torch.distributed.barrier()
        off = F.agreed_freeze(flag, torch.distributed.group.WORLD)
        torch.save(dict(on=on, off=off), os.path.join(out_dir, f"freeze{rank}.pt"))
    finally:
        torch.distributed.destroy_process_group()
