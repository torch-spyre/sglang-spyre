"""Card-free: the adaptive-tree adapter on REAL DFlash2 lattices (z-lab/Qwen3.8-27B-DFlash2 weights, real Qwen3.8 taps,
``/home/galbloch/sgl-tp/stf-data/dflash_taps.pt``). Per prompt, two greedy speculative runs over the fixed target
continuation: the drafter's chain (greedy walk, today) and the adaptive 16-node tree (``stf_dflash_tree``). Every
round's adapter tree is checked against the host best-first reference. Prints AL (committed tokens per round) for both.
usage: python tests/stf_dflash_tree_real.py [--prompts 3] [--n 16] [--k 4]"""
import argparse
import json
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sglang_spyre_backend import dflash_spyre as ds  # noqa: E402
from sglang_spyre_backend import stf_dflash_tree as T  # noqa: E402
from dflash_real_weights import DRAFT  # noqa: E402


def run(d, req, block, mode, n, k, stats):
    ids, P, taps = req["ids"], req["prompt_len"], req["taps"].float()
    d.reset(1, ids.shape[0] + 4 * block)
    d.append([taps[:P]])
    pos, new, rounds, committed = P, None, 0, 0
    while pos + block < ids.shape[0]:
        anchor = int(ids[pos])
        chain = d.propose([anchor], [new])[0]
        want = ids[pos + 1 : pos + block]
        if mode == "chain":
            acc = int((chain == want).int().cumprod(0).sum())
        else:
            L = d.last
            tr = T.build_tree(L["ids"], L["scores"], [anchor], n=n, k_use=k)
            ref = T.host_reference(L["ids"], L["scores"], [anchor], n=n, k_use=k)[0]
            got = [(tr.parents[0][i], int(tr.depth[0, i]), int(tr.cand[0, i]), float(tr.score[0, i]),
                    int(tr.tokens[0, i])) for i in range(n)]
            stats["rounds"] += 1
            stats["exact"] += got == ref
            acc = T.accepted(tr, 0, want.tolist())
        new = taps[pos : pos + acc + 1]
        pos += acc + 1
        rounds += 1
        committed += acc + 1
    return committed / max(rounds, 1), rounds


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="/home/galbloch/sgl-tp/stf-data/dflash_taps.pt")
    ap.add_argument("--prompts", type=int, default=3)
    ap.add_argument("--n", type=int, default=16)
    ap.add_argument("--k", type=int, default=4)
    a = ap.parse_args()
    t = time.time()
    data = torch.load(a.data)
    cfg, weights = ds.load_checkpoint(DRAFT)
    d = ds.SpyreDFlash2Drafter(cfg, weights, embed=data["embed"], lm_head=data["lm_head"], dtype=torch.float32,
                               block=cfg.block)
    print(f"loaded {time.time() - t:.0f}s", flush=True)
    out = {"n": a.n, "k": a.k, "requests": []}
    stats = {"rounds": 0, "exact": 0}
    for r, req in enumerate(data["requests"][: a.prompts]):
        al_c, rc = run(d, req, cfg.block, "chain", a.n, a.k, stats)
        al_t, rt = run(d, req, cfg.block, "tree", a.n, a.k, stats)
        row = dict(prompt=r, chain_AL=round(al_c, 3), chain_rounds=rc, tree_AL=round(al_t, 3), tree_rounds=rt)
        print("REQUEST " + json.dumps(row), flush=True)
        out["requests"].append(row)
    out.update(adapter_rounds=stats["rounds"], adapter_exact=stats["exact"])
    print("RESULT " + json.dumps(out), flush=True)


if __name__ == "__main__":
    main()
