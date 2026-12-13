"""Card-free DFlash2 ACCEPTANCE test: real Qwen3.8-27B taps, real z-lab/Qwen3.8-27B-DFlash2 weights, the serving glue.

Earlier CPU tests planted drafts (oracle) or compared the drafter to sglang's; none measured how often the drafts
equal the target's own greedy tokens through ``SpyreDFlashWorker``'s code. This one does, teacher-forced:

* the target side is recorded (``tests/dflash_real_weights.py --stage target``: HF bf16 greedy continuation, the taps
  after layers 5/19/33/47/61 of every position, the embedding and lm_head);
* each round runs the WORKER's own ``_DraftRunner.forward`` -> ``_propose`` (block embeddings = the target table's
  rows of ``[bonus, mask * 7]``, as upstream's ``embed_module(block_ids)``), then sglang's greedy accept against the
  recorded continuation (``correct_drafts_and_bonus``), then the worker's
  ``_append_target_hidden_to_draft_kv_by_loc`` with the verify rows' taps and ``commit_lens`` (prefill: the prompt
  rows with ``extend_lens``);
* ``--mode host``: the worker's ``_build_drafter`` on a host target (fp32 drafter, host head);
  ``--mode card``: the card form on the host: fp16, residual scale 16, the head as TP4 DeviceLMHead-style padded
  ``[H, 63488]`` shards (``SpyreLMHeadMethod.build_weight_t``) with the ranks' top-k merged by the drafter's own
  ``all_gather`` path (the other 3 ranks emulated on the same hidden rows);
* ``--ablate``: the bisect knobs (one at a time, host fp32): taps one row late, block positions +1, anchor = the
  previous token, mask row zeroed, verify rows misaligned by one.

Prints per-position match rate (draft position i vs the target token at i, i = 1..7), mean committed tokens per round
(AL) and accepted-length histogram. Card safety: nothing asks for ``device="spyre"``.
"""

import sglang.srt.utils.common  # noqa: F401  isort: skip

import argparse
import copy
import json
import os
import sys
import time
from types import SimpleNamespace
from unittest.mock import patch

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

_ts_c = vars(sys.modules["torch_spyre"]).get("_C") if "torch_spyre" in sys.modules else None
if _ts_c is not None:
    def _refuse(*a, **k):
        raise RuntimeError("card-free script tried to open a Spyre card")

    _ts_c.start_runtime = _refuse

DRAFT = "/home/galbloch/hub/models--z-lab--Qwen3.8-27B-DFlash2/snapshots/50307d4c4cde6860d4eee73e2547cd786fe8e8a4"
DATA = "/home/galbloch/sgl-tp/stf-data/dflash_taps.pt"


def make_worker(cfg, weights, lm_head, ctx_len):
    """A ``SpyreDFlashWorker`` (the real class) with only the attributes its draft side reads; TP1 host target."""
    import sglang.srt.runtime_context as rc

    par = SimpleNamespace(tp_rank=0, tp_size=1, attn_dp_enabled=False)
    with patch.object(rc, "get_parallel", lambda: par):
        from sglang_spyre_backend import dflash_worker

        cls = dflash_worker.spyre_dflash_worker_cls()
    w = object.__new__(cls)
    lm = SimpleNamespace(weight=lm_head, shard_indices=None, org_vocab_size=lm_head.shape[0])
    model_runner = SimpleNamespace(model=SimpleNamespace(lm_head=lm), model_config=SimpleNamespace(context_len=ctx_len))
    vars(w).update(dflash_cfg=cfg, _weights=weights, device="cpu", block_size=cfg.block, _drafter=None, _pending=None,
                   _draft_ms=None, _target_worker=SimpleNamespace(model_runner=model_runner, device="cpu"),
                   model_runner=model_runner)
    w._draft_sampler = dflash_worker._Sampler("cpu")
    w.draft_model_runner = dflash_worker._DraftRunner(w)
    return w, par


def tp4_card_drafter(cfg, weights, lm_head, world=4):
    """The card's TP4 drafter form on the host: fp16, res_scale 16, the [H, Vs_pad] padded head shard of rank 0,
    the ranks' top-k merged through ``all_gather`` (ranks 1..3 = shallow copies holding their own shard)."""
    import torch.nn.functional as F

    from sglang_spyre_backend import dflash_spyre as ds
    from sglang_spyre_backend.custom_ops.linear import LM_HEAD_ROW_ALIGN

    V = lm_head.shape[0]
    shard = V // world

    def shard_t(r):
        w = lm_head[r * shard : (r + 1) * shard].to(torch.float16)
        pad = (-w.shape[0]) % LM_HEAD_ROW_ALIGN
        return F.pad(w, (0, 0, 0, pad)).t().contiguous()  # build_weight_t: rows padded, then transposed

    hold = {}
    d = ds.SpyreDFlash2Drafter(cfg, weights, embed=None, lm_head=None, head_t=shard_t(0), device="cpu",
                               dtype=torch.float16, compile=False, block=cfg.block, vocab_start=0,
                               vocab_valid=shard, all_gather=lambda t: all_gather(t))
    peers = []
    for r in range(1, world):
        p = copy.copy(d)
        p.head_t, p.vocab_start, p.all_gather = shard_t(r), r * shard, None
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
    print(f"card form: fp16 res_scale {d.res_scale}, head shard {tuple(d.head_t.shape)} valid {shard} x{world}",
          flush=True)
    return d


def run_request(req, cfg, embed, *, worker=None, drafter=None, ablate=None, max_rounds=1000):
    from sglang_spyre_backend import dflash_spyre as ds

    ids, P, taps = req["ids"], req["prompt_len"], req["taps"].float()
    B, mask = cfg.block, cfg.mask_token_id
    n, rounds = P, []
    pos_hit, pos_tot = [0] * (B - 1), [0] * (B - 1)
    # prefill: the prompt's taps (extend_lens) -> the drafter's append graphs
    if worker is not None:
        worker._append_target_hidden_to_draft_kv_by_loc(target_hidden=taps[:P], cache_loc=None,
                                                       positions=torch.arange(P), extend_lens=torch.tensor([P]))
    else:
        drafter.reset(1, 4096)
        drafter.append([taps[:P]])
        pending = None
    while n + B < ids.shape[0] and len(rounds) < max_rounds:
        anchor = int(ids[n - 1]) if ablate == "anchor" else int(ids[n])
        block_ids = torch.full((1, B), mask, dtype=torch.long)
        block_ids[0, 0] = anchor
        embeds = embed[block_ids.reshape(-1)].clone()
        if ablate == "mask_zero":
            embeds[1:] = 0
        if worker is not None:
            fb = SimpleNamespace(batch_size=1, input_ids=block_ids.reshape(-1), positions=n + torch.arange(B),
                                 input_embeds=embeds)
            worker.draft_model_runner.forward(fb)
            drafts = worker._draft_sampler.out.reshape(-1)
        else:
            drafts = drafter.propose([anchor], [pending], embeds=embeds)[0]
        cand = torch.cat([torch.tensor([int(ids[n])]), drafts.to(torch.long)])[None]
        target_predict = ids[n + 1 : n + 1 + B][None]  # greedy target rows (correct up to the accept boundary)
        accept, _bonus = ds.correct_drafts_and_bonus(cand, target_predict)
        a = int(accept[0])
        for i in range(B - 1):
            pos_tot[i] += 1
            pos_hit[i] += int(int(drafts[i]) == int(ids[n + 1 + i]))
        commit = a + 1
        lo = n + (1 if ablate == "verify_shift" else 0)
        verify_taps = taps[lo : lo + B]  # the verify rows' taps: rows 0..accept are the committed tokens'
        if ablate == "taps_late":
            verify_taps = taps[n + 1 : n + 1 + B]
        if worker is not None:
            worker._append_target_hidden_to_draft_kv_by_loc(target_hidden=verify_taps, cache_loc=None,
                                                           positions=n + torch.arange(B),
                                                           commit_lens=torch.tensor([commit]))
        else:
            pending = verify_taps[:commit]
        rounds.append(a)
        n += commit
    return rounds, pos_hit, pos_tot


def summarize(name, results, B):
    rounds = [a for r in results for a in r[0]]
    hit = [sum(r[1][i] for r in results) for i in range(B - 1)]
    tot = [sum(r[2][i] for r in results) for i in range(B - 1)]
    al = sum(a + 1 for a in rounds) / max(len(rounds), 1)
    hist = [rounds.count(k) for k in range(B)]
    per_req = [round(sum(a + 1 for a in r[0]) / max(len(r[0]), 1), 3) for r in results]
    rec = dict(name=name, rounds=len(rounds), al=round(al, 3), al_per_request=per_req,
               pos_match=[round(h / max(t, 1), 3) for h, t in zip(hit, tot)], accept_hist=hist)
    print("ACCEPT " + json.dumps(rec), flush=True)
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["host", "card"], default="host")
    ap.add_argument("--ablate", default="", help="comma list: taps_late,pos_plus1,anchor,mask_zero,verify_shift")
    ap.add_argument("--prompts", type=int, default=3)
    ap.add_argument("--rounds", type=int, default=1000)
    ap.add_argument("--data", default=DATA)
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "4")))

    from sglang_spyre_backend import dflash_spyre as ds

    t = time.time()
    data = torch.load(args.data, mmap=True)
    embed, lm_head = data["embed"], data["lm_head"]
    cfg, weights = ds.load_checkpoint(DRAFT)
    reqs = data["requests"][: args.prompts]
    print(f"loaded {time.time() - t:.0f}s: vocab {tuple(lm_head.shape)}, block {cfg.block}, taps "
          f"{cfg.target_layer_ids}, mask {cfg.mask_token_id}, {len(reqs)} requests", flush=True)
    out = []
    if args.mode == "host":
        w, _par = make_worker(cfg, weights, lm_head, ctx_len=4096)
        res = []
        for req in reqs:
            res.append(run_request(req, cfg, embed, worker=w, max_rounds=args.rounds))
        d = w._drafter
        assert d.device.type == "cpu" and d.dtype == torch.float32
        assert torch.equal(d.head_t[:, : lm_head.shape[0]], lm_head.t()), "drafter head != target head"
        out.append(summarize("worker_host_fp32", res, cfg.block))
        for ab in [a for a in args.ablate.split(",") if a]:
            w2, _ = make_worker(cfg, weights, lm_head, ctx_len=4096)
            w2._build_drafter()
            if ab == "pos_plus1":
                d2, rot = w2._drafter, w2._drafter._rot
                d2._rot = lambda positions, _r=rot: _r(positions + 1)
            res = [run_request(reqs[0], cfg, embed, worker=w2, ablate=ab, max_rounds=args.rounds)]
            out.append(summarize(f"ablate_{ab}", res, cfg.block))
    else:
        d = tp4_card_drafter(cfg, weights, lm_head)
        res = [run_request(req, cfg, embed, drafter=d, max_rounds=args.rounds) for req in reqs]
        out.append(summarize("card_form_fp16_tp4_padded_head", res, cfg.block))
    if args.out:
        with open(args.out, "w") as f:
            json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
