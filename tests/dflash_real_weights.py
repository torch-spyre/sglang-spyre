"""Card-free: the Spyre DFlash2 drafter on the REAL z-lab/Qwen3.8-27B-DFlash2 weights and real Qwen3.8-27B taps.

Two stages (run on pf2; heavy, not a pytest):

* ``--stage target``: HF ``Qwen3.8-27B`` (bf16, CPU) greedily continues each prompt by ``--gen`` tokens, then one
  forward over prompt + continuation with ``output_hidden_states`` gives every position's taps (hidden states AFTER
  target layers 5/19/33/47/61 = HF ``hidden_states[i + 1]``, as DFlash / sglang's "+1" capture) and the greedy
  ids. Saved to ``--data`` with the target's embedding and lm_head (fp32 host).
* ``--stage parity``: offline greedy speculative decoding over that fixed greedy sequence (lossless greedy verify
  accepts exactly the drafts that equal the greedy continuation, so the target need not run again):

  - sglang's own ``DFlash2DraftModel`` (eagle.9, fp32, loaded by its ``load_weights``; the same reference as
    tests/test_dflash_spyre.py) vs ``SpyreDFlash2Drafter`` fp32: candidate ids, unary logits, lattice scores and
    draft tokens every round, and the acceptance length (AL = committed tokens per round);
  - ``SpyreDFlash2Drafter`` fp16 on the host (the card dtype; the card adds DL16 on top): its own AL and its
    token agreement with fp32;
  - per drafter layer, the fp16 vs fp32 error of the block graph on the SAME (fp32-propagated) inputs: rel and
    max |err| of the MLP output and the residual stream, plus the residual's max |value| (fp16 overflow margin).

Card safety: ``torch_spyre._C.start_runtime`` raises; nothing asks for ``device="spyre"``.
"""

import sglang.srt.utils.common  # noqa: F401  isort: skip

import argparse
import json
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

_ts_c = vars(sys.modules["torch_spyre"]).get("_C") if "torch_spyre" in sys.modules else None
if _ts_c is not None:
    def _refuse(*a, **k):
        raise RuntimeError("card-free script tried to open a Spyre card")

    _ts_c.start_runtime = _refuse

HUB = "/home/galbloch/hub"
TARGET = f"{HUB}/models--Qwen--Qwen3.8-27B/snapshots/37561816e66b5b9153b1b64c10968c18c1e6f4a0"
DRAFT = f"{HUB}/models--z-lab--Qwen3.8-27B-DFlash2/snapshots/50307d4c4cde6860d4eee73e2547cd786fe8e8a4"
PROMPTS = [
    "The following is a multiple choice question about high school physics.\n\nA ball is thrown vertically upward "
    "with a speed of 20 m/s. Neglecting air resistance, how long does it take to reach its highest point?\n"
    "A. 1 s\nB. 2 s\nC. 3 s\nD. 4 s\nAnswer: Let's think step by step.",
    "def fibonacci(n):\n    \"\"\"Return the n-th Fibonacci number using an iterative loop.\"\"\"\n",
    "Explain in three sentences why the sky is blue.",
]


def stage_target(args):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from sglang_spyre_backend import dflash_spyre as ds

    with open(os.path.join(DRAFT, "config.json")) as f:
        cfg = ds.DFlash2Config.from_hf(json.load(f))
    tok = AutoTokenizer.from_pretrained(TARGET)
    t = time.time()
    model = AutoModelForCausalLM.from_pretrained(TARGET, dtype=torch.bfloat16).eval()
    print(f"target loaded {time.time() - t:.0f}s {type(model).__name__}", flush=True)
    out = {"taps_layers": list(cfg.target_layer_ids), "requests": []}
    for p in PROMPTS[: args.prompts]:
        msgs = [{"role": "user", "content": p}]
        try:
            text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        except Exception:  # noqa: BLE001
            text = p
        ids = tok(text, return_tensors="pt").input_ids
        t = time.time()
        with torch.no_grad():
            gen = model.generate(ids, max_new_tokens=args.gen, do_sample=False)
            fwd = model(gen, output_hidden_states=True)
        hs = fwd.hidden_states
        taps = torch.cat([hs[i + 1][0] for i in cfg.target_layer_ids], dim=-1).float()  # [L, 5H]
        print(f"prompt {len(out['requests'])}: {ids.shape[1]} + {gen.shape[1] - ids.shape[1]} tokens, "
              f"{time.time() - t:.0f}s; text: {tok.decode(gen[0, ids.shape[1]:])[:120]!r}", flush=True)
        out["requests"].append(dict(ids=gen[0].clone(), prompt_len=int(ids.shape[1]), taps=taps.half()))
    out["embed"] = model.get_input_embeddings().weight.detach().float().clone()
    out["lm_head"] = model.get_output_embeddings().weight.detach().float().clone()
    torch.save(out, args.data)
    print(f"saved {args.data}", flush=True)


def _spec_rounds(propose, req, block, max_rounds):
    """Greedy speculative decoding over the fixed greedy sequence ``req``; ``propose(anchor, new, n)`` -> tokens."""
    ids, P, taps = req["ids"], req["prompt_len"], req["taps"].float()
    n = P  # committed context rows; ids[n] is the anchor (the target's bonus token at the prompt end)
    new, rounds, log = None, 0, []
    while n + block < ids.shape[0] and rounds < max_rounds:
        anchor = int(ids[n])
        tokens = propose(anchor, new, n)
        want = ids[n + 1 : n + block]
        match = (tokens == want).int()
        accept = int(match.cumprod(0).sum())
        commit = accept + 1  # the anchor + accepted drafts; the bonus is ids[n + commit]
        log.append(dict(tokens=tokens.clone(), accept=accept))
        new = taps[n : n + commit]
        n += commit
        rounds += 1
    return log


def stage_parity(args):
    from test_dflash_spyre import Reference  # the eagle.9 reference harness (sglang_rank, stub attention)

    from sglang_spyre_backend import dflash_spyre as ds

    data = torch.load(args.data)
    with open(os.path.join(DRAFT, "config.json")) as f:
        hf_cfg = json.load(f)
    from transformers import Qwen3Config

    t = time.time()
    cfg, weights = ds.load_checkpoint(DRAFT)
    print(f"draft weights {time.time() - t:.0f}s", flush=True)
    embed, lm_head = data["embed"], data["lm_head"]
    block = cfg.block
    res = {"block": block, "requests": []}

    # sglang reference (fp32), built from the published config + checkpoint tensors.
    qcfg = Qwen3Config(**{k: v for k, v in hf_cfg.items() if k not in ("dflash_config", "architectures")})
    for k in ("dflash_config", "architectures", "is_causal", "num_target_layers"):
        setattr(qcfg, k, hf_cfg[k])
    from safetensors.torch import load_file

    sd = {k: v.float() for k, v in load_file(os.path.join(DRAFT, "model.safetensors")).items()}
    t = time.time()
    ref = Reference(qcfg, sd, embed, lm_head, block)
    del sd
    print(f"reference built {time.time() - t:.0f}s", flush=True)

    def drafter(dtype):
        return ds.SpyreDFlash2Drafter(cfg, weights, embed=embed, lm_head=lm_head.to(dtype), dtype=dtype, block=block)

    d32, d16 = drafter(torch.float32), drafter(torch.float16)
    for r_i, req in enumerate(data["requests"][: args.prompts]):
        P = req["prompt_len"]
        taps = req["taps"].float()
        cap = req["ids"].shape[0] + 4 * block
        ref.ctx = {}
        ref.append(0, taps[:P], torch.arange(P))
        for d in (d32, d16):
            d.reset(1, cap)
            d.append([taps[:P]])
        rec = dict(prompt_len=P, ref=[], mine=[])
        ref_state = {"n": P}

        def prop_ref(anchor, new, n):
            if new is not None:
                ref.append(0, new, torch.arange(n - new.shape[0], n))
            out = ref.propose(0, anchor, n)
            rec["ref"].append(out)
            return out["tokens"]

        def prop32(anchor, new, n):
            tok = d32.propose([anchor], [new])[0]
            rec["mine"].append({k: v[0].clone() for k, v in d32.last.items()})
            return tok

        def prop16(anchor, new, n):
            return d16.propose([anchor], [new])[0]

        t = time.time()
        log_ref = _spec_rounds(prop_ref, req, block, args.rounds)
        log32 = _spec_rounds(prop32, req, block, args.rounds)
        log16 = _spec_rounds(prop16, req, block, args.rounds)
        ids_eq = all(torch.equal(m["ids"], r["ids"]) for m, r in zip(rec["mine"], rec["ref"]))
        tok_eq = all(torch.equal(a["tokens"], b["tokens"]) for a, b in zip(log32, log_ref))
        unary = max(float((m["unary"] - r["unary"]).abs().max()) for m, r in zip(rec["mine"], rec["ref"]))
        scores = max(float((m["scores"] - r["scores"].float()).abs().max()) for m, r in zip(rec["mine"], rec["ref"]))
        al = lambda log: sum(x["accept"] + 1 for x in log) / max(len(log), 1)  # noqa: E731
        n16 = min(len(log16), len(log32))
        agree16 = sum(int((a["tokens"] == b["tokens"]).sum()) for a, b in zip(log16[:n16], log32[:n16]))
        out = dict(prompt_len=P, rounds=len(log_ref), ids_equal=ids_eq, tokens_equal=tok_eq,
                   rounds_equal=len(log32) == len(log_ref), unary_max_abs=unary, scores_max_abs=scores,
                   al_ref=round(al(log_ref), 3), al_fp32=round(al(log32), 3), al_fp16=round(al(log16), 3),
                   fp16_token_agree_first_rounds=f"{agree16}/{n16 * (block - 1)}", seconds=round(time.time() - t))
        print("REQUEST " + json.dumps(out), flush=True)
        res["requests"].append(out)

    # Per-layer fp16 vs fp32 on the same inputs (first request, first draft after the prompt).
    req = data["requests"][0]
    P, taps = req["prompt_len"], req["taps"].float()
    layers = []
    for d in (d32, d16):
        d.reset(1, req["ids"].shape[0] + 4 * block)
        d.append([taps[:P]])
    B = block
    with torch.no_grad():
        n = P
        feats, pos = d32._write([None], B)
        d16._write([None], B)
        emb = d32.mask_row.expand(1, B, -1).clone()
        emb[:, 0] = embed[int(req["ids"][P])]
        h32, res32, ctx32 = emb.reshape(1, B, -1), None, None
        rot = (n + torch.arange(B))
        for i in range(cfg.layers):
            args32 = (d32, h32, res32, ctx32)
            outs = {}
            for d, dt in ((d32, torch.float32), (d16, torch.float16)):
                S = d.res_scale  # the residual stream (h, res, m) is carried divided by S
                cv = (lambda t, s=1.0: None if t is None else (t / s).to(dt))
                split = d._split(feats)
                o = d._fn("block", i)(cv(h32, S), cv(res32, S), split, cv(ctx32), d._rot(pos.reshape(-1)), d._rot(rot),
                                      d._mask(), d.keys[i], d.values[i],
                                      torch.arange(d._last_start, d._last_start + B), d.block_index, d._shifts,
                                      d.expand)
                last = i == cfg.layers - 1
                outs[dt] = tuple(t.float() * (S if (not last and j < 2) else 1.0) for j, t in enumerate(o))
                if dt == torch.float16:
                    fp16_max = [float(t.float().abs().max()) for t in o]
            a, b = outs[torch.float32], outs[torch.float16]
            names = ["hidden", "ctx"] if i == cfg.layers - 1 else ["m", "res", "ctx"]
            row = {"layer": i}
            for nm, x32, x16 in zip(names, a, b):
                if nm == "ctx" and i > 0:
                    continue
                err = x16.float() - x32
                row[nm] = dict(rel=float(err.norm() / x32.norm()), max_abs=float(err.abs().max()),
                               max_val=float(x32.abs().max()), fp16_stored_max=fp16_max[names.index(nm)])
            layers.append(row)
            print("LAYER " + json.dumps(row), flush=True)
            if i < cfg.layers - 1:
                h32, res32, ctx32 = a
    res["layers"] = layers
    res["pass"] = all(r["ids_equal"] and r["tokens_equal"] and r["rounds_equal"] for r in res["requests"])
    print("RESULT " + json.dumps(res), flush=True)
    with open(args.out, "w") as f:
        json.dump(res, f, indent=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["target", "parity"], required=True)
    ap.add_argument("--data", default="/home/galbloch/sgl-tp/stf-data/dflash_taps.pt")
    ap.add_argument("--out", default="/home/galbloch/sgl-tp/stf-data/dflash_real_parity.json")
    ap.add_argument("--prompts", type=int, default=3)
    ap.add_argument("--gen", type=int, default=96)
    ap.add_argument("--rounds", type=int, default=40)
    args = ap.parse_args()
    os.makedirs(os.path.dirname(args.data), exist_ok=True)
    torch.set_num_threads(int(os.environ.get("DFLASH_THREADS", "32")))
    with torch.no_grad():
        (stage_target if args.stage == "target" else stage_parity)(args)


if __name__ == "__main__":
    main()
