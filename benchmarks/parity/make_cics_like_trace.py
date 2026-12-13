#!/usr/bin/env python3
"""Construct a cics-like agentic trace (stand-in for cics_results_2025.11.03_e2ee1b0_correct_order.jsonl,
sha256 e0efa895..., which needs Artifactory credentials we do not have).

Shape: recorded-order agentic router sessions. Every request = shared system/tool prompt (~1.8k tok)
+ the session's user task + the growing history of earlier tool calls/results in that session, so
consecutive requests share long prefixes (prefix-cache reuse like the real trace). Output lengths:
tool-call turns 24-220 tokens, final-answer turns 180-700. Prompt lengths clamp to <= 7400 tokens
so prompt+output fits max-model-len 8192. Deterministic (seed 20261213).
Usage: python make_cics_like_trace.py <tokenizer_dir> <out.jsonl> [n=100]
"""
import json, random, sys
from transformers import AutoTokenizer

tok = AutoTokenizer.from_pretrained(sys.argv[1])
out = sys.argv[2]
N = int(sys.argv[3]) if len(sys.argv) > 3 else 100
rng = random.Random(20261213)
W = ("CICS transaction region program dataset VSAM file queue TSQ TDQ abend ASRA AEY9 commarea channel "
     "container DFHCOMMAREA EXEC LINK XCTL RETURN START syncpoint rollback task terminal LU62 MRO ISC "
     "CEMT CEDA CSD group list resource definition JCL SYSOUT log message DFHAC2206 storage violation "
     "dump SVC monitor statistics interval CPU dispatcher TCB QR L8 open threadsafe DB2 thread plan "
     "package entry pool MQ bridge web service pipeline URIMAP JSON XML request response status error "
     "the a of to and for in on with by is are was be this that from as at check list find show which "
     "region applid sysid user transaction id program name file status enabled disabled closed open "
     "recover backout journal keypoint shutdown startup warm cold emergency initial").split()

def words(n_tok):
    s, ids = [], 0
    while True:
        chunk = " ".join(rng.choice(W) for _ in range(64))
        s.append(chunk)
        if len(tok(" ".join(s)).input_ids) >= n_tok:
            break
    text = " ".join(s)
    ids = tok(text).input_ids[:n_tok]
    return tok.decode(ids)

SYSTEM = ("You are a CICS operations agent. Tools: inquire_transaction, inquire_program, inquire_file, "
          "set_file, read_log, get_dump_summary, get_statistics, run_cemt. Answer with one JSON tool call "
          "per turn or a final answer.\n" + words(1800))
recs = []
sess = 0
while len(recs) < N:
    sess += 1
    user = f"\n[session {sess}] USER TASK: " + words(rng.randint(40, 400))
    hist = ""
    turns = rng.randint(2, 7)
    for t in range(turns):
        final = t == turns - 1
        # Like the real traces, prompts carry their chat template already (the harness passes
        # --skip-chat-template). Fixed date so the text is reproducible.
        prompt = tok.apply_chat_template([{"role": "user", "content": SYSTEM + user + hist}],
                                         add_generation_prompt=True, tokenize=False,
                                         date_string="December 13, 2026")
        n_in = len(tok(prompt).input_ids)
        if n_in > 7400:
            break
        o = rng.randint(180, 700) if final else rng.randint(24, 220)
        recs.append({"prompt": prompt, "output_tokens": o, "session": sess, "turn": t, "prompt_tokens": n_in})
        if len(recs) >= N:
            break
        hist += f"\nASSISTANT TOOL CALL {t}: " + words(rng.randint(24, 120)) + \
                f"\nTOOL RESULT {t}: " + words(rng.randint(150, 1400))
with open(out, "w") as f:
    for r in recs:
        f.write(json.dumps(r) + "\n")
ins = [r["prompt_tokens"] for r in recs]; outs = [r["output_tokens"] for r in recs]
print(f"n={len(recs)} sessions={sess} in mean={sum(ins)/len(ins):.0f} min={min(ins)} max={max(ins)} "
      f"out mean={sum(outs)/len(outs):.0f} min={min(outs)} max={max(outs)}")
