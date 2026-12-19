"""Shared-prefix image workload against a running SGLang server: exactness + TTFT, radix ON vs OFF.

Requests share a long system prompt and an image; each image gets several questions, and the first
question of every image is repeated at the end (identical request). Phases:

- ``e2e``: the 4 tests/sglang_vision_e2e.py prompts via /generate (raw chat-templated text, greedy,
  2 reps): the regression check against earlier radix-off runs; with radix on, rep 1 repeats rep 0.
- ``seq``: the shared-prefix set one request at a time (deterministic batches) -> exactness.
- ``conc``: the same set at --concurrency (twice; the first pass warms the shapes), cache flushed
  before each pass -> TTFT p50/p99, wall time, throughput.

Every request is greedy, streamed, with top-2 logprobs, so a divergence between two runs can be
classified with the near-tie rule (compare.py). The cached-token count per request comes from
usage.prompt_tokens_details (server flag --enable-cache-report).

usage: radix_mm_client.py --url http://127.0.0.1:PORT --model M --images a.jpg b.jpg ... --out res.json
"""

import argparse
import base64
import json
import os
import statistics
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import requests

SYSTEM = " ".join(
    [
        "You are a careful visual assistant that answers questions about photographs for a museum archive.",
        "Follow every rule below for each answer.",
    ]
    + [
        f"Rule {i + 1}: {r}"
        for i, r in enumerate(
            [
                "Look at the whole photograph before answering and mention only what is visible.",
                "Never guess the identity of a person, a brand or a place that is not written in the image.",
                "Use plain English, short sentences and no lists unless the question asks for one.",
                "When counting objects, count each object once and say if some are partly hidden.",
                "Name colors with common words such as red, dark blue or light gray.",
                "If the question cannot be answered from the image, say so in one sentence.",
                "Describe the setting first when the question is about a location.",
                "Do not describe the camera, the file or the resolution of the photograph.",
                "Keep every answer under forty words unless the question asks for more detail.",
                "Prefer concrete nouns over vague words like thing or stuff.",
                "Mention animals before inanimate objects when both are present.",
                "Use the present tense for what the image shows.",
                "Do not add greetings, apologies or follow-up offers.",
                "Treat reflections and pictures inside the picture as separate from the main scene.",
                "When the lighting matters, say whether the scene is indoors or outdoors.",
                "Avoid speculation about what happened before or after the photograph was taken.",
                "If text appears in the image, quote it exactly and only if it is legible.",
                "Write numbers as digits.",
                "Answer the question that was asked, not a different one.",
                "End every answer with a period.",
            ]
            * 2
        )
    ]
)
QUESTIONS_ALT = [  # Ministral-3 answers the short questions below with an immediate EOS; these all yield text
    "Describe the image in one sentence.",
    "Describe the main subject of the image in one sentence.",
    "Describe the colors in the image in one sentence.",
    "Describe the background of the image in one sentence.",
]
QUESTIONS = [
    "Describe the image in one sentence.",
    "How many people or animals are visible? Answer briefly.",
    "What is the dominant color in the image?",
    "Where could this photo have been taken?",
]


def _data_uri(path):
    with open(path, "rb") as f:
        return "data:image/jpeg;base64," + base64.b64encode(f.read()).decode()


def build_requests(images):
    reqs = []
    for qi, q in enumerate(QUESTIONS):  # question-major: each wave of --concurrency has distinct images
        for img in images:
            reqs.append(dict(id=f"{os.path.basename(img)}|q{qi}", image=img, question=q))
    for img in images:  # identical repeats
        reqs.append(dict(id=f"{os.path.basename(img)}|q0|repeat", image=img, question=QUESTIONS[0]))
    return reqs


def chat_one(url, model, req, max_tokens, uris):
    body = dict(
        model=model, max_tokens=max_tokens, temperature=0.0, stream=True, logprobs=True, top_logprobs=2,
        stream_options={"include_usage": True},
        messages=[
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": uris[req["image"]]}},
                {"type": "text", "text": req["question"]},
            ]},
        ],
    )
    t0 = time.perf_counter()
    ttft, toks, text, usage, finish, t_end_ev = None, [], [], None, None, None
    with requests.post(f"{url}/v1/chat/completions", json=body, stream=True, timeout=3600) as r:
        r.raise_for_status()
        for line in r.iter_lines():
            if not line or not line.startswith(b"data:"):
                continue
            data = line[5:].strip()
            if data == b"[DONE]":
                break
            ev = json.loads(data)
            if ev.get("usage"):
                usage = ev["usage"]
            for ch in ev.get("choices") or []:
                if ch.get("finish_reason"):
                    finish, t_end_ev = ch["finish_reason"], time.perf_counter() - t0
                delta = (ch.get("delta") or {}).get("content")
                lp = (ch.get("logprobs") or {}).get("content") or []
                if (delta or lp) and ttft is None:
                    ttft = time.perf_counter() - t0
                if delta:
                    text.append(delta)
                for t in lp:
                    toks.append(dict(token=t["token"], logprob=t["logprob"],
                                     top=[(x["token"], x["logprob"]) for x in t.get("top_logprobs") or []]))
    dt = time.perf_counter() - t0
    if ttft is None:  # no streamed token (first token was EOS): the first token arrived with the finish event
        ttft = t_end_ev if t_end_ev is not None else dt
    details = (usage or {}).get("prompt_tokens_details") or {}
    return dict(id=req["id"], text="".join(text), tokens=toks, ttft=ttft, e2e=dt,
                prompt_tokens=(usage or {}).get("prompt_tokens"), completion_tokens=(usage or {}).get("completion_tokens"),
                cached_tokens=details.get("cached_tokens"), finish_reason=finish)


def generate_one(url, prompt, img, max_new):
    body = dict(text=prompt, image_data=[_data_uri(img)], return_logprob=True, top_logprobs_num=2,
                sampling_params={"max_new_tokens": max_new, "temperature": 0.0})
    t0 = time.perf_counter()
    r = requests.post(f"{url}/generate", json=body, timeout=3600)
    r.raise_for_status()
    out = r.json()
    meta = out["meta_info"]
    return dict(image=os.path.basename(img), text=out["text"], seconds=time.perf_counter() - t0,
                ids=[t[1] for t in meta["output_token_logprobs"]],
                lps=[t[0] for t in meta["output_token_logprobs"]],
                top=[[(int(x[1]), x[0]) for x in s] for s in meta["output_top_logprobs"]],
                prompt_tokens=meta.get("prompt_tokens"), cached_tokens=meta.get("cached_tokens"))


def flush(url):
    for _ in range(60):
        r = requests.post(f"{url}/flush_cache", timeout=60)
        if r.status_code == 200:
            return
        time.sleep(2)
    raise RuntimeError("flush_cache refused")


def pct(xs, p):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, max(0, round(p / 100 * len(xs) + 0.5) - 1))]


def summarize(rows, wall):
    ttft = [r["ttft"] * 1000 for r in rows]
    out_toks = sum(r["completion_tokens"] or len(r["tokens"]) for r in rows)
    in_toks = sum(r["prompt_tokens"] or 0 for r in rows)
    cached = sum(r["cached_tokens"] or 0 for r in rows)
    return dict(n=len(rows), wall_s=wall, ttft_ms_p50=statistics.median(ttft), ttft_ms_p99=pct(ttft, 99),
                ttft_ms_mean=statistics.mean(ttft), out_tok_s=out_toks / wall, total_tok_s=(in_toks + out_toks) / wall,
                req_s=len(rows) / wall, prompt_tokens=in_toks, cached_tokens=cached,
                hit_rate=cached / in_toks if in_toks else None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--images", nargs="+", required=True)
    ap.add_argument("--ref-dir", default=None, help="HF reference dir with <img>.causal.json prompts (phase e2e)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--phases", default="e2e,seq,conc")
    ap.add_argument("--max-tokens", type=int, default=48)
    ap.add_argument("--concurrency", type=int, default=4)
    ap.add_argument("--questions", choices=["default", "alt"], default=os.environ.get("RADIX_QUESTIONS", "default"))
    a = ap.parse_args()
    if a.questions == "alt":
        QUESTIONS[:] = QUESTIONS_ALT
    uris = {img: _data_uri(img) for img in a.images}
    reqs = build_requests(a.images)
    res = dict(config=vars(a), system_prompt=SYSTEM, questions=QUESTIONS)
    phases = a.phases.split(",")
    if "e2e" in phases and a.ref_dir:
        rows = []
        for rep in range(2):
            for img in a.images:
                p = os.path.join(a.ref_dir, os.path.splitext(os.path.basename(img))[0] + ".causal.json")
                if not os.path.exists(p):
                    continue
                r = generate_one(a.url, json.load(open(p))["prompt"], img, a.max_tokens)
                r["rep"] = rep
                rows.append(r)
                print("e2e", json.dumps({k: r[k] for k in ("image", "rep", "seconds", "prompt_tokens", "cached_tokens", "text")}), flush=True)
        res["e2e"] = rows
        json.dump(res, open(a.out, "w"), indent=1)
    if "seq" in phases:
        flush(a.url)
        t0 = time.perf_counter()
        rows = []
        for req in reqs:
            r = chat_one(a.url, a.model, req, a.max_tokens, uris)
            rows.append(r)
            print("seq", json.dumps({k: r[k] for k in ("id", "ttft", "prompt_tokens", "cached_tokens", "completion_tokens", "finish_reason", "text")}), flush=True)
        res["seq"] = rows
        res["seq_summary"] = summarize(rows, time.perf_counter() - t0)
        print("seq_summary", json.dumps(res["seq_summary"]), flush=True)
        json.dump(res, open(a.out, "w"), indent=1)
    if "conc" in phases:
        for pas in ("conc_warm", "conc"):
            flush(a.url)
            lock, done = threading.Lock(), {}
            t0 = time.perf_counter()

            def run(i_req):
                i, req = i_req
                r = chat_one(a.url, a.model, req, a.max_tokens, uris)
                with lock:
                    done[i] = r

            with ThreadPoolExecutor(a.concurrency) as ex:
                list(ex.map(run, enumerate(reqs)))
            wall = time.perf_counter() - t0
            rows = [done[i] for i in range(len(reqs))]
            res[pas] = rows
            res[pas + "_summary"] = summarize(rows, wall)
            print(pas + "_summary", json.dumps(res[pas + "_summary"]), flush=True)
            json.dump(res, open(a.out, "w"), indent=1)
    json.dump(res, open(a.out, "w"), indent=1)
    print("CLIENT_DONE", flush=True)


if __name__ == "__main__":
    main()
