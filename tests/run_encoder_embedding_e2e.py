"""SGLang Spyre encoder (encoder.py) embeddings / rerank scores vs stock-HF fp32 CPU references.

Embedding models: cosine of every pooled vector against ``AutoModel`` fp32 with the
checkpoint's sentence-transformers pooling (CLS / MEAN, then L2 if it has a
Normalize module). Cross-encoders (``*ForSequenceClassification``): the score of
every (query, document) pair against ``AutoModelForSequenceClassification`` fp32.

``SGLANG_SPYRE_HOST_BODY=1`` runs the same plan on the host (card-free proof);
otherwise the body runs on Spyre. Run one engine per process.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

TEXTS = [
    "IBM develops computing systems.",
    "A short sentence about the weather.",
    "What is the capital of France? Paris is the capital and largest city of France.",
    "This paragraph discusses software, hardware, and language models. " * 7,
    "The quick brown fox jumps over the lazy dog near the river bank on a sunny afternoon.",
    "Embeddings map text to vectors so that similar meanings land close together. " * 3,
    "Short.",
    "Accelerators such as the Spyre card run matrix multiplications in fp16 with 64-element sticks. " * 12,
]
QUERY = "Which city is the capital of France?"


def st_pooling(model_path: str):
    from transformers.utils.hub import cached_file

    def read(name):
        try:
            p = cached_file(model_path, name, _raise_exceptions_for_missing_entries=False)
        except Exception:
            return None
        return json.loads(Path(p).read_text()) if p else None

    modules = read("modules.json") or []
    pool = next((m for m in modules if m.get("type", "").endswith(".Pooling")), None)
    meta = read(f"{pool['path']}/config.json") if pool else {}
    mode = "MEAN" if (meta or {}).get("pooling_mode_mean_tokens") else "CLS"
    normalize = any(m.get("type", "").endswith(".Normalize") for m in modules) if modules else True
    return mode, normalize


def _vfio_devices() -> dict[int, int]:
    """``{pid: vfio-device fd count}`` over this process's descendants."""
    children, todo = set(), [os.getpid()]
    while todo:
        pid = todo.pop()
        try:
            with open(f"/proc/{pid}/task/{pid}/children") as f:
                kids = [int(k) for k in f.read().split()]
        except OSError:
            continue
        children.update(kids)
        todo += kids
    out = {}
    for pid in children | {os.getpid()}:
        try:
            n = sum("vfio-device" in os.readlink(f"/proc/{pid}/fd/{fd}") for fd in os.listdir(f"/proc/{pid}/fd"))
        except OSError:
            continue
        if n:
            out[pid] = n
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--context-length", type=int, default=None)
    ap.add_argument("--max-running-requests", type=int, default=None)
    ap.add_argument("--prefix", default="", help="text prefix, e.g. 'query: ' for e5")
    args = ap.parse_args()

    import torch
    import torch.nn.functional as F
    from transformers import AutoConfig, AutoModel, AutoModelForSequenceClassification, AutoTokenizer

    cfg = AutoConfig.from_pretrained(args.model)
    cross = any("SequenceClassification" in a for a in (cfg.architectures or []))
    tok = AutoTokenizer.from_pretrained(args.model)
    texts = [args.prefix + t for t in TEXTS]
    report = {"model": args.model, "cross_encoder": cross, "host_body": os.environ.get("SGLANG_SPYRE_HOST_BODY") == "1"}
    with torch.inference_mode():
        if cross:
            ref_model = AutoModelForSequenceClassification.from_pretrained(args.model, dtype=torch.float32).eval()
            refs = []
            for t in texts:
                enc = tok(QUERY, t, return_tensors="pt", truncation=True, max_length=512)
                refs.append(ref_model(**enc).logits[0, 0].item())
            reference = torch.tensor(refs)
        else:
            mode, normalize = st_pooling(args.model)
            report.update(pooling=mode, normalize=normalize)
            ref_model = AutoModel.from_pretrained(args.model, dtype=torch.float32).eval()
            refs = []
            for t in texts:
                enc = tok(t, return_tensors="pt", truncation=True, max_length=512)
                hidden = ref_model(**enc).last_hidden_state[0]
                v = hidden[0] if mode == "CLS" else hidden.mean(0)
                refs.append(F.normalize(v, dim=-1) if normalize else v)
            reference = torch.stack(refs)
    report["token_lens"] = [len(tok(t)["input_ids"]) for t in texts]
    del ref_model

    import sglang as sgl

    settings = dict(
        model_path=args.model, is_embedding=True, device="cpu", dtype="float16",
        disable_cuda_graph=True, log_level="info",
        # Bounded host RAM on the shared pods (an unbounded KV pool OOM-killed pf).
        max_total_tokens=8192,
    )
    if args.context_length:
        settings["context_length"] = args.context_length
    if args.max_running_requests:
        settings["max_running_requests"] = args.max_running_requests
    report["settings"] = settings
    t0 = time.time()
    engine = sgl.Engine(**settings)
    report["startup_s"] = round(time.time() - t0, 1)
    report["vfio_devices"] = _vfio_devices()
    if not report["host_body"] or report["vfio_devices"]:
        # Multi-tenant pods: the engine must hold exactly the one card SPYRE_DEVICES pins.
        assert sum(report["vfio_devices"].values()) == 1 and os.environ.get("SPYRE_DEVICES"), report["vfio_devices"]
    try:
        if cross:
            def score(batch):
                out = engine.rerank([[QUERY, t] for t in batch]) if hasattr(engine, "rerank") else None
                if out is None:
                    raise RuntimeError("engine has no rerank()")
                vals = [o["embedding"] if isinstance(o, dict) else o for o in out]
                return torch.tensor([v[0] if isinstance(v, list) else v for v in vals], dtype=torch.float32)

            first = score(texts)
            single = torch.cat([score([t]) for t in texts])
            # Upstream gate (tests/e2e/test_encoder_models.py): sigmoid scores within 0.03 and the same order.
            sig, ref_sig = torch.sigmoid(first), torch.sigmoid(reference)
            report.update(
                reference_logits=reference.tolist(), logits=first.tolist(),
                max_abs_logit_err=float((first - reference).abs().max()),
                max_abs_score_err=float((sig - ref_sig).abs().max()),
                same_order=bool(torch.equal(sig.argsort(), ref_sig.argsort())),
                batch_single_max_abs=float((first - single).abs().max()),
            )
            report["passed"] = bool(report["max_abs_score_err"] < 0.03 and report["same_order"])
        else:
            def encode(batch):
                out = engine.encode(batch)
                if isinstance(out, dict):
                    out = [out]
                return torch.tensor([o["embedding"] for o in out], dtype=torch.float32)

            t1 = time.time()
            first = encode(texts)
            report["first_encode_s"] = round(time.time() - t1, 2)
            repeated = encode(texts)
            reordered = encode(list(reversed(texts))).flip(0)
            single = torch.cat([encode(t) for t in texts])
            cos = F.cosine_similarity(first, reference)
            cons = [F.cosine_similarity(first, v).min().item() for v in (repeated, reordered, single)]
            report.update(
                shape=list(first.shape), reference_cosine=[round(c, 6) for c in cos.tolist()],
                min_cosine=float(cos.min()), consistency_cosine=cons,
                norms=[round(n, 5) for n in first.norm(dim=-1).tolist()],
            )
            report["passed"] = bool(cos.min() > 0.999 and min(cons) > 0.9999 and torch.isfinite(first).all())
    finally:
        engine.shutdown()
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
