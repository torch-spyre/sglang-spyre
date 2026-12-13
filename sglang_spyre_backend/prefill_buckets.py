"""SPYRE_PREFILL_BUCKETS: static prefill token buckets (no device or sglang imports, so card-free tests import it)."""

PREFILL_BUCKETS_ENV = "SPYRE_PREFILL_BUCKETS"
_DEFAULT_PREFILL_BUCKETS = (64, 128, 256)


def prefill_buckets(limit: int) -> list[int]:
    """``SPYRE_PREFILL_BUCKETS``: extra static token buckets below the prefill bucket, for the body forward and the
    attention query axis (default off: a prompt chunk pads to ``min(chunked_prefill_size, 512)`` rows).

    "1" means 64,128,256; otherwise a comma list. Only buckets in ``(1, limit)`` are kept, each a multiple of 8
    (the projections' row block, ``custom_ops.linear._PAD_ROWS``). Compile time is not counted, so every bucket is a
    static graph, pre-warmed by the bench (``--prewarm-prefill``) and by the attention recorder."""
    import os

    raw = os.environ.get(PREFILL_BUCKETS_ENV, "").strip()
    if raw in ("", "0"):
        return []
    vals = _DEFAULT_PREFILL_BUCKETS if raw == "1" else tuple(int(v) for v in raw.split(",") if v.strip())
    bad = [v for v in vals if v % 8]
    if bad:
        raise ValueError(f"{PREFILL_BUCKETS_ENV}: buckets must be multiples of 8, got {bad}")
    return sorted({v for v in vals if 1 < v < limit})
