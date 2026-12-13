"""``SPYRE_OOR_TIMERS=<path prefix>``: wall-clock attribution of the time OUTSIDE decode rounds (speed_pusher).

Default off; with the env unset every hook is a no-op flag check. Each scheduler process (one per TP rank) appends
one JSON line per scheduler batch to ``<prefix>.rank<r>.jsonl``:

``{"ev": "batch", "rank", "mode", "t0", "t1" (time.time() around Scheduler.run_batch), "t2" (end of
process_batch_result), "ntok" (extend tokens), "bs", "acc": {...}}``

``acc`` holds the sub-phase accumulators of that batch (ms and counts), filled by the hooks in this tree:

* ``gdn_wait`` / ``gdn_host`` / ``gdn_h2d`` (+ ``gdn_n`` layer calls): the HOST GDN path of qwen3_5._gdn_core --
  the D2H of the projections (it waits for all card work queued before it), the host split + recurrence + gated
  norm, and the H2D of the core output. The card-resident path is counted as ``gdn_card`` (enqueue time).
* ``app`` (+ ``app_d2h``): the DFlash drafter's prompt-context append (and its D2H of the target taps).
* ``upl`` / ``upl_n``: DeviceGDNStates.load uploads (host state -> card), ``dl`` / ``dl_n``: to_host write-backs.

No sync is added anywhere: every number is the wall time of host code that already exists. The bench
(tests/mmlu_sglang_vs_vllm_bench_eagle4.py) writes each timed generate's wall start/end, so
latency = setup (outside the scheduler batches) + extend batches + decode batches + gaps.
"""

from __future__ import annotations

import json
import os
import time

ENV = "SPYRE_OOR_TIMERS"
ON = bool(os.environ.get(ENV))
ACC: dict = {}


def add(key: str, ms: float, n_key: str | None = None) -> None:
    ACC[key] = ACC.get(key, 0.0) + ms
    if n_key:
        ACC[n_key] = ACC.get(n_key, 0) + 1


def now() -> float:
    return time.perf_counter()


_INSTALLED = [False]


def install() -> None:
    """Wrap Scheduler.run_batch / process_batch_result (idempotent; call after sglang.srt is imported)."""
    if not ON or _INSTALLED[0]:
        return
    try:
        from sglang.srt.managers import scheduler as sched_mod
    except Exception:  # pragma: no cover - never block a run on the timers
        return
    cls = sched_mod.Scheduler
    run_orig, proc_orig = cls.run_batch, cls.process_batch_result
    state: dict = {}

    def _path(self):
        rank = getattr(self, "tp_rank", None)
        if rank is None:
            try:
                from sglang.srt.distributed import get_tensor_model_parallel_rank

                rank = get_tensor_model_parallel_rank()
            except Exception:
                rank = os.environ.get("LOCAL_RANK", f"p{os.getpid()}")
        return rank, f"{os.environ[ENV]}.rank{rank}.jsonl"

    def run_batch(self, batch, *args, **kwargs):
        ACC.clear()
        t0 = time.time()
        out = run_orig(self, batch, *args, **kwargs)
        state["cur"] = {
            "t0": t0, "t1": time.time(), "mode": str(getattr(batch.forward_mode, "name", batch.forward_mode)),
            "ntok": int(getattr(batch, "extend_num_tokens", 0) or 0), "bs": len(getattr(batch, "reqs", []) or []),
            "acc": {k: (round(v, 3) if isinstance(v, float) else v) for k, v in ACC.items()},
        }
        return out

    def process_batch_result(self, batch, result, *args, **kwargs):
        out = proc_orig(self, batch, result, *args, **kwargs)
        cur = state.pop("cur", None)
        if cur is not None:
            rank, path = _path(self)
            cur.update(ev="batch", rank=rank, pid=os.getpid(), t2=time.time())
            try:
                with open(path, "a") as f:
                    f.write(json.dumps(cur) + "\n")
            except OSError:
                pass
        return out

    cls.run_batch, cls.process_batch_result = run_batch, process_batch_result
    _INSTALLED[0] = True
