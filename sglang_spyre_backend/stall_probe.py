# Copyright 2026 The Spyre-Inference Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

"""Per-rank stall diagnostics and a lossless GC policy for serve runs (EAT stall S5).

Every flag is off by default; off, the hooks cost one ``is None`` check.

``SPYRE_STALL_PROBE=<prefix>`` writes ``<prefix>.rank<R>.jsonl``, one JSON object per line, ``t`` = wall clock:

- ``fwd``: every ``init_forward_metadata`` of a Spyre attention backend (kind ``target`` / ``draft``, forward mode,
  token count), with what happened since the previous ``fwd``: ``dt_ms``, ``gc_ms`` and per-generation GC counts,
  ``comp`` / ``comp_ms`` (dynamo compiles), ``ug`` (dynamo ``unique_graphs`` total). One TARGET_VERIFY per round,
  so consecutive ones bracket a round.
- ``gc``: each gen-2 collection, and any gen-0/1 collection over ``SPYRE_STALL_PROBE_GC_MS`` (10 ms): ``ms``,
  ``collected``.
- ``compile``: every dynamo compile, first compiles included (``TORCH_LOGS=recompiles`` shows only recompiles,
  and must not be on in a timed run): compile id (``frame/entry``; entry 0 = first compile of that code), the
  code being compiled, ``ms``.
- ``stall``: a watchdog thread samples the forward thread's Python stack when no attention call or forward has
  happened for ``SPYRE_STALL_PROBE_WATCH_MS`` (300 ms), then every 250 ms of the same gap, at most 6 samples.
- ``gil``: the watchdog woke more than 100 ms late, so something held the GIL that long (a full GC, or C code
  that does not release it). A device wait releases the GIL and shows up as a ``stall`` sample in a torch op.

Overhead: a few us per collection (gc callback), one attribute store per attention call, a 20 Hz thread.

GC policy (lossless: collection timing never changes a computed value):

- ``SPYRE_GC_FREEZE=1``: ``gc.freeze()`` at install and at every target prefill (a new request), so the dynamo,
  FX and inductor objects of earlier requests leave the collected heap and a gen-2 pass scans only what the current
  request allocated. Cyclic garbage frozen this way is never freed; check ``collected`` of the gen-2 events.
- ``SPYRE_GC_GEN2=0``: no automatic gen-2 collections (CPython 3.12 threshold semantics); gen 0/1 still run.
"""

from __future__ import annotations

import atexit
import gc
import json
import os
import sys
import threading
import time
import traceback

ENV = "SPYRE_STALL_PROBE"
WATCH_ENV = "SPYRE_STALL_PROBE_WATCH_MS"
GC_LOG_ENV = "SPYRE_STALL_PROBE_GC_MS"
GC_FREEZE_ENV = "SPYRE_GC_FREEZE"
GC_GEN2_ENV = "SPYRE_GC_GEN2"

PROBE: "StallProbe | None" = None
_FREEZE = False
_installed = False


def _rank() -> int:
    try:
        import torch.distributed as dist

        if dist.is_available() and dist.is_initialized():
            return int(dist.get_rank())
    except Exception:
        pass
    try:
        from sglang.srt.distributed import get_tensor_model_parallel_rank

        return int(get_tensor_model_parallel_rank())
    except Exception:
        pass
    for name in ("RANK", "LOCAL_RANK"):
        if os.environ.get(name, "").isdigit():
            return int(os.environ[name])
    return os.getpid()


def _compiling_code() -> str:
    """The code object dynamo is compiling, read off the ``compile_inner`` frame (compile time only)."""
    f = sys._getframe(2)
    while f is not None:
        if f.f_code.co_name in ("compile_inner", "_compile_inner", "_compile"):
            code = f.f_locals.get("code")
            if code is not None and hasattr(code, "co_name"):
                return f"{code.co_name}@{os.path.basename(code.co_filename)}:{code.co_firstlineno}"
        f = f.f_back
    return "?"


class StallProbe:
    def __init__(self, prefix: str, rank: int, *, watch_ms: float = 300.0, gc_log_ms: float = 10.0) -> None:
        self.path = f"{prefix}.rank{rank}.jsonl"
        os.makedirs(os.path.dirname(os.path.abspath(self.path)), exist_ok=True)
        self._f = open(self.path, "a", buffering=1)
        self._lock = threading.Lock()
        self.rank = rank
        self._gc_log_s = gc_log_ms / 1e3
        # Since the previous fwd event.
        self._gc_s = 0.0
        self._gc_n = [0, 0, 0]
        self._comp = 0
        self._comp_s = 0.0
        self._last_fwd = None
        # In-flight GC / compile start (perf_counter), for the watchdog's sample annotation.
        self._gc_t0 = None
        self._c_t0 = None
        self._c_name = "?"
        self._c_id = "?"
        # Watchdog state: the last attention call / forward (perf_counter) and the thread that made it.
        self._beat = time.perf_counter()
        self._thread = None
        self._watch_s = watch_ms / 1e3
        self._stop = threading.Event()
        self.totals = {"gc_ms": 0.0, "gc2": 0, "comp": 0, "comp_ms": 0.0, "stall_samples": 0, "gil": 0}
        self._write({"ev": "start", "pid": os.getpid(), "rank": rank, "gc_threshold": gc.get_threshold(),
                     "watch_ms": watch_ms, "freeze": _FREEZE, "gen2": os.environ.get(GC_GEN2_ENV, "1")})
        gc.callbacks.append(self._on_gc)
        self._install_compile_callbacks()
        self._watcher = threading.Thread(target=self._watch, name="spyre-stall-probe", daemon=True)
        self._watcher.start()
        atexit.register(self.close)

    # -- output ------------------------------------------------------------------------------
    def _write(self, rec: dict) -> None:
        rec.setdefault("t", time.time())
        line = json.dumps(rec, separators=(",", ":"))
        with self._lock:
            if not self._f.closed:
                self._f.write(line + "\n")

    def close(self) -> None:
        self._stop.set()
        if self._on_gc in gc.callbacks:
            gc.callbacks.remove(self._on_gc)
        callbacks, self._compile_callbacks = getattr(self, "_compile_callbacks", None), None
        if callbacks is not None:
            import torch._dynamo

            handler = torch._dynamo.callback_handler
            for registered, cb in ((handler.start_callbacks, callbacks[0]), (handler.end_callbacks, callbacks[1])):
                if cb in registered:
                    registered.remove(cb)
        if self._f.closed:
            return
        self._write({"ev": "end", "totals": {k: round(v, 2) for k, v in self.totals.items()}})
        with self._lock:
            self._f.close()

    # -- hooks -------------------------------------------------------------------------------
    def beat(self) -> None:
        self._beat = time.perf_counter()

    def forward(self, kind: str, mode: str, tokens: int) -> None:
        now = time.perf_counter()
        self._beat = now
        if self._thread is None:
            self._thread = threading.get_ident()
        rec = {
            "ev": "fwd",
            "kind": kind,
            "mode": mode,
            "n": tokens,
            "dt_ms": None if self._last_fwd is None else round((now - self._last_fwd) * 1e3, 2),
            "gc_ms": round(self._gc_s * 1e3, 2),
            "gc": self._gc_n,
            "comp": self._comp,
            "comp_ms": round(self._comp_s * 1e3, 1),
            "ug": _unique_graphs(),
        }
        self._last_fwd = now
        self._gc_s, self._gc_n, self._comp, self._comp_s = 0.0, [0, 0, 0], 0, 0.0
        self._write(rec)

    def note(self, ev: str, **fields) -> None:
        self._write({"ev": ev, **fields})

    def _on_gc(self, phase: str, info: dict) -> None:
        if phase == "start":
            self._gc_t0 = time.perf_counter()
            return
        t0, self._gc_t0 = self._gc_t0, None
        if t0 is None:
            return
        dt = time.perf_counter() - t0
        gen = int(info.get("generation", 0))
        self._gc_s += dt
        self._gc_n[min(gen, 2)] += 1
        self.totals["gc_ms"] += dt * 1e3
        if gen >= 2:
            self.totals["gc2"] += 1
        if gen >= 2 or dt >= self._gc_log_s:
            self._write({"ev": "gc", "t": time.time() - dt, "gen": gen, "ms": round(dt * 1e3, 2),
                         "collected": info.get("collected"), "uncollectable": info.get("uncollectable")})

    def _install_compile_callbacks(self) -> None:
        try:
            import torch._dynamo

            handler = torch._dynamo.callback_handler
        except Exception:
            return

        def start(args=None):
            self._c_t0 = time.perf_counter()
            self._c_name = _compiling_code()
            self._c_id = str(getattr(args, "compile_id", "?"))

        def end(args=None):
            t0, self._c_t0 = self._c_t0, None
            if t0 is None:
                return
            dt = time.perf_counter() - t0
            self._comp += 1
            self._comp_s += dt
            self.totals["comp"] += 1
            self.totals["comp_ms"] += dt * 1e3
            cid = str(getattr(args, "compile_id", self._c_id))
            entry = cid.split("/")[-1].split("_")[0].strip("]")
            self._write({"ev": "compile", "t": time.time() - dt, "id": cid, "first": entry == "0",
                         "fn": self._c_name, "ms": round(dt * 1e3, 1)})

        handler.register_start_callback(start)
        handler.register_end_callback(end)
        self._compile_callbacks = (start, end)

    # -- watchdog ----------------------------------------------------------------------------
    def _watch(self) -> None:
        poll, resample, late_s, max_samples = 0.05, 0.25, 0.1, 6
        sampled_beat, samples, last_sample = None, 0, 0.0
        expected = time.perf_counter() + poll
        while not self._stop.wait(poll):
            now = time.perf_counter()
            late = now - expected
            expected = now + poll
            if late > late_s:
                self.totals["gil"] += 1
                self._write({"ev": "gil", "t": time.time() - late, "late_ms": round(late * 1e3, 1),
                             "in_gc": self._gc_t0 is not None, "in_compile": self._c_t0 is not None})
            beat = self._beat
            held = now - beat
            if held < self._watch_s or self._thread is None:
                continue
            if beat != sampled_beat:
                sampled_beat, samples, last_sample = beat, 0, 0.0
            if samples >= max_samples or now - last_sample < resample:
                continue
            frame = sys._current_frames().get(self._thread)
            if frame is None:
                continue
            stack = [f"{os.path.basename(s.filename)}:{s.lineno} {s.name}" for s in traceback.extract_stack(frame)[-24:]]
            samples += 1
            last_sample = now
            self.totals["stall_samples"] += 1
            self._write({"ev": "stall", "held_ms": round(held * 1e3, 1), "sample": samples,
                         "in_gc": self._gc_t0 is not None,
                         "in_compile": None if self._c_t0 is None else self._c_name, "stack": stack})


def _unique_graphs():
    try:
        from torch._dynamo.utils import counters

        return int(counters["stats"]["unique_graphs"])
    except Exception:
        return None


def _apply_gc_policy() -> None:
    global _FREEZE
    if os.environ.get(GC_GEN2_ENV, "1") == "0":
        t0, t1, _ = gc.get_threshold()
        gc.set_threshold(t0, t1, 2**31 - 1)
    _FREEZE = os.environ.get(GC_FREEZE_ENV, "0") == "1"
    if _FREEZE:
        gc.freeze()


def install_from_env() -> "StallProbe | None":
    """Apply the GC policy flags and start the probe, once per process (the first Spyre attention backend)."""
    global PROBE, _installed
    if _installed:
        return PROBE
    _installed = True
    _apply_gc_policy()
    prefix = os.environ.get(ENV)
    if prefix:
        PROBE = StallProbe(
            prefix,
            _rank(),
            watch_ms=float(os.environ.get(WATCH_ENV, "300")),
            gc_log_ms=float(os.environ.get(GC_LOG_ENV, "10")),
        )
    return PROBE


def on_forward(kind: str, mode: str, tokens: int) -> None:
    """An attention backend's ``init_forward_metadata``: log it, and freeze the GC heap at a new request."""
    if _FREEZE and kind == "target" and mode == "EXTEND":
        t0 = time.perf_counter()
        gc.freeze()
        if PROBE is not None:
            PROBE.note("freeze", ms=round((time.perf_counter() - t0) * 1e3, 3))
    if PROBE is not None:
        PROBE.forward(kind, mode, tokens)


__all__ = ["ENV", "GC_FREEZE_ENV", "GC_GEN2_ENV", "PROBE", "StallProbe", "install_from_env", "on_forward"]
