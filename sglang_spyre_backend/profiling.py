"""On-card torch profiles of served forwards (``SPYRE_TORCH_PROF=<dir>:<skip>:<count>``).

The torch profiler with CPU + PrivateUse1 (Spyre) activities, as torch-spyre documents it, over decode forwards
``skip .. skip + count`` of TP rank 0's ``ModelRunner.forward``; each forward is a ``spyre_forward_<n>`` span. Writes
``trace.json`` and key-average tables to ``<dir>``. Speculative rounds have their own window in
``eagle_harness_port`` (``SPYRE_EAGLE_TORCH_PROF``).
"""

from __future__ import annotations

import logging
import os

import torch

logger = logging.getLogger(__name__)

ENV = "SPYRE_TORCH_PROF"


def _rank() -> int:
    try:
        from sglang.srt.distributed.parallel_state import get_tp_group

        return get_tp_group().rank_in_group
    except Exception:
        return 0


def write_profile(prof, out: str) -> None:
    os.makedirs(out, exist_ok=True)
    prof.export_chrome_trace(os.path.join(out, "trace.json"))
    ka = prof.key_averages()
    with open(os.path.join(out, "tables.txt"), "w") as f:
        for key in ("self_cpu_time_total", "self_device_time_total", "cpu_time_total"):
            try:
                f.write(f"=== {key}\n" + ka.table(sort_by=key, row_limit=60, max_name_column_width=90) + "\n")
            except Exception as e:  # pragma: no cover - device columns absent
                f.write(f"=== {key}: {e}\n")


def start_profile():
    from torch.profiler import ProfilerActivity, profile

    # SPYRE_TORCH_PROF_STACK=1: Python call stacks on host events (locates the call site of a copy / sync).
    stack = os.environ.get("SPYRE_TORCH_PROF_STACK") == "1"
    prof = profile(
        activities=[ProfilerActivity.CPU, ProfilerActivity.PrivateUse1], record_shapes=True, with_stack=stack
    )
    prof.__enter__()
    return prof


def install() -> None:
    """Wrap ``ModelRunner.forward`` when ``SPYRE_TORCH_PROF`` is set (idempotent)."""
    if not os.environ.get(ENV):
        return
    from sglang.srt.model_executor import model_runner as mr

    cls = mr.ModelRunner
    if getattr(cls.forward, "_spyre_prof", False):
        return
    original = cls.forward
    state = {"n": 0, "prof": None}

    def forward(self, forward_batch, *args, **kwargs):
        spec = os.environ.get(ENV)
        mode = forward_batch.forward_mode
        # SPYRE_TORCH_PROF_MODE=extend (speed_pusher): count and profile the prefill (extend) forwards instead.
        # (is_extend() is also true for TARGET_VERIFY / DRAFT_EXTEND: only a real prefill counts)
        # oor_closer: in the DFlash port the tree verify is also an EXTEND forward (spd_ext profiled a VERIFY), so a
        # real prefill is an extend with more tokens than any verify (tree16 verify <= 17 rows; prompts >= 69).
        if os.environ.get("SPYRE_TORCH_PROF_MODE") == "extend":
            want = (mode.is_extend_without_speculative()
                    and int(getattr(forward_batch, "extend_num_tokens", 0) or 0) > 32)
        else:
            want = mode.is_decode()
        decode = want and not getattr(self, "is_draft_worker", False)
        # SPYRE_TORCH_PROF_RANKS=all: every TP rank writes its own profile (<dir>/rank<r>), for rank-skew analysis.
        all_ranks = os.environ.get("SPYRE_TORCH_PROF_RANKS") == "all"
        if not spec or not decode or (_rank() != 0 and not all_ranks):
            return original(self, forward_batch, *args, **kwargs)
        out, skip, count = spec.rsplit(":", 2)
        if all_ranks:
            out = os.path.join(out, f"rank{_rank()}")
        skip, count = int(skip), int(count)
        n = state["n"]
        state["n"] = n + 1
        if n == skip and state["prof"] is None:
            try:
                state["prof"] = start_profile()
            except Exception:
                logger.exception("Spyre: torch profiler did not start")
                os.environ.pop(ENV, None)
        if state["prof"] is None:
            return original(self, forward_batch, *args, **kwargs)
        with torch.profiler.record_function(f"spyre_forward_{n}"):
            result = original(self, forward_batch, *args, **kwargs)
            from sglang_spyre_backend.eagle_harness_port import spyre_synchronize

            spyre_synchronize()
        if n + 1 == skip + count:
            prof, state["prof"] = state["prof"], None
            prof.__exit__(None, None, None)
            write_profile(prof, out)
            logger.warning("Spyre: torch profile of %d decode forwards in %s", count, out)
        return result

    forward._spyre_prof = True
    cls.forward = forward


# ---------------------------------------------------------------------------
# DFlash tree rounds (``SPYRE_DFLASH_TORCH_PROF=<dir>:<skip>:<count>``, every TP rank)
# ---------------------------------------------------------------------------

DFLASH_ENV = "SPYRE_DFLASH_TORCH_PROF"
_DF = {"n": 0, "prof": None, "patched": False}


def _span(name, fn):
    def wrapped(*a, **k):
        with torch.profiler.record_function(name):
            return fn(*a, **k)

    wrapped.__wrapped__ = fn
    return wrapped


def _patch_spans(worker) -> None:
    """record_function spans for the round's phases (only installed once the window opens)."""
    if _DF["patched"]:
        return
    _DF["patched"] = True
    from sglang_spyre_backend import dflash_spyre as ds, stf_dflash_tree

    D = ds.SpyreDFlash2Drafter
    for name in ("forward_block", "candidates", "propose", "append"):
        if hasattr(D, name):
            setattr(D, name, _span(f"draft.{name}", getattr(D, name)))
    for name in ("_topk_fn", "_logits_fn", "_head_fns"):
        if hasattr(D, name):
            orig = getattr(D, name)

            def maker(self, *a, _orig=orig, _name=name, **k):
                out = _orig(self, *a, **k)
                if isinstance(out, (tuple, list)):
                    return type(out)(_span(f"draft.head{_name}[{i}]", f) if callable(f) else f
                                     for i, f in enumerate(out))
                return _span(f"draft.head{_name}", out) if callable(out) else out

            setattr(D, name, maker)
    orig_fn = D._fn

    def layer_fn(self, kind, i, _orig=orig_fn):
        return _span(f"draft.{kind}.L{i}", _orig(self, kind, i))

    D._fn = layer_fn
    stf_dflash_tree.build_tree = _span("round.build_tree", stf_dflash_tree.build_tree)
    mr = worker.target_worker.model_runner
    mr.forward = _span("round.verify_forward", mr.forward)
    # no per-layer spans: the decoder layers are compiled modules (``_compiled_call_impl``) and replacing their
    # ``forward`` recompiles under the guard-skip stance (RuntimeError, prof_e2d 2026-11-26); layers are attributed
    # from the inductor "## Call CompiledFxGraph" spans instead


def dflash_round(worker, run):
    """Run one tree round ``run()``; inside the window ``skip .. skip + count`` (tree rounds, counted per rank) under
    the torch profiler (CPU + PrivateUse1, shapes, memory), each round a ``dflash_round_<n>`` span closed by a device
    sync. At the window's end: tensorboard trace + key-average tables in ``<dir>/rank<r>``."""
    spec = os.environ.get(DFLASH_ENV)
    if not spec:
        return run()
    out, skip, count = spec.rsplit(":", 2)
    skip, count = int(skip), int(count)
    n = _DF["n"]
    _DF["n"] = n + 1
    if n == skip and _DF["prof"] is None:
        from torch.profiler import ProfilerActivity, profile, tensorboard_trace_handler

        _patch_spans(worker)
        d = os.path.join(out, f"rank{_rank()}")
        os.makedirs(d, exist_ok=True)
        _DF["dir"] = d
        prof = profile(activities=[ProfilerActivity.CPU, ProfilerActivity.PrivateUse1], record_shapes=True,
                       profile_memory=True, on_trace_ready=tensorboard_trace_handler(d))
        prof.__enter__()
        _DF["prof"] = prof
    if _DF["prof"] is None:
        return run()
    from sglang_spyre_backend.eagle_harness_port import spyre_synchronize

    with torch.profiler.record_function(f"dflash_round_{n}"):
        result = run()
        spyre_synchronize()
    if n + 1 == skip + count:
        prof, _DF["prof"] = _DF["prof"], None
        prof.__exit__(None, None, None)
        d = _DF["dir"]
        ka = prof.key_averages()
        with open(os.path.join(d, "tables.txt"), "w") as f:
            for key in ("self_device_time_total", "cpu_time_total", "self_cpu_time_total"):
                try:
                    f.write(f"=== {key}\n" + ka.table(sort_by=key, row_limit=60, max_name_column_width=90) + "\n")
                except Exception as e:
                    f.write(f"=== {key}: {e}\n")
        try:
            prof.export_chrome_trace(os.path.join(d, "trace.json"))
        except Exception:
            pass
        logger.warning("Spyre: torch profile of %d DFlash rounds in %s", count, d)
    return result
