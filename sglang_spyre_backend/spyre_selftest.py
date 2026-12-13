"""Compile-time self-test of Spyre-compiled graphs (``SPYRE_GRAPH_SELFTEST``, default on for the card).

Why (2026-11-25, STF P0): torch-spyre's CP-SAT layout planner picks a different plan per process (see
``spyre_compile_guard``), and some plans are lowered to wrong code (delta verify y rel 7.568 / 0.185 vs the node path,
deterministic per plan, any card). With the deterministic solver every process gets the same plan, but that plan can
still be a wrong one. So the first card call of a compiled graph is checked against the same Python function run
eagerly on the CPU on a copy of the same inputs.

- :func:`compile_verified` (the delta graphs): compile -> self-test -> on failure recompile with the next CP-SAT
  ``random_seed`` (a fresh code object, so a fresh Dynamo / Inductor compile and a fresh plan) -> ... up to
  ``SPYRE_GRAPH_SELFTEST_TRIES`` (8) seeds, then raise. The passing seed is stored per graph key in the seed map
  (``SPYRE_CPSAT_SEED_MAP``, default ``~/.cache/sglang_spyre/cpsat_seed_map.json``), so later runs and the other
  ranks start at the verified seed (the same plan, no retries).
- :func:`wrap` (shared node / decode graph objects): check the first call of every input-shape signature, raise on
  failure (no retry).

Env: ``SPYRE_GRAPH_SELFTEST`` (1 on / 0 off), ``SPYRE_GRAPH_SELFTEST_TOL`` (rel-norm bound per output, default 1e-2: a CORRECT plan's delta-verify y is
9.3e-4 from eager CPU fp16 while 2.8e-8 from the card node path; the wrong plans seen are 0.185 and 7.568),
``SPYRE_GRAPH_SELFTEST_LOG`` (optional jsonl path; one line per check)."""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
import time

import torch

results: list = []


def enabled() -> bool:
    return os.environ.get("SPYRE_GRAPH_SELFTEST", "1") == "1"


def _tol(tag=None) -> float:
    if tag is not None and str(tag).startswith("dflash2:"):
        # (cand_cutter) DFlash2 drafter layer graphs (SPYRE_DFLASH_TP_MLP): a correct card plan is up to ~2.3e-2 from
        # eager fp16 in the MLP output (DL16 partial sums over K = 17408); wrong plans seen so far are >= 0.185.
        return float(os.environ.get("SPYRE_GRAPH_SELFTEST_TOL_DFLASH", "5e-2"))
    return float(os.environ.get("SPYRE_GRAPH_SELFTEST_TOL", "1e-2"))


def _to_cpu(x):
    if isinstance(x, torch.Tensor):
        return x.detach().to("cpu").clone()
    if isinstance(x, (list, tuple)):
        return type(x)(_to_cpu(v) for v in x)
    if isinstance(x, dict):
        return {k: _to_cpu(v) for k, v in x.items()}
    return x


def _flat(x, out):
    if isinstance(x, torch.Tensor):
        out.append(x)
    elif isinstance(x, (list, tuple)):
        for v in x:
            _flat(v, out)
    return out


def _rank():
    try:
        import torch.distributed as dist

        if dist.is_available() and dist.is_initialized():
            return dist.get_rank()
    except Exception:
        pass
    return int(os.environ.get("RANK", os.environ.get("LOCAL_RANK", "-1")))


def _lay(t):
    try:
        from sglang_spyre_backend.gdn_device import _layout_key

        return _layout_key(t)
    except Exception:
        return None


def _sig(args, kwargs, layouts: bool = False):
    """Input signature: shapes / dtypes / scalars, plus (``layouts``) stride and the Spyre device layout of every tensor
    -- the layout planner's model depends on the input layouts, so the same shapes from serving (block-graph outputs,
    store roots) are a different compile than fresh uploads (2026-11-25 chain10)."""
    flat = _flat(list(args) + list(kwargs.values()), [])
    scal = [a for a in list(args) + list(kwargs.values()) if isinstance(a, (int, float, bool, str))]
    if layouts:
        return tuple((tuple(t.shape), str(t.dtype), tuple(t.stride()), repr(_lay(t))) for t in flat), tuple(scal)
    return tuple((tuple(t.shape), str(t.dtype)) for t in flat), tuple(scal)


def _hilo_scale() -> float:
    try:
        from sglang_spyre_backend.gdn_device import HILO_SCALE

        return float(HILO_SCALE)
    except Exception:
        return 1024.0


def _hilo_pairs(exp):
    """Indices ``i`` where outputs ``i, i+1`` are a hi/lo split ``x = hi + lo / HILO_SCALE`` (gdn_device's
    ``_split_in_graph``): same shape, float, ``||lo / HILO_SCALE|| < 1e-2 ||hi||``."""
    sc = _hilo_scale()
    pairs = set()
    i = 0
    while i + 1 < len(exp):
        h, l = exp[i], exp[i + 1]
        if (h.is_floating_point() and l.is_floating_point() and tuple(h.shape) == tuple(l.shape)
                and h.float().norm().item() > 0 and l.float().norm().item() / sc < 1e-2 * h.float().norm().item()):
            pairs.add(i)
            i += 2
        else:
            i += 1
    return pairs


def _rel(g, e):
    gc, ec = g.to("cpu").float(), e.to("cpu").float()
    if tuple(gc.shape) != tuple(ec.shape):
        raise RuntimeError(f"selftest: output shape {tuple(gc.shape)} vs {tuple(ec.shape)}")
    den, num = ec.norm().item(), (gc - ec).norm().item()
    rel = num / den if den > 0 else num
    return float("inf") if rel != rel else rel


def compare(out, ref):
    """(max rel, per-output rel) of card ``out`` vs CPU ``ref`` (rel-norm per output; NaN -> inf).

    A hi/lo split state (``hi + lo / HILO_SCALE`` = the fp32 value) is compared JOINED, and both entries get the joined error: the
    card's fp16 is DL16, so the card's hi rounds differently and its lo compensates (the halves alone differ by
    O(||hi|| ulp), rel 2.5 of the lo, on a correct plan; 2026-11-25 det3 / proof1)."""
    got, exp = _flat(out, []), _flat(ref, [])
    if len(got) != len(exp):
        raise RuntimeError(f"selftest: {len(got)} card outputs vs {len(exp)} reference outputs")
    pairs, sc = _hilo_pairs(exp), _hilo_scale()
    per = [None] * len(exp)
    for i, (g, e) in enumerate(zip(got, exp)):
        if per[i] is not None:
            continue
        if i in pairs:
            r = _rel(got[i].to("cpu").float() + got[i + 1].to("cpu").float() / sc, e.float() + exp[i + 1].float() / sc)
            per[i] = per[i + 1] = r
        elif not (e.is_floating_point() or g.is_floating_point()):
            per[i] = float((g.to("cpu") != e).any().item())
        else:
            per[i] = _rel(g, e)
    return (max(per) if per else 0.0), per


def _record(tag, fn, worst, per, extra=None, tol=None):
    tol = _tol(tag) if tol is None else tol
    rec = {"tag": tag, "fn": getattr(fn, "__name__", "?"), "pid": os.getpid(), "rank": _rank(), "max_rel": worst,
           "per_out": [float("%.3e" % r) for r in per], "tol": tol, "ok": worst <= tol, "t": time.strftime("%T")}
    rec.update(extra or {})
    results.append(rec)
    seed = f" seed={rec['seed']}" if "seed" in rec else ""
    print(f"SPYRE_GRAPH_SELFTEST {'PASS' if rec['ok'] else 'MISMATCH'} tag={tag}{seed} rank={rec['rank']} "
          f"pid={rec['pid']} max_rel={worst:.3e} tol={tol:g}", flush=True)
    log = os.environ.get("SPYRE_GRAPH_SELFTEST_LOG")
    if log:
        with open(log, "a") as f:
            f.write(json.dumps(rec) + "\n")
    return rec


class SelftestFailure(RuntimeError):
    pass


def _fail(tag, msg, recoverable=False):
    """Raise :class:`SelftestFailure`. ``recoverable``: the caller may route around the graph (prints EXHAUSTED; the
    caller prints FAIL if it cannot), else prints FAIL (the job-failure marker the queues grep)."""
    word = "EXHAUSTED" if recoverable else "FAIL"
    print(f"SPYRE_GRAPH_SELFTEST {word} tag={tag} rank={_rank()} pid={os.getpid()}: {msg}", flush=True)
    raise SelftestFailure(f"SPYRE_GRAPH_SELFTEST {word}: {tag}: {msg}")


def check(fn, args, kwargs, out, tag):
    """Check card ``out`` against ``fn`` run eagerly on ``args`` (CPU copies taken BEFORE the card call); raise on
    mismatch."""
    with torch.no_grad():
        ref = fn(*args, **kwargs)
    worst, per = compare(out, ref)
    rec = _record(tag, fn, worst, per)
    if not rec["ok"]:
        _fail(tag, f"rel {worst:.3e} > {rec['tol']:g} vs eager CPU (miscompiled Spyre bundle); per-output "
                   f"{rec['per_out']}")


# ---------------------------------------------------------------------------
# seed map
# ---------------------------------------------------------------------------


def _seed_map_path() -> str:
    return os.environ.get("SPYRE_CPSAT_SEED_MAP",
                          os.path.join(os.path.expanduser("~"), ".cache", "sglang_spyre", "cpsat_seed_map.json"))


def _compiler_id() -> str:
    try:
        import torch_spyre

        p = os.path.join(os.path.dirname(torch_spyre.__file__), "_inductor", "scratchpad", "ilp_solver_ortools.py")
        with open(p, "rb") as f:
            solver = hashlib.md5(f.read()).hexdigest()[:8]
        st = os.stat(os.path.join(os.path.dirname(torch_spyre.__file__), "__init__.py"))
        return f"{solver}-{int(st.st_mtime)}"
    except Exception:
        return "unknown"


def seed_key(tag, args, kwargs) -> str:
    from sglang_spyre_backend import spyre_compile_guard as g

    sig = hashlib.md5(repr(_sig(args, kwargs, layouts=True)).encode()).hexdigest()[:10]
    # per rank: the TP shards are different inputs (and the planner's model can differ), so a seed that passes on one
    # rank can be wrong on another (2026-11-26 e2ad_d_real g1x8c4p8d8 seed 3: rank 0 0.061, rank 2 pass)
    return f"{tag}|{sig}|{_compiler_id()}|det{g.det_time():g}|r{_rank()}"


def seed_lookup(key):
    try:
        with open(_seed_map_path()) as f:
            return json.load(f).get(key)
    except (OSError, ValueError):
        return None


def seed_store(key, seed) -> None:
    path = _seed_map_path()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path + ".lock", "w") as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        try:
            with open(path) as f:
                m = json.load(f)
        except (OSError, ValueError):
            m = {}
        if m.get(key) != seed:
            m[key] = seed
            tmp = f"{path}.{os.getpid()}.tmp"
            with open(tmp, "w") as f:
                json.dump(m, f, indent=1, sort_keys=True)
            os.replace(tmp, path)
        fcntl.flock(lk, fcntl.LOCK_UN)


# ---------------------------------------------------------------------------
# wrappers
# ---------------------------------------------------------------------------


def _canon_cpu(x):
    """CPU copy through a fresh default-layout device tensor (``empty`` + ``copy_`` on the card, then ``.cpu()``)."""
    if isinstance(x, torch.Tensor):
        if x.device.type == "cpu":
            return x.detach().clone()
        n = torch.empty(tuple(x.shape), dtype=x.dtype, device=x.device)
        n.copy_(x)
        return n.to("cpu")
    if isinstance(x, (list, tuple)):
        return type(x)(_canon_cpu(v) for v in x)
    return x


def _dump(fn, tag, args, kwargs, cargs, ckw, out, ref):
    """Mismatch diagnostics (``SPYRE_GRAPH_SELFTEST_DUMP=<dir>``): the inputs copied out directly and through a
    canonical device copy, their differences, the reference on the canonical copies, the card outputs."""
    d = os.environ["SPYRE_GRAPH_SELFTEST_DUMP"]
    os.makedirs(d, exist_ok=True)
    try:
        canon = _canon_cpu(list(args))
        flat_d, flat_c, flat_dev = _flat(list(cargs), []), _flat(canon, []), _flat(list(args), [])
        diffs = []
        for t_d, t_c in zip(flat_d, flat_c):
            diffs.append(float((t_d.float() - t_c.float()).abs().max().item()) if t_d.numel() else 0.0)
        with torch.no_grad():
            ref2 = fn(*canon, **ckw)
        w2, p2 = compare(out, ref2)
        info = {"tag": tag, "rank": _rank(), "input_copy_maxdiff": diffs,
                "input_layouts": [repr(_lay(t)) for t in flat_dev],
                "input_strides": [tuple(t.stride()) for t in flat_dev],
                "rel_vs_ref_on_canon_inputs": w2, "per_out_canon": [float("%.3e" % r) for r in p2]}
        print("SPYRE_GRAPH_SELFTEST DUMP", json.dumps({k: info[k] for k in ("tag", "rank", "rel_vs_ref_on_canon_inputs",
                                                                           "per_out_canon")}), flush=True)
        torch.save({"info": info, "args_direct": cargs, "args_canon": canon, "kwargs": ckw,
                    "out": _to_cpu(out), "ref": ref, "ref_canon": ref2},
                   os.path.join(d, f"{tag.replace(':', '_')}_r{_rank()}_p{os.getpid()}.pt"))
        with open(os.path.join(d, "dump.jsonl"), "a") as f:
            f.write(json.dumps(info) + "\n")
    except Exception as exc:  # diagnostics never change the outcome
        print(f"SPYRE_GRAPH_SELFTEST DUMP failed: {exc!r}", flush=True)


_REF: list = []


class reference:
    """``with reference(build, pairs):`` the first-call self-test inside uses a CARD reference instead of eager CPU:
    ``build()`` -> reference data (computed once, before the candidate compiles), ``pairs(out, data)`` -> a list of
    ``(name, got, exp)`` or ``(name, got_hi, exp_hi, got_lo, exp_lo)`` (a hi/lo state, compared joined). The delta
    graphs use the card node path (itself self-tested), which avoids ``.cpu()`` of serving layouts (2026-11-25)."""

    def __init__(self, build, pairs):
        self.build, self.pairs = build, pairs

    def __enter__(self):
        _REF.append(self)
        return self

    def __exit__(self, *exc):
        _REF.pop()
        return False


def compare_pairs(pairs):
    sc = _hilo_scale()
    names, per = [], []
    for item in pairs:
        if len(item) == 3:
            name, g, e = item
            r = _rel(g, e)
        else:
            name, gh, eh, gl, el = item
            r = _rel(gh.to("cpu").float() + gl.to("cpu").float() / sc, eh.to("cpu").float() + el.to("cpu").float() / sc)
        names.append(name)
        per.append(r)
    return (max(per) if per else 0.0), per, names


def _card_tol() -> float:
    # the card node reference is far tighter than eager CPU: correct plans measured <= 1.2e-4 (2026-11-25/26); plans that
    # passed 1e-2 at 8.7e-4 / 2.0e-3 / 2.2e-3 on one input were 1.2e-2 on another (e2d8_raw g1x8c4p8d8 / c1x8d8)
    return float(os.environ.get("SPYRE_GRAPH_SELFTEST_CARD_TOL", "3e-4"))


def tp_agree():
    """``agree(ok)`` over the TP group's CPU (gloo) group: all ranks ok -> True. For graphs with an in-graph
    collective, so all ranks keep or retry a CP-SAT seed TOGETHER (a lone retrying rank hangs in the collective)."""
    def agree(ok):
        try:
            from sglang.srt.runtime_context import get_parallel

            group = get_parallel().tp_group.cpu_group
        except Exception:
            try:
                from sglang.srt.distributed.parallel_state import get_tp_group

                group = get_tp_group().cpu_group
            except Exception:
                return ok
        import torch.distributed as dist

        flag = torch.tensor([0 if ok else 1], dtype=torch.int64)
        dist.all_reduce(flag, group=group)
        return int(flag.item()) == 0

    return agree


def _default_agree():
    """Lockstep for EVERY compile_verified graph in a TP>1 job (SPYRE_GRAPH_SELFTEST_LOCKSTEP=1, default): a rank-local
    keep / retry / route-around decision changes that rank's later launch sequence, so the ranks' in-graph collectives
    (the target's all-reduces, the drafter's all-gather) stop matching and the card hangs (cc_tpmlp_prof 2026-11-26
    22:52: per-rank seed map ``delta:...d2|r1 = -1`` vs ``|r0,r2,r3 = 2``). Single-process runs: None (no agree)."""
    if os.environ.get("SPYRE_GRAPH_SELFTEST_LOCKSTEP", "1") != "1":
        return None
    try:
        import torch.distributed as dist

        if not (dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1):
            return None
    except Exception:
        return None
    return tp_agree()


_LATE = {"n": 0, "t": 0.0}

# Freeze (batch16_integrator, 2026-11-27): no RE-checks while frozen (first-call verification of a new graph still
# runs). The bench freezes for its timed waves; ``SPYRE_GRAPH_SELFTEST_FREEZE=1`` freezes the whole process. A TP job
# must flip it on every rank at the same call boundary (dflash_forest does it at the round start, after a TP
# all-reduce of the bench's flag file), or the ranks' check sequences, and the collectives inside them, diverge.
_FROZEN = [False]


def freeze(on: bool = True) -> None:
    _FROZEN[0] = bool(on)


def frozen() -> bool:
    return _FROZEN[0] or os.environ.get("SPYRE_GRAPH_SELFTEST_FREEZE", "0") == "1"


def _rechecks() -> int:
    # checks after acceptance, on later calls (other layers, other rounds): well beyond one per call site (48 GDN layers;
    # margin) before a plan is trusted; a plan wrong only on some layers' data passed 576 checks and then failed
    # (2026-11-26 e4dbg_allchk c1x8d1sV1)
    return int(os.environ.get("SPYRE_GRAPH_SELFTEST_RECHECKS", "512"))


def _frozen() -> bool:
    """Re-checks stop once the timed part of a run starts: ``SPYRE_GRAPH_SELFTEST_FREEZE=1`` in this process, or the
    file ``SPYRE_GRAPH_SELFTEST_FREEZE_FILE`` exists (a bench parent touches it at the timed-wave boundary; the TP
    workers are separate processes). The verdict is agreed across ranks (any rank frozen -> all stop re-checking)."""
    if os.environ.get("SPYRE_GRAPH_SELFTEST_FREEZE", "0") == "1":
        return True
    f = os.environ.get("SPYRE_GRAPH_SELFTEST_FREEZE_FILE")
    return bool(f) and os.path.exists(f)


def _recent_reseed() -> bool:
    return _LATE["n"] > 0 and time.time() - _LATE["t"] < float(os.environ.get("SPYRE_GRAPH_SELFTEST_DOWNSTREAM_S", "900"))


def _same_error(seen) -> bool:
    """2+ seeds tried and all gave the same error (rel within 1e-3 of each other), i.e. not a plan effect."""
    if len(seen) < 2:
        return False
    v = [x[1] for x in seen]
    return all(abs(x - v[0]) <= 1e-3 * max(abs(v[0]), 1e-30) for x in v)


def compile_verified(fn, tag, make_compiled, agree=None, collective=False):
    """A callable that, on its first card call, compiles ``make_compiled(seed)`` under CP-SAT ``seed``, self-tests it
    (card reference when a :class:`reference` is active, else eager CPU) and retries with the next seed on a mismatch
    (see the module doc). The next ``SPYRE_GRAPH_SELFTEST_RECHECKS`` (3) calls that carry a card reference (other
    layers, other data) are checked too; a late mismatch re-enters the seed search from the next seed.
    ``make_compiled`` must return a FRESH compiled object per seed (its own code object). ``agree(ok) -> bool`` (or
    ``collective=True``, which defaults it to :func:`tp_agree`): the ranks' verdicts combined on the host, so every
    keep / retry / late re-seed is taken by all ranks together (graphs with an in-graph collective)."""
    from sglang_spyre_backend import spyre_compile_guard as g

    if agree is None and collective:
        agree = tp_agree()
    if agree is None:
        agree = _default_agree()
    decide = (lambda ok: ok) if agree is None else (lambda ok: bool(agree(ok)))

    st = {"c": None, "seed": None, "key": None, "checks": _rechecks(), "first_cand": None}

    def check(out, prov, refdata, ref, extra):
        if prov is not None:
            worst, per, names = compare_pairs(prov.pairs(out, refdata))
            extra.update(ref="card", names=names)
            return _record(tag, fn, worst, per, extra, tol=_card_tol()), worst
        worst, per = compare(out, ref)
        extra.update(ref="cpu")
        return _record(tag, fn, worst, per, extra), worst

    def accept(c, seed, key, mapped, start, out):
        st["c"], st["seed"], st["key"] = c, seed, key
        if not mapped or seed != start:
            seed_store(key, seed)
        return out

    def search(args, kwargs, key, start, mapped, prov, refdata, cargs, ckw, ref, prior=None):
        """Seed search, discriminating by SEED-DEPENDENCE (2026-11-27 policy): the tolerance only triggers the
        search. The same error from 2+ plans is data-intrinsic numerics (BENIGN-DATA: keep the first plan, never fail
        the job; the token gate is the arbiter). Errors that differ across seeds are plan-dependent: keep searching and
        take the lowest-error seed; fail (recoverable) only if every plan is above SPYRE_GRAPH_SELFTEST_BAD (1e-2)."""
        import inspect

        tries = int(os.environ.get("SPYRE_GRAPH_SELFTEST_TRIES", "8"))
        bad = float(os.environ.get("SPYRE_GRAPH_SELFTEST_BAD", "1e-2"))
        try:
            takes_fx = "fx" in inspect.signature(make_compiled).parameters
        except (TypeError, ValueError):
            takes_fx = False
        cands = [] if prior is None else [prior]  # (seed, worst, compiled, out)
        for i in range(tries):
            seed = start + i
            # the persistent per-rank cache may serve / store this graph only for its verified seed (the seed map's,
            # first try); retry seeds compile fresh. Only makers that declare ``fx`` get the flag (cand_cutter's
            # dflash2 make(seed, ...) took a positional 2nd arg as something else, 2026-11-26 18:13)
            fx = bool(os.environ.get("SPYRE_INDUCTOR_CACHE_ROOT")) and mapped and i == 0 and prior is None
            t0 = time.time()
            # a lone raise would leave the other ranks inside the graph's collective: agree on "made" before any
            # rank runs (an error INSIDE the first call, i.e. a lazy Dynamo/Inductor failure, cannot be agreed before
            # the peers' collective; it is agreed after, to stop the ranks that got through)
            err = None
            try:
                cand = make_compiled(seed, fx=fx) if takes_fx else make_compiled(seed)
            except Exception as e:  # noqa: BLE001
                err = e
            if not decide(err is None):
                if err is not None:
                    raise err
                _fail(tag, f"another rank failed to build seed {seed}", recoverable=True)
            try:
                with g.cpsat_seed(seed):
                    out = cand(*args, **kwargs)
            except Exception as e:  # noqa: BLE001
                err = e
            if not decide(err is None):
                if err is not None:
                    raise err
                _fail(tag, f"another rank failed to run seed {seed}", recoverable=True)
            extra = {"seed": seed, "try": i, "mapped": mapped, "key": key, "compile_run_s": round(time.time() - t0, 1)}
            if i == 0:  # the input layouts (the planner's model depends on them)
                extra["inputs"] = [[tuple(t.shape), tuple(t.stride()), repr(_lay(t))[:160]]
                                   for t in _flat(list(args) + list(kwargs.values()), [])]
            rec, worst = check(out, prov, refdata, ref, extra)
            if (i == 0 and prov is None and os.environ.get("SPYRE_GRAPH_SELFTEST_DUMP")
                    and worst > float(os.environ.get("SPYRE_GRAPH_SELFTEST_DUMP_ABOVE", rec["tol"]))):
                _dump(fn, tag, args, kwargs, cargs, ckw, out, ref)
            if decide(rec["ok"]):
                return accept(cand, seed, key, mapped, start, out)
            cands.append((seed, float("%.3e" % worst), cand, out))
            # every rank evaluates the same verdicts in the same order (lockstep with ``agree``)
            if decide(_same_error([(c[0], c[1]) for c in cands])):
                s0, w0, c0, o0 = cands[0]
                # a SMALL seed-independent error is data-intrinsic numerics (BENIGN-DATA, the token gate arbitrates);
                # a seed-independent error is kept (INPUT-FAULT-KEPT) only while every seed is below the kept limit
                # (1e-2; 5e-2 for dflash2 tags). Above it the graph FAILs: ledger:LF4v16x8 lost 0.31 on every seed
                # and was kept with tol=inf (ledger_f3, 2026-11-28); only the probe's own check stopped it. Not
                # recoverable (another seed gives the same error) and no -1 seed-map entry (not plan-dependent).
                lim = 5e-2 if str(tag).startswith("dflash2:") else 1e-2
                if not decide(all(c[1] < lim for c in cands)):
                    _fail(tag, f"seed-independent error above {lim:g} on every seed (seed, rel): "
                               f"{[(c[0], c[1]) for c in cands]}", recoverable=False)
                label = "BENIGN-DATA" if w0 <= bad else "INPUT-FAULT-KEPT"
                print(f"SPYRE_GRAPH_SELFTEST {label} tag={tag} rank={_rank()} rel {w0:.3e} identical for seeds "
                      f"{[c[0] for c in cands]}: seed-independent, plan of seed {s0} kept", flush=True)
                _record(tag, fn, w0, [w0], {"seed": s0, "benign_data": True, "key": key}, tol=float("inf"))
                return accept(c0, s0, key, mapped and prior is None, start, o0)
        sb, wb, cb, ob = min(cands, key=lambda c: c[1])
        if decide(wb <= bad):
            print(f"SPYRE_GRAPH_SELFTEST PLAN-LOWEST tag={tag} rank={_rank()} seed {sb} rel {wb:.3e} (seeds/rels "
                  f"{[(c[0], c[1]) for c in cands]}): plan-dependent errors, lowest kept", flush=True)
            return accept(cb, sb, key, False, start, ob)
        if os.environ.get("SPYRE_GRAPH_SELFTEST_STORE_BAD", "1") == "1":
            seed_store(key, -1)
        _fail(tag, f"every CP-SAT seed plan above {bad:g} (seed, rel): {[(c[0], c[1]) for c in cands]}",
              recoverable=True)

    def run(*args, **kwargs):
        c = st["c"]
        if c is not None:
            prov = _REF[-1] if _REF else None
            # (whether a reference context is active is call-site structure, identical on every rank; the counters
            # move only through agreed decisions, so this branch is lockstep without a collective)
            if st["checks"] > 0 and prov is not None and enabled() and not torch.compiler.is_compiling():
                # freeze agreed across ranks (a rank-local skip would leave the others in the re-check's collective)
                if not decide(not _frozen()):
                    st["checks"] = 0
            if st["checks"] <= 0 or prov is None or not enabled() or torch.compiler.is_compiling() or frozen():
                return c(*args, **kwargs)
            st["checks"] -= 1
            with torch.no_grad():
                refdata = prov.build()
            out = c(*args, **kwargs)
            rec, worst = check(out, prov, refdata, None, {"seed": st["seed"], "recheck": True, "key": st["key"]})
            if decide(rec["ok"]):
                return out
            # a late mismatch: try the next seeds on this call (the current plan is the first candidate, so a
            # seed-independent error keeps it as BENIGN-DATA)
            prior = (int(st["seed"]), float("%.3e" % worst), c, out)
            st["c"] = None
            _LATE["n"] += 1
            _LATE["t"] = time.time()
            st["checks"] = _rechecks()  # the chosen plan is re-verified across call sites again
            return search(args, kwargs, st["key"], int(st["seed"]) + 1, False, prov, refdata, None, None, None,
                          prior=prior)
        if not enabled() or torch.compiler.is_compiling():
            c = st["c"] = make_compiled(None)
            return c(*args, **kwargs)
        key = seed_key(tag, args, kwargs)
        start = seed_lookup(key)
        # the seed map is per rank (``|r<rank>``): a rank-local "known bad" would route only that rank around
        if not decide(not (start is not None and int(start) < 0)):  # any rank known bad: all route around now
            _fail(tag, f"known bad in the seed map on some rank ({key}: {start})", recoverable=True)
        mapped = start is not None
        start = int(start) if mapped else 0
        prov = _REF[-1] if _REF else None
        refdata = cargs = ckw = ref = None
        if prov is not None:
            with torch.no_grad():
                refdata = prov.build()
        else:
            cargs, ckw = _to_cpu(args), _to_cpu(kwargs)
            with torch.no_grad():
                ref = fn(*cargs, **ckw)
        return search(args, kwargs, key, start, mapped, prov, refdata, cargs, ckw, ref)

    return run


def wrap(fn, compiled, tag, per_shape: bool = False):
    """``compiled`` with a self-test against eager ``fn`` on its first card call (``per_shape``: on the first call of
    every input-shape signature, i.e. every Dynamo recompile of a shared compiled object). Raises on mismatch."""
    if not enabled():
        return compiled
    seen = set()

    def run(*args, **kwargs):
        if (not per_shape and seen) or torch.compiler.is_compiling():
            return compiled(*args, **kwargs)
        sig = _sig(args, kwargs) if per_shape else None
        if sig in seen:
            return compiled(*args, **kwargs)
        cargs, ckw = _to_cpu(args), _to_cpu(kwargs)
        out = compiled(*args, **kwargs)
        seen.add(sig)
        check(fn, cargs, ckw, out, tag if sig is None else f"{tag}#{len(seen)}")
        return out

    run.__wrapped__ = compiled
    return run
