"""Delta-form GDN tree verify (``gdn_tree_delta.py``) vs the node path (``gdn_device`` node graph), real
Qwen3.8-27B layer (TP4 rank 0), forests of B requests x n rows. ONE graph form per card process.

Parts:

* ``cpureal`` -- card-free: delta (eager, or CPU inductor with fp16 cast emulation) vs node-by-node vs the
  fp32 host tree, every (n, B) in ``--widths`` x ``--batches``; y in fp16 ULPs, committed states.
* ``dverify`` (card) -- the delta verify graph only (``DeltaTreeRunner.tree_verify[_batch]``) at (n, B).
* ``dcommit`` (card) -- the delta commit graph only, on verify scratch computed on the host from the DL16
  round trip and uploaded (one graph per process).
* ``dcommit_layers`` (card) -- the checker commit forms on serving's dataflow (card V3 verify outputs): KREC
  (``SPYRE_GDN_DELTA_COMMIT_KREC``) and several layers per launch (``SPYRE_GDN_DELTA_COMMIT_LAYERS``), ``--layers``
  commits per round, timed with ``--freeze-timing``.
* ``node`` (card) -- the node path (``DeviceGDNStates.tree_verify[_batch]``) at (n, B): the baseline.

Card parts compare the first launch against (a) the same form run eagerly on the host from the DL16 round
trip of the uploaded inputs, (b) the other form (node <-> delta) on the host, (c) the fp32 host tree. Wrong
numerics stop the probe before any timed launch. Timing: ``sync_ms`` (one call + sync), ``host_ms`` (the call
returns, before sync), ``pipe_ms`` (back-to-back calls, one sync at the end, per call).
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
import warnings

os.environ.setdefault("TORCH_DEVICE_BACKEND_AUTOLOAD", "0")
os.environ["SPYRE_KERNEL_CACHE"] = "0"
for _k, _v in dict(RANK="0", WORLD_SIZE="1", LOCAL_RANK="0", LOCAL_WORLD_SIZE="1").items():
    os.environ.setdefault(_k, _v)

import torch  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sglang_spyre_backend import gdn_device as dev  # noqa: E402
from sglang_spyre_backend import gdn_tree_delta as dl  # noqa: E402

TREES = {
    1: [-1],  # batch_scaler SPAB K0: W=1 (the spec-free step through the delta forms)
    2: [-1, 0],
    8: [-1, 0, 0, 1, 1, 2, 3, 4],
    12: [-1, 0, 0, 0, 1, 1, 2, 3, 4, 4, 5, 6],
    16: [-1, 0, 0, 0, 1, 1, 2, 3, 4, 4, 5, 6, 8, 9, 12, 13],
}


def mark(msg):
    print(f"PROBE_MARK {time.strftime('%H:%M:%S')} {msg}", flush=True)


def _sync():
    fn = getattr(getattr(torch, "spyre", None), "synchronize", None)
    if fn is not None:
        fn()


def _err(out, ref):
    d = out.float() - ref.float()
    r = ref.float()
    return {"max_abs": d.abs().max().item(), "rel_l2": (d.norm() / r.norm().clamp_min(1e-30)).item(),
            "finite": bool(torch.isfinite(out.float()).all())}


def ulps(a, b):
    """Element distance of two fp16 tensors in fp16 ULPs of the larger magnitude."""
    a, b = a.half().float(), b.half().float()
    m = torch.maximum(a.abs(), b.abs())
    e = torch.floor(torch.log2(m.clamp_min(2.0 ** -24))).clamp_min(-14)
    return (a - b).abs() / torch.pow(2.0, e - 10)


def ulp_stats(a, b):
    """Per element ULPs (``max``, fractions) and ``row_max``: the error in ULPs of the row's largest |value|
    (an element near zero inside a row of O(1) values is not judged by its own tiny ULP)."""
    u = ulps(a, b).flatten()
    a2, b2 = a.half().float().reshape(-1, a.shape[-1]), b.half().float().reshape(-1, b.shape[-1])
    m = torch.maximum(a2.abs(), b2.abs()).amax(-1, keepdim=True)
    e = torch.floor(torch.log2(m.clamp_min(2.0 ** -24))).clamp_min(-14)
    row = ((a2 - b2).abs() / torch.pow(2.0, e - 10)).max().item()
    return {"max": u.max().item(), "row_max": row,
            "frac_gt1": (u > 1).float().mean().item(), "frac_gt4": (u > 4).float().mean().item(),
            "bitexact": bool((u == 0).all())}


def _depth(parents, i):
    d = 0
    while parents[i] >= 0:
        i, d = parents[i], d + 1
    return d


def pf_tree(t, gen, topk=4, deep=0.6, max_depth=None):
    """Random EAGLE-like tree in parent-first row order (the delta form's contract): row 0 is the child of the
    committed state, every row's parent is an earlier row, <= ``topk`` children each, biased deep; depth of any row
    <= ``max_depth`` (row 0 has depth 0)."""
    par, kids, dep = [-1], {0: 0}, [0]
    for i in range(1, t):
        while True:
            if torch.rand(1, generator=gen).item() < deep:
                lo = max(0, i - 1 - int(torch.randint(0, 3, (1,), generator=gen)))
                p = int(torch.randint(lo, i, (1,), generator=gen))
            else:
                p = int(torch.randint(0, i, (1,), generator=gen))
            if kids[p] < topk and (max_depth is None or dep[p] + 1 <= max_depth):
                break
        kids[p] += 1
        kids[i] = 0
        par.append(p)
        dep.append(dep[p] + 1)
    return par


CHAIN = [False]  # --chain: every request's tree is an n-node chain (the DFlash2 K=1 forest's shape)


def trees_for(n, nreq, seed):
    """Request 0: the fixed EAGLE-like tree; the rest: random parent-first EAGLE-shape trees. ``--chain``: every
    request is the chain ``[-1, 0, 1, ..., n-2]`` (the batched DFlash2 chain through the delta verifier)."""
    if CHAIN[0]:
        return [[-1] + list(range(n - 1)) for _ in range(nreq)]
    gen = torch.Generator().manual_seed(seed + 100 * n + nreq)
    # no fixed tree for e.g. n=24 (pb1_split3rows, 2026-11-28): request 0 gets a random parent-first tree too
    first = list(TREES[n]) if n in TREES else pf_tree(n, gen)
    return [first] + [pf_tree(n, gen) for _ in range(nreq - 1)]


# ---------------------------------------------------------------------------
# real layer
# ---------------------------------------------------------------------------


def _real_layer(layer, rank, acts_path):
    import gdn_numerics_study as study

    cfg = study.text_config()
    w = study.layer_ranks(cfg, layer, 4)[rank]
    acts = torch.load(acts_path)["acts"][layer].float()
    return study, cfg, w, acts


def _proj(h, wt):  # Spyre projection output: fp16 operands, DL16 result
    return dev.round_dl16(h.half().float() @ wt.half().float().t()).half()


def prefixes(nreq, n, base):
    return [base + b * (n + 8) for b in range(nreq)]


def build_case(study, cfg, w, acts, nreq, n, base, rows=None):
    """Roots (fp32 host state after prefix_b real tokens) and the verify rows (the next n real tokens)."""
    pre = prefixes(nreq, n, base)
    c = w["conv_weight"].shape[0]
    conv_h, ssm_h = torch.zeros(1, c, 3), torch.zeros(1, w["num_v_heads"], w["dv"], w["dk"])
    want, states = set(pre), {}
    for t in range(max(pre)):
        ref = study.host_step(w, _proj(acts[t:t + 1], w["in_proj_qkvz"])[None],
                              _proj(acts[t:t + 1], w["in_proj_ba"])[None], conv_h, ssm_h, cfg.rms_norm_eps)
        conv_h, ssm_h = ref.conv_state, ref.ssm_state
        if t + 1 in want:
            states[t + 1] = (conv_h, ssm_h)
    hv = w["num_v_heads"]
    qs, bs = [], []
    for p in pre:
        qs.append(_proj(acts[p:p + n], w["in_proj_qkvz"]))
        bs.append(study.pad_ba(_proj(acts[p:p + n], w["in_proj_ba"]), hv))
    qkvz, ba = torch.cat(qs), torch.cat(bs)
    rows = rows or qkvz.shape[0]
    if rows > qkvz.shape[0]:
        qkvz = torch.cat([qkvz, qkvz.new_zeros(rows - qkvz.shape[0], qkvz.shape[1])])
        ba = torch.cat([ba, ba.new_zeros(rows - ba.shape[0], ba.shape[1])])
    conv_pool = torch.zeros(nreq + 1, c, 3, dtype=torch.float16)
    ssm_pool = torch.zeros(nreq + 1, hv, w["dv"], w["dk"])
    for b, p in enumerate(pre):
        conv_pool[b + 1] = states[p][0][0].half()
        ssm_pool[b + 1] = states[p][1][0]
    return qkvz, ba, conv_pool, ssm_pool


def host_tree(study, cfg, w, parents, qkvz, ba_pad, conv0, ssm0, off=0, nodes=None):
    hv = w["num_v_heads"]
    out = {}
    for node in (range(len(parents)) if nodes is None else nodes):
        path, j = [], node
        while j >= 0:
            path.append(j)
            j = parents[j]
        conv, ssm = conv0, ssm0
        for r in reversed(path):
            ref = study.host_step(w, qkvz[None, off + r:off + r + 1].float(),
                                  torch.cat(dev.unpad_ba(ba_pad[None, off + r:off + r + 1], hv), -1).float(),
                                  conv, ssm, cfg.rms_norm_eps)
            y, conv, ssm = ref.output[0, 0], ref.conv_state, ref.ssm_state
        out[node] = (y, conv, ssm)
    return out


def node_verify(store, w, slots, qkvz, ba, parents_list, conv_pool, ssm_pool):
    n = len(parents_list[0])
    if len(slots) == 1:
        return store.tree_verify(0, w["params"], slots[0], qkvz, ba, parents_list[0], conv_pool, ssm_pool)
    return store.tree_verify_batch(0, w["params"], slots, [i * n for i in range(len(slots))], qkvz, ba,
                                   parents_list, conv_pool, ssm_pool)


def delta_verify(run, store, w, slots, qkvz, ba, parents_list, conv_pool, ssm_pool):
    n = len(parents_list[0])
    if len(slots) == 1:
        return run.tree_verify(store, 0, w["params"], slots[0], qkvz, ba, parents_list[0], conv_pool, ssm_pool)
    return run.tree_verify_batch(store, 0, w["params"], slots, [i * n for i in range(len(slots))], qkvz, ba,
                                 parents_list, conv_pool, ssm_pool)


def node_states(store):
    pend = store.pending[0]
    return pend[1] if isinstance(pend, tuple) and not isinstance(pend, dev.BatchPending) else pend.states


def delta_pending(store):
    pend = store.pending[0]
    return pend[1] if not isinstance(pend, dev.BatchPending) else pend.states


def _state_err(a, b):
    return _err(dev.join_hilo(a[1].to("cpu"), a[2].to("cpu")), dev.join_hilo(b[1].to("cpu"), b[2].to("cpu")))


def commit_draws(parents_list, k, seed):
    """k step vectors (one accepted row per request): the deepest row, then random rows."""
    gen = torch.Generator().manual_seed(seed)
    draws = [[max(range(len(p)), key=lambda i: _depth(p, i)) for p in parents_list]]
    for _ in range(k - 1):
        draws.append([int(torch.randint(0, len(p), (1,), generator=gen)) for p in parents_list])
    return draws


def _emulate_casts():
    import torch._inductor.config as icfg

    icfg.emulate_precision_casts = True


# ---------------------------------------------------------------------------
# card-free real-weight proof
# ---------------------------------------------------------------------------


def cpu_real(args):
    study, cfg, w, acts = _real_layer(args.layer, args.rank, args.acts)
    backend = None if args.backend == "eager" else args.backend
    if backend:
        _emulate_casts()
    out = []
    for n in [int(x) for x in args.widths.split(",")]:
        for nreq in [int(x) for x in args.batches.split(",")]:
            t0 = time.perf_counter()
            qkvz, ba, conv_pool, ssm_pool = build_case(study, cfg, w, acts, nreq, n, args.prefix)
            plist = trees_for(n, nreq, args.seed)
            slots = list(range(1, nreq + 1))
            node = dev.DeviceGDNStates("cpu")
            y_node = node_verify(node, w, slots, qkvz, ba, plist, conv_pool, ssm_pool)
            st_node = node_states(node)
            store = dev.DeviceGDNStates("cpu")
            run = dl.DeltaTreeRunner(eager=backend is None)
            if backend:
                dl._compiled.clear()
                dl._compile.__globals__["torch"] = torch
            y = delta_verify(run, store, w, slots, qkvz, ba, plist, conv_pool, ssm_pool)
            pend = delta_pending(store)
            rows = nreq * n
            r = {"n": n, "B": nreq, "backend": args.backend, "y_ulp_vs_node": ulp_stats(y[:rows], y_node[:rows]),
                 "y_rel_vs_node": _err(y[:rows], y_node[:rows])["rel_l2"]}
            # fp32 host tree: every request for B = 1, the first 4 requests for B > 1
            hreq = range(min(nreq, 4 if nreq > 1 else 1))
            yh, yn, yd, hst = [], [], [], {}
            for b in hreq:
                conv0 = dev.conv_state_from_device(dev.conv_state_to_device(conv_pool[b + 1:b + 2])).float()
                host = host_tree(study, cfg, w, plist[b], qkvz, ba, conv0, ssm_pool[b + 1:b + 2], off=b * n)
                hst[b] = host
                for i in range(n):
                    yh.append(host[i][0])
                    yn.append(y_node[b * n + i].float())
                    yd.append(y[b * n + i].float())
            yh, yn, yd = torch.stack(yh), torch.stack(yn), torch.stack(yd)
            r["y_rel_vs_fp32"] = {"delta": _err(yd, yh)["rel_l2"], "node": _err(yn, yh)["rel_l2"]}
            r["y_ulp_vs_fp32"] = {"delta": ulp_stats(yd, yh)["max"], "node": ulp_stats(yn, yh)["max"]}
            # commits: B = 1 every row; B > 1 several draws of one row per request (one graph per draw)
            draws = [[s] for s in range(n)] if nreq == 1 else commit_draws(plist, args.draws, args.seed)
            s_vs_node, s_vs_h, n_vs_h, conv_ok = 0.0, 0.0, 0.0, True
            for steps in draws:
                res = pend.commit_rows(list(range(nreq)), steps)
                for b, s in enumerate(steps):
                    ref = st_node[b * n + s]
                    s_vs_node = max(s_vs_node, _state_err(res[b], ref)["rel_l2"])
                    conv_ok &= bool(torch.equal(res[b][0], ref[0]))
                    if b in hst:
                        hs = hst[b][s][2]
                        s_vs_h = max(s_vs_h, _err(dev.join_hilo(res[b][1], res[b][2]), hs)["rel_l2"])
                        n_vs_h = max(n_vs_h, _err(dev.join_hilo(ref[1], ref[2]), hs)["rel_l2"])
            r.update(ssm_rel_vs_node=s_vs_node, ssm_rel_vs_fp32={"delta": s_vs_h, "node": n_vs_h},
                     conv_exact=conv_ok, commits=len(draws), launches={"delta_verify": run.verifies,
                     "delta_commit": run.commits, "node_verify": nreq * n}, sec=round(time.perf_counter() - t0, 1))
            print("CPU_REAL " + json.dumps(r), flush=True)
            out.append(r)
    return out


# ---------------------------------------------------------------------------
# card parts
# ---------------------------------------------------------------------------


def _rt(t):
    return t.to("cpu")


def _card_case(args, device):
    study, cfg, w, acts = _real_layer(args.layer, args.rank, args.acts)
    n, nreq = args.n, args.B
    qkvz, ba, conv_pool, ssm_pool = build_case(study, cfg, w, acts, nreq, n, args.prefix, args.rows)
    plist = trees_for(n, nreq, args.seed)
    slots = list(range(1, nreq + 1))
    # the DL16 round trip of everything the card sees
    q_d, ba_d = qkvz.to(device), ba.to(device)
    q_rt, ba_rt = _rt(q_d), _rt(ba_d)
    cp_rt, sp_rt = conv_pool.clone(), ssm_pool.clone()
    for s in slots:
        hi, lo = (_rt(t.to(device)) for t in dev.split_hilo(ssm_pool[s:s + 1], dl16=True))
        sp_rt[s] = dev.join_hilo(hi, lo)[0]
        cp_rt[s] = dev.conv_state_from_device(_rt(dev.conv_state_to_device(conv_pool[s:s + 1]).to(device)))[0]
    return study, cfg, w, plist, slots, (qkvz, ba, conv_pool, ssm_pool), (q_d, ba_d), (q_rt, ba_rt, cp_rt, sp_rt)


def _host_refs(study, cfg, w, plist, q_rt, ba_rt, cp_rt, sp_rt, nreq, n, hreq):
    out = {}
    for b in range(min(nreq, hreq)):
        conv0 = dev.conv_state_from_device(dev.conv_state_to_device(cp_rt[b + 1:b + 2])).float()
        out[b] = host_tree(study, cfg, w, plist[b], q_rt, ba_rt, conv0, sp_rt[b + 1:b + 2], off=b * n)
    return out


def _y_vs_host(y, host, n):
    yh = torch.stack([host[b][i][0] for b in host for i in range(n)])
    yo = torch.stack([y[b * n + i].float() for b in host for i in range(n)])
    return {"rel": _err(yo, yh)["rel_l2"], "ulp_max": ulp_stats(yo, yh)["max"], "finite": bool(torch.isfinite(yo).all())}


def _bad(res):
    v = res["vs_fp32"]
    return (not v["finite"]) or v["rel"] > 5e-2


def _time(call, iters):
    sync_ms, host_ms = [], []
    for _ in range(iters):
        _sync()
        t0 = time.perf_counter()
        call()
        t1 = time.perf_counter()
        _sync()
        t2 = time.perf_counter()
        host_ms.append((t1 - t0) * 1e3)
        sync_ms.append((t2 - t0) * 1e3)
    _sync()
    t0 = time.perf_counter()
    for _ in range(iters):
        call()
    _sync()
    pipe = (time.perf_counter() - t0) * 1e3 / iters
    return {"sync_ms": statistics.median(sync_ms), "sync_ms_min": min(sync_ms),
            "host_ms": statistics.median(host_ms), "pipe_ms": pipe}


def _profile(call, iters):
    """Device kernel time per call from the torch profiler (CPU + PrivateUse1), when it works."""
    try:
        from torch.profiler import ProfilerActivity, profile

        acts = [ProfilerActivity.CPU, ProfilerActivity.PrivateUse1]
        with profile(activities=acts) as prof:
            for _ in range(iters):
                call()
            _sync()
        dev_us = 0.0
        n_k = 0
        top = []
        for ev in prof.key_averages():
            t = getattr(ev, "self_device_time_total", 0.0) or getattr(ev, "self_privateuse1_time_total", 0.0) or 0.0
            if t > 0:
                dev_us += t
                n_k += ev.count
                top.append((t, ev.key[:60], ev.count))
        top.sort(reverse=True)
        return {"device_ms_per_call": dev_us / 1e3 / iters, "device_events_per_call": n_k / iters,
                "device_top": [(round(t / iters, 1), k, c / iters) for t, k, c in top[:6]]}
    except Exception as e:  # noqa: BLE001
        return {"profile_error": repr(e)[:200]}


def card_node(args, device):
    study, cfg, w, plist, slots, host_in, dev_in, rt_in = _card_case(args, device)
    qkvz, ba, conv_pool, ssm_pool = host_in
    q_d, ba_d = dev_in
    q_rt, ba_rt, cp_rt, sp_rt = rt_in
    n, nreq = args.n, args.B
    host = _host_refs(study, cfg, w, plist, q_rt, ba_rt, cp_rt, sp_rt, nreq, n, args.hreq)
    ref = dev.DeviceGDNStates("cpu")
    y_ref = node_verify(ref, w, slots, q_rt, ba_rt, plist, cp_rt, sp_rt)
    mark(f"node: references done n={n} B={nreq} rows={q_d.shape[0]}")
    store = dev.DeviceGDNStates(device)
    t0 = time.perf_counter()
    y = node_verify(store, w, slots, q_d, ba_d, plist, conv_pool, ssm_pool)
    _sync()
    first = time.perf_counter() - t0
    mark("node: compiled + first verify done")
    y = _rt(y)
    rows = nreq * n
    st = node_states(store)
    st_ref = node_states(ref)
    res = {"part": "node", "n": n, "B": nreq, "rows": q_d.shape[0], "compile_plus_first_s": round(first, 1),
           "vs_fp32": _y_vs_host(y, host, n), "vs_host_graph_y": _err(y[:rows], y_ref[:rows]),
           "vs_host_graph_y_ulp": ulp_stats(y[:rows], y_ref[:rows]),
           "ssm_rel_vs_host_graph_max": max(_state_err(a, b)["rel_l2"] for a, b in zip(st, st_ref)),
           "launches_per_verify": rows}
    if _bad(res):
        res["stopped"] = "wrong numerics on first verify"
        return res
    # second round from a committed node-graph output (the serving root layout), then time it
    if nreq == 1:
        store.commit(slots[0], max(range(n), key=lambda i: _depth(plist[0], i)))
    else:
        store.commit_batch(slots, commit_draws(plist, 1, args.seed)[0])
    call = lambda: node_verify(store, w, slots, q_d, ba_d, plist, conv_pool, ssm_pool)  # noqa: E731
    t0 = time.perf_counter()
    call()
    _sync()
    res["second_root_first_s"] = round(time.perf_counter() - t0, 1)
    res.update(_time(call, args.iters))
    if args.profile:
        res.update(_profile(call, min(args.iters, 5)))
    return res


def card_dverify(args, device):
    study, cfg, w, plist, slots, host_in, dev_in, rt_in = _card_case(args, device)
    qkvz, ba, conv_pool, ssm_pool = host_in
    q_d, ba_d = dev_in
    q_rt, ba_rt, cp_rt, sp_rt = rt_in
    n, nreq = args.n, args.B
    rows = nreq * n
    host = _host_refs(study, cfg, w, plist, q_rt, ba_rt, cp_rt, sp_rt, nreq, n, args.hreq)
    node_ref = dev.DeviceGDNStates("cpu")
    y_node = node_verify(node_ref, w, slots, q_rt, ba_rt, plist, cp_rt, sp_rt)
    dref = dev.DeviceGDNStates("cpu")
    y_dref = delta_verify(dl.DeltaTreeRunner(eager=True), dref, w, slots, q_rt, ba_rt, plist, cp_rt, sp_rt)
    scr_ref = delta_pending(dref).scratch
    mark(f"dverify: references done n={n} B={nreq} rows={q_d.shape[0]} chunk={dl._chunk()}")
    store = dev.DeviceGDNStates(device)
    run = dl.DeltaTreeRunner()
    t0 = time.perf_counter()
    y = delta_verify(run, store, w, slots, q_d, ba_d, plist, conv_pool, ssm_pool)
    _sync()
    first = time.perf_counter() - t0
    mark("dverify: compiled + first verify done")
    y = _rt(y)
    scr = [_rt(t) for t in delta_pending(store).scratch]
    names = ["d", "k", "g"]
    scr_err = {}
    for i, nm in enumerate(names):
        a = dev.join_hilo(scr[2 * i], scr[2 * i + 1])
        b = dev.join_hilo(scr_ref[2 * i], scr_ref[2 * i + 1])
        scr_err[nm] = _err(a, b)["rel_l2"]
    res = {"part": "dverify", "n": n, "B": nreq, "rows": q_d.shape[0], "chunk": run.chunk,
           "compile_plus_first_s": round(first, 1), "vs_fp32": _y_vs_host(y, host, n),
           "vs_host_graph_y": _err(y[:rows], y_dref[:rows]), "vs_host_graph_y_ulp": ulp_stats(y[:rows], y_dref[:rows]),
           "vs_host_node_y": _err(y[:rows], y_node[:rows]), "vs_host_node_y_ulp": ulp_stats(y[:rows], y_node[:rows]),
           "scratch_rel_vs_host_graph": scr_err,
           "pad_rows_zero": bool(y[rows:].abs().max() == 0) if y.shape[0] > rows else True,
           "launches_per_verify": 1}
    if _bad(res) or max(scr_err.values()) > 1e-2:
        res["stopped"] = "wrong numerics on first verify"
        return res
    call = lambda: delta_verify(run, store, w, slots, q_d, ba_d, plist, conv_pool, ssm_pool)  # noqa: E731
    _freeze_for_timing(args)
    res.update(_time(call, args.iters))
    res["verify_launches_total"] = run.verifies
    if args.profile:
        res.update(_profile(call, min(args.iters, 5)))
    return res


def card_dcommit(args, device):
    """The commit graph alone: scratch from the host delta graph on the DL16 round trip, uploaded."""
    study, cfg, w, plist, slots, host_in, dev_in, rt_in = _card_case(args, device)
    qkvz, ba, conv_pool, ssm_pool = host_in
    q_d, ba_d = dev_in
    q_rt, ba_rt, cp_rt, sp_rt = rt_in
    n, nreq = args.n, args.B
    steps = commit_draws(plist, 1, args.seed)[0]
    host = {}
    for b in range(min(nreq, args.hreq)):
        conv0 = dev.conv_state_from_device(dev.conv_state_to_device(cp_rt[b + 1:b + 2])).float()
        host[b] = host_tree(study, cfg, w, plist[b], q_rt, ba_rt, conv0, sp_rt[b + 1:b + 2], off=b * n,
                            nodes=[steps[b]])[steps[b]]
    node_ref = dev.DeviceGDNStates("cpu")
    node_verify(node_ref, w, slots, q_rt, ba_rt, plist, cp_rt, sp_rt)
    st_node = node_states(node_ref)
    dref = dev.DeviceGDNStates("cpu")
    eager_run = dl.DeltaTreeRunner(eager=True)
    if args.fold_depth:  # --fold-depth D: one commit graph at depth bucket D (serving's fixed fold_depth; d8 = c1x16d8)
        eager_run.fold_depth = args.fold_depth
    delta_verify(eager_run, dref, w, slots, q_rt, ba_rt, plist, cp_rt, sp_rt)
    pref = delta_pending(dref)
    # The scratch crosses the host -> card boundary here (in serving it never does: verify graph output). Upload it
    # DL16-exact (re-split for DL16) and take the reference from the round trip of what was uploaded: a plain
    # fp16 hi/lo upload loses hi's last bit (DL16) -- the first run (2026-11-23 10:58) compared against the
    # un-rounded scratch and read 2.8e-4.
    scr_host = []
    for i in range(0, 6, 2):
        hi, lo = dev.split_hilo(dev.join_hilo(pref.scratch[i], pref.scratch[i + 1]), dl16=True)
        scr_host += [hi, lo]
    scratch = [t.to(device) for t in scr_host]
    pref.scratch = [_rt(t) for t in scratch]
    res_ref = pref.commit_rows(list(range(nreq)), steps)
    mark(f"dcommit: references done n={n} B={nreq} steps={steps}")
    store = dev.DeviceGDNStates(device)
    run = dl.DeltaTreeRunner()
    if args.fold_depth:
        run.fold_depth = args.fold_depth
    p, tensors = store.layer_params(0, w["params"])
    roots = [store.load(0, s, conv_pool, ssm_pool) for s in slots]
    plan, _ = run._plan(store, plist, n, torch.float16)
    pend = dl.DeltaPending(run, store, 0, plan, q_d, roots, scratch, (p, tensors))
    t0 = time.perf_counter()
    out = pend.commit_rows(list(range(nreq)), steps)
    _sync()
    first = time.perf_counter() - t0
    mark("dcommit: compiled + first commit done")
    out = [tuple(_rt(t) for t in o) for o in out]
    s_ref = max(_state_err(a, b)["rel_l2"] for a, b in zip(out, res_ref))
    s_node = max(_state_err(a, st_node[b * n + s])["rel_l2"] for b, (a, s) in enumerate(zip(out, steps)))
    s_h = max(_err(dev.join_hilo(out[b][1], out[b][2]), host[b][2])["rel_l2"] for b in host)
    conv_ok = all(torch.equal(a[0], st_node[b * n + s][0]) for b, (a, s) in enumerate(zip(out, steps)))
    fin = all(torch.isfinite(t.float()).all() for o in out for t in o)
    res = {"part": "dcommit", "n": n, "B": nreq, "steps": steps, "compile_plus_first_s": round(first, 1),
           "ssm_rel_vs_host_graph": s_ref, "ssm_rel_vs_host_node": s_node, "ssm_rel_vs_fp32": s_h,
           "conv_exact_vs_node": conv_ok, "finite": bool(fin), "launches_per_commit": 1}
    if not fin or s_h > 1e-2 or not conv_ok:
        res["stopped"] = "wrong numerics on first commit"
        return res
    call = lambda: pend.commit_rows(list(range(nreq)), steps)  # noqa: E731
    res.update(_time(call, args.iters))
    if args.profile:
        res.update(_profile(call, min(args.iters, 5)))
    return res


def card_dcommit_serving(args, device):
    """Serving's commit DATAFLOW in isolation (2026-12-14, the pf3 ``delta:c1x16d8sV3`` failure): the card verify graph
    (V3 with ``SPYRE_GDN_TREE_DELTA_SPLIT3=1``, as serving) produces the scratch and the kept qkvz, and the commit graph
    reads THOSE device tensors (serving's layouts), not host uploads as in ``--part dcommit`` (which passes).

    Prints the layouts of every commit input vs a fresh upload's (``GDN_DELTA_COMMIT_LAYOUTS``) and checks several
    accepted-step draws (all-zero = serving's prewarm_commits first, then random paths) through ONE compiled commit
    against (a) the eager host commit on the CPU copies of the same device inputs, (b) the host node path, (c) fp32.

    Arms: ``SPYRE_GDN_DELTA_CANON_COMMIT=1`` (or ``all``) = the candidate fix (inputs copied into upload layouts: the
    passing ``dcommit`` form). Without it the commit runs on raw verify-output layouts = the serving form that FAILED on
    pf3; RULES.md forbids re-running a wrong-numerics form, so that arm needs ``--allow-known-wrong`` (user decision)."""
    if dl.canon_commit_mode() == "0" and not args.allow_known_wrong:
        return {"part": "dcommit_serving", "stopped": "raw-layout commit = the pf3 known-wrong form; set "
                "SPYRE_GDN_DELTA_CANON_COMMIT=1 (candidate fix) or pass --allow-known-wrong (needs the user's OK)"}
    study, cfg, w, plist, slots, host_in, dev_in, rt_in = _card_case(args, device)
    qkvz, ba, conv_pool, ssm_pool = host_in
    q_d, ba_d = dev_in
    q_rt, ba_rt, cp_rt, sp_rt = rt_in
    n, nreq = args.n, args.B
    os.environ["SPYRE_GDN_DELTA_LAYOUT_LOG"] = "1"
    store = dev.DeviceGDNStates(device)
    run = dl.DeltaTreeRunner()
    run.fold_depth = args.fold_depth or None
    t0 = time.perf_counter()
    delta_verify(run, store, w, slots, q_d, ba_d, plist, conv_pool, ssm_pool)
    _sync()
    mark(f"dcommit_serving: card verify done ({time.perf_counter() - t0:.1f} s) split3={dl.split3_enabled()}")
    pend = delta_pending(store)
    # host twins of serving's commit inputs: CPU copies of the device tensors (direct .cpu(), and through a
    # canonical device copy, which must agree: the copy is exact)
    from sglang_spyre_backend.spyre_selftest import _canon_cpu

    hq, hscr = _rt(pend.qkvz), [_rt(t) for t in pend.scratch]
    hroots = [tuple(_rt(t) for t in r) for r in pend.roots]
    cq = _canon_cpu(pend.qkvz)
    copy_diff = float((hq.float() - cq.float()).abs().max())
    host_store = dev.DeviceGDNStates("cpu")
    hparams = (pend.params[0], tuple(_rt(t) for t in pend.params[1]))  # the card's own params (eye_v etc.)
    hpend = dl.DeltaPending(dl.DeltaTreeRunner(eager=True), host_store, 0, pend.plan, hq, hroots, hscr, hparams,
                            pend.slots)
    hpend.runner.fold_depth = run.fold_depth
    node_ref = dev.DeviceGDNStates("cpu")
    node_verify(node_ref, w, slots, q_rt, ba_rt, plist, cp_rt, sp_rt)
    st_node = node_states(node_ref)
    draws = [[0] * nreq] + commit_draws(plist, args.draws, args.seed)
    res = {"part": "dcommit_serving", "n": n, "B": nreq, "fold_depth": args.fold_depth,
           "canon_mode": dl.canon_commit_mode(), "split3": dl.split3_enabled(), "src": pend.src,
           "qkvz_direct_vs_canon_copy_maxdiff": copy_diff, "draws": []}
    for k, steps in enumerate(draws):
        t1 = time.perf_counter()
        out = pend.commit_rows(list(range(nreq)), steps)
        _sync()
        dt = time.perf_counter() - t1
        out = [tuple(_rt(t) for t in o) for o in out]
        ref = hpend.commit_rows(list(range(nreq)), steps)
        host = {}
        for b in range(min(nreq, args.hreq)):
            conv0 = dev.conv_state_from_device(dev.conv_state_to_device(cp_rt[b + 1:b + 2])).float()
            host[b] = host_tree(study, cfg, w, plist[b], q_rt, ba_rt, conv0, sp_rt[b + 1:b + 2], off=b * n,
                                nodes=[steps[b]])[steps[b]]
        d = {"steps": steps, "s": round(dt, 2),
             "ssm_rel_vs_host_graph": max(_state_err(a, b)["rel_l2"] for a, b in zip(out, ref)),
             "ssm_rel_vs_host_node": max(_state_err(a, st_node[b * n + s])["rel_l2"]
                                         for b, (a, s) in enumerate(zip(out, steps))),
             "ssm_rel_vs_fp32": max(_err(dev.join_hilo(out[b][1], out[b][2]), host[b][2])["rel_l2"] for b in host),
             "conv_exact_vs_host_graph": all(torch.equal(a[0], b[0]) for a, b in zip(out, ref)),
             "finite": all(bool(torch.isfinite(t.float()).all()) for o in out for t in o)}
        res["draws"].append(d)
        mark(f"dcommit_serving: draw {k} {json.dumps(d)}")
        if not d["finite"] or d["ssm_rel_vs_host_graph"] > 1e-3 or not d["conv_exact_vs_host_graph"]:
            res["stopped"] = f"wrong numerics on draw {k}"
            return res
    res["commits"] = run.commits
    return res


def _freeze_for_timing(args):
    """``--freeze-timing``: stop the graph self-test RE-checks for the timed calls only (the first launch of every
    graph was already checked above; serving benches freeze at the timed-wave boundary the same way). Without it the
    timed loop includes a host CPU node-forest reference per checked call (probe3-dverify: B1 125 ms 'sync')."""
    if getattr(args, "freeze_timing", False):
        from sglang_spyre_backend import spyre_selftest

        spyre_selftest.freeze(True)


def card_dcommit_layers(args, device):
    """The checker commit forms on serving's dataflow (2026-12-16): the card V3 verify produces scratch / kept qkvz /
    roots (as ``dcommit_serving``), then ``--layers`` layer commits per round through
    :meth:`DeltaTreeRunner.commit_many` in the form the env selects (ONE form per process):
    ``SPYRE_GDN_DELTA_COMMIT_KREC`` (0: k scratch, canon copies; 1: k recomputed, no copies) and
    ``SPYRE_GDN_DELTA_COMMIT_LAYERS`` (layers per launch). Every layer of a round commits the same pending verify
    (independent inputs per launch slot; the cost is per layer). Checks each draw's committed states vs the eager host
    commit on the CPU copies of the same device inputs, the host node path and fp32, then (``--iters``) times a round of
    ``--layers`` commits: ``sync_ms`` / ``pipe_ms`` per round, ``launches_per_round``."""
    if dl.canon_commit_mode() == "0" and not args.allow_known_wrong:
        return {"part": "dcommit_layers", "stopped": "raw-layout commit = the pf3 known-wrong form (canon mode 0)"}
    study, cfg, w, plist, slots, host_in, dev_in, rt_in = _card_case(args, device)
    qkvz, ba, conv_pool, ssm_pool = host_in
    q_d, ba_d = dev_in
    q_rt, ba_rt, cp_rt, sp_rt = rt_in
    n, nreq = args.n, args.B
    store = dev.DeviceGDNStates(device)
    run = dl.DeltaTreeRunner()
    run.fold_depth = args.fold_depth or None
    delta_verify(run, store, w, slots, q_d, ba_d, plist, conv_pool, ssm_pool)
    _sync()
    pend = delta_pending(store)
    mark(f"dcommit_layers: card verify done krec={dl.commit_krec_enabled()} layers/launch={dl.commit_layers()}")
    hq, hscr = _rt(pend.qkvz), [_rt(t) for t in pend.scratch]
    hroots = [tuple(_rt(t) for t in r) for r in pend.roots]
    hparams = (pend.params[0], tuple(_rt(t) for t in pend.params[1]))
    hpend = dl.DeltaPending(dl.DeltaTreeRunner(eager=True), dev.DeviceGDNStates("cpu"), 0, pend.plan, hq, hroots, hscr,
                            hparams, pend.slots)
    hpend.runner.fold_depth = run.fold_depth
    node_ref = dev.DeviceGDNStates("cpu")
    node_verify(node_ref, w, slots, q_rt, ba_rt, plist, cp_rt, sp_rt)
    st_node = node_states(node_ref)
    nl = max(1, args.layers)
    pends = [dl.DeltaPending(run, store, i, pend.plan, pend.qkvz, pend.roots, pend.scratch, pend.params, pend.slots,
                             ba=pend.ba, src=pend.src) for i in range(nl)]
    reqs = list(range(nreq))
    draws = [[0] * nreq] + commit_draws(plist, args.draws, args.seed)
    res = {"part": "dcommit_layers", "n": n, "B": nreq, "layers": nl, "krec": dl.commit_krec_enabled(),
           "layers_per_launch": dl.commit_layers(), "fold_depth": args.fold_depth, "canon_mode": dl.canon_commit_mode(),
           "split3": dl.split3_enabled(), "src": pend.src, "draws": []}
    for k, steps in enumerate(draws):
        c0 = run.commits
        outs = run.commit_many([(pp, reqs, steps) for pp in pends])
        _sync()
        ref = hpend.commit_rows(reqs, steps)
        host = {}
        for b in range(min(nreq, args.hreq)):
            conv0 = dev.conv_state_from_device(dev.conv_state_to_device(cp_rt[b + 1:b + 2])).float()
            host[b] = host_tree(study, cfg, w, plist[b], q_rt, ba_rt, conv0, sp_rt[b + 1:b + 2], off=b * n,
                                nodes=[steps[b]])[steps[b]]
        out0 = [tuple(_rt(t) for t in o) for o in outs[0]]
        same = all(torch.equal(_rt(x), y) for o in outs[1:] for a, b in zip(o, out0) for x, y in zip(a, b))
        d = {"steps": steps, "launches": run.commits - c0,
             "ssm_rel_vs_host_graph": max(_state_err(a, b)["rel_l2"] for a, b in zip(out0, ref)),
             "ssm_rel_vs_host_node": max(_state_err(a, st_node[b * n + s])["rel_l2"]
                                         for b, (a, s) in enumerate(zip(out0, steps))),
             "ssm_rel_vs_fp32": max(_err(dev.join_hilo(out0[b][1], out0[b][2]), host[b][2])["rel_l2"] for b in host),
             "conv_exact_vs_host_graph": all(torch.equal(a[0], b[0]) for a, b in zip(out0, ref)),
             "layers_identical": bool(same),
             "finite": all(bool(torch.isfinite(t.float()).all()) for o in out0 for t in o)}
        res["draws"].append(d)
        mark(f"dcommit_layers: draw {k} {json.dumps(d)}")
        if (not d["finite"] or d["ssm_rel_vs_host_graph"] > 1e-3 or not d["conv_exact_vs_host_graph"]
                or not d["layers_identical"]):
            res["stopped"] = f"wrong numerics on draw {k}"
            return res
    if args.iters:
        steps = draws[-1]
        _freeze_for_timing(args)
        c0 = run.commits
        res.update(_time(lambda: run.commit_many([(pp, reqs, steps) for pp in pends]), args.iters))
        res["launches_per_round"] = (run.commits - c0) / (2 * args.iters)
        if args.profile:
            res.update(_profile(lambda: run.commit_many([(pp, reqs, steps) for pp in pends]), min(args.iters, 5)))
    return res


# ---------------------------------------------------------------------------
# zero-launch deferred commit: many rounds
# ---------------------------------------------------------------------------


def _path(par, s):
    out = []
    while s >= 0:
        out.append(s)
        s = par[s]
    return out[::-1]


def run_deferred(args, device):
    """``--rounds`` verify rounds of B requests: node path (verify + commit), delta with the commit graph, delta
    with the zero-launch deferred commit (host eager), and -- on the card -- the deferred graph on the card.
    Every round: random parent-first trees (depth <= ``--max-depth``), a random accepted row per request, the
    requests advance by their accepted path over real layer-48 activations; the fp32 host steps the paths."""
    study, cfg, w, acts = _real_layer(args.layer, args.rank, args.acts)
    nreq = args.B
    widths = [int(x) for x in args.widths.split(",")] if args.vary else [args.n]
    qkvz0, ba0, conv_pool, ssm_pool = build_case(study, cfg, w, acts, nreq, max(widths), args.prefix)
    pos = prefixes(nreq, max(widths), args.prefix)
    slots = list(range(1, nreq + 1))
    hv = w["num_v_heads"]
    on_card = device.type != "cpu"
    # the card sees DL16 roots: every host form starts from the DL16 round trip of the roots
    if on_card:
        for s in slots:
            hi, lo = (_rt(t.to(device)) for t in dev.split_hilo(ssm_pool[s:s + 1], dl16=True))
            ssm_pool[s] = dev.join_hilo(hi, lo)[0]
    host = {b: (dev.conv_state_from_device(dev.conv_state_to_device(conv_pool[b + 1:b + 2])).float(),
                ssm_pool[b + 1:b + 2].clone()) for b in range(nreq)}
    node = dev.DeviceGDNStates("cpu")
    ex_store, ex_run = dev.DeviceGDNStates("cpu"), dl.DeltaTreeRunner(eager=True)
    df_store, df_run = dev.DeviceGDNStates("cpu"), dl.DeltaTreeRunner(eager=True)
    df_run.fold_depth = args.fold_depth or None
    df_run.fold_form = args.fold_form
    if on_card:
        cd_store, cd_run = dev.DeviceGDNStates(device), dl.DeltaTreeRunner()
        cd_run.fold_depth = args.fold_depth or None
        cd_run.fold_form = args.fold_form
    gen = torch.Generator().manual_seed(args.seed + 7)
    agg = {"y_def_vs_explicit_bitexact": True, "y_def_vs_explicit_row_ulp_max": 0.0, "y_def_vs_node_ulp_max": 0.0, "y_def_vs_node_row_ulp_max": 0.0,
           "y_def_vs_node_frac_gt4_max": 0.0, "y_path_rel_vs_fp32_max": {"deferred": 0.0, "node": 0.0},
           "root_rel_vs_node_max": 0.0, "root_rel_vs_fp32_max": {"deferred": 0.0, "node": 0.0},
           "root_conv_exact": True, "accepted_tokens": 0}
    if on_card:
        agg.update(card_y_vs_hostdef_ulp_max=0.0, card_y_vs_hostdef_row_ulp_max=0.0, card_y_vs_node_row_ulp_max=0.0,
                   card_y_path_rel_vs_fp32_max=0.0, card_root_rel_vs_fp32_max=0.0, card_root_rel_vs_node_max=0.0,
                   card_root_conv_exact=True, card_round_ms=[])
    curve = []
    t_start = time.perf_counter()
    for rnd in range(args.rounds):
        n = widths[int(torch.randint(0, len(widths), (1,), generator=gen))]
        plist = [pf_tree(n, gen, max_depth=args.max_depth) for _ in range(nreq)]
        steps = [int(torch.randint(0, n, (1,), generator=gen)) for _ in range(nreq)]
        if any(p + n > acts.shape[0] for p in pos):
            mark(f"deferred: out of activations at round {rnd}")
            break
        qkvz = torch.cat([_proj(acts[p:p + n], w["in_proj_qkvz"]) for p in pos])
        ba = torch.cat([study.pad_ba(_proj(acts[p:p + n], w["in_proj_ba"]), hv) for p in pos])
        if on_card:
            q_d, ba_d = qkvz.to(device), ba.to(device)
            qkvz, ba = _rt(q_d), _rt(ba_d)
        y_n = node_verify(node, w, slots, qkvz, ba, plist, conv_pool, ssm_pool)
        y_e = delta_verify(ex_run, ex_store, w, slots, qkvz, ba, plist, conv_pool, ssm_pool)
        y_f = df_run.tree_verify_deferred(df_store, 0, w["params"], slots, qkvz, ba, plist, conv_pool, ssm_pool)
        if on_card:
            _sync()
            t0 = time.perf_counter()
            y_c = cd_run.tree_verify_deferred(cd_store, 0, w["params"], slots, q_d, ba_d, plist, conv_pool, ssm_pool)
            _sync()
            agg["card_round_ms"].append((time.perf_counter() - t0) * 1e3)
            y_c = _rt(y_c)
        rows = nreq * n
        # roots this round (= committed state after the previous round): deferred vs node vs fp32
        if rnd > 0:
            for b, s in enumerate(slots):
                rd, rn = df_store.entries[(0, s)], node.entries[(0, s)]
                agg["root_rel_vs_node_max"] = max(agg["root_rel_vs_node_max"], _state_err(rd, rn)["rel_l2"])
                agg["root_conv_exact"] &= bool(torch.equal(rd[0], rn[0]))
                for nm, st in (("deferred", rd), ("node", rn)):
                    e = _err(dev.join_hilo(st[1], st[2]), host[b][1])["rel_l2"]
                    agg["root_rel_vs_fp32_max"][nm] = max(agg["root_rel_vs_fp32_max"][nm], e)
                if on_card:
                    rc = tuple(_rt(t) for t in cd_store.entries[(0, s)])
                    agg["card_root_rel_vs_fp32_max"] = max(agg["card_root_rel_vs_fp32_max"],
                                                           _err(dev.join_hilo(rc[1], rc[2]), host[b][1])["rel_l2"])
                    agg["card_root_rel_vs_node_max"] = max(agg["card_root_rel_vs_node_max"], _state_err(rc, rn)["rel_l2"])
                    agg["card_root_conv_exact"] &= bool(torch.equal(dev.conv_state_from_device(rc[0]).float(),
                                                                    host[b][0]))
        agg["y_def_vs_explicit_bitexact"] &= bool(torch.equal(y_f, y_e))
        agg["y_def_vs_explicit_row_ulp_max"] = max(agg["y_def_vs_explicit_row_ulp_max"],
                                                   ulp_stats(y_f[:rows], y_e[:rows])["row_max"])
        u = ulp_stats(y_f[:rows], y_n[:rows])
        agg["y_def_vs_node_ulp_max"] = max(agg["y_def_vs_node_ulp_max"], u["max"])
        agg["y_def_vs_node_row_ulp_max"] = max(agg["y_def_vs_node_row_ulp_max"], u["row_max"])
        agg["y_def_vs_node_frac_gt4_max"] = max(agg["y_def_vs_node_frac_gt4_max"], u["frac_gt4"])
        if on_card:
            uc = ulp_stats(y_c[:rows], y_f[:rows])
            un = ulp_stats(y_c[:rows], y_n[:rows])
            agg["card_y_vs_hostdef_ulp_max"] = max(agg["card_y_vs_hostdef_ulp_max"], uc["max"])
            agg["card_y_vs_hostdef_row_ulp_max"] = max(agg["card_y_vs_hostdef_row_ulp_max"], uc["row_max"])
            agg["card_y_vs_node_row_ulp_max"] = max(agg["card_y_vs_node_row_ulp_max"], un["row_max"])
            if (not torch.isfinite(y_c.float()).all() or uc["row_max"] > 16
                    or agg["card_root_rel_vs_fp32_max"] > 1e-4 or not agg["card_root_conv_exact"]):
                agg["stopped"] = f"wrong numerics on card at round {rnd}"
                break
        # accept: fp32 host steps the paths; node / explicit commit; deferred accept (no launch)
        yh, yn, yd, yc = [], [], [], []
        for b in range(nreq):
            conv, ssm = host[b]
            for r in _path(plist[b], steps[b]):
                ref = study.host_step(w, qkvz[None, b * n + r:b * n + r + 1].float(),
                                      torch.cat(dev.unpad_ba(ba[None, b * n + r:b * n + r + 1], hv), -1).float(),
                                      conv, ssm, cfg.rms_norm_eps)
                conv, ssm = ref.conv_state, ref.ssm_state
                yh.append(ref.output[0, 0])
                yn.append(y_n[b * n + r].float())
                yd.append(y_f[b * n + r].float())
                if on_card:
                    yc.append(y_c[b * n + r].float())
            host[b] = (conv, ssm)
            pos[b] += len(_path(plist[b], steps[b]))
            agg["accepted_tokens"] += len(_path(plist[b], steps[b]))
        yh = torch.stack(yh)
        agg["y_path_rel_vs_fp32_max"]["deferred"] = max(agg["y_path_rel_vs_fp32_max"]["deferred"],
                                                        _err(torch.stack(yd), yh)["rel_l2"])
        agg["y_path_rel_vs_fp32_max"]["node"] = max(agg["y_path_rel_vs_fp32_max"]["node"],
                                                    _err(torch.stack(yn), yh)["rel_l2"])
        if on_card:
            agg["card_y_path_rel_vs_fp32_max"] = max(agg["card_y_path_rel_vs_fp32_max"], _err(torch.stack(yc), yh)["rel_l2"])
        if nreq == 1:
            node.commit(slots[0], steps[0])
        else:
            node.commit_batch(slots, steps)
        res = delta_pending(ex_store).commit_rows(list(range(nreq)), steps)
        for s, st in zip(slots, res):
            ex_store.entries[(0, s)] = st
        ex_store.pending.clear()
        df_run.accept(df_store, slots, steps)
        if on_card:
            cd_run.accept(cd_store, slots, steps)
        if rnd % 10 == 0 or rnd == args.rounds - 1:
            curve.append({"round": rnd, "root_rel_vs_fp32_def": agg["root_rel_vs_fp32_max"]["deferred"],
                          "root_rel_vs_fp32_node": agg["root_rel_vs_fp32_max"]["node"],
                          **({"card_root_rel_vs_fp32": agg["card_root_rel_vs_fp32_max"]} if on_card else {})})
            mark(f"deferred: round {rnd} {json.dumps(curve[-1])}")
    # final materialize (one commit launch per layer) vs node / fp32
    df_run.materialize(df_store)
    fin = {"rel_vs_node": 0.0, "rel_vs_fp32": 0.0, "conv_exact": True}
    for b, s in enumerate(slots):
        rd, rn = df_store.entries[(0, s)], node.entries[(0, s)]
        fin["rel_vs_node"] = max(fin["rel_vs_node"], _state_err(rd, rn)["rel_l2"])
        fin["rel_vs_fp32"] = max(fin["rel_vs_fp32"], _err(dev.join_hilo(rd[1], rd[2]), host[b][1])["rel_l2"])
        fin["conv_exact"] &= bool(torch.equal(dev.conv_state_from_device(rd[0]).float(), host[b][0]))
    agg["final_materialized"] = fin
    agg["launches"] = {"deferred_verifies": df_run.deferred_verifies, "deferred_plain_verifies": df_run.verifies,
                       "deferred_commit_launches_in_rounds": 0, "materialize_commits": df_run.commits,
                       "explicit_verifies": ex_run.verifies, "explicit_commits": ex_run.commits}
    if on_card and args.no_card_materialize:
        # spec_compiler 2026-11-30: the card's final materialize runs the commit graph c1x{n}d{bucket}sG3, and
        # delta:c1x16d4sG3 is banned (seed-independent wrong numerics in serving); the host materialize above checks
        # the deferred chain's committed state, the card's per-round roots are checked every round
        agg["card_final_materialized"] = "skipped (--no-card-materialize)"
        ms = agg.pop("card_round_ms")
        agg["card_round_ms_median"] = statistics.median(ms[2:]) if len(ms) > 2 else None
        agg["card_round_ms_first"] = ms[:2]
        agg["card_launches"] = {"deferred_verifies": cd_run.deferred_verifies, "plain_verifies": cd_run.verifies,
                                "commits": cd_run.commits}
    elif on_card:
        cd_run.materialize(cd_store)
        cfin = {"rel_vs_fp32": 0.0, "conv_exact": True}
        for b, s in enumerate(slots):
            rc = tuple(_rt(t) for t in cd_store.entries[(0, s)])
            cfin["rel_vs_fp32"] = max(cfin["rel_vs_fp32"], _err(dev.join_hilo(rc[1], rc[2]), host[b][1])["rel_l2"])
            cfin["conv_exact"] &= bool(torch.equal(dev.conv_state_from_device(rc[0]).float(), host[b][0]))
        agg["card_final_materialized"] = cfin
        ms = agg.pop("card_round_ms")
        agg["card_round_ms_median"] = statistics.median(ms[2:]) if len(ms) > 2 else None
        agg["card_round_ms_first"] = ms[:2]
        agg["card_launches"] = {"deferred_verifies": cd_run.deferred_verifies, "plain_verifies": cd_run.verifies,
                                "commits": cd_run.commits}
    # (after the final checks: timing advances the card state) steady-state cost of one folded layer call: the last round's tree, rows and accept repeated (per-round plan
    # constants cached, as when 48 layers share one round's plan); accept() is host bookkeeping (no launch)
    if on_card and args.time_iters and "stopped" not in agg:
        cd_run._deferred.clear()  # materialized above; restart from the committed entries (null fold)
        last = (plist, steps, q_d, ba_d)

        def call():
            cd_run.tree_verify_deferred(cd_store, 0, w["params"], slots, last[2], last[3], last[0], conv_pool,
                                        ssm_pool)
            cd_run.accept(cd_store, slots, last[1])
        call()
        _sync()
        _freeze_for_timing(args)
        agg["fold_layer_timing"] = _time(call, args.time_iters)
        if args.profile:
            agg["fold_layer_profile"] = _profile(call, 5)
    agg["fold_depths"] = {str(k): v for k, v in sorted(dl.FOLD_DEPTHS.items())} if hasattr(dl, "FOLD_DEPTHS") else None
    agg.update(part="deferred", fold_form=args.fold_form, B=nreq, widths=widths, rounds=rnd + 1, fold_depth=args.fold_depth,
               max_depth=args.max_depth, curve=curve, sec=round(time.perf_counter() - t_start, 1))
    return agg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", default="cpureal", choices=["cpureal", "dverify", "dcommit", "dcommit_serving", "dcommit_layers", "node", "deferred", "dfold"])
    ap.add_argument("--n", type=int, default=16)
    ap.add_argument("--B", type=int, default=1)
    ap.add_argument("--rows", type=int, default=0, help="row bucket R (default B*n)")
    ap.add_argument("--widths", default="8,12,16")
    ap.add_argument("--batches", default="1,16")
    ap.add_argument("--draws", type=int, default=4)
    ap.add_argument("--hreq", type=int, default=2, help="card parts: requests checked vs the fp32 host tree")
    ap.add_argument("--prefix", type=int, default=512)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--iters", type=int, default=20)
    ap.add_argument("--layer", type=int, default=48)
    ap.add_argument("--rank", type=int, default=0)
    ap.add_argument("--acts", default="/home/galbloch/sgl-tp/agent-gdn/study/acts.pt")
    ap.add_argument("--backend", default="eager")
    ap.add_argument("--profile", action="store_true")
    ap.add_argument("--rounds", type=int, default=100)
    ap.add_argument("--vary", action="store_true", help="deferred: width per round drawn from --widths")
    ap.add_argument("--fold-depth", type=int, default=0, help="deferred: fixed commit depth bucket (0: per path)")
    ap.add_argument("--max-depth", type=int, default=None, help="deferred: max tree depth")
    ap.add_argument("--fold-form", default="fold2", choices=["fold2", "fold"])
    ap.add_argument("--time-iters", type=int, default=0, help="deferred (card): steady-state timing calls")
    ap.add_argument("--device-index", type=int, default=0)
    ap.add_argument("--no-card-materialize", action="store_true", help="deferred (card): skip the final card commit")
    ap.add_argument("--cpu-dry-run", action="store_true")
    ap.add_argument("--layers", type=int, default=48, help="dcommit_layers: layer commits per round")
    ap.add_argument("--freeze-timing", action="store_true",
                    help="dverify / dcommit_layers / deferred: no self-test re-checks inside the timed calls")
    ap.add_argument("--chain", action="store_true", help="every tree an n-node chain (DFlash2 K=1 shape)")
    ap.add_argument("--allow-known-wrong", action="store_true",
                    help="dcommit_serving: run the raw-layout commit (the pf3 known-wrong form; needs the user's OK)")
    args = ap.parse_args()
    CHAIN[0] = args.chain
    if args.part == "cpureal":
        cpu_real(args)
        return
    global _sync
    if args.cpu_dry_run:
        device = torch.device("cpu")
        _sync = lambda: None  # noqa: E731
    else:
        import torch_spyre

        torch_spyre._autoload()
        from torch_spyre.ops.fallbacks import FallbackWarning

        warnings.simplefilter("error", FallbackWarning)
        torch.spyre.set_device(args.device_index)
        device = torch.device("spyre")
    mark(f"start part={args.part} n={args.n} B={args.B} device={device}")
    fn = {"node": card_node, "dverify": card_dverify, "dcommit": card_dcommit,
          "dcommit_serving": card_dcommit_serving, "dcommit_layers": card_dcommit_layers, "deferred": run_deferred,
          "dfold": run_deferred}[args.part]  # dfold = the deferred rounds (fold2 by default; launch_cutter)
    result = fn(args, device)
    print("PROBE_RESULT=" + json.dumps(result), flush=True)
    mark("done")
    if result.get("stopped"):
        sys.exit(2)


if __name__ == "__main__":
    main()
