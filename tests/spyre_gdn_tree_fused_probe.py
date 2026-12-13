"""Card probe of the fused GDN tree verify (``gdn_tree_fused.py``), ONE graph per process.

Usage (card 0 only, nothing else on the cards, kernel cache off, one part per run):

    tests/run_spyre_gdn_tree_fused_probe.sh pick
    tests/run_spyre_gdn_tree_fused_probe.sh fused --mode chunk            # N=C=W=8 graph
    tests/run_spyre_gdn_tree_fused_probe.sh fused --mode window --width 16     # W=8 single graph
    tests/run_spyre_gdn_tree_fused_probe.sh fused --mode full --width 8
    tests/run_spyre_gdn_tree_fused_probe.sh fused --mode full --width 16
    tests/run_spyre_gdn_tree_fused_probe.sh fused --mode full --width 32

Parts:

* ``pick``  -- the one-hot candidate pick alone (``gdn_tree_fused._pick``):
  17 fp16 ``hi`` / ``lo`` / conv candidates, TP4 shapes, ``[N, C+N, 1, 1]``
  table. Must be bit exact (one nonzero term). Run first: it is the new op form.
* ``fused`` -- the production runner (``FusedTreeRunner.tree_verify``) on a real
  Qwen3.8-27B layer (TP4 rank), committed state = fp32 host state after
  ``--prefix`` real tokens, rows = the next real activations, a fixed EAGLE-like
  tree (``--tree``: eagle | chain | wide). Every node's y / state vs (a) the fp32
  host recurrence along its root path and (b) the node-by-node form on the host,
  both from the DL16 round trip (``x.to('spyre').cpu()``) of the uploaded inputs.
  ``--mode chunk`` runs the width-16 tree as 2 launches of the N=8 chunk graph.

A ``FallbackWarning`` is an error (filter set in code). Wrong numerics on the
first run stop the probe before any timed launch (bus-fence rule).
``--cpu-dry-run`` runs everything on the host (``--backend eager|inductor``);
``cpu_real_check`` is the card-free real-weight proof used by the tests.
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
from sglang_spyre_backend import gdn_tree_fused as fused  # noqa: E402

HK, HV, DK, DV = 4, 12, 128, 128

TREES = {
    # EAGLE-like width 8/16/32 (parent-first is not required; BFS reorders)
    "eagle8": [-1, 0, 0, 1, 1, 2, 3, 4],
    "eagle16": [-1, 0, 0, 0, 1, 1, 2, 3, 4, 4, 5, 6, 8, 9, 12, 13],
    "eagle32": [-1, 0, 0, 0, 1, 1, 2, 3, 4, 4, 5, 6, 8, 9, 12, 13,
                14, 14, 15, 16, 17, 18, 18, 19, 20, 21, 22, 23, 24, 25, 26, 28],
}


def mark(msg):
    print(f"PROBE_MARK {time.strftime('%H:%M:%S')} {msg}", flush=True)


def _sync():
    fn = getattr(torch, "spyre", None)
    fn = getattr(fn, "synchronize", None) if fn is not None else None
    if fn is not None:
        fn()


def _err(out, ref):
    d = out.float() - ref.float()
    r = ref.float()
    return {"max_abs": d.abs().max().item(),
            "rel_l2": (d.norm() / r.norm().clamp_min(1e-30)).item(),
            "finite": bool(torch.isfinite(out.float()).all())}


def tree_for(name, width):
    if name == "eagle":
        return TREES[f"eagle{width}"]
    if name == "chain":
        return list(range(-1, width - 1))
    if name == "wide":  # 4 children per node, BFS (still fits window 8 at width <= 8)
        return [-1 if i < 4 else (i - 4) // 4 for i in range(width)]
    raise ValueError(name)


# ---------------------------------------------------------------------------
# real layer helpers (gdn_numerics_study: HF snapshot + acts.pt)
# ---------------------------------------------------------------------------


def _real_layer(layer, rank, acts_path):
    import gdn_numerics_study as study

    cfg = study.text_config()
    w = study.layer_ranks(cfg, layer, 4)[rank]
    acts = torch.load(acts_path)["acts"][layer].float()
    return study, cfg, w, acts


def _proj(h, wt):  # Spyre projection output: fp16 operands, DL16 result
    return dev.round_dl16(h.half().float() @ wt.half().float().t()).half()


def _prefix_state(study, cfg, w, acts, prefix):
    c = w["conv_weight"].shape[0]
    conv_h, ssm_h = torch.zeros(1, c, 3), torch.zeros(1, w["num_v_heads"], w["dv"], w["dk"])
    for t in range(prefix):
        ref = study.host_step(w, _proj(acts[t : t + 1], w["in_proj_qkvz"])[None],
                              _proj(acts[t : t + 1], w["in_proj_ba"])[None], conv_h, ssm_h,
                              cfg.rms_norm_eps)
        conv_h, ssm_h = ref.conv_state, ref.ssm_state
    return conv_h, ssm_h


def _host_tree(study, cfg, w, parents, qkvz, ba_pad, conv0, ssm0):
    """fp32 host recurrence along each node's root path: [(y, conv, ssm)] per node."""
    hv = w["num_v_heads"]
    out = []
    for node in range(len(parents)):
        path, j = [], node
        while j >= 0:
            path.append(j)
            j = parents[j]
        conv, ssm = conv0, ssm0
        for r in reversed(path):
            ref = study.host_step(w, qkvz[None, r : r + 1].float(),
                                  torch.cat(dev.unpad_ba(ba_pad[None, r : r + 1], hv), -1).float(),
                                  conv, ssm, cfg.rms_norm_eps)
            conv, ssm = ref.conv_state, ref.ssm_state
        out.append((ref.output[0, 0], conv, ssm))
    return out


def _pools(conv_h, ssm_h):
    conv_pool = torch.zeros(2, conv_h.shape[1], 3, dtype=torch.float16)
    conv_pool[1] = conv_h[0].half()
    ssm_pool = torch.zeros(2, *ssm_h.shape[1:])
    ssm_pool[1] = ssm_h[0]
    return conv_pool, ssm_pool


def _compare(y, states, host, t):
    """Per-node errors of (y [R, D], per-row (conv, hi, lo)) vs the host tree."""
    e = {"y": [], "ssm": [], "conv_exact": []}
    for node in range(t):
        y_ref, conv_ref, ssm_ref = host[node]
        c_d, hi, lo = (x.to("cpu") for x in states[node])
        e["y"].append(_err(y[node : node + 1].float(), y_ref[None]))
        e["ssm"].append(_err(dev.join_hilo(hi, lo), ssm_ref))
        e["conv_exact"].append(bool(torch.equal(dev.conv_state_from_device(c_d).float(), conv_ref)))
    return {"y_rel_max": max(x["rel_l2"] for x in e["y"]),
            "ssm_rel_max": max(x["rel_l2"] for x in e["ssm"]),
            "finite": all(x["finite"] for x in e["y"] + e["ssm"]),
            "conv_exact": all(e["conv_exact"])}


def _states_equal(sa, sb):
    return all(torch.equal(a.to("cpu"), b.to("cpu")) for x, y in zip(sa, sb) for a, b in zip(x, y))


# ---------------------------------------------------------------------------
# card-free real-weight proof (tests, --cpu-dry-run)
# ---------------------------------------------------------------------------


def cpu_real_check(layer=48, rank=0, widths=(8, 16, 32), trees=3, prefix=256,
                   acts="study/acts.pt", backend="eager", modes=fused.MODES, seed=0):
    """Real Qwen3.8 layer on the host: fused (eager or inductor) vs the node-by-node
    store vs the fp32 host tree, random EAGLE-like trees per width."""
    from test_gdn_tree_fused import random_tree

    study, cfg, w, acts_t = _real_layer(layer, rank, acts)
    conv_h, ssm_h = _prefix_state(study, cfg, w, acts_t, prefix)
    conv_pool, ssm_pool = _pools(conv_h, ssm_h)
    hv = w["num_v_heads"]
    gen = torch.Generator().manual_seed(seed)
    graph = None
    compile_s = {}
    if backend != "eager":
        _emulate_casts()
        graph = torch.compile(fused.fused_tree_graph, backend=backend, fullgraph=True, dynamic=False)
    results = []
    for width in widths:
        rows = acts_t[prefix : prefix + width]
        qkvz = _proj(rows, w["in_proj_qkvz"])
        ba = study.pad_ba(_proj(rows, w["in_proj_ba"]), hv)
        for k in range(trees):
            parents = tree_for("eagle", width) if k == 0 else random_tree(width, gen)
            node = dev.DeviceGDNStates("cpu")
            y_node = node.tree_verify(0, w["params"], 1, qkvz, ba, parents, conv_pool, ssm_pool)
            host = _host_tree(study, cfg, w, parents, qkvz, ba, conv_h, ssm_h)
            for mode in modes:
                store = dev.DeviceGDNStates("cpu")
                run = fused.FusedTreeRunner(mode, graph=graph)
                t0 = time.perf_counter()
                y = run.tree_verify(store, 0, w["params"], 1, qkvz, ba, parents, conv_pool, ssm_pool)
                dt = time.perf_counter() - t0
                plan_kind = run.plan(parents, qkvz.shape[0])[0]
                key = (mode, plan_kind, width)
                if graph is not None and key not in compile_s:
                    compile_s[key] = dt
                st = store.pending[0][1]
                r = {"width": width, "tree": k, "mode": mode, "plan": plan_kind,
                     "launches": run.launches, "parents": parents,
                     "fused_vs_node_bitexact": bool(torch.equal(y, y_node))
                     and _states_equal(st, node.pending[0][1])}
                if not r["fused_vs_node_bitexact"]:  # inductor: report the distance instead
                    r["fused_vs_node_y_rel"] = _err(y[:width], y_node[:width])["rel_l2"]
                    r["fused_vs_node_ssm_rel"] = max(
                        _err(dev.join_hilo(a[1], a[2]), dev.join_hilo(b[1], b[2]))["rel_l2"]
                        for a, b in zip(st, node.pending[0][1]))
                cmp = _compare(y, st, host, width)
                r.update(y_rel_vs_fp32=cmp["y_rel_max"], ssm_rel_vs_fp32=cmp["ssm_rel_max"],
                         conv_exact=cmp["conv_exact"], finite=cmp["finite"])
                # accepted-node commit: deepest node, then one more decode
                step = max(range(width), key=lambda i: _depth(parents, i))
                store.commit(1, step)
                node2 = dev.DeviceGDNStates("cpu")
                node2.tree_verify(0, w["params"], 1, qkvz, ba, parents, conv_pool, ssm_pool)
                node2.commit(1, step)
                nxt = acts_t[prefix + width : prefix + width + 1]
                q1 = torch.cat([_proj(nxt, w["in_proj_qkvz"]),
                                torch.zeros(7, qkvz.shape[1], dtype=qkvz.dtype)])
                b1 = torch.cat([study.pad_ba(_proj(nxt, w["in_proj_ba"]), hv),
                                torch.zeros(7, ba.shape[1], dtype=ba.dtype)])
                y1 = store.decode(0, w["params"], 1, q1, b1, conv_pool, ssm_pool)
                y1n = node2.decode(0, w["params"], 1, q1, b1, conv_pool, ssm_pool)
                r["commit_step"] = step
                r["commit_decode_equal_node"] = bool(torch.equal(y1, y1n)) if graph is None else \
                    _err(y1, y1n)["rel_l2"]
                results.append(r)
                print("CPU_REAL " + json.dumps({k2: v for k2, v in r.items() if k2 != "parents"}),
                      flush=True)
    if compile_s:
        print("CPU_COMPILE_S " + json.dumps({f"{m}/{p}/w{wd}": round(v, 1)
                                             for (m, p, wd), v in compile_s.items()}), flush=True)
    return results


def _emulate_casts():
    """CPU inductor: round fused fp16 intermediates like the card does. Without it
    inductor keeps them in fp32, the in-graph (hi, lo) split yields lo = 0 and the
    state loses its low half (1e-4 error; a CPU-inductor artifact, not the card)."""
    import torch._inductor.config as icfg

    icfg.emulate_precision_casts = True


def _depth(parents, i):
    d = 0
    while parents[i] >= 0:
        i, d = parents[i], d + 1
    return d


# ---------------------------------------------------------------------------
# card parts
# ---------------------------------------------------------------------------


def _run_pick(device, compile_fn):
    g = torch.Generator().manual_seed(0)
    n, c = 16, 1
    cands = []
    for _ in range(c + n):  # DL16-exact fp16 values (the device stores DL16)
        cands.append(tuple(dev.round_dl16(x).half() for x in (
            torch.randn(1, 3, 2 * HK * DK + HV * DV, generator=g),
            torch.randn(1, HV, DV, DK, generator=g),
            torch.randn(1, HV, DV, DK, generator=g))))
    plan = fused.make_plan(TREES["eagle16"], n, n)
    parsel = plan.parsel()
    # all 16 slots' picks against the full candidate list (slot s sees c + s)
    flat = [t for cd in cands for t in cd]

    def fn(parsel, *flat):
        cl = [tuple(flat[3 * i : 3 * i + 3]) for i in range(len(flat) // 3)]
        out = []
        for s in range(n):
            idx = list(range(0, c + s))
            out.extend(fused._pick(parsel, s, cl, idx, k) for k in range(3))
        return tuple(out)

    host = fn(parsel, *flat)
    dev_in = [parsel.to(device)] + [t.to(device) for t in flat]
    rt = [t.to("cpu") for t in dev_in]  # DL16 round trip of the inputs
    ref = fn(*rt)
    mark("pick: inputs on device")
    out = compile_fn(fn)(*dev_in)
    _sync()
    mark("pick: compiled + run")
    exact = [bool(torch.equal(o.to("cpu"), r)) for o, r in zip(out, ref)]
    expect = [bool(torch.equal(h, cands[plan.slot_parent[s]][k])) for s in range(n) for k in range(3)
              for h in [host[3 * s + k]]]
    return {"part": "pick", "all_exact": all(exact), "n_exact": sum(exact), "n": len(exact),
            "host_selects_parent": all(expect)}


def _run_fused(args, device, compile_backend):
    study, cfg, w, acts = _real_layer(args.layer, args.rank, args.acts)
    width = args.width  # tree width; --mode chunk runs it as ceil(width / 8) launches of the N=8 graph
    parents = tree_for(args.tree, width)
    conv_h, ssm_h = _prefix_state(study, cfg, w, acts, args.prefix)
    rows = acts[args.prefix : args.prefix + width]
    qkvz = _proj(rows, w["in_proj_qkvz"])
    ba = study.pad_ba(_proj(rows, w["in_proj_ba"]), w["num_v_heads"])
    if args.rows > width:
        qkvz = torch.cat([qkvz, qkvz.new_zeros(args.rows - width, qkvz.shape[1])])
        ba = torch.cat([ba, ba.new_zeros(args.rows - width, ba.shape[1])])
    conv_pool, ssm_pool = _pools(conv_h, ssm_h)
    q_d, ba_d = qkvz.to(device), ba.to(device)
    # references from the DL16 round trip of what the card holds
    q_rt, ba_rt = q_d.to("cpu"), ba_d.to("cpu")
    hi_rt, lo_rt = (t.to(device).to("cpu") for t in dev.split_hilo(ssm_pool[1:2], dl16=True))
    ssm0 = dev.join_hilo(hi_rt, lo_rt)
    conv0 = dev.conv_state_to_device(conv_pool[1:2]).to(device).to("cpu")
    conv0 = dev.conv_state_from_device(conv0).float()
    host = _host_tree(study, cfg, w, parents, q_rt, ba_rt, conv0, ssm0)
    node = dev.DeviceGDNStates("cpu")  # node-by-node form on the host, same start state
    cp_rt, sp_rt = conv_pool.clone(), ssm_pool.clone()
    sp_rt[1] = ssm0[0]
    y_node = node.tree_verify(0, w["params"], 1, q_rt, ba_rt, parents, cp_rt, sp_rt)
    mark("fused: references done")

    graph = None
    if compile_backend is not None:
        _emulate_casts()
        graph = torch.compile(fused.fused_tree_graph, backend=compile_backend, fullgraph=True,
                              dynamic=False)
    run = fused.FusedTreeRunner(args.mode, graph=graph)
    kind, plan = run.plan(parents, qkvz.shape[0])
    store = dev.DeviceGDNStates(device)
    mark(f"fused: mode={args.mode} plan={kind} width={width} slots={plan.n_slots} "
         f"select_terms={plan.select_terms}")
    t0 = time.perf_counter()
    y = run.tree_verify(store, 0, w["params"], 1, q_d, ba_d, parents, conv_pool, ssm_pool)
    _sync()
    first_s = time.perf_counter() - t0
    mark("fused: compiled + first verify done")
    y = y.to("cpu")
    st = store.pending[0][1]
    res = {"part": "fused", "mode": args.mode, "plan": kind, "width": width, "tree": args.tree,
           "parents": parents, "layer": args.layer, "rank": args.rank,
           "launches_per_verify": run.launches, "compile_plus_first_s": round(first_s, 1),
           "vs_fp32": _compare(y, st, host, width),
           "vs_node_y": _err(y[:width].float(), y_node[:width].float()),
           "vs_node_ssm_rel_max": max(_err(dev.join_hilo(h.to("cpu"), lo.to("cpu")),
                                           dev.join_hilo(hn, ln))["rel_l2"]
                                      for (_, h, lo), (_, hn, ln) in zip(st, node.pending[0][1])),
           "pad_rows_zero": bool(y[width:].abs().max() == 0) if y.shape[0] > width else True}
    if (not res["vs_fp32"]["finite"] or res["vs_fp32"]["ssm_rel_max"] > 1e-2
            or res["vs_fp32"]["y_rel_max"] > 5e-2):
        res["stopped"] = "wrong numerics on first verify"
        return res
    times = []
    for _ in range(args.iters):
        _sync()
        t0 = time.perf_counter()
        run.tree_verify(store, 0, w["params"], 1, q_d, ba_d, parents, conv_pool, ssm_pool)
        _sync()
        times.append((time.perf_counter() - t0) * 1e3)
    res["verify_ms_per_layer_median"] = statistics.median(times)
    res["verify_ms_per_layer_min"] = min(times)
    # commit the deepest node; the next decode then continues from it
    step = max(range(width), key=lambda i: _depth(parents, i))
    store.commit(1, step)
    c_d, hi, lo = (t.to("cpu") for t in store.entries[(0, 1)])
    res["commit_ssm_rel_vs_fp32"] = _err(dev.join_hilo(hi, lo), host[step][2])["rel_l2"]
    res["commit_conv_exact"] = bool(torch.equal(dev.conv_state_from_device(c_d).float(), host[step][1]))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", default="fused", choices=["pick", "fused", "cpureal"])
    ap.add_argument("--mode", default="full", choices=list(fused.MODES))
    ap.add_argument("--width", type=int, default=16)
    ap.add_argument("--rows", type=int, default=0, help="row bucket R (default: width)")
    ap.add_argument("--tree", default="eagle", choices=["eagle", "chain", "wide"])
    ap.add_argument("--prefix", type=int, default=512)
    ap.add_argument("--iters", type=int, default=30)
    ap.add_argument("--layer", type=int, default=48)
    ap.add_argument("--rank", type=int, default=0)
    ap.add_argument("--acts", default="study/acts.pt")
    ap.add_argument("--device-index", type=int, default=0)
    ap.add_argument("--cpu-dry-run", action="store_true")
    ap.add_argument("--backend", default="eager", help="cpu-dry-run / cpureal: eager | inductor")
    ap.add_argument("--widths", default="8,16,32", help="cpureal")
    ap.add_argument("--trees", type=int, default=3, help="cpureal")
    ap.add_argument("--modes", default="full,window,chunk", help="cpureal")
    args = ap.parse_args()
    if args.part == "cpureal":
        cpu_real_check(args.layer, args.rank, tuple(int(x) for x in args.widths.split(",")),
                       args.trees, args.prefix, args.acts, args.backend,
                       tuple(args.modes.split(",")))
        return

    global _sync
    if args.cpu_dry_run:
        device = torch.device("cpu")
        backend = None if args.backend == "eager" else args.backend
        _sync = lambda: None  # noqa: E731
    else:
        import torch_spyre

        torch_spyre._autoload()
        from torch_spyre.ops.fallbacks import FallbackWarning

        warnings.simplefilter("error", FallbackWarning)  # in code: -W on the command line is ignored
        torch.spyre.set_device(args.device_index)
        device = torch.device("spyre")
        backend = None  # FusedTreeRunner's compiled_graph() (inductor on Spyre, guard skip per env)
    args.rows = max(args.rows, args.width)
    mark(f"start part={args.part} mode={args.mode} width={args.width} device={device}")
    if args.part == "pick":
        cf = (lambda f: f) if backend is None and args.cpu_dry_run else \
            (lambda f: torch.compile(f, dynamic=False, fullgraph=True,
                                     **({} if backend is None else {"backend": backend})))
        result = _run_pick(device, cf)
    else:
        result = _run_fused(args, device, backend)
    print("PROBE_RESULT=" + json.dumps(result), flush=True)
    mark("done")
    if result.get("stopped"):
        sys.exit(2)


if __name__ == "__main__":
    main()
