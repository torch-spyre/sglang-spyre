"""Card probe of the level-batched GDN tree verify (``gdn_tree_levels.py``), ONE graph per process.

Usage (card 0 only, nothing else on the cards, kernel cache off, one part per run):

    tests/run_spyre_gdn_tree_levels_probe.sh level --k 1                  # (1, 1): the node graph form
    tests/run_spyre_gdn_tree_levels_probe.sh level --k 4                  # (4, 1): 4 distinct parents
    tests/run_spyre_gdn_tree_levels_probe.sh level --k 4 --form fanout    # (1, 4): 4 children of one parent
    tests/run_spyre_gdn_tree_levels_probe.sh level --k 8
    tests/run_spyre_gdn_tree_levels_probe.sh level --k 16
    tests/run_spyre_gdn_tree_levels_probe.sh tree --width 16 --shapes 1x1,1x4,4x1   # several graphs:
        # only after every shape it lists has passed its own `level` run

Parts:

* ``level`` -- one level graph of shape ``(P, c)`` (``--form distinct``: ``(k, 1)``, ``fanout``:
  ``(1, k)``, ``grid``: ``(k/2, 2)``) on a real Qwen3.8-27B layer (TP4 rank): the parents are
  ``P`` distinct real states (the fp32 host state after ``prefix + p`` real tokens), every slot a
  different real activation row, the last slot a padding slot (zero row). Every slot's y / state vs
  (a) the fp32 host step from its parent and (b) the same graph run eagerly on the host (= the
  node-by-node form, bit-exact on CPU), all from the DL16 round trip (``x.to('spyre').cpu()``) of
  the uploaded inputs. Then ``--iters`` timed launches: ms per launch and per slot.
* ``tree`` -- the production runner (``LevelTreeRunner.tree_verify``) on a fixed EAGLE-like tree,
  all its level launches, vs the fp32 host tree and the node form on the host; ms per layer.
  It compiles one graph per shape in the plan (printed first); run it only when all of them passed.
* ``cpureal`` -- card-free real-weight proof (tests): levels vs node-by-node, bit-exact.

A ``FallbackWarning`` is an error (filter set in code). Wrong numerics on the first run stop the
probe before any timed launch (bus-fence rule). ``--cpu-dry-run`` runs everything on the host.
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
from sglang_spyre_backend import gdn_tree_levels as lvl  # noqa: E402

TREES = {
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
    if name == "wide":
        return [-1] + [0 if i < 5 else (i - 1) // 4 for i in range(1, width)]
    raise ValueError(name)


def _depth(parents, i):
    d = 0
    while parents[i] >= 0:
        i, d = parents[i], d + 1
    return d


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


def _host_states(study, cfg, w, acts, upto, keep_from):
    """fp32 host (conv, ssm) after ``n`` real tokens for ``n`` in ``keep_from .. upto``."""
    c = w["conv_weight"].shape[0]
    conv_h, ssm_h = torch.zeros(1, c, 3), torch.zeros(1, w["num_v_heads"], w["dv"], w["dk"])
    out = {}
    if keep_from == 0:
        out[0] = (conv_h, ssm_h)
    for t in range(upto):
        ref = study.host_step(w, _proj(acts[t : t + 1], w["in_proj_qkvz"])[None],
                              _proj(acts[t : t + 1], w["in_proj_ba"])[None], conv_h, ssm_h,
                              cfg.rms_norm_eps)
        conv_h, ssm_h = ref.conv_state, ref.ssm_state
        if t + 1 >= keep_from:
            out[t + 1] = (conv_h, ssm_h)
    return out


def _host_step(study, cfg, w, qkvz_row, ba_row_pad, conv, ssm):
    hv = w["num_v_heads"]
    ref = study.host_step(w, qkvz_row[None].float(),
                          torch.cat(dev.unpad_ba(ba_row_pad[None], hv), -1).float(), conv, ssm,
                          cfg.rms_norm_eps)
    return ref.output[0, 0], ref.conv_state, ref.ssm_state


def _host_tree(study, cfg, w, parents, qkvz, ba_pad, conv0, ssm0):
    out = []
    for node in range(len(parents)):
        path, j = [], node
        while j >= 0:
            path.append(j)
            j = parents[j]
        conv, ssm = conv0, ssm0
        for r in reversed(path):
            y, conv, ssm = _host_step(study, cfg, w, qkvz[r : r + 1], ba_pad[r : r + 1], conv, ssm)
        out.append((y, conv, ssm))
    return out


def _pools(conv_h, ssm_h):
    conv_pool = torch.zeros(2, conv_h.shape[1], 3, dtype=torch.float16)
    conv_pool[1] = conv_h[0].half()
    ssm_pool = torch.zeros(2, *ssm_h.shape[1:])
    ssm_pool[1] = ssm_h[0]
    return conv_pool, ssm_pool


def _compare(y, states, host, t):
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


def _emulate_casts():
    """CPU inductor: round fused fp16 intermediates like the card (else lo = 0 in the hi/lo split)."""
    import torch._inductor.config as icfg

    icfg.emulate_precision_casts = True


# ---------------------------------------------------------------------------
# card-free real-weight proof (tests)
# ---------------------------------------------------------------------------


def cpu_real_check(layer=48, rank=0, widths=(8, 16, 32), trees=3, prefix=256,
                   acts="study/acts.pt", backend="eager", shapes=None, seed=0):
    """Real Qwen3.8 layer on the host: level runner (eager or CPU inductor) vs the node-by-node
    store vs the fp32 host tree, EAGLE-like trees per width; commit + next decode."""
    from test_gdn_tree_levels import eagle_tree, random_tree

    study, cfg, w, acts_t = _real_layer(layer, rank, acts)
    conv_h, ssm_h = _host_states(study, cfg, w, acts_t, prefix, prefix)[prefix]
    conv_pool, ssm_pool = _pools(conv_h, ssm_h)
    hv = w["num_v_heads"]
    gen = torch.Generator().manual_seed(seed)
    graph, cache, compile_s = None, {}, {}
    if backend != "eager":
        _emulate_casts()

        def graph(shape):
            if shape not in cache:
                cache[shape] = torch.compile(lvl.shape_graph(shape), backend=backend, fullgraph=True,
                                             dynamic=False)
            return cache[shape]
    results = []
    for width in widths:
        rows = acts_t[prefix : prefix + width]
        qkvz = _proj(rows, w["in_proj_qkvz"])
        ba = study.pad_ba(_proj(rows, w["in_proj_ba"]), hv)
        for k in range(trees):
            if k == 0:
                parents = tree_for("eagle", width)
            elif k % 2:
                parents = eagle_tree(width, gen)
            else:
                parents = random_tree(width, gen)
            node = dev.DeviceGDNStates("cpu")
            y_node = node.tree_verify(0, w["params"], 1, qkvz, ba, parents, conv_pool, ssm_pool)
            host = _host_tree(study, cfg, w, parents, qkvz, ba, conv_h, ssm_h)
            store = dev.DeviceGDNStates("cpu")
            run = lvl.LevelTreeRunner(shapes, graph=graph)
            before = set(cache)
            t0 = time.perf_counter()
            y = run.tree_verify(store, 0, w["params"], 1, qkvz, ba, parents, conv_pool, ssm_pool)
            dt = time.perf_counter() - t0
            plan = run.plan(parents, qkvz.shape[0])
            new = set(cache) - before
            if new:
                compile_s[f"w{width}t{k}:" + ",".join(f"{p}x{c}" for p, c in sorted(new))] = round(dt, 1)
            st = store.pending[0][1]
            r = {"width": width, "tree": k, "depth": plan.depth, "launches": len(plan.launches),
                 "slots": plan.slots, "shapes": [f"{a}x{b}" for a, b in (lc.shape for lc in plan.launches)],
                 "parents": parents,
                 "levels_vs_node_bitexact": bool(torch.equal(y, y_node)) and _states_equal(st, node.pending[0][1])}
            if not r["levels_vs_node_bitexact"]:
                r["levels_vs_node_y_rel"] = _err(y[:width], y_node[:width])["rel_l2"]
                r["levels_vs_node_ssm_rel"] = max(
                    _err(dev.join_hilo(a[1], a[2]), dev.join_hilo(b[1], b[2]))["rel_l2"]
                    for a, b in zip(st, node.pending[0][1]))
                r["levels_vs_node_conv_exact"] = all(torch.equal(a[0], b[0]) for a, b in zip(st, node.pending[0][1]))
            cmp = _compare(y, st, host, width)
            r.update(y_rel_vs_fp32=cmp["y_rel_max"], ssm_rel_vs_fp32=cmp["ssm_rel_max"],
                     conv_exact=cmp["conv_exact"], finite=cmp["finite"])
            # commit the deepest node, then one decode and a second verify round from it
            step = max(range(width), key=lambda i: _depth(parents, i))
            store.commit(1, step)
            node.commit(1, step)
            nxt = acts_t[prefix + width : prefix + width + 1]
            q1 = torch.cat([_proj(nxt, w["in_proj_qkvz"]), torch.zeros(7, qkvz.shape[1], dtype=qkvz.dtype)])
            b1 = torch.cat([study.pad_ba(_proj(nxt, w["in_proj_ba"]), hv),
                            torch.zeros(7, ba.shape[1], dtype=ba.dtype)])
            y1 = store.decode(0, w["params"], 1, q1, b1, conv_pool, ssm_pool)
            y1n = node.decode(0, w["params"], 1, q1, b1, conv_pool, ssm_pool)
            y2 = run.tree_verify(store, 0, w["params"], 1, qkvz, ba, parents, conv_pool, ssm_pool)
            y2n = node.tree_verify(0, w["params"], 1, qkvz, ba, parents, conv_pool, ssm_pool)
            r["commit_step"] = step
            if graph is None:
                r["commit_decode_equal_node"] = bool(torch.equal(y1, y1n)) and bool(torch.equal(y2, y2n)) \
                    and _states_equal(store.pending[0][1], node.pending[0][1])
            else:
                r["commit_decode_equal_node"] = max(_err(y1, y1n)["rel_l2"], _err(y2, y2n)["rel_l2"])
            results.append(r)
            print("CPU_REAL " + json.dumps({k2: v for k2, v in r.items() if k2 != "parents"}), flush=True)
    if compile_s:
        print("CPU_COMPILE_S " + json.dumps(compile_s), flush=True)
    return results


def cpu_explain(shapes=None, layer=48, rank=0, rows=16):
    """Dynamo explain of every level shape at the real TP4 rank shapes: graphs / breaks / FX ops."""
    import gdn_numerics_study as study
    import torch._dynamo as dynamo

    cfg = study.text_config()
    w = study.layer_ranks(cfg, layer, 4)[rank]
    p = w["params"]
    store = dev.DeviceGDNStates("cpu")
    _, tensors = store.layer_params(0, p)
    g = torch.Generator().manual_seed(0)
    width = 2 * p.num_k_heads * p.head_k_dim + 2 * p.num_v_heads * p.head_v_dim
    qkvz = torch.randn(rows, width, generator=g).half()
    ba = torch.randn(rows, dev.ba_layout(p.num_v_heads)[0], generator=g).half()
    y0 = torch.zeros(rows, p.num_v_heads * p.head_v_dim, dtype=torch.float16)
    out = {}
    for shp in shapes or lvl.DEFAULT_SHAPES:
        n_par, n_ch = shp
        states = []
        for _ in range(n_par):
            hi, lo = dev.split_hilo(0.1 * torch.randn(1, p.num_v_heads, p.head_v_dim, p.head_k_dim, generator=g))
            states += [torch.randn(1, 3, p.conv_dim, generator=g).half(), hi, lo]
        rowsel = lvl.Launch(n_par, n_ch, tuple(range(n_par)), tuple(range(n_par * n_ch))).rowsel(rows)
        dynamo.reset()
        ex = dynamo.explain(lvl.shape_graph(shp))(qkvz, ba, rowsel, y0, states, list(tensors), n_ch,
                                                  p.num_k_heads, p.num_v_heads, p.head_k_dim,
                                                  p.head_v_dim, p.norm_eps)
        nodes = sum(len(gm.graph.nodes) for gm in ex.graphs)
        out[f"{n_par}x{n_ch}"] = {"graphs": ex.graph_count, "breaks": ex.graph_break_count, "fx_nodes": nodes}
        print("CPU_EXPLAIN " + json.dumps({f"{n_par}x{n_ch}": out[f"{n_par}x{n_ch}"]}), flush=True)
    return out


# ---------------------------------------------------------------------------
# card parts
# ---------------------------------------------------------------------------


def _form_shape(k, form):
    if form == "distinct":
        return (k, 1)
    if form == "fanout":
        return (1, k)
    if form == "grid":
        if k < 2:
            raise ValueError("--form grid needs k >= 2")
        return (k // 2, 2)
    raise ValueError(form)


def _run_level(args, device, backend):
    study, cfg, w, acts = _real_layer(args.layer, args.rank, args.acts)
    n_par, n_ch = _form_shape(args.k, args.form)
    k = n_par * n_ch
    rows = max(args.rows, k)
    hv = w["num_v_heads"]
    hs = _host_states(study, cfg, w, acts, args.prefix + n_par - 1, args.prefix)
    base = args.prefix + n_par  # activation rows after every parent's prefix
    qkvz = _proj(acts[base : base + rows], w["in_proj_qkvz"])
    ba = study.pad_ba(_proj(acts[base : base + rows], w["in_proj_ba"]), hv)
    # slot s -> row (rows permuted so the select is not the identity); the last slot pads (k > 1)
    perm = torch.randperm(rows, generator=torch.Generator().manual_seed(1)).tolist()
    slot_rows = [perm[s] for s in range(k)]
    if k > 1:
        slot_rows[-1] = -1
    launch = lvl.Launch(n_par, n_ch, tuple(range(n_par)), tuple(slot_rows))
    rowsel = launch.rowsel(rows)
    # parent states as the card holds them (DL16) and their round trip
    par_host = []
    for p in range(n_par):
        conv_h, ssm_h = hs[args.prefix + p]
        conv = dev.conv_state_to_device(conv_h.half())
        hi, lo = dev.split_hilo(ssm_h, dl16=device.type != "cpu")
        par_host.append((conv, hi, lo))
    store = dev.DeviceGDNStates(device)
    _, tensors = store.layer_params(0, w["params"])
    flat_d = [t.to(device) for st in par_host for t in st]
    q_d, ba_d, rs_d = qkvz.to(device), ba.to(device), rowsel.to(device)
    p = w["params"]
    out_dim = p.num_v_heads * p.head_v_dim
    y0_d = torch.zeros(rows, out_dim, dtype=torch.float16).to(device)
    static = (n_ch, p.num_k_heads, p.num_v_heads, p.head_k_dim, p.head_v_dim, p.norm_eps)
    rt = lambda t: t.to("cpu")  # noqa: E731  (the DL16 round trip)
    flat_rt = [rt(t) for t in flat_d]
    q_rt, ba_rt, rs_rt, y0_rt = rt(q_d), rt(ba_d), rt(rs_d), rt(y0_d)
    params_rt = [rt(t) for t in tensors]
    ref = lvl.shape_graph((n_par, n_ch))(q_rt, ba_rt, rs_rt, y0_rt, flat_rt, params_rt, *static)
    host = []
    for s, r in enumerate(slot_rows):
        if r < 0:
            host.append(None)
            continue
        conv_d, hi_d, lo_d = flat_rt[3 * (s // n_ch) : 3 * (s // n_ch) + 3]
        host.append(_host_step(study, cfg, w, q_rt[r : r + 1], ba_rt[r : r + 1],
                               dev.conv_state_from_device(conv_d).float(), dev.join_hilo(hi_d, lo_d)))
    mark(f"level: references done shape={n_par}x{n_ch} slots={k} rows={rows}")
    fn = lvl.shape_graph((n_par, n_ch)) if device.type == "cpu" and backend is None else \
        lvl.compiled_graph((n_par, n_ch), backend)
    args_d = (q_d, ba_d, rs_d, y0_d, flat_d, list(tensors), *static)
    t0 = time.perf_counter()
    out = fn(*args_d)
    _sync()
    first_s = time.perf_counter() - t0
    mark("level: compiled + first launch done")
    out = [rt(t) for t in out]
    res = {"part": "level", "shape": f"{n_par}x{n_ch}", "slots": k, "rows": rows, "layer": args.layer,
           "compile_plus_first_s": round(first_s, 1), "n_outputs": len(out), "n_tensor_inputs":
           4 + len(flat_d) + len(tensors)}
    y = out[0]
    real = [s for s, r in enumerate(slot_rows) if r >= 0]
    e_y = [_err(y[slot_rows[s] : slot_rows[s] + 1], host[s][0][None]) for s in real]
    e_s = [_err(dev.join_hilo(out[2 + 3 * s], out[3 + 3 * s]), host[s][2]) for s in real]
    conv_ok = [bool(torch.equal(dev.conv_state_from_device(out[1 + 3 * s]).float(), host[s][1])) for s in real]
    res["vs_fp32"] = {"y_rel_max": max(e["rel_l2"] for e in e_y), "ssm_rel_max": max(e["rel_l2"] for e in e_s),
                      "finite": all(e["finite"] for e in e_y + e_s), "conv_exact": all(conv_ok)}
    res["vs_host_graph"] = {
        "y": _err(y, ref[0]),
        "ssm_rel_max": max(_err(dev.join_hilo(out[2 + 3 * s], out[3 + 3 * s]),
                                dev.join_hilo(ref[2 + 3 * s], ref[3 + 3 * s]))["rel_l2"] for s in real),
        "conv_exact": all(torch.equal(out[1 + 3 * s], ref[1 + 3 * s]) for s in real)}
    used = {r for r in slot_rows if r >= 0}
    res["unused_rows_zero"] = bool(all(y[r].abs().max() == 0 for r in range(rows) if r not in used))
    res["pad_slot_finite"] = bool(all(torch.isfinite(t.float()).all() for t in out[1 + 3 * (k - 1):])) \
        if k > 1 else True
    if (not res["vs_fp32"]["finite"] or res["vs_fp32"]["ssm_rel_max"] > 1e-2
            or res["vs_fp32"]["y_rel_max"] > 5e-2 or not res["vs_fp32"]["conv_exact"]):
        res["stopped"] = "wrong numerics on first launch"
        return res
    times = []
    for _ in range(args.iters):
        _sync()
        t0 = time.perf_counter()
        fn(*args_d)
        _sync()
        times.append((time.perf_counter() - t0) * 1e3)
    res["launch_ms_median"] = statistics.median(times)
    res["launch_ms_min"] = min(times)
    res["ms_per_slot_median"] = res["launch_ms_median"] / k
    # back-to-back launches without a sync in between (host pipelining, as in serving)
    _sync()
    t0 = time.perf_counter()
    for _ in range(args.iters):
        fn(*args_d)
    _sync()
    res["launch_ms_pipelined"] = (time.perf_counter() - t0) * 1e3 / args.iters
    return res


def _run_tree(args, device, backend):
    study, cfg, w, acts = _real_layer(args.layer, args.rank, args.acts)
    width = args.width
    parents = tree_for(args.tree, width)
    conv_h, ssm_h = _host_states(study, cfg, w, acts, args.prefix, args.prefix)[args.prefix]
    rows = max(args.rows, width)
    qkvz = _proj(acts[args.prefix : args.prefix + width], w["in_proj_qkvz"])
    ba = study.pad_ba(_proj(acts[args.prefix : args.prefix + width], w["in_proj_ba"]), w["num_v_heads"])
    if rows > width:
        qkvz = torch.cat([qkvz, qkvz.new_zeros(rows - width, qkvz.shape[1])])
        ba = torch.cat([ba, ba.new_zeros(rows - width, ba.shape[1])])
    conv_pool, ssm_pool = _pools(conv_h, ssm_h)
    q_d, ba_d = qkvz.to(device), ba.to(device)
    q_rt, ba_rt = q_d.to("cpu"), ba_d.to("cpu")
    hi_rt, lo_rt = (t.to(device).to("cpu") for t in dev.split_hilo(ssm_pool[1:2], dl16=True))
    ssm0 = dev.join_hilo(hi_rt, lo_rt)
    conv0 = dev.conv_state_from_device(dev.conv_state_to_device(conv_pool[1:2]).to(device).to("cpu")).float()
    host = _host_tree(study, cfg, w, parents, q_rt, ba_rt, conv0, ssm0)
    node = dev.DeviceGDNStates("cpu")
    cp_rt, sp_rt = conv_pool.clone(), ssm_pool.clone()
    sp_rt[1] = ssm0[0]
    y_node = node.tree_verify(0, w["params"], 1, q_rt, ba_rt, parents, cp_rt, sp_rt)
    shapes = lvl.parse_shapes(args.shapes) if args.shapes else None
    run = lvl.LevelTreeRunner(shapes, backend=backend)
    plan = run.plan(parents, rows)
    mark(f"tree: width={width} depth={plan.depth} launches={len(plan.launches)} slots={plan.slots} "
         f"shapes={sorted({f'{a}x{b}' for a, b in (lc.shape for lc in plan.launches)})}")
    store = dev.DeviceGDNStates(device)
    t0 = time.perf_counter()
    y = run.tree_verify(store, 0, w["params"], 1, q_d, ba_d, parents, conv_pool, ssm_pool)
    _sync()
    first_s = time.perf_counter() - t0
    mark("tree: compiled + first verify done")
    y = y.to("cpu")
    st = store.pending[0][1]
    res = {"part": "tree", "width": width, "tree": args.tree, "parents": parents, "depth": plan.depth,
           "launches_per_verify": len(plan.launches), "slots": plan.slots,
           "shapes": [f"{a}x{b}" for a, b in (lc.shape for lc in plan.launches)],
           "compile_plus_first_s": round(first_s, 1), "vs_fp32": _compare(y, st, host, width),
           "vs_node_y": _err(y[:width].float(), y_node[:width].float()),
           "vs_node_ssm_rel_max": max(_err(dev.join_hilo(h.to("cpu"), lo.to("cpu")), dev.join_hilo(hn, ln))["rel_l2"]
                                      for (_, h, lo), (_, hn, ln) in zip(st, node.pending[0][1])),
           "pad_rows_zero": bool(y[width:].abs().max() == 0) if y.shape[0] > width else True}
    if (not res["vs_fp32"]["finite"] or res["vs_fp32"]["ssm_rel_max"] > 1e-2
            or res["vs_fp32"]["y_rel_max"] > 5e-2 or not res["vs_fp32"]["conv_exact"]):
        res["stopped"] = "wrong numerics on first verify"
        return res
    # commit the deepest node, then a second verify whose root is a level-graph output (new root layout)
    step = max(range(width), key=lambda i: _depth(parents, i))
    store.commit(1, step)
    c_d, hi, lo = (t.to("cpu") for t in store.entries[(0, 1)])
    res["commit_ssm_rel_vs_fp32"] = _err(dev.join_hilo(hi, lo), host[step][2])["rel_l2"]
    res["commit_conv_exact"] = bool(torch.equal(dev.conv_state_from_device(c_d).float(), host[step][1]))
    t0 = time.perf_counter()
    run.tree_verify(store, 0, w["params"], 1, q_d, ba_d, parents, conv_pool, ssm_pool)
    _sync()
    res["second_root_layout_first_s"] = round(time.perf_counter() - t0, 1)
    times = []
    for _ in range(args.iters):
        _sync()
        t0 = time.perf_counter()
        run.tree_verify(store, 0, w["params"], 1, q_d, ba_d, parents, conv_pool, ssm_pool)
        _sync()
        times.append((time.perf_counter() - t0) * 1e3)
    res["verify_ms_per_layer_median"] = statistics.median(times)
    res["verify_ms_per_layer_min"] = min(times)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", default="level", choices=["level", "tree", "cpureal", "explain"])
    ap.add_argument("--k", type=int, default=4, help="level: slots (1, 2, 4, 8, 16)")
    ap.add_argument("--form", default="distinct", choices=["distinct", "fanout", "grid"])
    ap.add_argument("--width", type=int, default=16)
    ap.add_argument("--rows", type=int, default=16, help="row bucket R (at least k / width)")
    ap.add_argument("--tree", default="eagle", choices=["eagle", "chain", "wide"])
    ap.add_argument("--shapes", default="", help="tree / cpureal: PxC list (default: DEFAULT_SHAPES)")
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
    args = ap.parse_args()
    if args.part == "explain":
        cpu_explain(lvl.parse_shapes(args.shapes) if args.shapes else lvl.ALL_SHAPES, args.layer, args.rank)
        return
    if args.part == "cpureal":
        cpu_real_check(args.layer, args.rank, tuple(int(x) for x in args.widths.split(",")),
                       args.trees, args.prefix, args.acts, args.backend,
                       lvl.parse_shapes(args.shapes) if args.shapes else None)
        return

    global _sync
    if args.cpu_dry_run:
        device = torch.device("cpu")
        backend = None if args.backend == "eager" else args.backend
        if backend is not None:
            _emulate_casts()
        _sync = lambda: None  # noqa: E731
    else:
        import torch_spyre

        torch_spyre._autoload()
        from torch_spyre.ops.fallbacks import FallbackWarning

        warnings.simplefilter("error", FallbackWarning)  # in code: -W on the command line is ignored
        torch.spyre.set_device(args.device_index)
        device = torch.device("spyre")
        backend = None  # compiled_graph(): inductor on Spyre, guard skip per env
    mark(f"start part={args.part} k={args.k} form={args.form} width={args.width} device={device}")
    if args.part == "level":
        result = _run_level(args, device, backend)
    else:
        result = _run_tree(args, device, backend)
    print("PROBE_RESULT=" + json.dumps(result), flush=True)
    mark("done")
    if result.get("stopped"):
        sys.exit(2)


if __name__ == "__main__":
    main()
