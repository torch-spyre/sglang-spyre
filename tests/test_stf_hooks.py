"""Card-free: the STF-R E3 target hooks (``stf_hooks.py`` + the flag-gated lines in qwen3_5 / attention /
gdn_tree_delta) equal the host paths they replace.

1. RoPE: ``target_rot_rows`` (one-hot picks of a per-segment table) == ``build_rotation_cache(...)[positions]``.
2. Mask: ``target_mask_stacks`` == ``SpyreAttentionMetadataBuilder._build_attention_mask`` with tree masks (the
   host verify mask) on a hole-free layout, and == the visibility definition (prefix + valid slots + tree block)
   with no-move holes.
3. GDN: ``DeltaTreeRunner`` verify + commit (explicit and deferred fold2) with a ``DevicePlan`` built by
   ``stf_resident.adaptive_topology`` / ``delta_commit_selectors`` / ``fold_lagsel`` == the host-plan path for the
   same trees and accepted rows: y and committed states bit-equal.
Run with ``SPYRE_STF_RESIDENT=1`` (set below before the hook module is imported).
"""

from __future__ import annotations

import os
import pathlib
import sys
import types

os.environ["SPYRE_STF_RESIDENT"] = "1"

import pytest  # noqa: E402
import torch  # noqa: E402

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from sglang_spyre_backend import gdn_device as dev  # noqa: E402
from sglang_spyre_backend import gdn_tree_delta as dl  # noqa: E402
from sglang_spyre_backend import stf_hooks as H  # noqa: E402
from sglang_spyre_backend import stf_resident as S  # noqa: E402

F16 = torch.float16


def gen(seed):
    return torch.Generator().manual_seed(seed)


def _adaptive(g, bs, n=16):
    a = S.adaptive_consts(n, 7, 16)
    logits = torch.randn(bs, 7, 16, 16, generator=g) * 2.5
    logits[..., 0] += 3.0
    edges = S.edge_table(S.quantize_edge_scores(torch.log_softmax(logits, -1)))
    par, dep, cand, _ = S.adaptive_select(edges, a.u_slot, a.iota_s3, a.iota_l3, a.iota64, a.iota_r3, a.unit,
                                          a.negf3, a.par0, n, a.e, a.k)
    return a, par, dep


def _qwen_build_rotation_cache():
    """``qwen3_5.build_rotation_cache``, loaded from its source (importing qwen3_5 pulls in the Spyre device)."""
    import ast

    src = (pathlib.Path(__file__).resolve().parents[1] / "sglang_spyre_backend" / "qwen3_5.py").read_text()
    node = next(n for n in ast.parse(src).body if isinstance(n, ast.FunctionDef) and n.name == "build_rotation_cache")
    ns = {"torch": torch}
    exec(compile(ast.Module([node], []), "qwen3_5.py", "exec"), ns)
    return ns["build_rotation_cache"]


def test_rot_rows_equal_host_cache():
    build_rotation_cache = _qwen_build_rotation_cache()

    g = gen(1)
    hd, rot_dim, P = 256, 64, 5000
    ang = torch.arange(P)[:, None].float() * (1.0 / (1e7 ** (torch.arange(rot_dim // 2) / (rot_dim // 2))))[None]
    cos_sin = torch.cat([ang.cos(), ang.sin()], -1)
    cache = build_rotation_cache(cos_sin, hd).to(F16)
    for bs in (1, 3):
        a, par, dep = _adaptive(g, bs)
        p0 = torch.randint(100, 4000, (bs,), generator=g).tolist()
        table = H.target_rot_table(cos_sin, hd, p0, 128, cache=cache.float())
        delta = torch.randint(0, 50, (bs, 1), generator=g).half()
        iota_j = torch.arange(128, dtype=F16).reshape(1, 1, 128)
        got = H.target_rot_rows(delta, dep, a.eye_np, iota_j, table, 16)
        pos = torch.tensor([p0[b] + int(delta[b, 0]) + int(dep[b, i]) for b in range(bs) for i in range(16)])
        assert torch.equal(got, cache[pos].view(-1, 2, 2, hd // 2))


def _host_builder():
    from sglang_spyre_backend.spyre_attention import SpyreAttentionMetadataBuilder

    return types.SimpleNamespace(sliding_window=None, model_dtype=F16,
                                 build=SpyreAttentionMetadataBuilder._build_attention_mask)


def test_mask_stacks_equal_host_tree_mask_and_holes():
    g = gen(2)
    hb = _host_builder()
    n, bs_blk, rounds = 16, 64, 8
    slots = 64 * -(-rounds * n // 64)
    for prefix_len in (37, 128, 300):
        nb = -(-(prefix_len + slots) // bs_blk)
        for aligned_q in (16, 32):
            a, par, dep = _adaptive(g, 1)
            topo = S.adaptive_topology(par, dep, a.iota_col, a.iota_row, a.eye_np, a.root, a.nonroot, a.real,
                                       a.lanepos, a.iota_d4, a.q_nonnode, a.lag_r, a.lag_l,
                                       S.tree_consts(S.DEFAULT_TREE16, 1).shift_q,
                                       S.tree_consts(S.DEFAULT_TREE16, 1).conv_blk, a.eye5, n)
            tree_block = topo[5]  # [1, 16, 64]
            lay = H.mask_layout([prefix_len], slots, n, aligned_q, nb, bs_blk)
            place0 = torch.zeros(64, slots, dtype=F16)
            place0[torch.arange(n), torch.arange(n)] = 1
            # round 0 (no holes): the verify's keys are exactly the prefix + the 16 new rows
            seg = torch.matmul(tree_block, place0)
            got = H.target_mask_stacks(seg, lay.prefix, lay.place, lay.rowmap, lay.neg, nb, bs_blk)[0]
            tm = tree_block[0, :, :n].bool()
            want = hb.build(hb, torch.tensor([prefix_len + n]), torch.tensor([n]), True, aligned_q, nb * bs_blk, [tm])
            want = want[0].reshape(aligned_q, -1, bs_blk).transpose(0, 1).contiguous()
            assert torch.equal(got, want)
            # round 3 with no-move holes: visible = prefix + valid slots + this round's tree block at 3*16 + i
            valid = torch.zeros(1, slots, dtype=F16)
            valid[0, torch.randperm(3 * n, generator=g)[:20]] = 1
            place3 = torch.zeros(64, slots, dtype=F16)
            place3[torch.arange(n), 3 * n + torch.arange(n)] = 1
            seg = valid.unsqueeze(1) + torch.matmul(tree_block, place3)
            got = H.target_mask_stacks(seg, lay.prefix, lay.place, lay.rowmap, lay.neg, nb, bs_blk)[0]
            vis = torch.zeros(aligned_q, nb * bs_blk, dtype=torch.bool)
            for r in range(aligned_q):
                i = min(r, n - 1)
                vis[r, :prefix_len] = True
                vis[r, prefix_len + valid[0].nonzero().flatten()] = True
                vis[r, prefix_len + 3 * n + tm[i].nonzero().flatten()] = True
            want = torch.where(vis, torch.tensor(0.0, dtype=F16), torch.tensor(torch.finfo(F16).min, dtype=F16))
            assert torch.equal(got, want.reshape(aligned_q, nb, bs_blk).transpose(0, 1).contiguous())


def _gdn_case(g, bs, n=16):
    hk, hv, dk, dv, K = 1, 2, 64, 64, 4
    C = 2 * hk * dk + hv * dv
    p = dev.prepare_device_params(conv_weight=torch.randn(C, 1, K, generator=g) * 0.3,
                                  A_log=torch.log(torch.rand(hv, generator=g) * 15 + 1),
                                  dt_bias=torch.randn(hv, generator=g) * 0.1, norm_weight=torch.ones(dv),
                                  norm_eps=1e-6, num_k_heads=hk, num_v_heads=hv, head_k_dim=dk, head_v_dim=dv)
    W = 2 * hk * dk + 2 * hv * dv
    BA = dev.ba_layout(hv)[0]
    qkvz = (torch.randn(bs * n, W, generator=g) * 0.5).float()
    ba = (torch.randn(bs * n, BA, generator=g) * 0.5).float()
    conv_pool = torch.randn(bs, C, K - 1, generator=g) * 0.1
    ssm_pool = torch.randn(bs, hv, dv, dk, generator=g) * 0.01
    return p, qkvz, ba, conv_pool, ssm_pool


@pytest.mark.parametrize("bs", [1, 3])
def test_delta_runner_device_plan_equals_host_plan(bs):
    g = gen(10 + bs)
    n = 16
    c = S.tree_consts(S.DEFAULT_TREE16, bs)
    p, qkvz, ba, conv_pool, ssm_pool = _gdn_case(g, bs, n)
    slots = list(range(bs))
    for deferred in (False, True):
        runs = {}
        for mode in ("host", "device"):
            H.clear_round()
            run = dl.DeltaTreeRunner(eager=True)
            store = dev.DeviceGDNStates("cpu")
            g2 = gen(99)
            ys, states = [], []
            prev_cs = None
            for rnd in range(3):
                a, par, dep = _adaptive(g2, bs, n)
                topo = S.adaptive_topology(par, dep, a.iota_col, a.iota_row, a.eye_np, a.root, a.nonroot, a.real,
                                           a.lanepos, a.iota_d4, a.q_nonnode, a.lag_r, a.lag_l, c.shift_q,
                                           c.conv_blk, a.eye5, n)
                parents = [[int(x) for x in par[b, :n]] for b in range(bs)]
                steps = [int(torch.randint(n, (1,), generator=g2)) for _ in range(bs)]
                sel = torch.zeros(bs, 64, dtype=F16)
                path = torch.zeros(bs, 64, dtype=F16)
                rec = torch.zeros(bs, 64, dtype=F16)
                for b, s_ in enumerate(steps):
                    tree = S.StaticTree(tuple(parents[b]), (-1,) + tuple(range(n - 1)))  # ranks unused here
                    sel[b, s_] = 1
                    path[b, tree.path(s_)] = 1
                    rec[b, 3] = tree.depths[s_]
                ps, ls, cs = S.delta_commit_selectors(sel, path, rec, c.e4, c.eye_p, topo[9], c.shift_q, c.q_isconv,
                                                      c.q_r, topo[10], c.k3, c.conv_blk)
                q_r = qkvz + rnd * 0.01
                if mode == "device":
                    fold = None
                    if prev_cs is not None:
                        ec, fc, gx = S.fold_lagsel_consts(bs, bs * n, bs * n)
                        fold = S.fold_lagsel(topo[8], prev_cs[2], ec, fc, gx)
                    plan = dl.DevicePlan(bs, n, topo[8], topo[6], topo[7], *(prev_cs or (None, None, None)),
                                         depth=8, fold_lagsel=fold)
                    H.set_round(gdn_plan=plan)
                if deferred:
                    run.fold_depth = 8
                    y = run.tree_verify_deferred(store, 0, p, slots, q_r, ba, parents, conv_pool, ssm_pool)
                elif bs == 1:
                    y = run.tree_verify(store, 0, p, 0, q_r, ba, parents[0], conv_pool, ssm_pool)
                else:
                    y = run.tree_verify_batch(store, 0, p, slots, [b * n for b in range(bs)], q_r, ba, parents,
                                              conv_pool, ssm_pool)
                ys.append(y)
                if mode == "device":  # this round's selectors drive its commit
                    H.set_round(gdn_plan=dl.DevicePlan(bs, n, topo[8], topo[6], topo[7], ps, ls, cs, depth=8,
                                                       fold_lagsel=None))
                if deferred:
                    run.accept(store, slots, steps)
                elif bs == 1:
                    store.commit(0, steps[0])
                else:  # the delta form commits a forest in one graph (DeltaPending.commit_rows)
                    pend = store.pending[0].states
                    for s_, st_ in zip(slots, pend.commit_rows(list(range(bs)), steps)):
                        store.entries[(0, s_)] = st_
                    store.pending.clear()
                prev_cs = (ps, ls, cs)
            run.materialize(store)
            states = [tuple(t.clone() for t in store.entries[(0, s)]) for s in slots]
            runs[mode] = (ys, states)
        H.clear_round()
        for yh, yd in zip(runs["host"][0], runs["device"][0]):
            assert torch.equal(yh, yd)
        for sh, sd in zip(runs["host"][1], runs["device"][1]):
            for th, td in zip(sh, sd):
                assert torch.equal(th, td)
