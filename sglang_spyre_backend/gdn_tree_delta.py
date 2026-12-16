"""GDN EAGLE tree verify without per-node states: the delta form (``SPYRE_GDN_TREE_DELTA=1``, default off).

Why (iter 03, gdn_batcher; card numbers 2026-11-18): the node graph (``gdn_device._tree_node_graph``) is
one SDSC bundle of ~153 ops per tree node: ~126 small per-row ops (conv, gates with the Newton exp /
Taylor decay, l2norm, silu, gated norm) and ~27 full-state passes (hi/lo join, decay, k-dot, update,
q-dot, hi/lo split). Its HBM traffic is ~2.9 MB (cost model 28 us) but it runs 84.5 us on the card: the
per-node op chain, not the state bytes, sets the cost. Level batching (k slots per graph) copies the
whole chain k times and overflows LX (k4: 503 ops, 24.5 MB HBM), so it never amortizes.

The delta form runs ONE graph per layer for the whole verify forest (B requests x W rows) and never
materializes a node state. With a per-head scalar decay ``a_i = exp(g_i)``, path-cumulative log decay
``G_i = sum_{m in P(i)} g_m`` (``P(i)``: ancestors of ``i`` and ``i``), ``gamma_i = exp(G_i)`` and
``d_ij = exp(G_i - G_j)`` for ``j`` in ``P(i)``, the node recursion
``h = a_i S_par; delta_i = beta_i (v_i - h k_i); S_i = h + delta_i k_i^T; o_i = S_i q_i`` unrolls to

    delta_i = beta_i (v_i - gamma_i S0 k_i - sum_{j in P(i), j != i} d_ij (k_j . k_i) delta_j)
    o_i     = gamma_i S0 q_i + sum_{j in P(i)} d_ij (k_j . q_i) delta_j
    S_i     = gamma_i S0 + sum_{j in P(i)} d_ij delta_j k_j^T

so the only full-state work is ``S0 k_i`` / ``S0 q_i`` per row (the root state is read once per request)
and the commit of the ACCEPTED node only (a rank-``depth`` update). Everything else is per-row work on
``[B, W, HV, Dv]`` rows, done for all ``B*W`` rows at once (no per-node op chain).

Numerics: every value is an fp32 elementwise op (mul / add / sum / the card-accurate Newton exp and
near-one Taylor decay of :mod:`gdn_device`), the same op classes as the card-proven decode step. There
is NO matmul on fp32 data (the chunk-WY form's fp16 matmuls / inverse gave rel 0.37 on the card); the
only matmuls are exact one-hot row picks of fp16 values (the ``gate_expand`` precedent). The triangular
solve is row-by-row forward substitution (stable), not a power series. Layouts follow gdn_device's rules:
per-head scalars come out of last-dim keepdim reductions (one-hot lane pick, exact), rows keep Dk / Dv on
the stick, the ``S0 k`` column is turned into a row with the eye trick, fp16-only graph boundary (fp32
crosses as ``(hi, lo)`` pairs).

Contract: :class:`DeltaTreeRunner.tree_verify` / ``tree_verify_batch`` replace the
``DeviceGDNStates`` methods; ``store.pending[layer]`` holds a :class:`DeltaPending` that behaves like the
node path's per-row state list (``len``, ``[row] -> (conv, hi, lo)``, computed on demand by the commit
graph), so ``DeviceGDNStates.commit`` is unchanged and ``commit_batch`` batches the commit of all
requests into one graph per layer.

No sglang / torch_spyre imports: importable and testable card-free.
"""

from __future__ import annotations

import contextlib
import os
from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn.functional as F

from sglang_spyre_backend import gdn_device as dev
from sglang_spyre_backend import spyre_selftest

KM1 = 3  # conv state rows (kernel 4)


def delta_enabled() -> bool:
    return os.environ.get("SPYRE_GDN_TREE_DELTA", "0") == "1"


def _chunk() -> int:
    return max(1, int(os.environ.get("SPYRE_GDN_TREE_DELTA_CHUNK", "4")))


# ---------------------------------------------------------------------------
# host plan (once per round, shared by all GDN layers)
# ---------------------------------------------------------------------------


def _depths(parents) -> list:
    out = []
    for i, p in enumerate(parents):
        if p >= i:
            raise ValueError(f"delta tree rows must be parent-first: parents[{i}] = {p}")
        out.append(0 if p < 0 else out[p] + 1)
    return out


def _bucket_pow2(n: int) -> int:
    b = 1
    while b < n:
        b *= 2
    return b


@dataclass
class DeltaPlan:
    """Constants of one verify forest (``B`` requests x ``W`` rows each, parent-first)."""

    nreq: int
    width: int
    parents: tuple  # per request, tuple of W parents (-1: committed state)
    lagsel: torch.Tensor  # [3N, 3B+N] one-hot: rows of X_ext = [conv rows (3 per request) | x rows]
    anc: torch.Tensor  # [B, W, W, 1, 1] inclusive ancestor mask
    strict: torch.Tensor  # [B, W, W, 1, 1] strict ancestor mask
    eye_w: torch.Tensor  # [W, W, 1, 1]: row i is a [W, 1, 1] one-hot with W off the stick

    @property
    def rows(self) -> int:
        return self.nreq * self.width

    def path(self, r: int, step: int) -> list:
        """Rows of request ``r``'s accepted path, root first (request-local indices)."""
        par = self.parents[r]
        out, j = [], step
        while j >= 0:
            out.append(j)
            j = par[j]
        return out[::-1]


def make_delta_plan(parents_list, width: Optional[int] = None, dtype=torch.float16) -> DeltaPlan:
    """``parents_list[b]``: request ``b``'s tree (parent-first; -1: child of the committed state). Trees
    shorter than ``width`` are padded with isolated rows (children of the committed state; their outputs
    are discarded)."""
    nreq = len(parents_list)
    w = width or max(len(p) for p in parents_list)
    pars = []
    for p in parents_list:
        p = [int(x) for x in p]
        if len(p) > w:
            raise ValueError(f"tree of {len(p)} rows exceeds width {w}")
        p = p + [-1] * (w - len(p))
        _depths(p)
        pars.append(tuple(p))
    n = nreq * w
    lagsel = torch.zeros(KM1 * n, KM1 * nreq + n, dtype=dtype)
    anc = torch.zeros(nreq, w, w, 1, 1, dtype=dtype)
    for b, par in enumerate(pars):
        dep = _depths(par)
        for i in range(w):
            row = b * w + i
            # lag L predecessor (L = 1..3): ancestor L steps up, else conv-state row KM1 - (L - depth - 1)
            j, up = i, 0
            chain = []
            while len(chain) < KM1:
                j = par[j] if j >= 0 else -1
                if j < 0:
                    break
                chain.append(j)
            for lag in range(1, KM1 + 1):
                if lag <= len(chain):
                    col = KM1 * nreq + b * w + chain[lag - 1]
                else:
                    back = lag - len(chain)  # 1 = newest committed conv row
                    col = b * KM1 + (KM1 - back)
                lagsel[(lag - 1) * n + row, col] = 1
            j = i
            while j >= 0:
                anc[b, i, j] = 1
                j = par[j]
        del dep
    eye = torch.eye(w, dtype=dtype).reshape(1, w, w, 1, 1)
    strict = anc - eye * anc
    # eye_w as [W, W, 1, 1]: a [W] row of a [W, W] eye sits on the stick and cannot be broadcast as an outer
    # dim (torch-spyre lowering: "no mechanism to resolve stick incompatibility", buf221 [16, 16]).
    return DeltaPlan(nreq, w, tuple(pars), lagsel, anc, strict, torch.eye(w, dtype=dtype).reshape(w, w, 1, 1))


@dataclass
class CommitPlan:
    """One-hot picks of a commit: request ``b`` takes its accepted row ``steps[b]``."""

    depth: int  # path rows per request (power-of-2 bucket)
    pathsel: torch.Tensor  # [B, D, W, 1, 1]: request b's path rows (root first, request-local), zero rows pad
    lastsel: torch.Tensor  # [B, W, 1, 1]: the accepted row (request-local)
    convsel: torch.Tensor  # [3B, 3B+N]: new conv rows (oldest first) from X_ext


def tree_depth_bucket(plan: DeltaPlan) -> int:
    """Commit depth bucket covering every row of the forest (one deferred graph per tree shape, any accept)."""
    return _bucket_pow2(max(max(_depths(par)) for par in plan.parents) + 1)


def make_commit_plan(plan: DeltaPlan, steps, dtype=torch.float16, depth: Optional[int] = None) -> CommitPlan:
    """``steps=None``: the NULL commit (every request keeps its root: zero path picks, conv rows unchanged), the
    deferred graph's first round after a decode / prefill."""
    nreq, w, n = plan.nreq, plan.width, plan.rows
    if steps is None:
        depth = depth or 1
        convsel = torch.zeros(KM1 * nreq, KM1 * nreq + n, dtype=dtype)
        for r in range(KM1 * nreq):
            convsel[r, r] = 1
        return CommitPlan(depth, torch.zeros(nreq, depth, w, 1, 1, dtype=dtype), torch.zeros(nreq, w, 1, 1, dtype=dtype),
                          convsel)
    paths = [plan.path(b, s) for b, s in enumerate(steps)]
    need = _bucket_pow2(max(len(p) for p in paths))
    if depth is None:
        depth = need
    elif depth < need:
        raise ValueError(f"commit depth {depth} < accepted path bucket {need}")
    pathsel = torch.zeros(nreq, depth, w, 1, 1, dtype=dtype)
    lastsel = torch.zeros(nreq, w, 1, 1, dtype=dtype)
    convsel = torch.zeros(KM1 * nreq, KM1 * nreq + n, dtype=dtype)
    for b, path in enumerate(paths):
        for d, j in enumerate(path):
            pathsel[b, d, j] = 1
        lastsel[b, path[-1]] = 1
        # new conv state = the last KM1 tokens of (old conv rows, path tokens), oldest first
        seq = [("c", r) for r in range(KM1)] + [("x", j) for j in path]
        for k, (kind, idx) in enumerate(seq[-KM1:]):
            col = b * KM1 + idx if kind == "c" else KM1 * nreq + b * w + idx
            convsel[b * KM1 + k, col] = 1
    return CommitPlan(depth, pathsel, lastsel, convsel)


# ---------------------------------------------------------------------------
# graphs
# ---------------------------------------------------------------------------


def _lane0(x, eye_v):
    """``[.., D]`` lane-replicated value -> ``[.., 1]`` (exact one-hot lane pick, keepdim)."""
    return (x * eye_v[:1]).sum(-1, keepdim=True)


def _col_to_row(col, eye):
    """``[.., D, 1]`` -> ``[.., D]`` exactly (eye trick; no re-stick)."""
    return (col * eye).sum(-2)


def _row_to_col(row, eye):
    """``[.., D]`` -> ``[.., D, 1]`` exactly."""
    return (eye * row.unsqueeze(-2)).sum(-1, keepdim=True)


def _params(taps_hi, taps_lo, neg_a_hi, neg_a_lo, dtb_hi, dtb_lo, eye_v, norm_hi, norm_lo):
    j = dev.join_hilo
    return (j(taps_hi, taps_lo), j(neg_a_hi, neg_a_lo), j(dtb_hi, dtb_lo), eye_v.to(torch.float32),
            j(norm_hi, norm_lo))


def tree_delta_graph(qkvz, ba, lagsel, anc, strict, eye_w, roots, params, nreq: int, width: int,
                     chunk: int, hk: int, hv: int, dk: int, dv: int, norm_eps: float, fold=None, uq=None, kqv=None):
    """The whole verify forest of one layer.

    ``kqv`` (``SPYRE_GDN_TREE_DELTA_SPLIT3_NOREC=1``, spec_compiler 2026-11-30): ``[k_hi, k_lo, q_hi, q_lo, v_hi, v_lo]``
    from the kq graph; the front (conv, silu, l2norm) is NOT recomputed here (same math, k/q/v cross as fp16 hi/lo).

    ``uq`` (``SPYRE_GDN_TREE_DELTA_SPLIT3=1``, :func:`tree_delta_fold3`): ``[u_hi, u_lo, sq_hi, sq_lo]``
    ``[N, HV, Dv]``, the root products ``S0 k`` / ``S0 q`` computed by :func:`tree_delta_prod_graph`; the
    in-graph products are skipped (the fold correction below still applies).

    ``qkvz`` / ``ba``: the whole ``[R, *]`` projections, request ``b``'s rows at ``b*W .. b*W+W-1``
    (``R >= B*W``; rows past ``B*W`` padding). ``roots``: ``[conv_0, hi_0, lo_0, conv_1, ...]`` (one
    distinct triple per request, the committed states). ``params``: ``hilo_params`` tensors.
    Returns ``(y [R, HV*Dv], delta_hi, delta_lo [N, HV, Dv], k_hi, k_lo [N, HV, Dk], g_hi, g_lo [N, HV, Dk])``
    with ``N = B*W``; ``g`` is the path-cumulative log decay, lane-replicated.

    ``fold`` (:func:`tree_delta_fold_graph`): ``(x_prev_ext, cdelta [B, D, HV, Dv], kpath [B, D, HV, Dk],
    gam [B, HV, 1, 1])`` of the previous round's accepted commit. Then ``roots`` are the PREVIOUS roots, ``lagsel``
    picks from ``[x_prev_ext | x rows]`` and the root products are taken on the committed state algebraically,
    ``S k = gam (S_prev k) + sum_d cdelta_d (k_d . k)``: no state computed in the graph is consumed by it.
    """
    f32 = torch.float32
    (taps_hi, taps_lo, gate_expand, neg_a_hi, neg_a_lo, dtb_hi, dtb_lo, eye_v, norm_hi, norm_lo) = params
    taps, neg_a, dtb, eye, norm_w = _params(taps_hi, taps_lo, neg_a_hi, neg_a_lo, dtb_hi, dtb_lo, eye_v,
                                            norm_hi, norm_lo)
    b_, w_ = nreq, width
    n = b_ * w_
    rows = qkvz.shape[0]
    act_dtype = qkvz.dtype
    key_dim = hk * dk
    conv_dim = 2 * key_dim + hv * dv
    convs = [roots[3 * b] for b in range(b_)]
    cdt = convs[0].dtype
    q_rows = qkvz[:n]
    x_raw = q_rows[:, :conv_dim]
    z = q_rows[:, conv_dim:].reshape(n, hv, dv)

    if kqv is not None:
        k = dev.join_hilo(kqv[0], kqv[1])
        q = dev.join_hilo(kqv[2], kqv[3])
        v = dev.join_hilo(kqv[4], kqv[5])
    else:
        # --- conv over each row's tree ancestors (exact one-hot picks of fp16 rows) ---
        if fold is None:
            x_ext = torch.cat([c[0] for c in convs] + [x_raw.to(cdt)], dim=0)  # [3B + N, C]
        else:
            x_ext = torch.cat([fold[0], x_raw.to(cdt)], dim=0)  # [3B + N_prev + N, C]
        lag = torch.matmul(lagsel.to(cdt), x_ext)  # [3N, C]
        w = taps
        acc = x_raw.to(f32) * w[KM1]
        for l_ in range(1, KM1 + 1):
            acc = acc + lag[(l_ - 1) * n: l_ * n].to(f32) * w[KM1 - l_]
        act = dev._silu(acc)
        q = dev._l2norm(act[:, :key_dim].reshape(n, hk, dk))
        k = dev._l2norm(act[:, key_dim: 2 * key_dim].reshape(n, hk, dk))
        v = act[:, 2 * key_dim:].reshape(n, hv, dv)
        q = dev._repeat_heads(q, hv // hk) * (dk ** -0.5)
        k = dev._repeat_heads(k, hv // hk)

    # --- gates: log decay g and beta per row, per head (lane-replicated -> keepdim scalars) ---
    ab = torch.matmul(ba[:n], gate_expand.to(ba.dtype)).to(f32)
    a_rep = ab[:, : hv * dk].reshape(n, hv, dk)
    b_rep = ab[:, hv * dk:].reshape(n, hv, dv)
    g_rep = neg_a.reshape(hv, dk) * dev._softplus(a_rep + dtb.reshape(hv, dk))
    beta = _lane0(dev._sigmoid(b_rep), eye).reshape(b_, w_, hv, 1)
    g = _lane0(g_rep, eye).reshape(b_, w_, hv, 1)

    # --- path decays ---
    ancf, strf = anc.to(f32), strict.to(f32)  # [B, W, W, 1, 1]
    cum = (ancf * g.unsqueeze(1)).sum(2)  # [B, W, HV, 1]   G_i = sum_{m in P(i)} g_m
    gam = dev._exp_nonpos(cum)  # gamma_i
    dif = torch.clamp(cum.unsqueeze(2) - cum.unsqueeze(1), max=0.0)  # [B, Wi, Wj, HV, 1]
    dec = dev._exp_nonpos(dif) * ancf  # d_ij on P(i), 0 elsewhere

    kk = k.reshape(b_, w_, hv, dk)
    qq = q.reshape(b_, w_, hv, dk)
    vv = v.reshape(b_, w_, hv, dv)
    k_dot = (kk.unsqueeze(2) * kk.unsqueeze(1)).sum(-1, keepdim=True)  # [B, Wi, Wj, HV, 1]: k_j . k_i
    q_dot = (qq.unsqueeze(2) * kk.unsqueeze(1)).sum(-1, keepdim=True)  # q_i . k_j
    amat = beta.unsqueeze(2) * dec * k_dot * strf
    cmat = dec * q_dot

    # --- root-state products S0 k_i, S0 q_i (the only full-state passes), chunked per request ---
    if uq is not None:
        u = dev.join_hilo(uq[0], uq[1]).reshape(b_, w_, hv, dv)
        sq = dev.join_hilo(uq[2], uq[3]).reshape(b_, w_, hv, dv)
    else:
        u, sq = _root_products(kk, qq, roots, eye, b_, w_, chunk)
    if fold is not None:
        _, cdel, kpath, gprev = fold
        gprev = gprev.reshape(b_, 1, hv, 1)
        ck = cdel.unsqueeze(2)  # [B, D, 1, HV, Dv]
        kp5 = kpath.unsqueeze(2)  # [B, D, 1, HV, Dk]
        dot_k = (kp5 * kk.unsqueeze(1)).sum(-1, keepdim=True)  # [B, D, W, HV, 1]: k_d . k_i
        dot_q = (kp5 * qq.unsqueeze(1)).sum(-1, keepdim=True)
        u = gprev * u + (ck * dot_k).sum(1)
        sq = gprev * sq + (ck * dot_q).sum(1)

    # --- delta: forward substitution in row order (parent-first), all requests at once ---
    r = beta * (vv - gam * u)  # [B, W, HV, Dv]
    eyew = eye_w.to(f32)
    dmat = r * 0.0
    for i in range(w_):
        d_i = r[:, i]
        if i > 0:
            d_i = d_i - (amat[:, i, :i] * dmat[:, :i]).sum(1)
        dmat = dmat + eyew[i].reshape(1, w_, 1, 1) * d_i.unsqueeze(1)
    o = gam * sq + (cmat * dmat.unsqueeze(1)).sum(2)  # [B, W, HV, Dv]

    y = dev._gated_norm(o.reshape(n, hv, dv), z, norm_w, norm_eps, act_dtype).reshape(n, hv * dv)
    if rows > n:
        y = F.pad(y, (0, 0, 0, rows - n))
    d_hi, d_lo = dev._split_in_graph(dmat.reshape(n, hv, dv))
    k_hi, k_lo = dev._split_in_graph(k.reshape(n, hv, dk))
    g_hi, g_lo = dev._split_in_graph(cum.reshape(n, hv, 1) + eye[:1] * 0.0)  # lane-replicated
    return y, d_hi, d_lo, k_hi, k_lo, g_hi, g_lo


def _root_products(kk, qq, roots, eye, nreq, width, chunk):
    """``S0 k_i`` / ``S0 q_i`` rows ``[B, W, HV, Dv]`` (the only full-state passes of the verify), chunked per request."""
    u_rows, s_rows = [], []
    for b in range(nreq):
        s0 = dev.join_hilo(roots[3 * b + 1], roots[3 * b + 2])  # [1, HV, Dv, Dk]
        us, qs = [], []
        for c0 in range(0, width, chunk):
            c1 = min(width, c0 + chunk)
            kc = kk[b, c0:c1].unsqueeze(-2)  # [c, HV, 1, Dk]
            qc = qq[b, c0:c1].unsqueeze(-2)
            us.append(_col_to_row((s0 * kc).sum(-1, keepdim=True), eye))  # [c, HV, Dv]
            qs.append(_col_to_row((s0 * qc).sum(-1, keepdim=True), eye))
        u_rows.append(torch.cat(us, 0) if len(us) > 1 else us[0])
        s_rows.append(torch.cat(qs, 0) if len(qs) > 1 else qs[0])
    u = torch.stack(u_rows, 0) if nreq > 1 else u_rows[0].unsqueeze(0)  # [B, W, HV, Dv]
    sq = torch.stack(s_rows, 0) if nreq > 1 else s_rows[0].unsqueeze(0)
    return u, sq


# ---------------------------------------------------------------------------
# 3-graph fold2 (SPYRE_GDN_TREE_DELTA_SPLIT3=1, launch_cutter 2026-11-26)
# ---------------------------------------------------------------------------
# The fold2 graph is 1.93 ms per GDN layer on the card (profile_e2d), ~2/3 of its HBM traffic being the root products'
# [c, HV, Dv, Dv] eye-trick products, which go through HBM inside the big graph but stay in LX in a graph that holds
# nothing else (lower_probe cost model: products alone B1 W16 66 us vs ~500 us inside). So the fold2 verify runs as
#   1. tree_delta_kq_graph:   the per-row front (conv over the fold lag picks, silu, l2norm) -> k / q rows (hi/lo);
#   2. tree_delta_prod_graph: S_prev k, S_prev q on the PREVIOUS roots (the fold algebra's root term) -> u / sq;
#   3. tree_delta_fold_solve_graph: the fold2 graph with those products as inputs (it recomputes the cheap front).
# Same ops as fold2; k / q and u / sq cross graph boundaries as fp16 hi/lo. Cost model B1 W16 452 vs 750 us,
# B16 W8 2376 vs 5230 us (plain verify); CPU real layer 48 within the row-ULP gate (launch_cutter.md section 7).


def split3_enabled() -> bool:
    return os.environ.get("SPYRE_GDN_TREE_DELTA_SPLIT3", "0") == "1"


def norec_enabled() -> bool:
    """SPLIT3 without the front recompute in the solve graph (spec_compiler partition F(k,q,v) | Pk+Pq | D+S+O):
    the kq graph also emits v, the solve graph receives k / q / v (lowering B1 W16: 60.4 + 65.6 + 199.2 = 325 us vs
    SPLIT3 447 us)."""
    return split3_enabled() and (os.environ.get("SPYRE_GDN_TREE_DELTA_SPLIT3_NOREC", "0") == "1" or split2kqv_enabled())


def split2kqv_enabled() -> bool:
    """2-graph verify (spec_compiler rank 1, partition F(k,q,v) | Pk+Pq+D+S+O): the kqv graph, then ONE graph with the
    root products (one chunk of W rows), the in-tree solve and the output; no products graph (lowering B1 W16:
    60.4 + 242.8 = 303 us vs SPLIT3 447 us). Requires SPYRE_GDN_TREE_DELTA_SPLIT3=1 (reuses the 3-graph call path)."""
    return split3_enabled() and os.environ.get("SPYRE_GDN_TREE_DELTA_SPLIT2KQV", "0") == "1"


def _form_suffix() -> str:
    """compiled-cache / seed-map tag suffix of the spec_compiler split variants ('' = shipped SPLIT3 / one-graph)."""
    if split2kqv_enabled():
        return "K"
    s = "N" if norec_enabled() else ""
    c = int(os.environ.get("SPYRE_GDN_TREE_DELTA_PROD_CHUNK", "0")) if split3_enabled() else 0
    return s + (f"p{c}" if c > 0 else "")


def norec_fold_skip() -> frozenset:
    """Fold depth buckets the NOREC fold2 (tag ``G3N...``) never builds (spec_compiler 2026-11-30 card probe
    spc2_nr1_fold_n16b1: delta:G3Ng1x16c4p16d2 rel 0.391 and d8 rel 0.213 on every CP-SAT seed, d1 / d4 / d16 pass).
    A skipped bucket is routed to the next larger one BEFORE any compile (a bigger bucket commits a shorter path
    exactly: zero path picks, the same routing as the self-test fallback), and :meth:`tree_verify_deferred` refuses to
    build one. ``SPYRE_GDN_TREE_DELTA_NOREC_FOLD_SKIP`` (default ``2,8``; empty = none). NOREC only (not SPLIT2KQV, not
    the shipped SPLIT3, whose G3 d2 / d8 pass)."""
    if not norec_enabled() or split2kqv_enabled():
        return frozenset()
    s = os.environ.get("SPYRE_GDN_TREE_DELTA_NOREC_FOLD_SKIP", "")  # spc_foldbug: d2/d8 now run the G3 fold instead
    return frozenset(int(x) for x in s.split(",") if x.strip())


def split_fold_g3() -> frozenset:
    """Fold depth buckets where the NOREC / SPLIT2KQV fold runs the shipped SPLIT3 fold graphs (tag ``G3...``: kq graph,
    products graph with one chunk of W rows, solve graph that recomputes the front) instead of its own (``G3N`` /
    ``G3K``: the solve graph receives k / q / v as fp16 hi/lo). spc_foldbug 2026-12-01: ``G3N`` d2 / d8 and ``G3K`` d2
    fail the card self-test with a seed-independent error (rel 0.39 / 0.21 / 0.30; the d2/d8 solve programs are
    byte-identical across CP-SAT seeds), while SPLIT3's ``G3`` d2 / d8 passed ~5000 times. The fold's inputs and
    outputs are the same tensors in the same device layouts for every form (self-test input signatures equal), so the
    G3 fold is a legal drop-in for any bucket; on CPU its outputs are bit-equal to SPLIT3's fold. The bucket keeps
    its own depth (no promotion to the next bucket). ``SPYRE_GDN_TREE_DELTA_SPLIT_FOLD_G3`` (default ``2,8`` for
    NOREC, ``2`` for SPLIT2KQV; empty = none, ``all`` = every bucket). Empty when NOREC / SPLIT2KQV is off."""
    if not norec_enabled():
        return frozenset()
    s = os.environ.get("SPYRE_GDN_TREE_DELTA_SPLIT_FOLD_G3", "2" if split2kqv_enabled() else "2,8").strip()
    if s == "all":
        return frozenset(1 << i for i in range(16))
    return frozenset(int(x) for x in s.split(",") if x.strip())


FOLD_DEPTHS: dict = {}  # fold depth bucket actually built/run -> calls (CPU checks and probes: the routing ran)
FOLD_FORMS: dict = {}  # (fold tag prefix, depth) -> calls (CPU checks: which fold graphs ran)


def _prod_chunk(width: int) -> int:
    """root-product chunk of the products graph (spec_compiler rank 3: 4; default: the whole width, launch_cutter)."""
    c = int(os.environ.get("SPYRE_GDN_TREE_DELTA_PROD_CHUNK", "0"))
    return c if c > 0 else width


def tree_delta_kq_graph(qkvz, flagsel, prev_qkvz, prev_roots, taps_hi, taps_lo, eye_v, nreq: int, width: int,
                        pwidth: int, hk: int, hv: int, dk: int, dv: int):
    """Graph 1: ``(k_hi, k_lo, q_hi, q_lo)`` ``[N, HV, Dk]`` of the fold2 verify rows (heads repeated, q scaled)."""
    conv_dim = 2 * hk * dk + hv * dv
    convs = [prev_roots[3 * b] for b in range(nreq)]
    cdt = convs[0].dtype
    # x_prev exactly as _commit_terms builds it: [prev conv rows | prev x rows]
    x_prev = torch.cat([c[0] for c in convs] + [prev_qkvz[:nreq * pwidth, :conv_dim].to(cdt)], dim=0)
    return _kq_front(qkvz, flagsel, x_prev, cdt, taps_hi, taps_lo, nreq, width, hk, hv, dk, dv)


def tree_delta_kqv_graph(qkvz, flagsel, prev_qkvz, prev_roots, taps_hi, taps_lo, eye_v, nreq: int, width: int,
                         pwidth: int, hk: int, hv: int, dk: int, dv: int):
    """NOREC graph 1 (fold2): :func:`tree_delta_kq_graph` outputs plus ``(v_hi, v_lo)`` ``[N, HV, Dv]``."""
    conv_dim = 2 * hk * dk + hv * dv
    convs = [prev_roots[3 * b] for b in range(nreq)]
    cdt = convs[0].dtype
    x_prev = torch.cat([c[0] for c in convs] + [prev_qkvz[:nreq * pwidth, :conv_dim].to(cdt)], dim=0)
    return _kq_front(qkvz, flagsel, x_prev, cdt, taps_hi, taps_lo, nreq, width, hk, hv, dk, dv, with_v=True)


def tree_delta_kqv_plain_graph(qkvz, lagsel, roots, taps_hi, taps_lo, eye_v, nreq: int, width: int, hk: int, hv: int,
                               dk: int, dv: int):
    """NOREC graph 1 (plain verify): :func:`tree_delta_kq_plain_graph` outputs plus ``(v_hi, v_lo)``."""
    convs = [roots[3 * b] for b in range(nreq)]
    return _kq_front(qkvz, lagsel, torch.cat([c[0] for c in convs], dim=0), convs[0].dtype, taps_hi, taps_lo, nreq,
                     width, hk, hv, dk, dv, with_v=True)


def tree_delta_kq_plain_graph(qkvz, lagsel, roots, taps_hi, taps_lo, eye_v, nreq: int, width: int, hk: int, hv: int,
                              dk: int, dv: int):
    """Graph 1 of the 3-graph PLAIN verify (``tree_verify[_batch]``, the B > 1 forest): lags from the roots' conv rows."""
    convs = [roots[3 * b] for b in range(nreq)]
    return _kq_front(qkvz, lagsel, torch.cat([c[0] for c in convs], dim=0), convs[0].dtype, taps_hi, taps_lo, nreq,
                     width, hk, hv, dk, dv)


def _kq_front(qkvz, lagsel, x_head, cdt, taps_hi, taps_lo, nreq, width, hk, hv, dk, dv, with_v=False):
    """conv over the lag picks of ``[x_head | x rows]`` -> silu -> l2norm -> ``(k_hi, k_lo, q_hi, q_lo)``, exactly the
    front of :func:`tree_delta_graph`."""
    f32 = torch.float32
    taps = dev.join_hilo(taps_hi, taps_lo)
    n = nreq * width
    key_dim = hk * dk
    conv_dim = 2 * key_dim + hv * dv
    x_raw = qkvz[:n, :conv_dim]
    x_ext = torch.cat([x_head, x_raw.to(cdt)], dim=0)
    lag = torch.matmul(lagsel.to(cdt), x_ext)
    acc = x_raw.to(f32) * taps[KM1]
    for l_ in range(1, KM1 + 1):
        acc = acc + lag[(l_ - 1) * n: l_ * n].to(f32) * taps[KM1 - l_]
    act = dev._silu(acc)
    q = dev._l2norm(act[:, :key_dim].reshape(n, hk, dk))
    k = dev._l2norm(act[:, key_dim: 2 * key_dim].reshape(n, hk, dk))
    q = dev._repeat_heads(q, hv // hk) * (dk ** -0.5)
    k = dev._repeat_heads(k, hv // hk)
    if with_v:
        v = act[:, 2 * key_dim:].reshape(n, hv, dv)
        return (*dev._split_in_graph(k), *dev._split_in_graph(q), *dev._split_in_graph(v))
    return (*dev._split_in_graph(k), *dev._split_in_graph(q))


def _prod_hilo_batched(k, q, prev_roots, eye_v, nreq, width, chunk):
    """B > 1 products as fp16 hi/lo ``(u_hi, u_lo, sq_hi, sq_lo)`` ``[N, HV, Dv]``.

    2026-12-16, torch-spyre 57f6bd95: the fp32 torch.stack of the per-request products does not lower ("writers of buf
    store mixed element arrangements ['DL16_TO_FP32', 'STANDARD']"). Split each request's products to fp16 hi/lo
    first and concatenate the fp16 halves: the same elementwise values in the same row order as splitting the stacked
    tensor (bit-identical on the host), no mixed-arrangement fp32 buffer."""
    hv = k.shape[2]
    eye = eye_v.to(torch.float32)
    parts = [[], [], [], []]
    for b in range(nreq):
        u_b, sq_b = _root_products(k[b:b + 1], q[b:b + 1], prev_roots[3 * b: 3 * b + 3], eye, 1, width, chunk)
        dv = u_b.shape[-1]
        for i, t in enumerate((*dev._split_in_graph(u_b.reshape(width, hv, dv)),
                               *dev._split_in_graph(sq_b.reshape(width, hv, dv)))):
            parts[i].append(t)
    return tuple(torch.cat(t, 0) for t in parts)


def tree_delta_prod_graph(k_hi, k_lo, q_hi, q_lo, prev_roots, eye_v, nreq: int, width: int):
    """Graph 2: ``(u_hi, u_lo, sq_hi, sq_lo)`` ``[N, HV, Dv]``: ``S k`` / ``S q`` on ``prev_roots`` (one chunk of W rows
    per request: the products stay in LX only in a graph of their own)."""
    hv, dk = k_hi.shape[1], k_hi.shape[2]
    n = nreq * width
    k = dev.join_hilo(k_hi, k_lo).reshape(nreq, width, hv, dk)
    q = dev.join_hilo(q_hi, q_lo).reshape(nreq, width, hv, dk)
    if nreq > 1:
        return _prod_hilo_batched(k, q, prev_roots, eye_v, nreq, width, _prod_chunk(width))
    u, sq = _root_products(k, q, prev_roots, eye_v.to(torch.float32), nreq, width, _prod_chunk(width))
    dv = u.shape[-1]
    return (*dev._split_in_graph(u.reshape(n, hv, dv)), *dev._split_in_graph(sq.reshape(n, hv, dv)))


def tree_delta_commit_graph(qkvz, pathsel, lastsel, convsel, d_hi, d_lo, k_hi, k_lo, g_hi, g_lo, eye_v,
                            roots, nreq: int, depth: int, hk: int, hv: int, dk: int, dv: int):
    """Committed state of every request's accepted row: ``S = gamma S0 + sum_j d_j delta_j k_j^T`` over
    its path (``depth`` rows, zero-padded), plus the new conv rows. Returns ``[conv, hi, lo]`` per request
    (each its own computation, no output views)."""
    x_ext, dp, kp, coef, gam = _commit_terms(qkvz, pathsel, lastsel, d_hi, d_lo, k_hi, k_lo, g_hi, g_lo, eye_v,
                                             roots, nreq, hk, hv, dk, dv)
    return _commit_outputs(x_ext, convsel, roots, dp, kp, coef, gam, eye_v, nreq)


def tree_delta_commit_chunk_graph(qkvz, pathsel, lastsel, basesel, convsel, d_hi, d_lo, k_hi, k_lo, g_hi, g_lo,
                                  eye_v, roots, nreq: int, depth: int, hk: int, hv: int, dk: int, dv: int):
    """One CHUNK of an accepted path (``SPYRE_GDN_DELTA_COMMIT_CHUNK``): ``roots`` hold the committed state at the
    chunk's base row ``a`` (``basesel``; zero = the tree root), the chunk's rows ``j`` (``pathsel``, ``depth`` = the
    chunk size) end at ``l`` (``lastsel``): ``S_l = exp(g_l - g_a) S_a + sum_j exp(g_l - g_j) d_j k_j^T``. The
    scratch ``d``/``g`` are relative to the tree root (the verify's), so the chunks telescope to
    :func:`tree_delta_commit_graph` of the whole path (up to one hi/lo rounding of the state per chunk boundary, as
    the node path rounds per row)."""
    x_ext, dp, kp, coef, gam = _commit_terms(qkvz, pathsel, lastsel, d_hi, d_lo, k_hi, k_lo, g_hi, g_lo, eye_v,
                                             roots, nreq, hk, hv, dk, dv, basesel=basesel)
    return _commit_outputs(x_ext, convsel, roots, dp, kp, coef, gam, eye_v, nreq)


def commit_krec_enabled() -> bool:
    """``SPYRE_GDN_DELTA_COMMIT_KREC=1`` (checker 2026-12-16, default off until card-validated): the commit graph
    recomputes its accepted path's k rows from the kept ``qkvz`` and the roots' conv rows (the verify front's exact op
    order, :func:`_kq_front`) instead of reading the verify's k scratch. The k scratch is the only commit input in a
    non-upload device layout (FP32_TO_DL16, GDN_DELTA_COMMIT_LAYOUTS 2026-12-14/16), so with KREC the canonical-layout
    mode copies nothing: -2 eager device copies per layer per round (96 / round on 48 GDN layers)."""
    return os.environ.get("SPYRE_GDN_DELTA_COMMIT_KREC", "0") == "1"


def make_commit_ksel(plan: "DeltaPlan", cp: "CommitPlan", dtype=torch.float16) -> torch.Tensor:
    """``[(KM1+1) * B * D, 3B + N]`` one-hot picks over ``X_ext = [conv rows | x rows]`` for :func:`tree_delta_commit_krec_graph`:
    block 0 row ``b*D + d`` = request ``b``'s path row ``d`` itself, block ``l`` (1..3) = its lag-``l`` row (the verify's
    ``lagsel`` row). Padded path slots are zero rows (k = 0 there, and their ``d`` pick is zero anyway)."""
    nreq, w, n = plan.nreq, plan.width, plan.rows
    depth = cp.depth
    bd = nreq * depth
    ksel = torch.zeros((KM1 + 1) * bd, KM1 * nreq + n, dtype=dtype)
    ps = cp.pathsel.reshape(nreq, depth, w)
    lag = plan.lagsel
    for b in range(nreq):
        for d in range(depth):
            hit = torch.nonzero(ps[b, d]).flatten()
            if hit.numel() == 0:
                continue
            j = int(hit[0])
            ksel[b * depth + d, KM1 * nreq + b * w + j] = 1
            for l_ in range(1, KM1 + 1):
                ksel[l_ * bd + b * depth + d] = lag[(l_ - 1) * n + b * w + j].to(dtype)
    return ksel


def _commit_kpath(x_ext, ksel, taps_hi, taps_lo, nreq, depth, hk, hv, dk):
    """``[B, D, HV, Dk]`` path k rows recomputed exactly as :func:`_kq_front` computes them (fp32 conv over the
    one-hot picks, silu, l2norm, head repeat), on the key columns only (elementwise ops: same values)."""
    f32 = torch.float32
    key_dim = hk * dk
    taps = dev.join_hilo(taps_hi, taps_lo)[:, key_dim: 2 * key_dim]
    bd = nreq * depth
    pick = torch.matmul(ksel.to(x_ext.dtype), x_ext[:, key_dim: 2 * key_dim])  # [(KM1+1) BD, key_dim]
    acc = pick[:bd].to(f32) * taps[KM1]
    for l_ in range(1, KM1 + 1):
        acc = acc + pick[l_ * bd:(l_ + 1) * bd].to(f32) * taps[KM1 - l_]
    k = dev._l2norm(dev._silu(acc).reshape(bd, hk, dk))
    return dev._repeat_heads(k, hv // hk).reshape(nreq, depth, hv, dk)


def tree_delta_commit_krec_graph(qkvz, pathsel, lastsel, convsel, ksel, d_hi, d_lo, g_hi, g_lo, taps_hi, taps_lo,
                                 eye_v, roots, nreq: int, depth: int, hk: int, hv: int, dk: int, dv: int):
    """:func:`tree_delta_commit_graph` without the k scratch (``SPYRE_GDN_DELTA_COMMIT_KREC=1``): the path k rows come
    from :func:`_commit_kpath`. Same outputs ``[conv, hi, lo]`` per request."""
    f32 = torch.float32
    w_ = pathsel.shape[2]
    n = nreq * w_
    eye = eye_v.to(f32)
    conv_dim = 2 * hk * dk + hv * dv
    convs = [roots[3 * b] for b in range(nreq)]
    cdt = convs[0].dtype
    x_ext = torch.cat([c[0] for c in convs] + [qkvz[:n, :conv_dim].to(cdt)], dim=0)
    psel, lsel = pathsel.to(f32), lastsel.to(f32)

    def rows(hi, lo):
        return dev.join_hilo(hi, lo).reshape(nreq, w_, hv, hi.shape[-1])

    gr = rows(g_hi, g_lo)
    dp = (psel * rows(d_hi, d_lo).unsqueeze(1)).sum(2)
    kp = _commit_kpath(x_ext, ksel, taps_hi, taps_lo, nreq, depth, hk, hv, dk)
    gp = _lane0((psel * gr.unsqueeze(1)).sum(2), eye)
    gl = _lane0((lsel * gr).sum(1), eye)
    coef = dev._exp_nonpos(torch.clamp(gl.unsqueeze(1) - gp, max=0.0))
    gam = dev._exp_nonpos(gl).unsqueeze(-1)
    return _commit_outputs(x_ext, convsel, roots, dp, kp, coef, gam, eye_v, nreq)


def commit_layers() -> int:
    """``SPYRE_GDN_DELTA_COMMIT_LAYERS=L`` (checker 2026-12-16, default 1): the post-accept commits of up to L
    consecutive same-shape GDN layers run as ONE graph launch (:func:`tree_delta_commit_multi_graph`): the per-layer
    commit is dominated by fixed per-launch cost, not math (bs1 ~1.7 ms/layer vs ~0.8 ms for all 3 verify graphs)."""
    v = int(os.environ.get("SPYRE_GDN_DELTA_COMMIT_LAYERS", "1") or 1)
    if v < 1:
        raise ValueError(f"SPYRE_GDN_DELTA_COMMIT_LAYERS={v}: expected >= 1")
    return v


def tree_delta_commit_multi_graph(per_layer, nreq: int, depth: int, hk: int, hv: int, dk: int, dv: int):
    """L layers' :func:`tree_delta_commit_graph` in one graph: ``per_layer[i]`` = layer i's positional inputs (up to
    ``roots``). Independent subgraphs, outputs concatenated in layer order (``[conv, hi, lo] * B`` per layer)."""
    outs = []
    for a in per_layer:
        outs += tree_delta_commit_graph(*a, nreq, depth, hk, hv, dk, dv)
    return outs


def tree_delta_commit_krec_multi_graph(per_layer, nreq: int, depth: int, hk: int, hv: int, dk: int, dv: int):
    """:func:`tree_delta_commit_multi_graph` of :func:`tree_delta_commit_krec_graph`."""
    outs = []
    for a in per_layer:
        outs += tree_delta_commit_krec_graph(*a, nreq, depth, hk, hv, dk, dv)
    return outs


def commit_chunk() -> int:
    """``SPYRE_GDN_DELTA_COMMIT_CHUNK`` = c in {1, 2, 4} (default 0 = off): an accepted path longer than c commits as
    ceil(len / c) launches of the depth-c chunk graph (:func:`tree_delta_commit_chunk_graph`) instead of one
    depth-8 / depth-16 commit graph (pf3 57f6bd95 lowers delta:c1x16d8sV3 wrong in serving; G3 fold d1 passes)."""
    c = int(os.environ.get("SPYRE_GDN_DELTA_COMMIT_CHUNK", "0") or 0)
    if c not in (0, 1, 2, 4):
        raise ValueError(f"SPYRE_GDN_DELTA_COMMIT_CHUNK={c}: expected 0, 1, 2 or 4")
    return c


def make_commit_chunk_plans(plan: "DeltaPlan", steps, chunk: int, dtype=torch.float16):
    """Per chunk ``k``: ``(rows, pathsel [B, c, W, 1, 1], lastsel [B, W, 1, 1], basesel [B, W, 1, 1], convsel)`` and the
    chunk's last row per request (the reference row of its self-test). A request whose path ended in an earlier chunk
    keeps its state (no path rows, last = base, conv rows unchanged)."""
    nreq, w, n = plan.nreq, plan.width, plan.rows
    paths = [plan.path(b, s) for b, s in enumerate(steps)]
    out = []
    for k in range((max(len(p) for p in paths) + chunk - 1) // chunk):
        pathsel = torch.zeros(nreq, chunk, w, 1, 1, dtype=dtype)
        lastsel = torch.zeros(nreq, w, 1, 1, dtype=dtype)
        basesel = torch.zeros(nreq, w, 1, 1, dtype=dtype)
        convsel = torch.zeros(KM1 * nreq, KM1 * nreq + n, dtype=dtype)
        last = []
        for b, path in enumerate(paths):
            rows = path[k * chunk:(k + 1) * chunk]
            base = path[k * chunk - 1] if 0 < k * chunk <= len(path) else (path[-1] if k * chunk > len(path) else -1)
            for d, j in enumerate(rows):
                pathsel[b, d, j] = 1
            if base >= 0:
                basesel[b, base] = 1
            end = rows[-1] if rows else base
            if end >= 0:
                lastsel[b, end] = 1
            last.append(end)
            seq = [("c", r) for r in range(KM1)] + [("x", j) for j in rows]
            for i, (kind, idx) in enumerate(seq[-KM1:]):
                col = b * KM1 + idx if kind == "c" else KM1 * nreq + b * w + idx
                convsel[b * KM1 + i, col] = 1
        out.append((pathsel, lastsel, basesel, convsel, last))
    return out


def _commit_terms(qkvz, pathsel, lastsel, d_hi, d_lo, k_hi, k_lo, g_hi, g_lo, eye_v, roots, nreq, hk, hv, dk, dv,
                  basesel=None):
    f32 = torch.float32
    w_ = pathsel.shape[2]
    n = nreq * w_
    eye = eye_v.to(f32)
    conv_dim = 2 * hk * dk + hv * dv
    convs = [roots[3 * b] for b in range(nreq)]
    cdt = convs[0].dtype
    x_ext = torch.cat([c[0] for c in convs] + [qkvz[:n, :conv_dim].to(cdt)], dim=0)

    # Exact one-hot picks as fp32 masked sums over the request's own W rows (W an outer dim; no matmul over a
    # factorized [N, HV*D] view: torch-spyre "cannot canonicalize factorized y_var", card compile 2026-11-23).
    psel, lsel = pathsel.to(f32), lastsel.to(f32)

    def rows(hi, lo):
        return dev.join_hilo(hi, lo).reshape(nreq, w_, hv, hi.shape[-1])

    def pick_path(x):  # [B, W, HV, D] -> [B, depth, HV, D]
        return (psel * x.unsqueeze(1)).sum(2)

    gr = rows(g_hi, g_lo)
    dp = pick_path(rows(d_hi, d_lo))
    kp = pick_path(rows(k_hi, k_lo))
    gp = _lane0(pick_path(gr), eye)  # [B, D, HV, 1]
    gl = _lane0((lsel * gr).sum(1), eye)  # [B, HV, 1]
    coef = dev._exp_nonpos(torch.clamp(gl.unsqueeze(1) - gp, max=0.0))  # [B, D, HV, 1]
    if basesel is None:
        gam = dev._exp_nonpos(gl).unsqueeze(-1)  # [B, HV, 1, 1]
    else:  # chunked commit: the roots are the state at the base row, so the decay runs from there
        gb = _lane0((basesel.to(f32) * gr).sum(1), eye)  # [B, HV, 1] (zero one-hot: the tree root, gb = 0)
        gam = dev._exp_nonpos(torch.clamp(gl - gb, max=0.0)).unsqueeze(-1)
    return x_ext, dp, kp, coef, gam


def _commit_outputs(x_ext, convsel, roots, dp, kp, coef, gam, eye_v, nreq):
    eye = eye_v.to(torch.float32)
    cdt = roots[0].dtype
    outs = []
    for b in range(nreq):
        s0 = dev.join_hilo(roots[3 * b + 1], roots[3 * b + 2])[0]  # [HV, Dv, Dk]
        dcol = _row_to_col(coef[b] * dp[b], eye)  # [D, HV, Dv, 1]
        upd = (dcol * kp[b].unsqueeze(-2)).sum(0)  # [HV, Dv, Dk]
        s_new = (s0 * gam[b] + upd).unsqueeze(0)
        hi, lo = dev._split_in_graph(s_new)
        conv = torch.matmul(convsel[KM1 * b: KM1 * b + KM1].to(cdt), x_ext).unsqueeze(0)  # [1, 3, C]
        outs += [conv, hi, lo]
    return outs


def tree_delta_deferred_graph(qkvz, ba, lagsel, anc, strict, eye_w, prev_qkvz, pathsel, lastsel, convsel,
                              prev_scratch, prev_roots, params, nreq: int, width: int, chunk: int, depth: int,
                              hk: int, hv: int, dk: int, dv: int, norm_eps: float):
    """Zero-launch deferred commit (design §6 item 3): the previous round's accepted-path commit
    (:func:`tree_delta_commit_graph` on its scratch, roots and the commit picks) runs at the top of THIS round's
    verify graph, and its result is this round's root. Returns the :func:`tree_delta_graph` outputs followed by the
    new roots ``[conv, hi, lo] * B`` (the committed states, kept as the next round's ``prev_roots``).

    The root crosses the same fp16 hi/lo rounding as a separate commit launch (split, then joined by the verify), so
    the result is bit-equal to commit graph + verify graph."""
    eye_v = params[7]
    roots = tree_delta_commit_graph(prev_qkvz, pathsel, lastsel, convsel, *prev_scratch, eye_v, prev_roots, nreq,
                                    depth, hk, hv, dk, dv)
    out = tree_delta_graph(qkvz, ba, lagsel, anc, strict, eye_w, roots, params, nreq, width, chunk, hk, hv, dk, dv,
                           norm_eps)
    return (*out, *roots)


def tree_delta_fold_graph(qkvz, ba, flagsel, anc, strict, eye_w, prev_qkvz, pathsel, lastsel, convsel,
                          prev_scratch, prev_roots, params, nreq: int, width: int, chunk: int, depth: int,
                          hk: int, hv: int, dk: int, dv: int, norm_eps: float):
    """Zero-launch deferred commit, inputs-only dataflow ("fold2"). Same contract as
    :func:`tree_delta_deferred_graph` (outputs: verify outputs, then the committed roots), but the verify never
    consumes a state the graph itself produced: the committed roots are OUTPUTS only, the verify works from the
    previous roots + the accepted path's rank-``depth`` terms (``fold`` of :func:`tree_delta_graph`), and its conv
    lags pick straight from ``[prev conv rows | prev x rows | x rows]`` (``flagsel`` = host composition of the verify
    lag picks with the commit conv picks). Not bit-equal to commit + verify (the root's hi/lo rounding is skipped);
    the difference is at the fp32 rounding level.

    Why: the first deferred form (:func:`tree_delta_deferred_graph`, verify on the in-graph split/joined root) gave
    WRONG y on the card from its second round on (row error 920 fp16 ULPs, 2026-11-23), while its committed roots
    were right."""
    eye_v = params[7]
    x_prev, dp, kp, coef, gam = _commit_terms(prev_qkvz, pathsel, lastsel, *prev_scratch, eye_v, prev_roots, nreq,
                                              hk, hv, dk, dv)
    roots = _commit_outputs(x_prev, convsel, prev_roots, dp, kp, coef, gam, eye_v, nreq)
    out = tree_delta_graph(qkvz, ba, flagsel, anc, strict, eye_w, prev_roots, params, nreq, width, chunk, hk, hv, dk,
                           dv, norm_eps, fold=(x_prev, coef * dp, kp, gam))
    return (*out, *roots)


def tree_delta_fold_solve_graph(qkvz, ba, flagsel, anc, strict, eye_w, prev_qkvz, pathsel, lastsel, convsel,
                                prev_scratch, prev_roots, params, nreq: int, width: int, chunk: int, depth: int,
                                hk: int, hv: int, dk: int, dv: int, norm_eps: float, uq=None, kqv=None):
    """Graph 3: :func:`tree_delta_fold_graph` with the root products ``uq`` (and, NOREC, ``kqv``) as inputs."""
    eye_v = params[7]
    x_prev, dp, kp, coef, gam = _commit_terms(prev_qkvz, pathsel, lastsel, *prev_scratch, eye_v, prev_roots, nreq,
                                              hk, hv, dk, dv)
    roots = _commit_outputs(x_prev, convsel, prev_roots, dp, kp, coef, gam, eye_v, nreq)
    out = tree_delta_graph(qkvz, ba, flagsel, anc, strict, eye_w, prev_roots, params, nreq, width, chunk, hk, hv, dk,
                           dv, norm_eps, fold=(x_prev, coef * dp, kp, gam), uq=uq, kqv=kqv)
    return (*out, *roots)


def compose_fold_lagsel(lagsel: torch.Tensor, convsel: torch.Tensor, nreq: int) -> torch.Tensor:
    """``[3N, 3B + N_prev + N]``: the verify lag picks over ``[new conv rows | x rows]`` with the new conv rows
    replaced by their commit picks over ``[prev conv rows | prev x rows]`` (both one-hot: the product is one-hot)."""
    k = KM1 * nreq
    conv_part = lagsel[:, :k].float() @ convsel.float()
    return torch.cat([conv_part, lagsel[:, k:].float()], dim=1).to(lagsel.dtype)


def _keep_qkvz(fn):
    """``fn``'s outputs plus an OWNED copy of its ``qkvz`` input, made inside the same graph (no extra launch).

    The pending verify keeps ``qkvz`` until its commit (the commit graph, or the next round's fold). In serving,
    ``qkvz`` is an intermediate of the calling decoder-block graph (``in_proj_qkvz`` -> opaque ``gdn_core``), whose
    buffer the block graph / the next block call reuses: a kept reference reads other data by commit time, so the
    committed GDN state (and every later verify) was wrong on the card (E2, 2026-11-24). The kernel probes passed
    ``qkvz`` as a fresh graph input, so they never saw it. Graph outputs are owned (the probe-proven roots)."""

    def keep(qkvz, ba, *args, **kwargs):
        # ... and of ``ba`` (same reuse; the self-test's card node reference of the next round's fold needs it)
        return (*fn(qkvz, ba, *args, **kwargs), qkvz.clone(), ba.clone())

    keep.__name__ = keep.__qualname__ = fn.__name__ + "_keep"
    return keep


_VERIFY_KEEP = _keep_qkvz(tree_delta_graph)
_DEFERRED_KEEP = _keep_qkvz(tree_delta_deferred_graph)
_FOLD_KEEP = _keep_qkvz(tree_delta_fold_graph)
_FOLD3_SOLVE_KEEP = _keep_qkvz(tree_delta_fold_solve_graph)


def _fold3_call(kq_fn, prod_fn, solve_fn, qkvz, ba, flagsel, anc, strict, eye_w, prev_qkvz, pathsel, lastsel, convsel,
                prev_scratch, prev_roots, params, nreq, width, chunk, depth, hk, hv, dk, dv, norm_eps):
    """The 3-graph fold2 verify with ``_FOLD_KEEP``'s signature and outputs (graphs passed in: eager or compiled)."""
    kq = kq_fn(qkvz, flagsel, prev_qkvz, prev_roots, params[0], params[1], params[7], nreq, width, pathsel.shape[2],
               hk, hv, dk, dv)
    if prod_fn is None:  # SPLIT2KQV: products inside the solve graph, one chunk of W rows
        return solve_fn(qkvz, ba, flagsel, anc, strict, eye_w, prev_qkvz, pathsel, lastsel, convsel, prev_scratch,
                        prev_roots, params, nreq, width, width, depth, hk, hv, dk, dv, norm_eps, kqv=list(kq))
    uq = prod_fn(*kq[:4], prev_roots, params[7], nreq, width)
    extra = {"kqv": list(kq)} if len(kq) == 6 else {}
    return solve_fn(qkvz, ba, flagsel, anc, strict, eye_w, prev_qkvz, pathsel, lastsel, convsel, prev_scratch,
                    prev_roots, params, nreq, width, chunk, depth, hk, hv, dk, dv, norm_eps, uq=list(uq), **extra)


FOLD3_CALLS = [0]  # eager 3-graph fold2 calls (CPU tests check the path ran)


VERIFY3_CALLS = [0]


def _verify3_call(kq_fn, prod_fn, solve_fn, qkvz, ba, lagsel, anc, strict, eye_w, roots, params, nreq, width, chunk,
                  hk, hv, dk, dv, norm_eps):
    """The 3-graph plain verify with ``_VERIFY_KEEP``'s signature and outputs."""
    kq = kq_fn(qkvz, lagsel, roots, params[0], params[1], params[7], nreq, width, hk, hv, dk, dv)
    if prod_fn is None:  # SPLIT2KQV
        return solve_fn(qkvz, ba, lagsel, anc, strict, eye_w, roots, params, nreq, width, width, hk, hv, dk, dv,
                        norm_eps, kqv=list(kq))
    uq = prod_fn(*kq[:4], roots, params[7], nreq, width)
    extra = {"kqv": list(kq)} if len(kq) == 6 else {}
    return solve_fn(qkvz, ba, lagsel, anc, strict, eye_w, roots, params, nreq, width, chunk, hk, hv, dk, dv, norm_eps,
                    uq=list(uq), **extra)


def tree_delta_verify3(*args):
    """Eager 3-graph plain verify (CPU, and the eager reference of the compiled form)."""
    VERIFY3_CALLS[0] += 1
    kq = tree_delta_kqv_plain_graph if norec_enabled() else tree_delta_kq_plain_graph
    return _verify3_call(kq, None if split2kqv_enabled() else tree_delta_prod_graph, _VERIFY_KEEP, *args)


def tree_delta_fold3(*args):
    """Eager 3-graph fold2 (CPU, and the eager reference of the compiled form)."""
    FOLD3_CALLS[0] += 1
    out = _fold3_call(tree_delta_kqv_graph if norec_enabled() else tree_delta_kq_graph,
                      None if split2kqv_enabled() else tree_delta_prod_graph, _FOLD3_SOLVE_KEEP, *args)
    if os.environ.get("SPYRE_FOLD3_CHECK") == "1":  # debug: compare against the one-graph fold2
        ref = _FOLD_KEEP(*args)
        d = [float((a.float() - b.float()).abs().max()) for a, b in zip(out, ref)]
        print(f"FOLD3_CHECK y {d[0]:.3e} scratch {max(d[1:7]):.3e} roots {max(d[7:-2]) if len(d) > 9 else 0:.3e} "
              f"|y| {float(ref[0].abs().max()):.3e} dtype {args[0].dtype} {args[11][1].dtype} "
              f"shapes q{tuple(args[0].shape)} pq{tuple(args[6].shape)} ps{tuple(args[7].shape)}", flush=True)
    return out

def _g3_prod_graph(k_hi, k_lo, q_hi, q_lo, prev_roots, eye_v, nreq: int, width: int):
    """:func:`tree_delta_prod_graph` with SPLIT3's chunk (the whole width), whatever ``SPYRE_GDN_TREE_DELTA_PROD_CHUNK``
    says: the G3 fold is the shipped SPLIT3 graph set, op for op."""
    hv, dk = k_hi.shape[1], k_hi.shape[2]
    n = nreq * width
    k = dev.join_hilo(k_hi, k_lo).reshape(nreq, width, hv, dk)
    q = dev.join_hilo(q_hi, q_lo).reshape(nreq, width, hv, dk)
    if nreq > 1:  # B > 1: tree_delta_prod_graph's per-request fp16 hi/lo concat (no mixed-arrangement fp32 stack)
        return _prod_hilo_batched(k, q, prev_roots, eye_v, nreq, width, width)
    u, sq = _root_products(k, q, prev_roots, eye_v.to(torch.float32), nreq, width, width)
    dv = u.shape[-1]
    return (*dev._split_in_graph(u.reshape(n, hv, dv)), *dev._split_in_graph(sq.reshape(n, hv, dv)))



def tree_delta_fold3_g3(*args):
    """Eager SPLIT3 3-graph fold2 (kq graph, products graph, front-recomputing solve), whatever NOREC / SPLIT2KQV say."""
    FOLD3_CALLS[0] += 1
    return _fold3_call(tree_delta_kq_graph, _g3_prod_graph, _FOLD3_SOLVE_KEEP, *args)


_compiled: dict = {}


def _compile(fn, tag):
    from sglang_spyre_backend import spyre_selftest
    from sglang_spyre_backend.gdn_tree_levels import unique_code

    key = tag
    c = _compiled.get(key)
    if c is None:
        # FX graph cache OFF for the delta graphs: a cached artifact keyed by graph structure / input metadata (not the
        # Spyre device layout or this module's code) was served stale in TP4 serving and computed y rel 0.66 vs the
        # node path on the same tensors (2026-11-24 shadow1/shadow3); a fresh compile is exact (0.0 / 1e-5).
        def make(seed, fx=False):
            # a fresh code object per CP-SAT seed: a fresh Dynamo + Inductor compile, so a fresh layout plan; the FX
            # cache only for the seed map's verified seed with the persistent per-rank cache (spyre_selftest)
            t = tag if not seed else f"{tag}_s{seed}"
            return torch.compile(unique_code(fn, t), dynamic=False, fullgraph=True, options={"fx_graph_cache": bool(fx)})

        # first card call: compile -> self-test vs eager CPU -> retry with the next CP-SAT seed on a mismatch
        # (torch-spyre lowers some layout plans wrongly, 2026-11-25; spyre_selftest / spyre_compile_guard)
        if fn is tree_delta_fold3_g3:
            def make(seed, fx=False):  # noqa: F811
                def one(g, sub):
                    t = f"{tag}{sub}" if not seed else f"{tag}{sub}_s{seed}"
                    return torch.compile(unique_code(g, t), dynamic=False, fullgraph=True,
                                         options={"fx_graph_cache": bool(fx)})

                kq, prod, solve = one(tree_delta_kq_graph, "k"), one(_g3_prod_graph, "p"), one(_FOLD3_SOLVE_KEEP, "s")
                return lambda *a: _fold3_call(kq, prod, solve, *a)
        elif fn is tree_delta_fold3 or fn is tree_delta_verify3:
            # one CP-SAT seed for the three graphs; the self-test checks the composite's outputs (y + committed roots)
            def make(seed, fx=False):  # noqa: F811
                def one(g, sub):
                    t = f"{tag}{sub}" if not seed else f"{tag}{sub}_s{seed}"
                    return torch.compile(unique_code(g, t), dynamic=False, fullgraph=True,
                                         options={"fx_graph_cache": bool(fx)})

                if fn is tree_delta_fold3:
                    kq, prod, solve = one(tree_delta_kqv_graph if norec_enabled() else tree_delta_kq_graph, "k"), \
                        None if split2kqv_enabled() else one(tree_delta_prod_graph, "p"), one(_FOLD3_SOLVE_KEEP, "s")
                    return lambda *a: _fold3_call(kq, prod, solve, *a)
                kq, prod, solve = one(tree_delta_kqv_plain_graph if norec_enabled() else tree_delta_kq_plain_graph,
                                      "k"), None if split2kqv_enabled() else one(tree_delta_prod_graph, "p"), \
                    one(_VERIFY_KEEP, "s")
                return lambda *a: _verify3_call(kq, prod, solve, *a)
        c = _compiled[key] = spyre_selftest.compile_verified(fn, "delta:" + tag, make)
    return c


def _canon_graph(conv, hi, lo):
    return conv * 1.0, hi * 1.0, lo * 1.0


def canon_root(root):
    """Device-side copy of a ``(conv, hi, lo)`` root into the layout a fresh graph output has
    (``SPYRE_GDN_DELTA_CANON=1``; default OFF since the cause was found to be the nondeterministic CP-SAT plan,
    spyre_compile_guard: canon did not change the wrong results and costs 3 eager copies per root). The serving store hands over roots produced by
    other graphs (node graph, prefill, commit) whose device layouts differ (e.g. ``(128, 1, 2, 12, 64)`` with a
    stride-0 dim); the delta graphs computed wrong y on such inputs on some ranks (2026-11-25 chain5 / chain7)."""
    if os.environ.get("SPYRE_GDN_DELTA_CANON", "0") != "1" or root[1].device.type == "cpu":
        return root
    out = []
    for t in root:
        # a fresh default-layout allocation (the layout a host upload gets), filled by an eager device copy; a compiled
        # pointwise copy keeps the input's layout (chain8), so it does not normalize
        n = torch.empty(tuple(t.shape), dtype=t.dtype, device=t.device)
        n.copy_(t)
        out.append(n)
    return tuple(out)


def canon_inputs(qkvz, ba):
    """``SPYRE_GDN_DELTA_CANON_IN=1`` (default off; diagnostic, 2 eager copies per layer call): ``qkvz`` / ``ba`` copied
    into fresh default-layout tensors, the layouts the standalone replays (exact) compiled for; in serving they are
    block-graph intermediates."""
    if os.environ.get("SPYRE_GDN_DELTA_CANON_IN", "0") != "1" or qkvz.device.type == "cpu":
        return qkvz, ba
    out = []
    for t in (qkvz, ba):
        n = torch.empty(tuple(t.shape), dtype=t.dtype, device=t.device)
        n.copy_(t)
        out.append(n)
    return tuple(out)


_DEFAULT_LAYOUT: dict = {}
_LAYOUT_LOGGED: set = set()


def _default_layout(t):
    """The device layout a fresh ``torch.empty`` (= a host upload) of ``t``'s shape / dtype gets (cached)."""
    key = (tuple(t.shape), t.dtype, str(t.device))
    if key not in _DEFAULT_LAYOUT:
        _DEFAULT_LAYOUT[key] = dev._layout_key(torch.empty(tuple(t.shape), dtype=t.dtype, device=t.device))
    return _DEFAULT_LAYOUT[key]


def canon_commit_mode() -> str:
    """``SPYRE_GDN_DELTA_CANON_COMMIT``: ``1`` (default, auto) copy every commit-graph input whose device layout
    differs from a fresh upload's (e.g. a verify output with a non-STANDARD ElementArrangement) into a fresh
    default-layout tensor, ``all`` copy every input, ``0`` opt out (raw serving layouts: wrong on 57f6bd95, see below).
    Inputs already in the upload layout are not copied, so auto costs nothing where the layouts already agree.
    Default-on since 2026-12-14: STF Q01 FOLD=0 with it is 14.28 tok/s lossless on 4 cards (pf2, stock 57f6bd95);
    without it the serving self-test FAILs on that stack.

    Why (2026-12-14, pf3 torch-spyre 57f6bd95): the depth-8 delta commit ``delta:c1x16d8sV3`` lowers wrong in serving
    (rel 0.48-0.74 vs the card node path, every CP-SAT seed, stock and +ab132e85 alike), while the same graph at the
    same shapes on freshly UPLOADED inputs passes (probe ``--part dcommit --fold-depth 8``: rel 3e-7), and the CPU
    eager commit on the canonical copies of the serving inputs matches the node path (the V3 verify's scratch
    self-test). Serving's commit inputs are V3 verify-graph outputs (scratch, kept qkvz) and store roots, i.e.
    non-upload device layouts. The copy is exact (same dtype); the commit then compiles for upload layouts."""
    v = os.environ.get("SPYRE_GDN_DELTA_CANON_COMMIT", "").strip() or "1"
    if v not in ("0", "1", "all"):
        raise ValueError(f"SPYRE_GDN_DELTA_CANON_COMMIT={v!r}: expected 0 (off), 1 (auto, default) or all")
    return v


def canon_commit_inputs(tensors, tag=None):
    """``tensors`` with the non-upload-layout entries (mode ``1``) or all (``all``) replaced by fresh default-layout
    device copies (:func:`canon_commit_mode`). Host tensors pass through. With ``SPYRE_GDN_DELTA_LAYOUT_LOG=1`` (or
    canon on) the first call per ``tag`` prints every input's shape / stride / layout and whether it was copied
    (``GDN_DELTA_COMMIT_LAYOUTS``): the capture of serving's real commit inputs."""
    mode = canon_commit_mode()
    log = tag is not None and tag not in _LAYOUT_LOGGED and (
        mode != "0" or os.environ.get("SPYRE_GDN_DELTA_LAYOUT_LOG", "0") == "1")
    out, rows = [], []
    for i, t in enumerate(tensors):
        if not isinstance(t, torch.Tensor) or t.device.type == "cpu":
            out.append(t)
            continue
        lay = dev._layout_key(t) if (log or mode == "1") else None
        dflt = _default_layout(t) if (log or mode == "1") else None
        copy = mode == "all" or (mode == "1" and lay != dflt)
        if copy:
            n = torch.empty(tuple(t.shape), dtype=t.dtype, device=t.device)
            n.copy_(t)  # eager device copy into the upload layout (a compiled copy keeps the input layout, chain8)
            t = n
        out.append(t)
        if log:
            rows.append({"i": i, "shape": list(t.shape), "dtype": str(t.dtype).replace("torch.", ""),
                         "stride": list(tensors[i].stride()), "offset": int(tensors[i].storage_offset()),
                         "contig": bool(tensors[i].is_contiguous()), "layout": repr(lay)[:200],
                         "upload_layout": lay == dflt, "copied": bool(copy)})
    if log:
        import json

        _LAYOUT_LOGGED.add(tag)
        print("GDN_DELTA_COMMIT_LAYOUTS " + json.dumps({"tag": tag, "mode": mode, "inputs": rows}), flush=True)
    return out


# ---------------------------------------------------------------------------
# runtime
# ---------------------------------------------------------------------------


@dataclass
class DevicePlan:
    """STF-R E3 (``SPYRE_STF_RESIDENT=1``, set through ``stf_hooks.set_round(gdn_plan=...)``): this round's plan
    tensors built ON THE CARD (``stf_resident.adaptive_topology`` / ``delta_commit_selectors`` / ``fold_lagsel``),
    in exactly the layouts ``make_delta_plan`` / ``make_commit_plan`` / ``compose_fold_lagsel`` produce (bit-equal on
    CPU, test_stf_hooks). They replace the host plans; the host only keeps a shape plan (chain parents)."""

    nreq: int
    width: int
    lagsel: torch.Tensor
    anc: torch.Tensor
    strict: torch.Tensor
    pathsel: Optional[torch.Tensor] = None
    lastsel: Optional[torch.Tensor] = None
    convsel: Optional[torch.Tensor] = None
    depth: int = 8
    fold_lagsel: Optional[torch.Tensor] = None


def _device_plan() -> Optional[DevicePlan]:
    if os.environ.get("SPYRE_STF_RESIDENT", "0") != "1":
        return None  # STF-R off: no device plan (and trees without stf_hooks.py keep working)
    from sglang_spyre_backend import stf_hooks

    stf = stf_hooks.current()
    return None if stf is None else stf.gdn_plan


class DeltaPending:
    """Stands in for the node path's per-row ``[(conv, hi, lo)]`` list of one layer's verify:
    ``len`` = rows, ``[row]`` runs the commit graph for that row (bs1 ``DeviceGDNStates.commit``);
    :meth:`commit_rows` commits several requests in one graph (``commit_batch``)."""

    def __init__(self, runner, store, layer_id, plan, qkvz, roots, scratch, params, slots=None, ba=None, src="V1"):
        self.runner, self.store, self.layer_id, self.plan = runner, store, layer_id, plan
        self.qkvz, self.roots, self.scratch, self.params = qkvz, roots, scratch, params
        # the verify form that produced ``scratch`` (V1 plain, G1 fold2, F1 deferred, N null; split forms V3 / G3): part
        # of the commit graph's tag / seed key, so a commit fed by one producer never reuses (or blacklists) the seed
        # map entry of another (2026-11-26: e2d2's SPLIT3 commit wrote -1 over the fp16 c1x16d4 key)
        self.src = src
        self.ba = ba  # owned copy of the verify's ``ba`` (graph output; None for the null pending)
        self.slots = None if slots is None else tuple(int(s) for s in slots)

    def __len__(self):
        return self.plan.rows

    def __getitem__(self, row):
        row = int(row)
        if not 0 <= row < self.plan.rows:
            raise IndexError(row)
        w = self.plan.width
        if self.plan.nreq != 1:
            raise RuntimeError("batch verify committed one row at a time: use commit_rows")
        return self.commit_rows([row // w], [row % w])[0]

    def commit_rows(self, reqs, steps):
        """``(conv, hi, lo)`` of request ``reqs[k]``'s row ``steps[k]``, all requests of the forest in one
        graph (unlisted requests keep their root: they commit row -1)."""
        plan = self.plan
        full = [-1] * plan.nreq
        for r, s in zip(reqs, steps):
            full[r] = int(s)
        use = [s if s >= 0 else 0 for s in full]
        return self.runner._commit(self, use, full)


def _node_forest(store, tensors, static, roots, qkvz, ba, parents):
    """The card NODE path over a verify forest (the self-test reference of the delta graphs): request ``b``'s rows
    ``b*W .. b*W+W-1`` (``parents[b]``, request-local, -1 = ``roots[b]``), one ``gdn_device._tree_node_graph`` call
    per row (itself self-tested). Returns ``(y [R, HV*Dv], [(conv, hi, lo)] per forest row)``."""
    rows = qkvz.shape[0]
    hv, dv = static[1], static[3]
    w = len(parents[0])
    forest, owner = [], []
    for b, par in enumerate(parents):
        forest += [b * w + int(q) if int(q) >= 0 else -1 for q in par]
        owner += [b] * len(par)
    y = torch.zeros(rows, hv * dv, dtype=qkvz.dtype).to(store.device)
    fn = dev._tree_node_graph if store.device.type == "cpu" else dev._compiled_tree_node()
    states = [None] * len(forest)
    for i, par, sel in store._tree_plan(rows, qkvz.dtype, ba.dtype, forest):
        src = roots[owner[i]] if par < 0 else states[par]
        y, conv, hi, lo = fn(qkvz, ba, sel, y, *src, *tensors, *static)
        states[i] = (conv, hi, lo)
    return y, states


def _scratch_pairs(out, roots, states, plan, eye_v, static):
    """Self-test pairs for a verify's SCRATCH outputs (``out[1:7]``: d, k, g hi/lo), which only the later commit
    reads: on the CPU, the commit of every row (all requests at row ``s``, ``s = 0..W-1``) from the card scratch +
    ``roots`` + the kept ``qkvz`` (``out[-2]``) vs the card node path's state of that row (``states``).

    Applied to every verify form (one-graph and 3-graph, plain and fold2). Why (2026-11-26 e2d2_scr3): the 3-graph
    fold's self-test checked y and the committed roots only; a plan can lower
    y right and a scratch output wrong, and the next commit then failed its self-test identically on every commit
    seed (rel 0.12-0.48, conv exact, ssm wrong). This catches a bad scratch plan at the verify, where the CP-SAT seed
    retry can replace it."""
    from sglang_spyre_backend.spyre_selftest import _canon_cpu

    hk, hv, dk, dv = static[:4]
    scr = [_canon_cpu(t) for t in out[1:7]]
    q = _canon_cpu(out[-2])
    # roots arrive per request as (conv, hi, lo) tuples (plain verify) or already flat (fold outputs): flatten
    rts = [_canon_cpu(t) for rt in roots for t in (rt if isinstance(rt, (tuple, list)) else (rt,))]
    ev = _canon_cpu(eye_v)
    cplan = make_delta_plan([list(p) for p in plan.parents], plan.width, torch.float32)
    pairs = []
    for s_ in range(plan.width):
        steps = [s_] * plan.nreq
        cp = make_commit_plan(cplan, steps, torch.float32)
        with torch.no_grad():
            res = tree_delta_commit_graph(q, cp.pathsel, cp.lastsel, cp.convsel, *scr, ev, rts, plan.nreq, cp.depth,
                                          hk, hv, dk, dv)
        for b in range(plan.nreq):
            ref = states[b * plan.width + s_]
            pairs.append((f"scr_ssm{b}_{s_}", res[3 * b + 1], _canon_cpu(ref[1]), res[3 * b + 2], _canon_cpu(ref[2])))
    return pairs


def _state_pairs(flat, refs):
    """Self-test pairs of ``(conv, hi, lo)`` states (flat card outputs) vs reference states: conv, joined hi/lo."""
    out = []
    for b, r in enumerate(refs):
        out.append((f"conv{b}", flat[3 * b], r[0]))
        out.append((f"ssm{b}", flat[3 * b + 1], r[1], flat[3 * b + 2], r[2]))
    return out


class DeltaTreeRunner:
    def __init__(self, chunk: Optional[int] = None, eager: Optional[bool] = None):
        self.chunk = chunk or _chunk()
        self.eager = eager
        self._plans: dict = {}
        self._cplans: dict = {}
        self.verifies = 0
        self.commits = 0
        self.deferred_verifies = 0
        self.batch_accepts = 0  # B > 1 accepts deferred into the next fold (accept_batch)
        self.materialized = 0  # deferred commits run as commit graphs (materialize)
        # commit depth bucket of the folded commit: None = the accepted path's pow2 bucket (graph variants 1/2/4/8),
        # an int = one fixed bucket (one graph per (B, W, W_prev); the update work grows with it)
        self.fold_depth: Optional[int] = None
        # "fold2" (inputs-only dataflow, default) | "fold" (verify on the in-graph root: wrong y on the card)
        self.fold_form = os.environ.get("SPYRE_GDN_TREE_DELTA_FOLD", "fold2")
        self._fold_lag: dict = {}
        self._deferred: dict = {}  # layer_id -> (DeltaPending, steps): accepted, commit not yet run
        self._bad_fold: set = set()  # fold graph keys (form, B, W, W_prev, depth) that failed the self-test

    def _fn(self, store, which, tag):
        eager = self.eager if self.eager is not None else store.device.type == "cpu"
        fn = {"verify": tree_delta_verify3 if split3_enabled() else _VERIFY_KEEP, "commit": tree_delta_commit_graph,
              "commit_chunk": tree_delta_commit_chunk_graph, "commit_krec": tree_delta_commit_krec_graph,
              "commit_multi": tree_delta_commit_multi_graph, "commit_krec_multi": tree_delta_commit_krec_multi_graph,
              "deferred": _DEFERRED_KEEP, "fold2": tree_delta_fold3 if split3_enabled() else _FOLD_KEEP,
              "fold2g3": tree_delta_fold3_g3}[which]
        return fn if eager else _compile(fn, tag)

    def _plan(self, store, parents_list, width, dtype):
        dp_ = _device_plan()
        if dp_ is not None and len(parents_list) == dp_.nreq and (width or max(len(p) for p in parents_list)) == dp_.width:
            # STF-R: the topology is device data; the host plan only carries the shapes (chain parents)
            skey = (store.device, dtype, "stf-shape", dp_.nreq, dp_.width)
            shape = self._plans.get(skey)
            if shape is None:
                shape = self._plans[skey] = make_delta_plan([list(range(-1, dp_.width - 1))] * dp_.nreq, dp_.width,
                                                            dtype)
            eye_w = self._plans.setdefault((store.device, dtype, "stf-eye", dp_.width), shape.eye_w.to(store.device))
            return shape, (dp_.lagsel, dp_.anc, dp_.strict, eye_w)
        key = (store.device, dtype, width, tuple(tuple(int(x) for x in p) for p in parents_list))
        hit = self._plans.get(key)
        if hit is None:
            if len(self._plans) > 256:
                self._plans.clear()
            plan = make_delta_plan(parents_list, width, dtype)
            consts = tuple(t.to(store.device) for t in (plan.lagsel, plan.anc, plan.strict, plan.eye_w))
            hit = self._plans[key] = (plan, consts)
        return hit

    def tree_verify(self, store, layer_id, host_params, slot, qkvz, ba, parents, conv_pool, ssm_pool):
        """``DeviceGDNStates.tree_verify`` contract (batch 1)."""
        y, pend = self._verify(store, layer_id, host_params, [slot], qkvz, ba, [parents], conv_pool, ssm_pool)
        store.pending[layer_id] = (slot, pend)
        return y

    def tree_verify_batch(self, store, layer_id, host_params, slots, offsets, qkvz, ba, parents_list,
                          conv_pool, ssm_pool):
        """``DeviceGDNStates.tree_verify_batch`` contract: rows ``offsets[i] + j``; uniform width."""
        width = max(len(p) for p in parents_list)
        for i, off in enumerate(offsets):
            if off != i * width:
                raise ValueError(f"delta verify needs uniform rows: request {i} at {off}, width {width}")
        y, pend = self._verify(store, layer_id, host_params, slots, qkvz, ba, parents_list, conv_pool,
                               ssm_pool, width)
        store.pending[layer_id] = dev.BatchPending(tuple(int(s) for s in slots), tuple(int(o) for o in offsets),
                                                   tuple(len(q) for q in parents_list), pend)
        return y

    def _verify(self, store, layer_id, host_params, slots, qkvz, ba, parents_list, conv_pool, ssm_pool,
                width=None):
        p, tensors = store.layer_params(layer_id, host_params)
        if store._dl16:
            ba = ba.to(torch.float16)
        qkvz, ba = canon_inputs(qkvz, ba)
        roots = [canon_root(store.load(layer_id, int(s), conv_pool, ssm_pool)) for s in slots]
        cdt = roots[0][0].dtype
        plan, consts = self._plan(store, parents_list, width, cdt if store.device.type == "cpu" else torch.float16)
        if qkvz.shape[0] < plan.rows:
            raise ValueError(f"verify has {qkvz.shape[0]} rows for {plan.rows} tree rows")
        static = (p.num_k_heads, p.num_v_heads, p.head_k_dim, p.head_v_dim, p.norm_eps)
        flat = [t for rt in roots for t in rt]
        tag = f"v{plan.nreq}x{plan.width}c{self.chunk}" + _form_suffix()
        if split3_enabled():
            tag = "V3" + tag  # the 3-graph form: its own compiled cache entry and seed-map keys
            if plan.nreq > 1:
                tag += "h"  # B > 1 products graph: per-request fp16 hi/lo concat (tree_delta_prod_graph), own seeds
        rows = plan.rows
        # y, and the scratch the later commit reads (_scratch_pairs; every form, 2026-11-26)
        ref = spyre_selftest.reference(
            lambda: _node_forest(store, tensors, static, roots, qkvz, ba, plan.parents),
            lambda out, rd: [("y", out[0][:rows], rd[0][:rows])]
            + _scratch_pairs(out, roots, rd[1], plan, tensors[7], static))
        with ref:
            y, *scratch, keep, keep_ba = self._fn(store, "verify", tag)(qkvz, ba, *consts, flat, list(tensors),
                                                                         plan.nreq, plan.width, self.chunk, *static)
        self.verifies += 1
        store.tree_verifies += 1
        return y, DeltaPending(self, store, layer_id, plan, keep, roots, scratch, (p, tensors), slots, ba=keep_ba,
                               src="V3" if split3_enabled() else "V1")

    def _commit_plan(self, pend: DeltaPending, steps, depth=None):
        dp_ = _device_plan()
        if dp_ is not None and dp_.pathsel is not None and pend.plan.nreq == dp_.nreq and pend.plan.width == dp_.width:
            # STF-R: the accepted path's selectors are device data (``steps`` from the host are ignored)
            return CommitPlan(dp_.depth, dp_.pathsel, dp_.lastsel, dp_.convsel), (dp_.pathsel, dp_.lastsel, dp_.convsel)
        store, plan = pend.store, pend.plan
        dt = plan.lagsel.dtype
        key = (store.device, dt, plan.nreq, plan.width, plan.parents, None if steps is None else tuple(steps), depth)
        hit = self._cplans.get(key)
        if hit is None:
            if len(self._cplans) > 512:
                self._cplans.clear()
            cp = make_commit_plan(plan, steps, dt, depth)
            hit = self._cplans[key] = (cp, tuple(t.to(store.device) for t in (cp.pathsel, cp.lastsel, cp.convsel)))
        return hit

    def _commit_prep(self, pend: DeltaPending, steps):
        """Everything one layer's commit launch needs: ``(which, tag, args, static, build)`` (``build``: the self-test
        reference builder, None without a kept ``ba``)."""
        store, plan = pend.store, pend.plan
        # fold_depth set: one commit graph per width (no per-accept depth buckets compiling mid-run)
        cp, consts = self._commit_plan(pend, steps, self.fold_depth)
        p, tensors = pend.params
        eye_v = tensors[7]
        flat = [t for rt in pend.roots for t in rt]
        krec = commit_krec_enabled() and _device_plan() is None  # STF-R: device selectors, no host ksel
        tag = f"c{plan.nreq}x{plan.width}d{cp.depth}s{getattr(pend, 'src', 'V1')}" + ("K" if krec else "")
        # canonical-layout commit inputs (canon_commit_mode): its own tag, so it never shares a compiled object or a
        # seed-map entry with the raw-layout form (the tag depends on the env only: identical on every rank)
        mode = canon_commit_mode()
        if mode != "0":
            tag += "C" if mode == "1" else "Ca"
        scratch = list(pend.scratch)
        if krec:
            scratch = scratch[0:2] + scratch[4:6]  # d, g only: the k rows are recomputed in the graph
        qkvz_in, *rest = canon_commit_inputs([pend.qkvz, *scratch, *flat], tag)
        scratch_in, flat_in = rest[:len(scratch)], rest[len(scratch):]
        static = (p.num_k_heads, p.num_v_heads, p.head_k_dim, p.head_v_dim, p.norm_eps)
        if krec:
            kkey = ("ksel", id(consts[0]))
            hit = self._cplans.get(kkey)
            if hit is None or hit[0] is not consts[0]:
                hit = self._cplans[kkey] = (consts[0], make_commit_ksel(plan, cp, plan.lagsel.dtype).to(store.device))
            args = (qkvz_in, *consts, hit[1], *scratch_in, tensors[0], tensors[1], eye_v, flat_in)
        else:
            args = (qkvz_in, *consts, *scratch_in, eye_v, flat_in)
        build = None
        if pend.ba is not None:
            def build():
                _, st = _node_forest(store, tensors, static, pend.roots, pend.qkvz, pend.ba, plan.parents)
                return [st[b * plan.width + int(s)] for b, s in enumerate(steps)]
        return ("commit_krec" if krec else "commit"), tag, args, \
            (plan.nreq, cp.depth, p.num_k_heads, p.num_v_heads, p.head_k_dim, p.head_v_dim), build

    def _commit_result(self, pend, outs, full):
        res = []
        for b, s in enumerate(full):
            if s >= 0 and os.environ.get("SPYRE_GDN_DELTA_CLONE_COMMIT", "0") == "1":
                # diagnostic A/B (E4 B=1 bug a): own copies of the committed state, in case an output aliases a
                # buffer that a later graph overwrites
                res.append(tuple(t.clone() for t in outs[3 * b: 3 * b + 3]))
                continue
            res.append(tuple(outs[3 * b: 3 * b + 3]) if s >= 0 else pend.roots[b])
        return res

    def commit_many(self, items):
        """Commits of several layers (``items``: ``[(DeltaPending, reqs, steps)]``, :meth:`DeltaPending.commit_rows`
        arguments) with ``SPYRE_GDN_DELTA_COMMIT_LAYERS=L`` consecutive same-shape layers per launch
        (:func:`tree_delta_commit_multi_graph`). Returns each item's ``commit_rows`` result. L = 1 (default), the
        chunked commit, or STF-R: one launch per layer, unchanged."""
        fulls = []
        for pend, reqs, steps in items:
            full = [-1] * pend.plan.nreq
            for r, s in zip(reqs, steps):
                full[r] = int(s)
            fulls.append(full)
        lay = commit_layers()
        if lay <= 1 or commit_chunk() or _device_plan() is not None:
            return [self._commit(pend, [s if s >= 0 else 0 for s in full], full)
                    for (pend, _, _), full in zip(items, fulls)]
        preps = [self._commit_prep(pend, [s if s >= 0 else 0 for s in full]) for (pend, _, _), full in zip(items, fulls)]
        out = [None] * len(items)
        i = 0
        while i < len(items):
            j = i + 1
            while j < len(items) and j - i < lay and preps[j][:2] == preps[i][:2] and preps[j][3] == preps[i][3]:
                j += 1
            if j - i == 1:
                out[i] = self._commit(items[i][0], [s if s >= 0 else 0 for s in fulls[i]], fulls[i])
                i = j
                continue
            which, tag, _, static, _ = preps[i]
            group = list(range(i, j))
            builds = [preps[k][4] for k in group]
            ref = None
            if all(b is not None for b in builds):
                def build(builds=builds):
                    return [b() for b in builds]

                def pairs(outs, refs, nreq=static[0], group=group):
                    res = []
                    for g, r in enumerate(refs):
                        res += [(f"L{group[g]}{name}", *rest)
                                for name, *rest in _state_pairs(outs[3 * nreq * g: 3 * nreq * (g + 1)], r)]
                    return res

                ref = spyre_selftest.reference(build, pairs)
            with ref if ref is not None else contextlib.nullcontext():
                outs = self._fn(items[i][0].store, which + "_multi", f"{tag}L{j - i}")(
                    [list(preps[k][2]) for k in group], *static)
            self.commits += 1
            nreq = static[0]
            for g, k in enumerate(group):
                out[k] = self._commit_result(items[k][0], outs[3 * nreq * g: 3 * nreq * (g + 1)], fulls[k])
            i = j
        return out

    def _commit(self, pend: DeltaPending, steps, full):
        if commit_chunk() and _device_plan() is None:
            return self._commit_chunked(pend, steps, full, commit_chunk())
        which, tag, args, static, build = self._commit_prep(pend, steps)
        ref = None
        if build is not None:
            ref = spyre_selftest.reference(build, lambda out, refs: _state_pairs(out, refs))
        with ref if ref is not None else contextlib.nullcontext():
            outs = self._fn(pend.store, which, tag)(*args, *static)
        self.commits += 1
        return self._commit_result(pend, outs, full)

    def _commit_chunked(self, pend: DeltaPending, steps, full, chunk: int):
        """:meth:`_commit` as ceil(path / ``chunk``) launches of the depth-``chunk`` chunk graph, each on the previous
        chunk's committed state (:func:`tree_delta_commit_chunk_graph`). Each launch's self-test reference is the
        card node path's state at the chunk's last row. Needs canonical-layout inputs (canon_commit_mode): chunk k>0
        reads chunk k-1's outputs, whose layouts would otherwise differ from the warm-up's (a guard recompile)."""
        if canon_commit_mode() == "0":
            raise RuntimeError("SPYRE_GDN_DELTA_COMMIT_CHUNK needs SPYRE_GDN_DELTA_CANON_COMMIT=1 (default) or all, not 0")
        store, plan = pend.store, pend.plan
        p, tensors = pend.params
        eye_v = tensors[7]
        static = (p.num_k_heads, p.num_v_heads, p.head_k_dim, p.head_v_dim, p.norm_eps)
        mode = canon_commit_mode()
        tag = (f"c{plan.nreq}x{plan.width}d{chunk}k{getattr(pend, 'src', 'V1')}"
               + ("C" if mode == "1" else "Ca"))
        key = (store.device, plan.lagsel.dtype, plan.nreq, plan.width, plan.parents, tuple(int(s) for s in steps),
               "chunk", chunk)
        hit = self._cplans.get(key)
        if hit is None:
            if len(self._cplans) > 512:
                self._cplans.clear()
            hit = self._cplans[key] = [
                (tuple(t.to(store.device) for t in (ps, ls, bs, cs)), last)
                for ps, ls, bs, cs, last in make_commit_chunk_plans(plan, steps, chunk, plan.lagsel.dtype)]
        node = {}

        def node_states():
            if "st" not in node:
                node["st"] = _node_forest(store, tensors, static, pend.roots, pend.qkvz, pend.ba, plan.parents)[1]
            return node["st"]

        roots = list(pend.roots)
        fn = self._fn(store, "commit_chunk", tag)
        for consts, last in hit:
            flat = [t for rt in roots for t in rt]
            qkvz_in, *rest = canon_commit_inputs([pend.qkvz, *pend.scratch, *flat], tag)
            scratch_in, flat_in = rest[:len(pend.scratch)], rest[len(pend.scratch):]
            ref = None
            if pend.ba is not None:
                def build(last=last, roots_k=roots):
                    st = node_states()
                    # a request whose path ended earlier keeps its state: its reference is the current root
                    return [st[b * plan.width + int(r)] if r >= 0 else roots_k[b] for b, r in enumerate(last)]

                ref = spyre_selftest.reference(build, lambda out, refs: _state_pairs(out, refs))
            with ref if ref is not None else contextlib.nullcontext():
                outs = fn(qkvz_in, *consts, *scratch_in, eye_v, flat_in, plan.nreq, chunk, p.num_k_heads,
                          p.num_v_heads, p.head_k_dim, p.head_v_dim)
            self.commits += 1
            roots = [tuple(outs[3 * b: 3 * b + 3]) for b in range(plan.nreq)]
        return [roots[b] if s >= 0 else pend.roots[b] for b, s in enumerate(full)]

    # ------------------------------------------------------------------
    # zero-launch deferred commit (design §6 item 3)
    # ------------------------------------------------------------------

    def accept(self, store, slots, steps) -> None:
        """The post-verify commit WITHOUT a launch: request ``k`` (slot ``slots[k]``) accepted row ``steps[k]``
        in every layer of the pending delta verify. The commit runs at the top of that layer's next
        :meth:`tree_verify_deferred` (or in :meth:`materialize`). Every request of the forest must accept a row
        (``steps[k] >= 0``): the deferred graph commits the whole forest."""
        for layer_id, pend in list(store.pending.items()):
            dp = pend.states if isinstance(pend, dev.BatchPending) else pend[1]
            if not isinstance(dp, DeltaPending):
                raise RuntimeError(f"layer {layer_id}: deferred accept of a non-delta verify")
            if tuple(int(s) for s in slots) != dp.slots:
                raise RuntimeError(f"layer {layer_id}: accept for slots {tuple(slots)}, verified {dp.slots}")
            steps = [int(s) for s in steps]
            for b, s in enumerate(steps):
                if not 0 <= s < len(dp.plan.parents[b]):
                    raise ValueError(f"accepted step {s} outside request {b}'s {dp.plan.width} verify rows")
            self._deferred[layer_id] = (dp, steps)
            # the committed state is not materialized: no stale entry may be read meanwhile
            for s in dp.slots:
                store.entries.pop((layer_id, s), None)
        store.pending.clear()

    def accept_batch(self, store, slots, steps, src_rows=None) -> bool:
        """:meth:`accept` for a B > 1 forest (``BatchPending`` of a delta verify, maybe padded to a request bucket):
        ``slots[k]`` took request ``src_rows[k]``'s (default ``k``) row ``steps[k]`` (``commit_batch`` semantics).
        Padded dummy requests (a repeat of an earlier request's slot) accept row 0: their committed state is never
        stored (deduplicated writes) and their outputs are discarded. False, with nothing changed, when a live
        request has no accepted row (the caller commits now instead: the deferred fold commits every request)."""
        src_rows = list(range(len(steps))) if src_rows is None else list(src_rows)
        plans = []
        for layer_id, pend in store.pending.items():
            if not (isinstance(pend, dev.BatchPending) and isinstance(pend.states, DeltaPending)):
                return False
            dp = pend.states
            full = [None] * dp.plan.nreq
            for slot, step, r in zip(slots, steps, src_rows):
                if slot < 0 or step < 0 or not 0 <= r < len(pend.slots):
                    continue
                if int(pend.slots[r]) != int(slot):
                    return False
                full[r] = int(step)
            seen = set()
            for r, s in enumerate(dp.slots):
                if s in seen and full[r] is None:
                    full[r] = 0  # padded dummy request
                seen.add(s)
            if any(x is None for x in full):
                return False
            plans.append(full)
        if not plans or any(p != plans[0] for p in plans):
            return False
        dp0 = next(iter(store.pending.values())).states
        self.accept(store, dp0.slots, plans[0])
        self.batch_accepts += 1
        return True

    def prewarm_commits(self) -> int:
        """Compile the commit graph (materialize's) of every deferred layer's verify width, by running it on that
        layer's own pending tensors and discarding the result: nothing in the store changes. SPYRE_DFLASH_ADAPTIVE
        calls it once per width in a warm round, so a prompt boundary's materialize never compiles in a timed run.
        Returns the number of launches."""
        n = 0
        for dp, _steps in list(self._deferred.values()):
            zeros = [0] * dp.plan.nreq
            self._commit(dp, zeros, zeros)
            n += 1
        return n

    def has_deferred(self, layer_id=None) -> bool:
        return bool(self._deferred) if layer_id is None else layer_id in self._deferred

    def materialize(self, store, layer_ids=None) -> None:
        """Run the deferred commits as commit graphs (one launch per layer) into ``store.entries``: needed before
        anything else reads the state (decode, host write-back, a batch change)."""
        for layer_id in list(self._deferred if layer_ids is None else layer_ids):
            hit = self._deferred.pop(layer_id, None)
            if hit is None:
                continue
            dp, steps = hit
            self.materialized += 1
            seen = set()
            for s, st in zip(dp.slots, dp.commit_rows(list(range(dp.plan.nreq)), steps)):
                if s in seen:
                    continue  # padded dummy request (repeats a live slot): its state is discarded
                seen.add(s)
                store.entries[(layer_id, s)] = st

    def _null_pending(self, store, layer_id, host_params, slots, qkvz, parents_list, width, conv_pool, ssm_pool):
        """A stand-in previous round whose commit is the identity (the roots are the committed states): lets the
        first round after a decode / prefill run the same deferred graph as every later round."""
        p, tensors = store.layer_params(layer_id, host_params)
        roots = [canon_root(store.load(layer_id, int(s), conv_pool, ssm_pool)) for s in slots]
        cdt = roots[0][0].dtype
        plan, _ = self._plan(store, parents_list, width, cdt if store.device.type == "cpu" else torch.float16)
        n, hv, dk, dv = plan.rows, p.num_v_heads, p.head_k_dim, p.head_v_dim
        zeros = getattr(store, "_delta_zeros", None)
        if zeros is None:
            zeros = store._delta_zeros = {}
        key = (tuple(qkvz.shape), qkvz.dtype, n, hv, dk, dv)
        z = zeros.get(key)
        if z is None:
            h = torch.float16
            z = zeros[key] = tuple(t.to(store.device) for t in (
                torch.zeros(tuple(qkvz.shape), dtype=qkvz.dtype if store.device.type == "cpu" else h),
                torch.zeros(n, hv, dv, dtype=h), torch.zeros(n, hv, dv, dtype=h),
                torch.zeros(n, hv, dk, dtype=h), torch.zeros(n, hv, dk, dtype=h),
                torch.zeros(n, hv, dv, dtype=h), torch.zeros(n, hv, dv, dtype=h)))
        return DeltaPending(self, store, layer_id, plan, z[0], roots, list(z[1:]), (p, tensors), slots, src="N")

    def tree_verify_deferred(self, store, layer_id, host_params, slots, qkvz, ba, parents_list, conv_pool,
                             ssm_pool, null_fold: bool = True):
        """Verify of ``len(slots)`` requests (rows ``k*W .. k*W+W-1``) with the previous round's accepted commit
        folded into the same graph. Without a deferred commit for the layer: ``null_fold`` runs the same graph with
        the identity commit (one graph form for every round), else the plain delta verify.
        Sets ``store.pending[layer_id]`` like ``tree_verify`` (B = 1) / ``tree_verify_batch``; the committed
        states of the previous round land in ``store.entries``. Returns ``y``."""
        width = max(len(p) for p in parents_list)
        hit = self._deferred.pop(layer_id, None)
        if hit is None and null_fold:
            hit = (self._null_pending(store, layer_id, host_params, slots, qkvz, parents_list, width, conv_pool,
                                      ssm_pool), None)
        if hit is None:
            y, pend = self._verify(store, layer_id, host_params, slots, qkvz, ba, parents_list, conv_pool,
                                   ssm_pool, width)
        else:
            dp, steps = hit
            if tuple(int(s) for s in slots) != dp.slots:
                raise RuntimeError(f"layer {layer_id}: deferred verify of slots {tuple(slots)}, accepted {dp.slots}"
                                   " (materialize() first when the batch changes)")
            p, tensors = store.layer_params(layer_id, host_params)
            if store._dl16:
                ba = ba.to(torch.float16)
            qkvz, ba = canon_inputs(qkvz, ba)
            cdt = dp.roots[0][0].dtype
            plan, consts = self._plan(store, parents_list, width, cdt if store.device.type == "cpu" else torch.float16)
            if qkvz.shape[0] < plan.rows:
                raise ValueError(f"verify has {qkvz.shape[0]} rows for {plan.rows} tree rows")
            stf_plan = _device_plan()
            if stf_plan is not None and stf_plan.pathsel is not None:
                depth = int(stf_plan.depth)  # STF-R: one fixed bucket, no host read of the accepted path
            elif self.fold_depth:
                depth = int(self.fold_depth)
            elif steps is None:
                depth = 1
            else:
                depth = _bucket_pow2(max(len(dp.plan.path(b, st)) for b, st in enumerate(steps)))
            # a depth bucket whose fold graph failed the self-test on every CP-SAT seed is routed to the next larger
            # bucket (a bigger bucket commits a shorter path exactly; 2026-11-25 e2d_real: d2 wrong in serving)
            depth_cap = _bucket_pow2(dp.plan.width)
            skip = norec_fold_skip()
            while True:
                if depth in skip and depth < depth_cap and stf_plan is None:
                    depth *= 2  # NOREC: a bucket with a seed-independent wrong fold graph is never built
                    continue
                if depth in skip:
                    raise RuntimeError(f"NOREC fold depth bucket {depth} is skipped (SPYRE_GDN_TREE_DELTA_NOREC_FOLD_SKIP)"
                                       f" and cannot be routed (cap {depth_cap}, fixed STF-R depth {stf_plan is not None})")
                if (self.fold_form, plan.nreq, plan.width, dp.plan.width, depth) in self._bad_fold and depth < depth_cap:
                    depth *= 2
                    continue
                try:
                    cp, cconsts = self._commit_plan(dp, steps, depth)
                    static = (p.num_k_heads, p.num_v_heads, p.head_k_dim, p.head_v_dim, p.norm_eps)
                    prev_flat = [t for rt in (canon_root(r) for r in dp.roots) for t in rt]
                    form = "fold2" if self.fold_form == "fold2" else "deferred"
                    tag = f"{'g' if form == 'fold2' else 'f'}{plan.nreq}x{plan.width}c{self.chunk}p{dp.plan.width}d{depth}"
                    which = form
                    if form == "fold2" and split3_enabled():
                        if depth in split_fold_g3():
                            # spc_foldbug: this bucket runs SPLIT3's proven G3 fold (same tag / seed-map key as SPLIT3)
                            which = "fold2g3"
                            tag = "G3" + tag
                        else:
                            tag = "G3" + _form_suffix() + tag  # split forms: own compiled cache + seed-map keys
                        if plan.nreq > 1:
                            tag += "h"  # B > 1 products graph: per-request fp16 hi/lo concat (_g3_prod_graph), own seeds
                    # canonical-layout inputs for the folded commit too (canon_commit_mode; f01a131 on finish/spec-pf3):
                    # the previous round's scratch k arrives FP32_TO_DL16-arranged from its verify graph (pf2
                    # 2026-12-14 capture), the arrangement the 57f6bd95 d8 commit lowering reads wrong
                    prev_q, prev_scr = dp.qkvz, list(dp.scratch)
                    if canon_commit_mode() != "0":
                        tag += "C" if canon_commit_mode() == "1" else "Ca"
                        prev_q, *rest = canon_commit_inputs([dp.qkvz, *dp.scratch, *prev_flat], tag)
                        prev_scr, prev_flat = rest[:len(dp.scratch)], rest[len(dp.scratch):]
                    vconsts = consts
                    if form == "fold2" and stf_plan is not None and stf_plan.fold_lagsel is not None:
                        vconsts = (stf_plan.fold_lagsel,) + tuple(consts[1:])  # STF-R: composed on the card
                    elif form == "fold2":
                        fkey = (id(consts[0]), id(cconsts[2]))
                        hit2 = self._fold_lag.get(fkey)
                        if hit2 is None or hit2[0] is not consts[0] or hit2[1] is not cconsts[2]:
                            if len(self._fold_lag) > 512:
                                self._fold_lag.clear()
                            base_lag = consts[0] if stf_plan is not None else plan.lagsel  # STF-R: the device lagsel
                            lag = compose_fold_lagsel(base_lag, cp.convsel, plan.nreq).to(store.device)
                            hit2 = self._fold_lag[fkey] = (consts[0], cconsts[2], lag)
                        vconsts = (hit2[2],) + tuple(consts[1:])
                    ref = None
                    if steps is None or dp.ba is not None:
                        def build():
                            if steps is None:  # null fold: the committed states are the roots
                                comm = list(dp.roots)
                            else:
                                _, st = _node_forest(store, dp.params[1], static, dp.roots, dp.qkvz, dp.ba, dp.plan.parents)
                                comm = [st[b * dp.plan.width + int(s)] for b, s in enumerate(steps)]
                            y_ref, st_v = _node_forest(store, tensors, static, comm, qkvz, ba, plan.parents)
                            return y_ref, comm, st_v

                        rows = plan.rows
                        # y, the committed roots, and the scratch the later commit reads (every form)
                        ref = spyre_selftest.reference(
                            build, lambda out, rd: [("y", out[0][:rows], rd[0][:rows])] + _state_pairs(out[7:-2], rd[1])
                            + _scratch_pairs(out, out[7:-2], rd[2], plan, tensors[7], static))
                    with ref if ref is not None else contextlib.nullcontext():
                        outs = self._fn(store, which, tag)(qkvz, ba, *vconsts, prev_q, *cconsts, prev_scr,
                                                          prev_flat, list(tensors), plan.nreq, plan.width, self.chunk,
                                                          depth, *static)
                    FOLD_DEPTHS[depth] = FOLD_DEPTHS.get(depth, 0) + 1
                    fk = (tag[: tag.index("g")] if "g" in tag else tag, depth)
                    FOLD_FORMS[fk] = FOLD_FORMS.get(fk, 0) + 1
                    break
                except spyre_selftest.SelftestFailure as exc:
                    # (a fixed fold_depth too: correctness first, the next bucket is one more graph for that width)
                    if depth >= depth_cap or stf_plan is not None:
                        print(f"SPYRE_GRAPH_SELFTEST FAIL: no fold graph for depth {depth}: {exc}", flush=True)
                        raise
                    self._bad_fold.add((self.fold_form, plan.nreq, plan.width, dp.plan.width, depth))
                    print(f"gdn_tree_delta: fold depth bucket {depth} failed its self-test on every seed; "
                          f"using bucket {depth * 2}", flush=True)
                    depth *= 2
            y, scratch, flat, keep, keep_ba = outs[0], list(outs[1:7]), outs[7:-2], outs[-2], outs[-1]
            roots = [tuple(flat[3 * b: 3 * b + 3]) for b in range(plan.nreq)]
            seen = set()
            for s, rt in zip(slots, roots):
                if int(s) in seen:
                    continue  # a padded dummy request on a live request's slot (dflash_forest request_bucket)
                seen.add(int(s))
                store.entries[(layer_id, int(s))] = rt
            self.deferred_verifies += 1
            store.tree_verifies += 1
            pend = DeltaPending(self, store, layer_id, plan, keep, roots, scratch, (p, tensors), slots, ba=keep_ba,
                                src=("G3" if split3_enabled() else "G1") if form == "fold2" else "F1")
        if len(slots) == 1:
            store.pending[layer_id] = (int(slots[0]), pend)
        else:
            store.pending[layer_id] = dev.BatchPending(tuple(int(s) for s in slots),
                                                       tuple(i * width for i in range(len(slots))),
                                                       tuple(len(q) for q in parents_list), pend)
        return y


def commit_bs1_layers(store, slot: int, step: int) -> bool:
    """``DeviceGDNStates.commit`` of a batch-1 delta verify through :meth:`DeltaTreeRunner.commit_many` (several layers
    per launch, ``SPYRE_GDN_DELTA_COMMIT_LAYERS > 1``). False (nothing done): L = 1, or a pending layer is not a
    batch-1 delta verify (the caller runs the per-layer commit)."""
    if commit_layers() <= 1 or not store.pending:
        return False
    items = []
    for layer_id, pend in store.pending.items():
        if not (isinstance(pend, tuple) and len(pend) == 2 and isinstance(pend[1], DeltaPending)):
            return False
        vslot, dp = pend
        if vslot != slot:
            raise RuntimeError(f"device verify of slot {vslot} committed as slot {slot}")
        if dp.plan.nreq != 1 or not 0 <= step < dp.plan.rows:
            return False
        items.append((layer_id, dp))
    res = runner().commit_many([(dp, [0], [step]) for _, dp in items])
    for (layer_id, _), r in zip(items, res):
        store.entries[(layer_id, slot)] = r[0]
    store.pending.clear()
    return True


_RUNNER: Optional[DeltaTreeRunner] = None


def runner() -> DeltaTreeRunner:
    global _RUNNER
    if _RUNNER is None:
        _RUNNER = DeltaTreeRunner()
    return _RUNNER


__all__ = [
    "CommitPlan",
    "DeltaPending",
    "DeltaPlan",
    "DeltaTreeRunner",
    "delta_enabled",
    "make_commit_plan",
    "make_delta_plan",
    "runner",
    "tree_delta_commit_graph",
    "tree_delta_commit_chunk_graph",
    "make_commit_chunk_plans",
    "compose_fold_lagsel",
    "tree_delta_deferred_graph",
    "tree_delta_fold_graph",
    "tree_delta_graph",
    "tree_depth_bucket",
]
