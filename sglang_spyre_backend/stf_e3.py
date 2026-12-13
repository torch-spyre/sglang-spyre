"""STF-R E3: the resident round with the REAL DFlash2 drafter (``dflash_spyre.SpyreDFlash2Drafter``).

The drafter's own layer graphs are reused unchanged; only their per-round inputs, which the host drafter builds
from accepted lengths (``_write`` / ``_mask`` / ``_rot``), are built here by device graphs from the segment state,
so a round needs no host read:

* context rows: the previous round's 16 verify rows (the target taps) are written at a shared static cursor
  (16 slots per round, no-move); the accepted path becomes their validity;
* the attention mask: ``delta + b < G`` per slot, where ``G`` is the host's per-segment window threshold for slots
  committed before the segment (``clamp(window - (P0 - pos), 0, 128)``) and 128 for slots made valid in-segment and
  for the block columns (all within-segment offsets are <= 80, so every device value is a small exact integer);
* RoPE rows: one-hot picks (offset ``delta + depth`` / ``delta + b``) from the per-segment host table of the
  drafter's rotation rows for positions ``P0 + j``. Absolute positions never live on the card (DL16 is exact only
  to 1024);
* the lattice: per-rank head logits -> ``stf_resident.topk_local`` (K candidates) -> merge; the selector's
  predecessor / successor codebook rows by exact one-hot matmuls over the vocab shard (summed over ranks, as the
  embedding); scores = unary + bilinear, log-softmax over the K candidates, x8 clamp -> the ``edge_table``.

The block embeddings (anchor = the pending bonus, then mask rows) come from the program's one-hot embedding.

Host work per round: only enqueues; the cursor and the slot offsets are static. Per segment: one upload of
``G`` and the RoPE table, and the readout (``slot_positions_after_readout``) that records the positions of the slots
the segment validated.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Sequence

import torch

from sglang_spyre_backend import stf_resident as S

F16 = S.F16
STICK = S.STICK
G_OPEN = 128.0  # "always visible" threshold (> every within-segment offset)


def drafter_round_inputs(valid_new, path_prev, place_c, delta, delta_prev, dep_prev, g, b_col, iota_j, rot_tab,
                         eye_p, fill, n: int, blk: int, margin: float = 0.0):
    """Device inputs of one resident draft.

    ``valid_new [W, cols]``: slots validated in this segment; ``path_prev [W, 64]`` / ``dep_prev [W, 64]`` /
    ``delta_prev [W, 1]``: the previous round's accepted path, node depths and offset (its 16 verify rows are the
    context rows written now, at the columns ``place_c [64, cols]`` maps them to); ``delta [W, 1]``: the current
    offset (the anchor sits at ``P0 + delta``); ``g [W, cols]`` the host window thresholds; ``rot_tab [W, J, 2D]``.
    Returns ``(valid_new, mask [W, 1, B, cols], rot_ctx [W*n, 2, 2, D/2], rot_blk [W*B, 2, 2, D/2])``."""
    nreq = valid_new.shape[0]
    valid_new = valid_new + S._mm(path_prev, place_c)
    thr = g + G_OPEN * valid_new  # [W, cols]
    q = delta.unsqueeze(-1) + b_col  # [W, B, 1]
    ok = (q < thr.unsqueeze(1)).to(F16)  # [W, B, cols]
    mask = ((1 - ok) * fill).unsqueeze(1)
    dcol = (eye_p * dep_prev.unsqueeze(1)).sum(-1, keepdim=True)[:, :n]  # [W, n, 1]
    # the RoPE table starts ``margin`` rows before P0: the previous segment's last verify rows (written by this
    # segment's first draft) sit up to ``block`` positions before P0
    oh_c = ((delta_prev.unsqueeze(-1) + dcol + margin) == iota_j).to(rot_tab.dtype)  # [W, n, J]
    oh_b = ((q + margin) == iota_j).to(rot_tab.dtype)  # [W, B, J]
    d2 = rot_tab.shape[-1]
    rot_ctx = torch.matmul(oh_c, rot_tab).reshape(nreq * n, 2, 2, d2 // 4)
    rot_blk = torch.matmul(oh_b, rot_tab).reshape(nreq * blk, 2, 2, d2 // 4)
    return valid_new, mask, rot_ctx, rot_blk


def block_embeds(anchor_emb, mask_row, sel0, inv_scale: float):
    """``[W, H]`` anchor embeddings -> block input rows ``[1, W*B, H]`` = [anchor, mask, ...] / res_scale.
    ``sel0 [1, B, 1]`` = one-hot row 0; ``mask_row [1, 1, H]`` (the mask token's embedding)."""
    w, h = anchor_emb.shape
    rows = sel0 * anchor_emb.unsqueeze(1) + (1 - sel0) * mask_row  # [W, B, H]
    return (rows * inv_scale).reshape(1, -1, h)


def tp_codebook_rows(top, table, my_rank, chunk_of, off_of, unit, k: int, group_name):
    return S.tp_all_reduce(codebook_rows(top, table, my_rank, chunk_of, off_of, unit, k), group_name)


def head_logits(hout, head_t):
    return S._mm(hout, head_t)


def codebook_rows(top, table, my_rank, chunk_of, off_of, unit, k: int):
    """Codebook rows of the K merged candidates of every row: ``top [R, 4, 64]`` -> partial ``[R, K, r]`` (this
    rank's ids; sum over ranks)."""
    rows = top.shape[0]
    cols = [(unit[:k] * top[:, j, :].unsqueeze(1)).sum(-1, keepdim=True).reshape(rows * k, 1) for j in range(3)]
    out = S.embed_onehot(cols[0], cols[1], cols[2], table, my_rank, chunk_of, off_of)  # [R*K, r]
    return out.reshape(rows, k, -1)


def lattice_edges(top, hproj, pred_c, succ_c, pred_anchor, shift_b, sel1, eye_k, kmask, nreq: int, k: int):
    """Edge table ``[W, E*K, 64]`` from the merged candidates (``top`` values = unary), the selector projection
    ``hproj [W*B, r]`` and the codebook rows (``pred_c`` / ``succ_c [W*B, K, r]`` of each row's candidates,
    ``pred_anchor [W, r]``). Row ``b`` of the block is draft position ``b - 1``; its predecessors are row ``b - 1``'s
    candidates (``shift_b [B, B]``), or the anchor for ``b = 1`` (``sel1 [1, B, 1, 1]``)."""
    rb, kk, r = pred_c.shape
    blk = rb // nreq
    p4 = pred_c.reshape(nreq, blk, kk * r)
    preds = torch.matmul(shift_b, p4).reshape(nreq, blk, kk, r)  # row b <- row b - 1 (rows 0, 1 -> 0)
    preds = preds + sel1 * pred_anchor.reshape(nreq, 1, 1, r)
    a = preds * hproj.reshape(nreq, blk, 1, r)
    s3 = (a.unsqueeze(3) * succ_c.reshape(nreq, blk, 1, kk, r)).sum(-1, keepdim=True)  # [W, B, p, c, 1]
    s = (s3 * eye_k).sum(-2)  # [W, B, p, 64]: lane c
    unary = top[:, 3, :].reshape(nreq, blk, 1, STICK)
    x = s + unary
    x = x * kmask + (1 - kmask) * S.NEG  # lanes >= K are not candidates
    m = x.amax(-1, keepdim=True)
    z = (x - m).float()
    lse = torch.log(torch.exp(z).sum(-1, keepdim=True))
    lp = torch.clamp((z - lse) * S.SCORE_SCALE, min=-S.SCORE_MIN, max=0.0).to(F16)
    lp = lp * kmask + (1 - kmask) * S.PADL
    return lp[:, 1:].reshape(nreq, (blk - 1) * kk, STICK)


@dataclass
class ShardTables:
    """Per-rank vocab shards ``[Vp, *]`` (zero-padded rows): head ``[H, Vp]`` (transposed), pred / succ codebooks."""

    head_t: torch.Tensor
    pred: torch.Tensor
    succ: torch.Tensor


def shard_tables(lm_head: torch.Tensor, pred: torch.Tensor, succ: torch.Tensor, vocabs, dtype=F16) -> List[ShardTables]:
    out = []
    for v in vocabs:
        lo, hi = v.rank * v.shard, v.rank * v.shard + v.valid

        def pad(t):
            z = torch.zeros(v.vp, t.shape[1], dtype=dtype)
            z[: v.valid] = t[lo:hi].to(dtype)
            return z

        out.append(ShardTables(pad(lm_head).t().contiguous(), pad(pred), pad(succ)))
    return out


class ResidentDrafter:
    """The real drafter driven resident: ``draft_fn`` of :class:`stf_resident.StaticRoundProgram` (``adaptive`` +
    ``draft_cands``). ``taps_fn(round) -> per-tap [1, W*16, H]`` gives the previous verify's target taps (the
    program's verify output on the card; a test stub on the host)."""

    def __init__(self, drafter, vocabs: Sequence[S.VocabConsts], shards: Sequence[ShardTables], n: int = 16,
                 k: int = 4, device="cpu", tp: Optional[tuple] = None):
        """``tp = (group_name, world)``: one rank per process (``vocabs`` / ``shards`` = this rank's), in-graph
        collectives; None: all ranks in this process (tests)."""
        self.d, self.v = drafter, [v.to(device) for v in vocabs]
        self.sh = [ShardTables(*(t.to(device) for t in (s_.head_t, s_.pred, s_.succ))) for s_ in shards]
        self.tp = tp
        self.n, self.k = n, k
        self.dev = torch.device(device)
        cfg = drafter.cfg
        self.blk = drafter.block
        self.e = self.blk - 1
        dt = drafter.dtype
        b = self.blk
        self.b_col = torch.arange(b, dtype=F16).reshape(1, b, 1)
        self.sel0 = torch.zeros(1, b, 1, dtype=dt)
        self.sel0[0, 0] = 1
        self.sel1 = torch.zeros(1, b, 1, 1, dtype=F16)
        self.sel1[0, 1] = 1
        self.shift_b = torch.zeros(b, b, dtype=F16)
        for r in range(2, b):
            self.shift_b[r, r - 1] = 1
        self.eye_k = torch.zeros(k, STICK, dtype=F16)
        self.eye_k[torch.arange(k), torch.arange(k)] = 1
        self.kmask = torch.zeros(1, STICK, dtype=F16)
        self.kmask[0, :k] = 1
        self.eye_p = torch.eye(STICK, dtype=F16)
        self.mask_row = drafter.mask_row.to(dt).reshape(1, 1, -1)
        self.fill = float(drafter._fill())
        self.window = cfg.window
        self.sel_proj = drafter.sel_proj
        for name in ("b_col", "sel0", "sel1", "shift_b", "eye_k", "kmask", "eye_p", "mask_row"):
            setattr(self, name, getattr(self, name).to(self.dev))
        self.e4 = S.tree_consts(S.chain_tree(1), 1).e4

    # -- per segment (host) ------------------------------------------------------------------------------------
    def start_segment(self, rounds: int, slot_pos: torch.Tensor, p0: Sequence[int]):
        """``slot_pos [W, capacity]``: absolute position of every committed context slot (-1: hole / invalid),
        as the host knows it after the last readout. Uploads G and the RoPE table; resets the in-segment state."""
        d = self.d
        cap, cols = d.capacity, d.capacity + STICK
        W = d.batch
        g = torch.zeros(W, cols)
        for w in range(W):
            pos = slot_pos[w]
            ok = pos >= 0
            if self.window is None:
                thr = torch.full_like(pos, G_OPEN, dtype=torch.float32)
            else:
                thr = torch.clamp(self.window - (p0[w] - pos).float(), 0, G_OPEN)
            g[w, :cap] = torch.where(ok, thr, torch.zeros_like(thr))
            g[w, cap : cap + self.blk] = G_OPEN
        self.g = g.to(F16).to(self.dev)
        self.margin = self.blk  # >= the previous segment's last round (accepted + 1 <= block)
        self.jrows = STICK * -(-(self.margin + rounds * (self.e + 1) + self.e + 1 + self.blk) // STICK)
        tabs = [d._rot(torch.arange(p - self.margin, p - self.margin + self.jrows).clamp_min(0)).to("cpu")
                .reshape(self.jrows, -1) for p in p0]
        self.rot_tab = torch.stack(tabs).to(F16).to(self.dev)
        self.iota_j = torch.arange(self.jrows, dtype=F16).reshape(1, 1, self.jrows).to(self.dev)
        self.valid_new = torch.zeros(W, cols, dtype=F16, device=self.dev)
        self.seg_start_cursor = d.cursor

    def place(self, cursor: int):
        cols = self.d.capacity + STICK
        p = torch.zeros(STICK, cols, dtype=F16)
        for i in range(self.n):
            p[i, cursor + i] = 1
        return p.to(self.dev)

    # -- per round (device enqueues only) ----------------------------------------------------------------------
    def draft(self, anchor_emb, rec, delta, prev, feats_split):
        """``prev = (path_prev, dep_prev, delta_prev)`` device rows of the previous round, ``delta_prev`` relative to
        THIS segment's P0 (rebase it by the segment's committed count at a segment start; it is then in
        ``[-block, 0)``); zeros at the very first draft (the 16 written rows are then all invalid); ``feats_split``: per-tap ``[1, W*16, H]`` rows.
        Returns ``(cands [W*B, 4, 64], edges [W, E*K, 64])``."""
        d = self.d
        self._anchor_rec = rec  # the pending bonus token (the anchor), for the selector's predecessor row
        cursor = d.cursor
        if cursor + self.n > d.capacity:
            raise RuntimeError("resident draft context cache full (compaction at readout needed)")
        path_prev, dep_prev, delta_prev = prev
        self.valid_new, mask, rot_ctx, rot_blk = drafter_round_inputs(
            self.valid_new, path_prev, self.place(cursor), delta, delta_prev, dep_prev, self.g, self.b_col,
            self.iota_j, self.rot_tab, self.eye_p, self.fill, self.n, self.blk, float(self.margin))
        self._dbg_mask = mask
        h = block_embeds(anchor_emb.to(d.dtype), self.mask_row, self.sel0, 1.0 / d.res_scale).to(d.dtype)
        c_idx = torch.arange(cursor, cursor + self.n).to(self.dev)
        res = ctx = None
        mask = mask.to(d.dtype)
        rot_ctx, rot_blk = rot_ctx.to(d.dtype), rot_blk.to(d.dtype)
        for i in range(len(d.layers)):
            out = d._fn("block", i)(h, res, feats_split, ctx, rot_ctx, rot_blk, mask, d.keys[i], d.values[i], c_idx,
                                    d.block_index, d._shifts, d.expand)
            if i == len(d.layers) - 1:
                h, ctx = out
            else:
                h, res, ctx = out
        d.cursor = cursor + self.n
        self.last_hidden = h
        return self.lattice(h.to(F16), anchor_emb)

    def lattice(self, hout, anchor_emb):
        v0, k = self.v[0], self.k
        if self.tp is not None:
            gname, world = self.tp
            v, sh = v0, self.sh[0]
            top = S.tp_draft_topk(head_logits(hout, sh.head_t), v.keep3, v.neg3, v.iota_c3, v.off3, v.iota64, v.kmask,
                                  v.unit, v.cand_shift, v.cand_rank, v.cand_pad, k, world, gname)
            hproj = S._mm(hout, self.sel_proj.to(F16))
            pred_c = tp_codebook_rows(top, sh.pred, v.my_rank, v.chunk_of, v.off_of, v.unit, k, gname)
            succ_c = tp_codebook_rows(top, sh.succ, v.my_rank, v.chunk_of, v.off_of, v.unit, k, gname)
            pred_a = S.tp_embed_rec(self._anchor_rec, sh.pred, v.my_rank, v.chunk_of, v.off_of, self.e4, gname)
            edges = lattice_edges(top, hproj, pred_c, succ_c, pred_a, self.shift_b, self.sel1, self.eye_k,
                                  self.kmask, self.d.batch, k)
            self.last_top = top
            return top, edges
        local = []
        for v, sh in zip(self.v, self.sh):
            lg = head_logits(hout, sh.head_t)
            local.append(S.topk_local(lg, v.keep3, v.neg3, v.iota_c3, v.off3, v.iota64, v.kmask, v.unit, k))
        top = S.topk_merge(torch.stack(local, 0), v0.cand_shift, v0.cand_rank, v0.cand_pad, v0.iota64, v0.unit,
                           len(self.v), k)
        hproj = S._mm(hout, self.sel_proj.to(F16))
        pred_c = succ_c = pred_a = None
        rec = self._anchor_rec
        for v, sh in zip(self.v, self.sh):
            pc = codebook_rows(top, sh.pred, v.my_rank, v.chunk_of, v.off_of, v.unit, k)
            sc = codebook_rows(top, sh.succ, v.my_rank, v.chunk_of, v.off_of, v.unit, k)
            pa = S.embed_rec(rec, sh.pred, v.my_rank, v.chunk_of, v.off_of, self.e4)
            pred_c = pc if pred_c is None else pred_c + pc
            succ_c = sc if succ_c is None else succ_c + sc
            pred_a = pa if pred_a is None else pred_a + pa
        edges = lattice_edges(top, hproj, pred_c, succ_c, pred_a, self.shift_b, self.sel1, self.eye_k, self.kmask,
                              self.d.batch, k)
        self.last_top = top
        return top, edges


__all__ = ["ResidentDrafter", "ShardTables", "block_embeds", "codebook_rows", "drafter_round_inputs",
           "lattice_edges", "shard_tables"]
