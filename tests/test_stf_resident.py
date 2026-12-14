"""Card-free: STF-R's shape-static round (``sglang_spyre_backend/stf_resident.py``) vs host references.

1. Device argmax (chunk stats + stage 2 + TP combine) == ``torch.max``'s first id over the full vocabulary, with
   exact ties and shard padding, TP 1 and 4.
2. Lattice top-k (masked argmax passes + exact rank merge) == a stable sort, with ties, TP 1 and 4.
3. Accept graph == the greedy tree walk and sglang's ``verify_tree_greedy`` port (``eagle_harness_port``), >= 200
   random rounds at B = 1 and 16 on the default tree, chains and random lattice trees.
4. GDN commit selectors built on the "card" == ``gdn_tree_delta.make_commit_plan``.
5. End to end: N-round segments of the static program on a toy causal target (no-move KV + validity mask + RoPE
   picks + one-hot embeddings, TP 1 and 4): every round equals the host references, and the read-out token
   stream equals plain autoregressive greedy decoding of the same target, >= 100 rounds at B = 1 and B = 16.
6. Each graph compiles with inductor (CPU, fullgraph, dynamic=False) in one graph and is bit-equal to eager.

Modules are loaded by file path (no sglang, no torch_spyre). Never calls ``torch.manual_seed`` (it would open the
card through torch_spyre's lazy init on the pod): every generator is a local ``torch.Generator``.
"""

from __future__ import annotations

import importlib.util
import math
import os
import pathlib
import sys

import pytest
import torch

_ROOT = pathlib.Path(__file__).resolve().parents[1]
_PKG = _ROOT / "sglang_spyre_backend"


def _load(name):
    spec = importlib.util.spec_from_file_location(f"_{name}_under_test_stf", _PKG / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


S = _load("stf_resident")
port = _load("eagle_harness_port")
torch.set_num_threads(int(os.environ.get("STF_TEST_THREADS", "4")))
F16 = torch.float16


def gen(seed):
    return torch.Generator().manual_seed(seed)


def shard_logits(full, world, shard, vps):
    """Full ``[R, V]`` logits -> per-rank ``[R, Vp]`` (padding columns hold garbage that must never win)."""
    out = []
    for r in range(world):
        part = full[:, r * shard : (r + 1) * shard]
        pad = torch.full((full.shape[0], vps[r] - part.shape[1]), 6e4, dtype=full.dtype)  # would win unmasked
        out.append(torch.cat([part, pad], dim=1))
    return out


def decode(r, c, o, shard):
    return (r * shard + 64 * c + o).long()


def vocabs(world, shard, vocab, k):
    return [S.vocab_consts(world, r, shard, vocab, k) for r in range(world)]


# ---------------------------------------------------------------------------
# 1. device argmax
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("world", [1, 4])
def test_device_argmax_exact(world):
    g = gen(1)
    shard = 3000
    vocab = world * shard - 41  # the last rank's shard is short
    rows = 37
    full = (torch.randn(rows, vocab, generator=g) * 3).half()
    full[3, 5] = full[3].max() + 1  # winner in rank 0
    full[4, 100] = full[4].max() + 1
    full[4, vocab - 1] = full[4, 100]  # tie across ranks -> lowest id
    full[5, 70] = full[5].max() + 1
    full[5, 71] = full[5, 70]  # tie inside a chunk
    full[6, 64 * 7 + 3] = full[6].max() + 1
    full[6, 64 * 9] = full[6, 64 * 7 + 3]  # tie across chunks
    full[7] = 1.0  # all equal -> id 0
    vc = vocabs(world, shard, vocab, 4)
    parts = shard_logits(full, world, shard, [v.vp for v in vc])
    e4 = S.tree_consts(S.chain_tree(1), 1).e4
    local = [S.argmax_local(p, v.keep3, v.neg3, v.iota_c3, v.iota64, e4) for p, v in zip(parts, vc)]
    for p, v in zip(parts, vc):  # the constant-input stats == the card-proven chunk_argmax_stats
        got, want = S.chunk_stats(p, v.keep, v.neg_row, v.iota64), port.chunk_argmax_stats(p, v.valid)
        want = torch.where(want == -6.0e4, torch.full_like(want, S.NEG), want)  # only the mask value differs (DL16)
        assert torch.equal(got, want)
    tok = S.argmax_combine(torch.cat(local, 0), e4, world).float()
    ids = decode(tok[:, 0], tok[:, 1], tok[:, 2], shard)
    assert torch.equal(ids, S.ref_argmax(full))
    assert torch.equal(tok[:, 3], full.float().max(-1).values)


# ---------------------------------------------------------------------------
# 2. lattice top-k
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("world,k", [(1, 4), (4, 4), (4, 6), (1, 16)])
def test_topk_exact(world, k):
    g = gen(2 + k)
    shard = 2500
    vocab = world * shard - 9
    rows = 24
    full = (torch.randn(rows, vocab, generator=g) * 2).half()
    full[0, :] = 0.5  # all tied: ids 0..k-1
    full[1, 10] = full[1, 2000] = full[1, vocab - 1] = 9.0  # 3-way tie across ranks
    full[2, 64:70] = 8.0  # ties inside a chunk
    full[3, ::shard // 3] = 7.5  # ties spread over ranks
    vc = vocabs(world, shard, vocab, k)
    parts = shard_logits(full, world, shard, [v.vp for v in vc])
    e4 = S.tree_consts(S.chain_tree(1), 1).e4
    local = [S.topk_local(p, v.keep3, v.neg3, v.iota_c3, v.off3, v.iota64, v.kmask, v.unit, k)
             for p, v in zip(parts, vc)]
    v0 = vc[0]
    top = S.topk_merge(torch.stack(local, 0), v0.cand_shift, v0.cand_rank, v0.cand_pad, v0.iota64, v0.unit, world,
                       k).float()
    ids = decode(top[:, 0, :k], top[:, 1, :k], top[:, 2, :k], shard)
    want = S.ref_topk(full, k)
    assert torch.equal(ids, want)
    assert torch.equal(top[:, 3, :k], full.float().gather(1, want))


# ---------------------------------------------------------------------------
# 3. accept
# ---------------------------------------------------------------------------


def random_lattice_tree(g, n, max_depth=7, max_rank=4):
    paths = {()}
    while len(paths) < n:
        base = list(paths)[int(torch.randint(len(paths), (1,), generator=g))]
        if len(base) >= max_depth:
            continue
        r = int(torch.randint(max_rank, (1,), generator=g))
        paths.add(base + (r,))
    return S.StaticTree.from_rank_paths(paths)


def _tok_rows(ids, shard):
    """Token ids -> packed rows ``[R, 64]`` (rank, chunk, offset, 0)."""
    rows = torch.zeros(len(ids), 64, dtype=F16)
    for i, t in enumerate(ids):
        r, c, o = S.encode_token(int(t), shard)
        rows[i, 0], rows[i, 1], rows[i, 2] = r, c, o
    return rows


def _dtok(ids_b, shard):
    """Per request node ids -> ``[B, 4, NP]``."""
    out = torch.zeros(len(ids_b), 4, 64, dtype=F16)
    for b, ids in enumerate(ids_b):
        for i, t in enumerate(ids):
            r, c, o = S.encode_token(int(t), shard)
            out[b, 0, i], out[b, 1, i], out[b, 2, i] = r, c, o
    return out


def run_accept(c, tgt_rows, dtok):
    return S.accept_graph(tgt_rows, dtok, c.eye_n, c.e4, c.par_t, c.anc_t, c.anc, c.root, c.nonroot, c.real,
                          c.depth_row, c.score_row)


def sglang_accept(tree, draft_ids_b, target_ids_b):
    """eagle_harness_port.verify_tree_greedy_torch (the sgl-kernel VerifyTreeGreedy port) on B copies of the tree."""
    bs, n = len(draft_ids_b), tree.n
    ridx, nxt, sib = S.sglang_retrieve(tree)
    depth = tree.max_depth + 1
    cand = torch.tensor(draft_ids_b, dtype=torch.long)
    rindex = torch.tensor([[b * n + i for i in ridx] for b in range(bs)])
    predicts = torch.zeros(bs * n, dtype=torch.long)
    acc_index = torch.full((bs, depth), -1, dtype=torch.long)
    acc_num = torch.zeros(bs, dtype=torch.long)
    port.verify_tree_greedy_torch(predicts, acc_index, acc_num, cand, rindex, torch.tensor([nxt] * bs),
                                  torch.tensor([sib] * bs), torch.tensor(target_ids_b, dtype=torch.long).reshape(-1))
    return acc_index, acc_num, predicts


def _check_round(tree, c, draft_ids_b, target_ids_b, shard):
    bs = len(draft_ids_b)
    tgt = _tok_rows([t for row in target_ids_b for t in row], shard)
    dt = _dtok(draft_ids_b, shard)
    sel, path, rec = run_accept(c, tgt, dt)
    acc_index, acc_num, predicts = sglang_accept(tree, draft_ids_b, target_ids_b)
    stats = []
    for b in range(bs):
        node, p, acc, bonus = S.ref_tree_accept(tree, draft_ids_b[b], target_ids_b[b])
        want_sel = torch.zeros(64)
        want_sel[node] = 1
        want_path = torch.zeros(64)
        want_path[p] = 1
        assert torch.equal(sel[b].float(), want_sel), (b, node)
        assert torch.equal(path[b].float(), want_path), (b, p)
        r = rec[b].float()
        assert int(r[3]) == acc
        assert int(decode(r[0], r[1], r[2], shard)) == bonus
        # sglang kernel semantics: same accepted rows, count and bonus
        assert int(acc_num[b]) == acc
        assert [int(x) - b * tree.n for x in acc_index[b, : acc + 1]] == p
        assert int(predicts[b * tree.n + node]) == bonus
        stats.append(acc)
    return stats


def _random_round(g, tree, bs, vocab, p_hit=0.75):
    """Draft ids follow the lattice rule (node token = candidate rank of its depth); the target follows a random
    path through the tree with probability ``p_hit`` per step, else a random token."""
    dep = tree.depths
    draft_b, target_b = [], []
    for _ in range(bs):
        cands = [torch.randperm(vocab, generator=g)[:64].tolist() for _ in range(tree.max_depth)]
        draft = [int(torch.randint(vocab, (1,), generator=g))] + [cands[dep[i] - 1][tree.ranks[i]] for i in range(1, tree.n)]
        target = [int(torch.randint(vocab, (1,), generator=g)) for _ in range(tree.n)]
        children = [[] for _ in range(tree.n)]
        for i in range(1, tree.n):
            children[tree.parents[i]].append(i)
        for i in range(tree.n):  # each node: predict one of its children's tokens with prob p_hit
            if children[i] and float(torch.rand(1, generator=g)) < p_hit:
                target[i] = draft[children[i][int(torch.randint(len(children[i]), (1,), generator=g))]]
            elif float(torch.rand(1, generator=g)) < 0.1:
                target[i] = cands[min(dep[i], tree.max_depth - 1)][int(torch.randint(4, (1,), generator=g))]
        draft_b.append(draft)
        target_b.append(target)
    return draft_b, target_b


@pytest.mark.parametrize("bs", [1, 16])
def test_accept_random_rounds(bs):
    g = gen(10 + bs)
    shard, world = 62080, 4
    vocab = shard * world
    trees = [S.DEFAULT_TREE16, S.chain_tree(7), S.chain_tree(1)] + [random_lattice_tree(g, n) for n in (4, 8, 12, 16, 16, 24, 40)]
    total, hist = 0, {}
    for tree in trees:
        c = S.tree_consts(tree, bs)
        for _ in range(30 if tree is S.DEFAULT_TREE16 else 12):
            d, t = _random_round(g, tree, bs, vocab)
            for a in _check_round(tree, c, d, t, shard):
                hist[a] = hist.get(a, 0) + 1
            total += 1
    assert total >= 100
    assert len(hist) >= 6, hist  # accept lengths 0..7 all exercised
    print(f"accept rounds={total} bs={bs} accept histogram {dict(sorted(hist.items()))}")


def test_tree_validation():
    with pytest.raises(ValueError):
        S.StaticTree((-1, 0, 0), (-1, 0, 0))  # duplicate sibling rank
    with pytest.raises(ValueError):
        S.StaticTree((-1, 1), (-1, 0))
    t = S.DEFAULT_TREE16
    assert t.n == 16 and t.max_depth == 7


# ---------------------------------------------------------------------------
# 4. GDN delta commit selectors
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("bs", [1, 3, 16])
def test_delta_commit_selectors(bs):
    sys.path.insert(0, str(_ROOT))
    from sglang_spyre_backend import gdn_tree_delta as dl

    g = gen(40 + bs)
    for tree in (S.DEFAULT_TREE16, S.chain_tree(7), random_lattice_tree(g, 12)):
        c = S.tree_consts(tree, bs)
        plan = dl.make_delta_plan([list(tree.parents)] * bs, width=tree.n)
        assert dl.tree_depth_bucket(plan) == c.dbucket
        for _ in range(10):
            steps = [int(torch.randint(tree.n, (1,), generator=g)) for _ in range(bs)]
            sel = torch.zeros(bs, 64, dtype=F16)
            path = torch.zeros(bs, 64, dtype=F16)
            rec = torch.zeros(bs, 64, dtype=F16)
            for b, s in enumerate(steps):
                sel[b, s] = 1
                path[b, tree.path(s)] = 1
                rec[b, 3] = tree.depths[s]
            ps, ls, cs = S.delta_commit_selectors(sel, path, rec, c.e4, c.eye_p, c.depth_oh, c.shift_q, c.q_isconv,
                                                  c.q_r, c.q_depth, c.k3, c.conv_blk)
            want = dl.make_commit_plan(plan, steps, depth=c.dbucket)
            assert torch.equal(ps, want.pathsel)
            assert torch.equal(ls, want.lastsel)
            assert torch.equal(cs, want.convsel)


# ---------------------------------------------------------------------------
# 5. end to end: toy causal target, N-round segments
# ---------------------------------------------------------------------------


class ToyTarget:
    """One causal attention layer + LM head in fp64 over fp16 embeddings / RoPE rows. K and V of a token depend
    only on (token, position), so the no-move KV slot a verify node writes is exactly the AR cache entry when
    the node is accepted."""

    def __init__(self, vocab, hidden=64, rot=8, seed=0):
        g = gen(seed)
        self.vocab, self.h, self.rot = vocab, hidden, rot
        self.emb = (torch.randn(vocab, hidden, generator=g) * 0.5).half()
        d = torch.float64
        self.wq = torch.randn(hidden, hidden, generator=g, dtype=d) / math.sqrt(hidden)
        self.wk = torch.randn(hidden, hidden, generator=g, dtype=d) / math.sqrt(hidden)
        self.wv = torch.randn(hidden, hidden, generator=g, dtype=d) / math.sqrt(hidden)
        self.wout = torch.randn(vocab, hidden, generator=g, dtype=d) * 3.0
        self.inv = 1.0 / (100.0 ** (torch.arange(rot, dtype=d) / rot))

    def rope_rows(self, positions):
        """fp16 ``[len, 2*rot]`` (cos | sin) rows: the per-segment host table."""
        ang = torch.tensor(positions, dtype=torch.float64)[:, None] * self.inv[None]
        return torch.cat([ang.cos(), ang.sin()], dim=-1).half()

    def _rot(self, x, rope):
        cos, sin = rope[..., : self.rot].double(), rope[..., self.rot :].double()
        a, b = x[..., : self.rot], x[..., self.rot : 2 * self.rot]
        return torch.cat([a * cos - b * sin, a * sin + b * cos, x[..., 2 * self.rot :]], dim=-1)

    def kv(self, emb16, rope16):
        h = emb16.double()
        return self._rot(h @ self.wk.T, rope16), h @ self.wv.T

    def logits(self, emb16, rope16, keys, vals, mask):
        """Query rows ``[Q, H]`` over keys ``[S, H]`` with mask ``[Q, S]`` -> fp16 logits ``[Q, V]``."""
        h = emb16.double()
        q = self._rot(h @ self.wq.T, rope16)
        s = q @ keys.T / math.sqrt(self.h)
        s = torch.where(mask > 0, s, torch.full_like(s, -math.inf))
        o = h + torch.softmax(s, dim=-1) @ vals
        return (o @ self.wout.T).half()

    def greedy(self, prompt, steps):
        """Plain autoregressive greedy decoding: contiguous KV."""
        toks = list(prompt)
        keys, vals = [], []
        for pos, t in enumerate(toks):
            k, v = self.kv(self.emb[t : t + 1], self.rope_rows([pos]))
            keys.append(k)
            vals.append(v)
        out = []
        for _ in range(steps):
            pos = len(toks) - 1
            kk, vv = torch.cat(keys), torch.cat(vals)
            lg = self.logits(self.emb[toks[-1] : toks[-1] + 1], self.rope_rows([pos]), kk, vv, torch.ones(1, len(toks)))
            nxt = int(S.ref_argmax(lg)[0])
            out.append(nxt)
            toks.append(nxt)
            k, v = self.kv(self.emb[nxt : nxt + 1], self.rope_rows([pos + 1]))
            keys.append(k)
            vals.append(v)
        return out


class Harness:
    """Drives StaticRoundProgram on the toy target over W in-process ranks; checks every round against the host
    references (the test reads device tensors; the program itself never does)."""

    def __init__(self, world, bs, rounds, tree, seed, shard=1000, k=None, compile_fn=None, adaptive=False):
        self.world, self.bs, self.tree, self.rounds = world, bs, tree, rounds
        self.shard = shard
        self.vocab = world * shard - 13
        self.adaptive = S.adaptive_consts(tree.n, 7, 16) if adaptive else None
        self.k = 16 if adaptive else (k or (tree.max_rank + 1))
        self.vc = vocabs(world, shard, self.vocab, self.k)
        self.model = ToyTarget(self.vocab, seed=seed)
        tables = []
        for r, v in enumerate(self.vc):
            t = torch.zeros(v.vp, self.model.h, dtype=F16)
            t[: v.valid] = self.model.emb[r * shard : r * shard + v.valid]
            tables.append(t)
        self.prog = S.StaticRoundProgram(tree, bs, rounds, self.vc, tables, rope_dim=2 * self.model.rot, k=self.k,
                                         compile_fn=compile_fn, adaptive=self.adaptive)
        self.g = gen(seed + 1)
        self.n = tree.n
        self.e8 = self.prog.c.e8
        self.round_stats = []

    # -- host-side stubs standing in for the model forwards (they may read what they like)
    def draft_fn(self, st, anchor, kk):
        """Draft logits rows per request: position e+1's candidates, the true greedy continuation placed at a
        random rank (or missing), with exact ties sprinkled in."""
        rows = []
        bonus = self._dec(st.rec)
        for b in range(self.bs):
            want_emb = self.model.emb[bonus[b]].float()
            assert torch.equal(anchor[b].float(), want_emb)  # the anchor embedding pick is exact
            seq = self.seqs[b] + [bonus[b]]
            truth = self._cont(b, seq, self.tree.max_depth)  # the target's greedy continuation after the bonus
            for e in range(self.e8):
                lg = (torch.randn(self.vocab, generator=self.g) * 1.0).half()
                if e < len(truth):
                    u = float(torch.rand(1, generator=self.g))
                    rank = 0 if u < 0.55 else 1 if u < 0.7 else 2 if u < 0.78 else 3 if u < 0.83 else -1
                    others = torch.randperm(self.vocab, generator=self.g)[:4].tolist()
                    others = [o for o in others if o != truth[e]][:3]
                    top = [9.0, 8.5, 8.0, 7.5]
                    if rank >= 0:
                        lg[truth[e]] = top[rank]
                        for j, o in enumerate(x for x in others[:rank]):
                            lg[o] = top[j]
                        if rank == 0 and float(torch.rand(1, generator=self.g)) < 0.2:
                            lg[others[0]] = 9.0  # exact tie with the truth: lower id ranks first
                    else:
                        lg[truth[e]] = -9.0
                rows.append(lg)
        full = torch.stack(rows)
        self.last_draft_full = full
        parts = shard_logits(full, self.world, self.shard, [v.vp for v in self.vc])
        if self.adaptive is None:
            return parts
        # edge scores (the DFlash2 selector's role): integers, the truth's candidate usually favoured, with ties
        top = S.ref_topk(full, 16).reshape(self.bs, self.e8, 16)
        lq = torch.randint(-60, -6, (self.bs, 7, 16, 16), generator=self.g).half()
        for b in range(self.bs):
            seq = self.seqs[b] + [bonus[b]]
            truth = self._cont(b, seq, self.tree.max_depth)
            for e in range(7):
                hits = (top[b, e] == truth[e]).nonzero().flatten().tolist() if e < len(truth) else []
                for pp in range(16):
                    if hits and float(torch.rand(1, generator=self.g)) < 0.8:
                        lq[b, e, pp, hits[0]] = float(torch.randint(-4, 1, (1,), generator=self.g))
                    if float(torch.rand(1, generator=self.g)) < 0.2:
                        lq[b, e, pp, int(torch.randint(16, (1,), generator=self.g))] = lq[b, e, pp].max()  # tie
        self.last_lq = lq
        return parts, S.edge_table(lq)

    def _cont(self, b, seq, steps):
        key = tuple(seq)
        if key not in self.cache:
            self.cache[key] = self.model.greedy(seq, steps)
        return self.cache[key]

    def verify_fn(self, emb, mask, rope, slot_base, kk):
        n = self.n
        outs = []
        for b in range(self.bs):
            e_b = emb[b * n : (b + 1) * n]
            k_new, v_new = self.model.kv(e_b, rope[b])
            self.seg_k[b, slot_base : slot_base + n] = k_new  # shared static cursor for every request
            self.seg_v[b, slot_base : slot_base + n] = v_new
            keys = torch.cat([self.pre_k[b], self.seg_k[b]])
            vals = torch.cat([self.pre_v[b], self.seg_v[b]])
            m = torch.cat([torch.ones(n, self.pre_k[b].shape[0]), mask[b].float()], dim=1)
            outs.append(self.model.logits(e_b, rope[b], keys, vals, m))
        full = torch.cat(outs)
        self.last_target_full = full
        return shard_logits(full, self.world, self.shard, [v.vp for v in self.vc])

    def _dec(self, rec):
        r = rec.float()
        return [int(x) for x in decode(r[:, 0], r[:, 1], r[:, 2], self.shard)]

    def run(self, segments, prompt_len=5):
        bs = self.bs
        prompts = [torch.randint(self.vocab, (prompt_len,), generator=self.g).tolist() for _ in range(bs)]
        self.seqs = [list(p) for p in prompts]  # committed tokens (KV in the prefix)
        pend = [self.model.greedy(p, 1)[0] for p in prompts]
        self.cache = {}
        produced = [[p] for p in pend]
        for _seg in range(segments):
            self.p0 = [len(s) for s in self.seqs]
            # host segment start: prefix KV (compaction = rebuild from the committed tokens), rope table, pending
            self.pre_k, self.pre_v = [], []
            for s in self.seqs:
                k, v = self.model.kv(self.model.emb[s], self.model.rope_rows(list(range(len(s)))))
                self.pre_k.append(k)
                self.pre_v.append(v)
            slots = self.prog.slots
            self.seg_k = torch.zeros(bs, slots, self.model.h, dtype=torch.float64)
            self.seg_v = torch.zeros(bs, slots, self.model.h, dtype=torch.float64)
            tab = torch.stack([self.model.rope_rows(list(range(p, p + self.prog.jrows))) for p in self.p0])
            st = self.prog.start_segment(_tok_rows(pend, self.shard)[:, :].clone(), tab)
            for kk in range(self.rounds):
                prev_bonus = self._dec(st.rec)
                st = self.prog.run_round(st, kk, self.draft_fn, self.verify_fn)
                self._check(st, kk, prev_bonus)
                # test-side bookkeeping of the committed sequence (what readout will report)
                dtok, path, rec, sel = st.records[-1][:4]
                for b in range(bs):
                    nodes = [i for i in range(1, self.n) if path[b, i] > 0]  # parent-first: index order = depth order
                    toks = [int(decode(*(dtok[b, j, i].float() for j in range(3)), self.shard)) for i in nodes]
                    self.seqs[b] += [prev_bonus[b]] + toks
                    pend[b] = self._dec(rec)[b]
            outs = self.prog.readout(st)
            self.last_state = st
            for b in range(bs):
                produced[b] += outs[b]
        return prompts, produced

    def _check(self, st, kk, prev_bonus):
        dtok, path, rec, sel, sels = st.records[-1][:5]
        n, bs = self.n, self.bs
        top = S.ref_topk(self.last_draft_full, self.k).reshape(bs, self.e8, self.k)
        tgt = S.ref_argmax(self.last_target_full).reshape(bs, n)
        d_ids = decode(dtok[:, 0].float(), dtok[:, 1].float(), dtok[:, 2].float(), self.shard)
        accs = []
        trees = [self.tree] * bs
        if self.adaptive is not None:
            ex = st.records[-1][5]
            trees = []
            for b in range(bs):
                ref = S.ref_adaptive_tree(self.last_lq[b], n)
                got = [(int(ex["par"][b, i]), int(ex["dep"][b, i]), int(ex["cand"][b, i]), float(ex["score"][b, i]))
                       for i in range(n)]
                assert got == ref, (kk, b)
                trees.append(S.StaticTree(tuple(x[0] for x in ref), (-1,) + tuple(x[2] for x in ref[1:])))
                self.adaptive_trees = getattr(self, "adaptive_trees", 0) + 1
        for b in range(bs):
            tree = trees[b]
            dep = tree.depths
            want = [prev_bonus[b]] + [int(top[b, dep[i] - 1, tree.ranks[i]]) for i in range(1, n)]
            assert d_ids[b, :n].tolist() == want, (kk, b)
            node, p, acc, bonus = S.ref_tree_accept(tree, want, tgt[b].tolist())
            assert sel[b].float().nonzero().flatten().tolist() == [node]
            assert path[b].float().nonzero().flatten().tolist() == sorted(p)
            assert int(rec[b, 3]) == acc and self._dec(rec)[b] == bonus
            accs.append(acc)
        # validity: accepted slots of every finished round, nothing else
        for b in range(bs):
            v = st.valid[b].float()
            for j, (_, pa, *_r) in enumerate(st.records):
                assert torch.equal(v[j * n : (j + 1) * n], pa[b, :n].float())
            assert float(v[len(st.records) * n :].sum()) == 0
        self.round_stats.append(accs)


@pytest.mark.parametrize("world,bs,segments", [(1, 1, 13), (4, 1, 13), (4, 16, 13)])
def test_end_to_end_static_program(world, bs, segments):
    rounds = 8
    h = Harness(world, bs, rounds, S.DEFAULT_TREE16, seed=100 + world + bs)
    prompts, produced = h.run(segments)
    total_rounds = len(h.round_stats)
    assert total_rounds >= 100
    for b in range(bs):
        want = h.model.greedy(prompts[b], len(produced[b]))
        assert produced[b] == want, b
    accs = [a for r in h.round_stats for a in r]
    al = 1 + sum(accs) / len(accs)
    print(f"e2e world={world} bs={bs} rounds={total_rounds} tokens/request={len(produced[0])} AL={al:.3f} "
          f"host graph calls={h.prog.enqueued}")


def test_readout_eos_overshoot():
    """An EOS inside a segment: readout keeps tokens up to and including the first EOS, drops the overshoot."""
    h = Harness(1, 2, 4, S.DEFAULT_TREE16, seed=7)
    _prompts, produced = h.run(1)
    full = h.prog.readout(h.last_state)
    for b in range(2):
        assert full[b] == produced[b][1:]
        eos = full[b][len(full[b]) // 2]
        cut = h.prog.readout(h.last_state, eos=eos)[b]
        assert cut == full[b][: full[b].index(eos) + 1]
        assert len(cut) < len(full[b]) or full[b][-1] == eos


# ---------------------------------------------------------------------------
# 6. inductor CPU: one graph, bit-equal to eager
# ---------------------------------------------------------------------------


def _compile_check(fn, *args):
    import torch._dynamo as dynamo

    dynamo.reset()
    cnt = dynamo.testing.CompileCounterWithBackend("inductor")
    compiled = torch.compile(fn, backend=cnt, fullgraph=True, dynamic=False)
    want = fn(*args)
    got = compiled(*args)
    want = want if isinstance(want, (tuple, list)) else (want,)
    got = got if isinstance(got, (tuple, list)) else (got,)
    for a, b in zip(want, got):
        assert torch.equal(a, b)
    assert cnt.frame_count == 1
    return cnt


def test_inductor_graphs_bit_equal():
    import torch._dynamo.testing  # noqa: F401

    g = gen(77)
    world, shard, k, bs = 1, 3000, 4, 2
    vc = vocabs(world, shard, shard, k)[0]
    tree = S.DEFAULT_TREE16
    c = S.tree_consts(tree, bs)
    n = tree.n
    lg = (torch.randn(bs * n, vc.vp, generator=g) * 3).half()
    _compile_check(lambda x: S.argmax_local(x, vc.keep3, vc.neg3, vc.iota_c3, vc.iota64, c.e4), lg)
    loc = S.argmax_local(lg, vc.keep3, vc.neg3, vc.iota_c3, vc.iota64, c.e4)
    _compile_check(lambda x: S.argmax_combine(x, c.e4, 1), loc)
    dl = (torch.randn(bs * c.e8, vc.vp, generator=g) * 3).half()
    tk = lambda x: S.topk_local(x, vc.keep3, vc.neg3, vc.iota_c3, vc.off3, vc.iota64, vc.kmask, vc.unit,  # noqa: E731
                                k)
    _compile_check(tk, dl)
    tl = tk(dl)
    _compile_check(lambda x: S.topk_merge(x, vc.cand_shift, vc.cand_rank, vc.cand_pad, vc.iota64, vc.unit, 1, k), tl[None])
    top = S.topk_merge(tl[None], vc.cand_shift, vc.cand_rank, vc.cand_pad, vc.iota64, vc.unit, 1, k)
    rec = torch.zeros(bs, 64, dtype=F16)
    rec[:, 1] = 3
    _compile_check(lambda t, r: S.tree_tokens(t, r, c.rank_sel, c.depth_sel, c.root, c.e4, bs), top, rec)
    dtok = S.tree_tokens(top, rec, c.rank_sel, c.depth_sel, c.root, c.e4, bs)
    tgt = S.argmax_combine(loc, c.e4, 1)
    _compile_check(lambda t, d: run_accept(c, t, d), tgt, dtok)
    sel, path, rec2 = run_accept(c, tgt, dtok)
    table = (torch.randn(vc.vp, 128, generator=g)).half()
    _compile_check(lambda d: S.embed_nodes(d, table, vc.my_rank, vc.chunk_of, vc.off_of, c.eye_p, n), dtok)
    _compile_check(lambda r: S.embed_rec(r, table, vc.my_rank, vc.chunk_of, vc.off_of, c.e4), rec2)
    prog = S.StaticRoundProgram(tree, bs, 8, [vc], [table], rope_dim=16, k=k)
    tab = torch.randn(bs, prog.jrows, 16, generator=g).half()
    valid = torch.zeros(bs, prog.slots, dtype=F16)
    delta = torch.zeros(bs, 1, dtype=F16)
    _compile_check(lambda v, dd, p, r: S.segment_commit(v, dd, p, r, prog.place[0], prog.tree_at[1], c.depth_col,
                                                        prog.iota_j, tab, c.e4), valid, delta, path, rec2)
    _compile_check(lambda s, p, r: S.delta_commit_selectors(s, p, r, c.e4, c.eye_p, c.depth_oh, c.shift_q, c.q_isconv,
                                                            c.q_r, c.q_depth, c.k3, c.conv_blk), sel, path, rec2)
    feats = torch.randn(bs * n, 320, generator=g).half()
    _compile_check(lambda s, f: S.pick_rows(s, f, c.eye_p, n), sel, feats)
    got = S.pick_rows(sel, feats, c.eye_p, n)
    for b in range(bs):
        assert torch.equal(got[b], feats[b * n + int(sel[b].float().argmax())])


def test_end_to_end_compiled_graphs():
    """A short segment with every program graph compiled by inductor equals the eager program."""
    comp = lambda f: torch.compile(f, backend="inductor", fullgraph=True, dynamic=False)  # noqa: E731
    h = Harness(4, 2, 4, S.DEFAULT_TREE16, seed=5, compile_fn=comp)
    prompts, produced = h.run(2)
    for b in range(2):
        assert produced[b] == h.model.greedy(prompts[b], len(produced[b]))


# ---------------------------------------------------------------------------
# static tree optimizer
# ---------------------------------------------------------------------------


def test_optimizer_is_optimal_small():
    """Best-first == exhaustive search over prefix-closed trees on a small synthetic truth set."""
    import itertools

    g = gen(9)
    rows = 300
    truth = torch.full((rows, 3), -1, dtype=torch.long)
    for r in range(rows):
        for e in range(3):
            u = float(torch.rand(1, generator=g))
            v = 0 if u < 0.5 else 1 if u < 0.75 else 2 if u < 0.85 else -1
            truth[r, e] = v
            if v < 0:
                break
    mass = S.rank_prefix_counts(truth, 3)
    universe = [t for t in itertools.product(range(3), repeat=1)] + list(itertools.product(range(3), repeat=2)) \
        + list(itertools.product(range(3), repeat=3))
    for n_nodes in (2, 4, 6):
        tree = S.optimize_static_tree(mass, n_nodes, 3)
        got = float(S.realized_accept(tree, truth).sum())
        best = 0.0
        for combo in itertools.combinations(universe, n_nodes - 1):
            cs = set(combo)
            if all(t[:-1] in cs or len(t) == 1 for t in cs):
                best = max(best, sum(mass.get(t, 0.0) for t in cs))
        assert got == best


# ---------------------------------------------------------------------------
# 7. device-adaptive, shape-static tree
# ---------------------------------------------------------------------------


def _random_edges(g, bs, e=7, k=16, tie_range=None):
    """Quantized edge scores: a realistic spread (one strong candidate per row, a heavy tail) or, with
    ``tie_range``, values drawn from a tiny range so that path-score ties are frequent."""
    if tie_range is not None:
        return torch.randint(-tie_range, 1, (bs, e, k, k), generator=g).half()
    logits = torch.randn(bs, e, k, k, generator=g) * 2.5
    logits[..., 0] += 3.0
    return S.quantize_edge_scores(torch.log_softmax(logits, -1))


def _select(a, lq):
    return S.adaptive_select(S.edge_table(lq), a.u_slot, a.iota_s3, a.iota_l3, a.iota64, a.iota_r3, a.unit, a.negf3,
                             a.par0, a.n, a.e, a.k)


@pytest.mark.parametrize("bs", [1, 16])
def test_adaptive_select_vs_host_best_first(bs):
    g = gen(300 + bs)
    total, ties = 0, 0
    for n in (16, 8, 32):
        a = S.adaptive_consts(n, 7, 16)
        for rnd in range(100 if n == 16 else 12):
            lq = _random_edges(g, bs, tie_range=(3 if rnd % 3 == 0 else None))
            par, dep, cand, score = _select(a, lq)
            for b in range(bs):
                ref = S.ref_adaptive_tree(lq[b], n)
                got = [(int(par[b, i]), int(dep[b, i]), int(cand[b, i]), float(score[b, i])) for i in range(n)]
                assert got == ref, (n, rnd, b)
                for i in range(1, n):  # prefix-closed, parent-first
                    assert 0 <= got[i][0] < i and got[i][1] == got[got[i][0]][1] + 1
                ties += len({x[3] for x in ref[1:]}) < n - 1
            total += 1
    assert total >= 100
    assert ties > 0
    print(f"adaptive select: {total} rounds x B={bs}, rounds with score ties {ties}")


@pytest.mark.parametrize("bs", [1, 5, 16])
def test_adaptive_topology_matches_host_plans(bs):
    sys.path.insert(0, str(_ROOT))
    from sglang_spyre_backend import gdn_tree_delta as dl

    g = gen(400 + bs)
    n = 16
    a = S.adaptive_consts(n, 7, 16)
    c = S.tree_consts(S.DEFAULT_TREE16, bs)
    for _ in range(8):
        lq = _random_edges(g, bs, tie_range=None if float(torch.rand(1, generator=g)) < 0.5 else 2)
        par, dep, cand, score = _select(a, lq)
        (par_t, anc_t, anc, depth_row, score_row, tree_block, anc5, strict5, lagsel, depth_oh,
         q_depth) = S.adaptive_topology(par, dep, a.iota_col, a.iota_row, a.eye_np, a.root, a.nonroot, a.real,
                                        a.lanepos, a.iota_d4, a.q_nonnode, a.lag_r, a.lag_l, c.shift_q, c.conv_blk, a.eye5, n)
        trees = []
        for b in range(bs):
            ref = S.ref_adaptive_tree(lq[b], n)
            tree = S.StaticTree(tuple(x[0] for x in ref), (-1,) + tuple(x[2] for x in ref[1:]))
            trees.append(tree)
            tc = S.tree_consts(tree, 1)
            assert torch.equal(par_t[b], tc.par_t) and torch.equal(anc_t[b], tc.anc_t) and torch.equal(anc[b], tc.anc)
            assert torch.equal(depth_row[b], tc.depth_row[0]) and torch.equal(score_row[b], tc.score_row[0])
            assert torch.equal(tree_block[b], tc.anc[:n])
        plan = dl.make_delta_plan([list(t.parents) for t in trees], width=n)
        assert torch.equal(anc5, plan.anc) and torch.equal(strict5, plan.strict) and torch.equal(lagsel, plan.lagsel)
        # commit selectors from the per-request depth inputs == make_commit_plan
        steps = [int(torch.randint(n, (1,), generator=g)) for _ in range(bs)]
        sel = torch.zeros(bs, 64, dtype=F16)
        path = torch.zeros(bs, 64, dtype=F16)
        rec = torch.zeros(bs, 64, dtype=F16)
        for b, s_ in enumerate(steps):
            sel[b, s_] = 1
            path[b, trees[b].path(s_)] = 1
            rec[b, 3] = trees[b].depths[s_]
        ps, ls, cs = S.delta_commit_selectors(sel, path, rec, c.e4, c.eye_p, depth_oh, c.shift_q, c.q_isconv, c.q_r,
                                              q_depth, c.k3, c.conv_blk)
        want = dl.make_commit_plan(plan, steps, depth=c.dbucket)
        assert torch.equal(ps, want.pathsel) and torch.equal(ls, want.lastsel) and torch.equal(cs, want.convsel)
        # fold2 deferred form: next round's lag picks composed with this round's conv commit, on the card
        par2, dep2, _, _ = _select(a, _random_edges(g, bs))
        lag2 = S.adaptive_topology(par2, dep2, a.iota_col, a.iota_row, a.eye_np, a.root, a.nonroot, a.real, a.lanepos,
                                   a.iota_d4, a.q_nonnode, a.lag_r, a.lag_l, c.shift_q, c.conv_blk, a.eye5, n)[8]
        ec, fc, gx = S.fold_lagsel_consts(bs, bs * n, bs * n)
        assert torch.equal(S.fold_lagsel(lag2, cs, ec, fc, gx), dl.compose_fold_lagsel(lag2, cs, bs))


@pytest.mark.parametrize("world,bs,segments", [(1, 1, 13), (4, 1, 13), (4, 16, 13)])
def test_end_to_end_adaptive_program(world, bs, segments):
    h = Harness(world, bs, 8, S.DEFAULT_TREE16, seed=500 + world + bs, adaptive=True)
    prompts, produced = h.run(segments)
    assert len(h.round_stats) >= 100
    for b in range(bs):
        assert produced[b] == h.model.greedy(prompts[b], len(produced[b])), b
    accs = [x for r in h.round_stats for x in r]
    print(f"e2e adaptive world={world} bs={bs} rounds={len(h.round_stats)} trees checked={h.adaptive_trees} "
          f"AL={1 + sum(accs) / len(accs):.3f}")


def test_inductor_adaptive_graphs_bit_equal():
    import torch._dynamo.testing  # noqa: F401

    g = gen(600)
    bs, n = 3, 16
    a = S.adaptive_consts(n, 7, 16)
    c = S.tree_consts(S.DEFAULT_TREE16, bs)
    edges = S.edge_table(_random_edges(g, bs, tie_range=2))
    _compile_check(lambda x: S.adaptive_select(x, a.u_slot, a.iota_s3, a.iota_l3, a.iota64, a.iota_r3, a.unit,
                                               a.negf3, a.par0, n, a.e, a.k), edges)
    par, dep, cand, score = S.adaptive_select(edges, a.u_slot, a.iota_s3, a.iota_l3, a.iota64, a.iota_r3, a.unit,
                                              a.negf3, a.par0, n, a.e, a.k)
    topo = lambda p, d: S.adaptive_topology(p, d, a.iota_col, a.iota_row, a.eye_np, a.root, a.nonroot, a.real,  # noqa: E731
                                            a.lanepos, a.iota_d4, a.q_nonnode, a.lag_r, a.lag_l, c.shift_q,
                                            c.conv_blk, a.eye5, n)
    _compile_check(topo, par, dep)
    cands = torch.zeros(bs * 8, 4, 64, dtype=F16)
    cands[:, :3, :16] = torch.randint(0, 60, (bs * 8, 3, 16), generator=g).half()
    rec = torch.zeros(bs, 64, dtype=F16)
    _compile_check(lambda x, r, d, cc: S.adaptive_tree_tokens(x, r, d, cc, a.iota_e3, a.iota_k3, a.root, c.e4, bs),
                   cands, rec, dep, cand)
    tb = topo(par, dep)[5]
    prog = S.StaticRoundProgram(S.DEFAULT_TREE16, bs, 8, vocabs(1, 3000, 3000, 16), [torch.zeros(4096, 8).half()],
                                rope_dim=16, k=16, adaptive=a)
    tab = torch.randn(bs, prog.jrows, 16, generator=g).half()
    valid = torch.zeros(bs, prog.slots, dtype=F16)
    delta = torch.ones(bs, 1, dtype=F16)
    _compile_check(lambda v, dd, t, d: S.adaptive_round_inputs(v, dd, t, d, prog.place[2], a.eye_np, prog.iota_j, tab,
                                                               n), valid, delta, tb, dep)


def test_in_graph_constants_are_dl16_exact():
    """Every literal the graphs bake in must survive the card's DLFloat16 storage (R2 topk_local: -6e4 -> -60032)."""
    def dl16(x):
        xi = torch.tensor([float(x)], dtype=torch.float32).view(torch.int32)
        lsb = (xi >> 14) & 1
        return ((xi + 0x1FFF + lsb) & ~0x3FFF).view(torch.float32).item()

    for v in (S.NEG, S.NEGF, S.PADL, -S.SCORE_MIN, S.SCORE_SCALE, 128.0, -100.0, 512.0, 1024.0, float(S.STICK)):
        assert dl16(v) == float(v) == float(torch.tensor(v).half()), v
