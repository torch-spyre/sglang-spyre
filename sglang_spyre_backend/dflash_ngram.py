"""DForkTree's training-free n-gram path prior for the DFlash2 lattice -> tree selection (``SPYRE_DFLASH_ADAPTIVE_NGRAM``).

Port of DForkTree (arXiv 2611.12356, Nov 2026, §4): a trigram PMI prior from a corpus the TARGET wrote itself, tempered
into the drafter's conditional candidate probabilities, fork-aware, with best-first top-B prefixes. Training-free
and host-side; the verify is unchanged, so the tree stays lossless.

Statistics (DForkTree §4.1): unigram / bigram / trigram counts over the target's own responses (response tokens only;
trigrams seen once pruned, the bigram context counts recomputed from the kept trigrams); interpolated Dirichlet
smoothing

    P(c) = (n(c) + 1) / (N + |V|)
    P(c|b) = (n(b,c) + beta2 P(c)) / (n(b) + beta2),            beta2 = 20
    P(c|a,b) = (n(a,b,c) + beta3 P(c|b)) / (n(a,b) + beta3),     beta3 = 60
    T(a,b,c) = clip(log P(c|a,b) / P(c), -10, 10)               (PMI: the drafter already knows p(c))

Our corpus: Qwen3.8-27B greedy responses (H100 eat-flash horizon data, 5474 train prompts: MBPP train+validation+
prompt, GSM8K train, CodeAlpaca-20k train, MATH train; HumanEval dev excluded), 4.6M response tokens. No eval prompt
(MMLU, HumanEval 0-4, SPEED-Bench) is in it.

Rescoring (DForkTree Eq. 3-4) of the DFlash2 lattice: our drafter gives conditional candidate scores (the selector's
``scores[e, p, c]``, softmax over the K candidates = q_e(c | parent candidate p)). For a node at draft position
e >= 1 (the second position on) with path tokens (..., a, b):

    q~(c) = q(c) exp(lam T(a, b, c)) / (rho + sum_z q(z) exp(lam T(a, b, z)))

with rho the candidate set's missing mass (0 on Spyre: the top-k head gives no full-vocab partition; DForkTree notes
that renormalizing over the candidates is over-confident), lam = 0.3 while the path is the drafter's top-1 (spine)
and 0.6 after it forks (fork-aware). Position 0 is unchanged. The tree is the best-first top-B prefixes by the
rescored path log-probability, i.e. DForkTree's exact top-B (Prop. 4.3), over the top ``k_use`` candidates.
"""

from __future__ import annotations

import heapq
import json
import math
import os
from typing import Iterable, List, Optional, Sequence

import numpy as np
import torch

BETA2, BETA3, CLIP = 20.0, 60.0, 10.0
LAM_SPINE, LAM_FORK = 0.3, 0.6


def build_counts(sequences: Iterable[Sequence[int]], vocab: int, out: str) -> dict:
    """Count uni / bi / trigrams of ``sequences`` (response token ids), prune singleton trigrams, write ``out``
    (.npz: sorted packed keys + counts). Bigram context counts n(a,b) for the trigram level are recomputed from the
    kept trigrams (DForkTree)."""
    uni = np.zeros(vocab, dtype=np.int64)
    bis, tris = [], []
    V = np.int64(vocab)
    for seq in sequences:
        s = np.asarray(seq, dtype=np.int64)
        if s.size == 0:
            continue
        np.add.at(uni, s, 1)
        if s.size >= 2:
            bis.append(s[:-1] * V + s[1:])
        if s.size >= 3:
            tris.append((s[:-2] * V + s[1:-1]) * V + s[2:])
    bk, bc = np.unique(np.concatenate(bis), return_counts=True)
    tk, tc = np.unique(np.concatenate(tris), return_counts=True)
    keep = tc > 1
    tk, tc = tk[keep], tc[keep]
    ctx, cinv = np.unique(tk // V, return_inverse=True)  # (a,b) of the kept trigrams
    cc = np.bincount(cinv, weights=tc).astype(np.int64)
    # bigram context n(b) = sum_c n(b, c)
    bctx, binv = np.unique(bk // V, return_inverse=True)
    bcc = np.bincount(binv, weights=bc).astype(np.int64)
    np.savez_compressed(out, vocab=np.int64(vocab), uni=uni, bk=bk, bc=bc, bctx=bctx, bcc=bcc, tk=tk, tc=tc,
                        tctx=ctx, tcc=cc)
    return dict(tokens=int(uni.sum()), unigrams=int((uni > 0).sum()), bigrams=int(bk.size), trigrams=int(tk.size))


def _lookup(keys: np.ndarray, vals: np.ndarray, q: np.ndarray) -> np.ndarray:
    i = np.searchsorted(keys, q)
    i = np.minimum(i, keys.size - 1)
    return np.where(keys[i] == q, vals[i], 0).astype(np.float64)


class NgramPMI:
    """T(a, b, c) lookups (batched binary search over the packed sorted keys, DForkTree's GPU table, on the host)."""

    def __init__(self, path: str, beta2: float = BETA2, beta3: float = BETA3, clip: float = CLIP,
                 base: str = "unigram"):
        z = np.load(path)
        self.V = int(z["vocab"])
        self.uni = z["uni"].astype(np.float64)
        self.N = float(self.uni.sum())
        self.bk, self.bc, self.bctx, self.bcc = z["bk"], z["bc"], z["bctx"], z["bcc"]
        self.tk, self.tc, self.tctx, self.tcc = z["tk"], z["tc"], z["tctx"], z["tcc"]
        self.beta2, self.beta3, self.clip = beta2, beta3, clip
        # "unigram": DForkTree's T = log P(c|a,b) / P(c) (for a drafter that gives per-position marginals);
        # "bigram": log P(c|a,b) / P(c|b), the trigram's information beyond the bigram (the DFlash2 lattice's scores
        # are already conditional on the parent candidate, so the bigram part would be counted twice)
        self.base = base

    def pmi(self, a: int, b: int, cands) -> np.ndarray:
        """T(a, b, c) for every c in ``cands`` (token ids)."""
        c = np.asarray(cands, dtype=np.int64)
        V = np.int64(self.V)
        inv = (c < 0) | (c >= self.V)  # ids outside the table's vocabulary: unseen
        p1 = (np.where(inv, 0.0, self.uni[np.clip(c, 0, self.V - 1)]) + 1.0) / (self.N + self.V)
        nb = _lookup(self.bctx, self.bcc, np.full_like(c, b))
        nbc = _lookup(self.bk, self.bc, np.int64(b) * V + c)
        p2 = (nbc + self.beta2 * p1) / (nb + self.beta2)
        nab = _lookup(self.tctx, self.tcc, np.full_like(c, np.int64(a) * V + b))
        nabc = _lookup(self.tk, self.tc, (np.int64(a) * V + b) * V + c)
        p3 = (nabc + self.beta3 * p2) / (nab + self.beta3)
        return np.clip(np.log(p3 / (p2 if self.base == "bigram" else p1)), -self.clip, self.clip)


class _Rescorer:
    """DForkTree's rescored conditional rows over one lattice: ``row(depth, parent_cand, a, b, spine)`` -> log q~ over
    all K candidates (the first ``k_use`` lanes tempered by the PMI prior, normalized with the rest's mass + rho)."""

    def __init__(self, cand_ids, scores, ngram, k_use, lam_spine, lam_fork, rho):
        self.logq = torch.log_softmax(scores.float(), dim=-1).numpy().astype(np.float64)  # [E, K(parent), K]
        self.ids = cand_ids.long().numpy()
        self.ngram, self.k, self.lam, self.rho = ngram, k_use, (lam_spine, lam_fork), rho
        E = self.ids.shape[0]
        sc = scores.float().numpy()
        g = [int(np.argmax(sc[0, 0]))]
        for e in range(1, E):
            g.append(int(np.argmax(sc[e, g[-1]])))
        self.greedy = g

    def row(self, depth: int, pcand: int, a, b, spine: bool) -> np.ndarray:
        row = self.logq[depth, pcand if depth > 0 else 0].copy()
        if depth >= 1 and a is not None and self.ngram is not None:  # DForkTree: position 0 unchanged
            k = self.k
            lam = self.lam[0] if spine else self.lam[1]
            w = row[:k] + lam * self.ngram.pmi(a, b, self.ids[depth, :k])
            norm = math.log(self.rho + np.exp(row[k:]).sum() + np.exp(w).sum())
            row[:k] = w - norm
            row[k:] = row[k:] - norm
        return row


def pmi_tree_nodes(cand_ids: torch.Tensor, scores: torch.Tensor, anchor: int, prev: Optional[int], n: int,
                   ngram: Optional[NgramPMI], k_use: int = 4, lam_spine: float = LAM_SPINE,
                   lam_fork: float = LAM_FORK, rho: float = 0.0) -> List[tuple]:
    """Best-first top-``n`` tree (root included) over one request's lattice with the DForkTree rescoring.

    ``cand_ids [E, K]`` token ids, ``scores [E, K, K]`` selector scores (position 0 reads parent 0), ``anchor`` the
    root token (the bonus); ``prev`` (u_{-1}) is unused (position 0 is not rescored). ``ngram=None``: the plain
    selector softmax (= stf_resident.ref_adaptive_tree on float scores). Returns ``[(parent, depth, cand, logQ)]``
    in selection order (parent-first, prefix-closed: the n-node tree is the first n nodes of any wider one);
    children come from the first ``k_use`` lanes (the selector's unary order). Ties: lowest node, then lane."""
    R = _Rescorer(cand_ids, scores, ngram, k_use, lam_spine, lam_fork, rho)
    E = R.ids.shape[0]
    nodes = [(-1, 0, 0, 0.0)]
    meta = [(prev, int(anchor), True)]  # per node: (a, b) context for its children, on the spine
    heap: list = []

    def push(t: int):
        parent, depth, cand, lq = nodes[t]
        if depth >= E or len(nodes) >= n:
            return
        a, b, spine = meta[t]
        row = R.row(depth, cand, a, b, spine)
        for c in range(k_use):
            heapq.heappush(heap, (-(lq + row[c]), t, c))

    push(0)
    while len(nodes) < n and heap:
        neg, t, c = heapq.heappop(heap)
        _, depth, _, _ = nodes[t]
        d = depth + 1
        nodes.append((t, d, c, -neg))
        a, b, spine = meta[t]
        meta.append((b, int(R.ids[d - 1, c]), spine and c == R.greedy[d - 1]))
        push(len(nodes) - 1)
    return nodes


def chain_logq(cand_ids: torch.Tensor, scores: torch.Tensor, anchor: int, ngram: Optional[NgramPMI],
               k_use: int = 4, lam_spine: float = LAM_SPINE, lam_fork: float = LAM_FORK, rho: float = 0.0):
    """The greedy chain's rescored cumulative log path probabilities (one per draft position)."""
    R = _Rescorer(cand_ids, scores, ngram, k_use, lam_spine, lam_fork, rho)
    out, acc, a, b, prev = [], 0.0, None, int(anchor), 0
    for e, c in enumerate(R.greedy):
        acc += float(R.row(e, prev, a, b, True)[c])
        out.append(acc)
        a, b, prev = b, int(R.ids[e, c]), c
    return out


def tree_from_nodes(cand_ids: torch.Tensor, anchor: int, nodes: Sequence[tuple]):
    """``[(parent, depth, cand, logQ)]`` -> a ``stf_dflash_tree.DFlashTree`` (bs 1)."""
    from sglang_spyre_backend import dflash_adaptive as da

    K = cand_ids.shape[1]
    flat = cand_ids.long().reshape(-1)
    toks = [int(anchor)] + [int(flat[(int(d) - 1) * K + int(c)]) for _, d, c, _ in nodes[1:]]
    return da._tree(torch.tensor(toks), [int(p) for p, *_ in nodes], torch.tensor([int(d) for _, d, _, _ in nodes]),
                    torch.tensor([int(c) for _, _, c, _ in nodes]), torch.tensor([float(x) for *_, x in nodes]))


def pmi_tree(cand_ids: torch.Tensor, scores: torch.Tensor, anchor: int, prev: Optional[int], n: int, ngram,
             k_use: int = 4, **kw):
    """:func:`pmi_tree_nodes` as a ``stf_dflash_tree.DFlashTree`` (bs 1)."""
    return tree_from_nodes(cand_ids, anchor, pmi_tree_nodes(cand_ids, scores, anchor, prev, n, ngram, k_use, **kw))


def main():  # pragma: no cover - build the tables
    import argparse

    ap = argparse.ArgumentParser(description="build the DForkTree n-gram tables from target-generated responses")
    ap.add_argument("--gens", required=True, help="jsonl with output_ids (and split; split=dev rows are skipped)")
    ap.add_argument("--vocab", type=int, default=248320)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    def seqs():
        with open(a.gens) as fh:
            for line in fh:
                d = json.loads(line)
                if d.get("split") == "dev":
                    continue
                yield d["output_ids"]

    print(json.dumps(build_counts(seqs(), a.vocab, a.out)))


if __name__ == "__main__":  # pragma: no cover
    main()
