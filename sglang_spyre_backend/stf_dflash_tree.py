"""DFlash2 lattice -> device-adaptive 16-node verify tree, in the formats the Spyre tree verify already takes.

Thin adapter over :mod:`stf_resident` for the E2 PoC (DFlash2 + adaptive tree + delta-form GDN verify, host syncs
allowed). Input: the drafter's selector lattice (``SpyreDFlash2Drafter.last``: candidate ids ``[W, E, K]``, sorted by
unary desc, and edge scores ``[W, E, K, K]``, ``scores[w, e, p, c]`` = child ``c`` at position ``e`` after parent
candidate ``p``; position 0 reads ``p = 0``). The edge log-probs ``log_softmax_c(scores)`` are quantized to integers
(:func:`stf_resident.quantize_edge_scores`) and cut to the top ``k_use`` candidates; :func:`stf_resident.adaptive_select`
(the card graph; eager on the host here) then picks the best-first ``n`` nodes. Offline AL on the 256 H100 golden
rounds: 5.60 at n=16, K=4 (static tree 4.86, chain 4.45).

Output (:class:`DFlashTree`, per request ``w``, nodes parent-first, node 0 = the anchor / root):

* ``tokens [W, N]`` int64 verify-row token ids (root = anchor);
* ``parents`` list of W lists (root -1): ``gdn_tree_delta.make_delta_plan(parents, width=N)`` and
  ``DeviceGDNStates.tree_verify(..., parents)`` take this directly;
* ``depth [W, N]``: verify positions = committed length + depth;
* ``tree_mask [W, N, N]`` bool: row ``i`` attends node ``j`` iff ``j`` is an inclusive ancestor of ``i``;
* ``retrieve_index / retrieve_next_token / retrieve_next_sibling [W, N]`` int64: sglang's ``verify_tree_greedy``
  inputs (``eagle_harness_port.verify_tree_greedy_torch``); retrieve_index is already offset by ``w * N``;
* ``cand [W, N]`` (rank of each node's token in its position's candidate list) and ``score [W, N]`` (quantized path
  score), for logging.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional

import torch

from sglang_spyre_backend import stf_resident as S


@dataclass
class DFlashTree:
    tokens: torch.Tensor
    parents: List[List[int]]
    depth: torch.Tensor
    cand: torch.Tensor
    score: torch.Tensor
    tree_mask: torch.Tensor
    retrieve_index: torch.Tensor
    retrieve_next_token: torch.Tensor
    retrieve_next_sibling: torch.Tensor

    @property
    def n(self) -> int:
        return self.tokens.shape[1]


_CONSTS: dict = {}


def _consts(n: int, e: int, k: int, device):
    key = (n, e, k, str(device))
    if key not in _CONSTS:
        _CONSTS[key] = S.adaptive_consts(n, e, k).to(device)
    return _CONSTS[key]


def edge_scores(scores: torch.Tensor, k_use: int = 4) -> torch.Tensor:
    """``[W, E, K, K]`` selector scores -> the ``[W, E*K, 64]`` fp16 integer edge table (lanes >= k_use: PADL)."""
    lq = S.quantize_edge_scores(torch.log_softmax(scores.float(), dim=-1))
    table = S.edge_table(lq)
    table[:, :, k_use:] = S.PADL
    return table


def build_tree(cand_ids: torch.Tensor, scores: torch.Tensor, anchors, n: int = 16, k_use: int = 4,
               select_fn=None, device=None) -> DFlashTree:
    """The adapter. ``select_fn``: the (compiled, card) :func:`stf_resident.adaptive_select`; default eager on
    ``device`` (host). Reads the node tables back to the host (the PoC's one sync per round)."""
    W, E, K = cand_ids.shape
    device = torch.device("cpu") if device is None else torch.device(device)
    a = _consts(n, E, K, device)
    edges = edge_scores(scores, k_use).to(device)
    fn = select_fn or S.adaptive_select
    par, dep, cand, score = fn(edges, a.u_slot, a.iota_s3, a.iota_l3, a.iota64, a.iota_r3, a.unit, a.negf3, a.par0,
                               n, E, K)
    par, dep, cand, score = (t.to("cpu").float()[:, :n] for t in (par, dep, cand, score))
    par_i, dep_i, cand_i = par.long(), dep.long(), cand.long()
    anchors = torch.as_tensor([int(x) for x in anchors], dtype=torch.long)
    pos = (dep_i - 1).clamp_min(0)
    flat = cand_ids.long().reshape(W, E * K)
    tokens = flat.gather(1, pos * K + cand_i)
    tokens[:, 0] = anchors
    parents = [[int(x) for x in row] for row in par_i]
    tree_mask = torch.zeros(W, n, n, dtype=torch.bool)
    ridx = torch.zeros(W, n, dtype=torch.long)
    rnext = torch.full((W, n), -1, dtype=torch.long)
    rsib = torch.full((W, n), -1, dtype=torch.long)
    for w in range(W):
        tree = S.StaticTree(tuple(parents[w]), (-1,) + tuple(int(c) for c in cand_i[w, 1:]))
        for i in range(n):
            tree_mask[w, i, tree.path(i)] = True
        ri, nx, sb = S.sglang_retrieve(tree)
        ridx[w] = torch.tensor(ri) + w * n
        rnext[w] = torch.tensor(nx)
        rsib[w] = torch.tensor(sb)
    return DFlashTree(tokens, parents, dep_i, cand_i, score, tree_mask, ridx, rnext, rsib)


def host_reference(cand_ids: torch.Tensor, scores: torch.Tensor, anchors, n: int = 16, k_use: int = 4) -> list:
    """Per request ``[(parent, depth, cand, score, token)]``: the host best-first reference on the same table."""
    W, E, K = cand_ids.shape
    lq = S.quantize_edge_scores(torch.log_softmax(scores.float(), dim=-1))
    lq[..., k_use:] = -1e4  # never chosen (S.ref_adaptive_tree works on [E, K, K]); same cut as PADL lanes
    out = []
    for w in range(W):
        ref = S.ref_adaptive_tree(lq[w], n)
        toks = [int(anchors[w])] + [int(cand_ids[w, d - 1, c]) for (_, d, c, _) in ref[1:]]
        out.append([r + (t,) for r, t in zip(ref, toks)])
    return out


def accepted(tree: DFlashTree, w: int, continuation) -> int:
    """Accepted drafts of request ``w``'s tree against the target's greedy continuation (tokens after the anchor)."""
    cur, acc = 0, 0
    while acc < len(continuation):
        nxt = [i for i in range(1, tree.n) if tree.parents[w][i] == cur and int(tree.tokens[w, i]) == int(continuation[acc])]
        if not nxt:
            break
        cur, acc = nxt[0], acc + 1
    return acc


__all__ = ["DFlashTree", "accepted", "build_tree", "edge_scores", "host_reference"]
