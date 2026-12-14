"""Card-free: the DFlash2 lattice -> adaptive tree adapter (``stf_dflash_tree.py``) on synthetic lattices.
Real DFlash2 lattices (real weights + taps): ``tests/stf_dflash_tree_real.py``."""

from __future__ import annotations

import pathlib
import sys

import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from sglang_spyre_backend import eagle_harness_port as port  # noqa: E402
from sglang_spyre_backend import gdn_tree_delta as dl  # noqa: E402
from sglang_spyre_backend import stf_dflash_tree as T  # noqa: E402
from sglang_spyre_backend import stf_resident as S  # noqa: E402


def _lattice(g, W, E=7, K=16, vocab=248320):
    ids = torch.stack([torch.randperm(vocab, generator=g)[: E * K].reshape(E, K) for _ in range(W)])
    scores = torch.randn(W, E, K, K, generator=g) * 3
    scores[..., 0] += 4
    if W > 1:
        scores[1, :, :, 2] = scores[1, :, :, 1]  # exact ties
    return ids, scores


def test_adapter_formats_and_exactness():
    g = torch.Generator().manual_seed(3)
    for W in (1, 4):
        for _ in range(30):
            ids, scores = _lattice(g, W)
            anchors = torch.randint(248320, (W,), generator=g)
            tr = T.build_tree(ids, scores, anchors)
            ref = T.host_reference(ids, scores, anchors)
            for w in range(W):
                got = [(tr.parents[w][i], int(tr.depth[w, i]), int(tr.cand[w, i]), float(tr.score[w, i]),
                        int(tr.tokens[w, i])) for i in range(tr.n)]
                assert got == ref[w]
                for i in range(1, tr.n):
                    assert 0 <= tr.parents[w][i] < i
                    assert int(tr.cand[w, i]) < 4
            dl.make_delta_plan(tr.parents, width=tr.n)  # accepted by the delta form (parent-first check inside)
            # sglang verify_tree_greedy on the adapter's retrieve tensors == the plain tree walk
            target = torch.randint(248320, (W, tr.n), generator=g)
            for w in range(W):  # make the target follow a random path for a while
                cur = 0
                for _d in range(4):
                    kids = [i for i in range(1, tr.n) if tr.parents[w][i] == cur]
                    if not kids:
                        break
                    cur = kids[int(torch.randint(len(kids), (1,), generator=g))]
                    target[w, tr.parents[w][cur]] = tr.tokens[w, cur]
            depth = 8
            acc_index = torch.full((W, depth), -1, dtype=torch.long)
            acc_num = torch.zeros(W, dtype=torch.long)
            pred = torch.zeros(W * tr.n, dtype=torch.long)
            port.verify_tree_greedy_torch(pred, acc_index, acc_num, tr.tokens, tr.retrieve_index,
                                          tr.retrieve_next_token, tr.retrieve_next_sibling, target.reshape(-1))
            for w in range(W):
                tree = S.StaticTree(tuple(tr.parents[w]), (-1,) + tuple(int(c) for c in tr.cand[w, 1:]))
                node, path, acc, bonus = S.ref_tree_accept(tree, tr.tokens[w].tolist(), target[w].tolist())
                assert int(acc_num[w]) == acc and [int(x) - w * tr.n for x in acc_index[w, : acc + 1]] == path
                assert tr.tree_mask[w].nonzero().tolist() == [[i, j] for i in range(tr.n) for j in sorted(tree.path(i))]
