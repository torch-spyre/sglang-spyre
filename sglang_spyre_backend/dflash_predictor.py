"""DFlash2 lattice acceptance predictor: the H100 hybrid's (eat-flash selector_trainer, iter 01), ported verbatim.

Source: ``eat-flash/ccc/selector/lattice_predictor.py`` (H100 ``dflash_harness`` ``predictor`` option; weights
``lattice_predictor_lse16.pt``, 17 features, 2x64 MLP, trained on MBPP + GSM8K target-greedy DFLASH rounds of the
same z-lab/Qwen3.8-27B-DFlash2 @50307d4, validated on HumanEval dev 40-79). The ``lse16`` weights take
``lse = logsumexp(unary)`` (the top-16 candidates), so no full-vocab partition is needed: on Spyre every input is
already on the host after the draft (``SpyreDFlash2Drafter.last``: scores, unary).

Maps one round's lattice to conditional edge acceptance probabilities

    P[b, e, p, c] = P(target greedy token at slot e == cand[b, e, c] | prefix accepted, ending in state p)

A node's acceptance probability is the product of P along its path; the sum over a shape's verified nodes is its
expected accepted drafts (dflash_adaptive uses it as the per-round estimate, SPYRE_DFLASH_ADAPTIVE_PREDICTOR).

Inputs: scores [bs, E, K, K], unary [bs, E, K] (the candidates' head logits, the selector's unary), lse [bs, E],
hist [bs] (the request's mean accepted drafts over its last <= 8 rounds / 7; 0.5 without history), hist_n [bs]
(min(rounds, 8) / 8).
"""
from __future__ import annotations
import math
import torch
import torch.nn as nn

E_SLOTS, K = 7, 16
NUM_FEATURES = 10 + E_SLOTS


def lattice_features(scores, unary, lse, hist, hist_n):
    bs, E, Kp, Kc = scores.shape
    logq = torch.log_softmax(scores.float(), dim=-1)                       # [b,E,P,C]
    q = logq.exp()
    ent = -(q * logq).sum(-1, keepdim=True) / math.log(Kc)                 # [b,E,P,1]
    logq_max = logq.max(-1, keepdim=True).values
    rank = logq.argsort(-1, descending=True).argsort(-1).float() / (Kc - 1)
    lp_full = unary.float() - lse.float()[..., None]                        # [b,E,C] full-vocab draft logprob
    cover = torch.logsumexp(unary.float(), -1) - lse.float()                # [b,E]
    # parent's own full-vocab logprob (slot e-1 state p); slot 0 parent = anchor -> 0
    par = torch.cat([torch.zeros_like(lp_full[:, :1]), lp_full[:, :-1]], 1)  # [b,E,P]
    shp = (bs, E, Kp, Kc)
    feats = [
        logq.clamp_min(-30) / 10, q, rank, logq_max.expand(shp).clamp_min(-30) / 10, ent.expand(shp),
        lp_full[:, :, None, :].expand(shp).clamp_min(-30) / 10,
        cover[:, :, None, None].expand(shp).clamp_min(-30) / 10,
        par[:, :, :, None].expand(shp).clamp_min(-30) / 10,
        hist.float()[:, None, None, None].expand(shp), hist_n.float()[:, None, None, None].expand(shp),
    ]
    depth = torch.eye(E_SLOTS, device=scores.device, dtype=torch.float32)[:E]  # [E,E]
    feats.append(depth[None, :, None, None, :].expand(bs, E, Kp, Kc, E_SLOTS))
    out = torch.cat([f.unsqueeze(-1) if f.dim() == 4 else f for f in feats], -1)
    return out                                                              # [b,E,P,C,F]


class LatticeAcceptancePredictor(nn.Module):
    def __init__(self, hidden: int = 64):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(NUM_FEATURES, hidden), nn.SiLU(), nn.Linear(hidden, hidden), nn.SiLU(),
                                 nn.Linear(hidden, 1))

    def logits(self, feats):
        return self.net(feats).squeeze(-1)

    @torch.no_grad()
    def forward(self, scores, unary, lse, hist, hist_n):
        """-> P [bs, E, K, K] conditional edge acceptance probabilities."""
        return torch.sigmoid(self.logits(lattice_features(scores, unary, lse, hist, hist_n)))

    @staticmethod
    def load(path, device="cuda"):
        blob = torch.load(path, map_location=device)
        m = LatticeAcceptancePredictor(blob["hidden"]).to(device)
        m.load_state_dict(blob["state_dict"]); m.eval()
        return m


def raw_conditional(scores):
    """Baseline: DFlash2's own transition softmax over the K candidates."""
    return torch.softmax(scores.float(), dim=-1)


def greedy_path(scores):
    """DFlash2 greedy walk -> state indices [bs, E] (same as CandidateSelector.sample_path, greedy)."""
    idx = [scores[:, 0, 0].argmax(-1)]
    for e in range(1, scores.shape[1]):
        row = scores[:, e].gather(1, idx[-1][:, None, None].expand(-1, 1, scores.shape[-1]))[:, 0]
        idx.append(row.argmax(-1))
    return torch.stack(idx, 1)


def path_probs(P, path):
    """Cumulative acceptance probabilities of a path's prefixes: [bs, E]."""
    bs, E = path.shape
    par = torch.cat([torch.zeros_like(path[:, :1]), path[:, :-1]], 1)
    edge = P[torch.arange(bs, device=P.device)[:, None], torch.arange(E, device=P.device)[None], par, path]
    return edge.cumprod(1)
