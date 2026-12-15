"""Card-free: the per-round verify shape of the Spyre DFlash2 worker (``SPYRE_DFLASH_ADAPTIVE=1``, dflash_adaptive).

1. Unit, fake cost tables: the policy picks the shape with the most expected committed tokens per ms; warm-up and
   seeding order; calibration; per-GDN-form cost tables; acceptance estimates from the lattice path scores; the cut
   tree equals the best-first tree of that budget; the chain shape equals the selector's greedy walk.
2. End to end through the in-process sglang scheduler (tests/eagle_harness_cpu.py, tiny random target, GDN node path):
   greedy output equals spec-free with an oracle that plants the target's continuation on the round's verified
   shape, with injected cost tables that force chain8 / tree16 / a mix, and with live (host) costs; the shape of
   every model-priced round equals the argmax of the injected table.
"""

import json
import math
import os
import sys
from unittest.mock import patch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ["SPYRE_DFLASH"] = "1"
import eagle_harness_cpu as cpu  # noqa: E402  (sglang first, card guard)

import pytest  # noqa: E402
import torch  # noqa: E402

from sglang_spyre_backend import dflash_adaptive as da  # noqa: E402

LADDER = da.parse_shapes(da.DEFAULT_SHAPES)
CH8, T8, T12, T16 = (da.Shape.parse(x) for x in ("chain8", "tree8", "tree12", "tree16"))
# E2-node card costs (bs1 TP4, realistic): draft ~45 ms; verify chain8 240, tree16 289 (tree8 / tree12 interpolated)
CARD = {"chain8": [45.0, 240.0], "tree8": [45.0, 245.0], "tree12": [45.0, 268.0], "tree16": [45.0, 289.0]}



def _uncanon(tag):
    """Delta graph tag without the canonical-commit-input suffix (gdn_tree_delta.canon_commit_mode: C / Ca)."""
    return tag[:-2] if tag.endswith("Ca") else tag[:-1] if tag.endswith("C") else tag

def _policy(fixed=None, **kw):
    return da.ShapePolicy(LADDER, n_max=16, block=8, form="node", seed=kw.pop("seed", 3), fixed=fixed, **kw)


def _warm(pol):
    for s in pol.shapes:  # the cold rounds (one per shape, untimed)
        assert pol.choose({x: 0.0 for x in pol.shapes}) not in pol.warm
        pol.finish(pol.last["shape"], 1.0, 2.0, 0)
    assert pol.warm == set(pol.shapes)


def _gains(chain, tree8, tree12, tree16):
    return {CH8: chain, T8: tree8, T12: tree12, T16: tree16}


# ----------------------------------------------------------------------------------------------- unit


def test_choice_follows_injected_costs():
    g = _gains(3.0, 3.2, 4.0, 4.5)
    for cheap in LADDER:  # each shape made 2x cheaper than the rest is chosen
        table = {s.name: [10.0, 100.0 if s == cheap else 200.0] for s in LADDER}
        pol = _policy(table)
        _warm(pol)
        assert pol.choose(g) == cheap, (cheap, pol.rates(g))
        assert pol.last["reason"] == "model"


def test_choice_is_the_rate_argmax_on_card_costs():
    pol = _policy(CARD)
    _warm(pol)
    # deep confident lattice: tree16's extra accepted tokens pay for its 49 ms
    assert pol.choose(_gains(4.5, 4.7, 6.2, 7.0)) == T16
    # flat lattice (raw bench): the extra nodes accept little; the chain's round is cheaper
    assert pol.choose(_gains(1.6, 1.6, 1.7, 1.8)) == CH8
    # a middle point
    assert pol.choose(_gains(2.0, 2.1, 3.0, 3.1)) == T12
    for g in (_gains(1, 2, 3, 4), _gains(5, 5, 5, 5), _gains(0.3, 2.5, 2.6, 2.7)):
        rates = {s: (g[s] + 1) / sum(CARD[s.name]) for s in LADDER}
        assert pol.choose(g) == max(rates, key=rates.get)


def test_warm_then_seed_then_model_on_live_costs():
    pol = _policy(seed=2)
    order = []
    for _ in range(4):  # cold: widest first, never timed
        s = pol.choose(_gains(1, 1, 1, 1))
        order.append((s.name, pol.last["reason"]))
        pol.finish(s, 40.0, 1000.0, 0)
    assert [r for _, r in order] == ["warm"] * 4 and order[0][0] == "tree16"
    assert all(len(c) == 0 for c in pol.costs.cells.values()), "a compiling round was timed"
    verify = {CH8: 240.0, T8: 245.0, T12: 268.0, T16: 289.0}
    for _ in range(8):  # seeding: every shape twice
        s = pol.choose(_gains(1, 1, 1, 1))
        assert pol.last["reason"] == "seed"
        pol.finish(s, 45.0, 45.0 + verify[s], 1)
    assert all(len(c) == 2 for c in pol.costs.cells.values())
    assert pol.costs.cost(T16) == (45.0, 289.0)
    s = pol.choose(_gains(4.5, 4.7, 6.2, 7.0))
    assert pol.last["reason"] == "model" and s == T16
    # the live table moves: tree16 gets slow, the model follows
    for _ in range(40):
        pol.costs.record(T16, 45.0, 900.0)
    assert pol.choose(_gains(4.5, 4.7, 6.2, 7.0)) == T12


def test_calibration_reprices_overconfident_trees():
    pol = _policy(CARD)
    _warm(pol)
    g = _gains(4.5, 4.7, 6.2, 7.0)
    assert pol.choose(g) == T16
    for _ in range(40):  # tree16 realizes 40% of its predicted drafts; the chain 100%
        pol.choose(g)
        pol.last = dict(shape=T16, reason="model", gain=7.0, timed=True)
        pol.finish(T16, 45.0, 334.0, 3)
        pol.last = dict(shape=CH8, reason="model", gain=4.5, timed=True)
        pol.finish(CH8, 45.0, 285.0, 4)
    assert pol.calibration(T16) < 0.5 and pol.calibration(CH8) > 0.8
    assert pol.choose(g) != T16


def test_node_calibration_learns_sibling_acceptance(monkeypatch):
    """Per-node calibration: siblings (off the greedy chain) that the selector prices at 5% but that verify far more
    often raise the trees' calibrated gain until they win; the raw sums never move."""
    monkeypatch.setenv("SPYRE_DFLASH_ADAPTIVE_CAL", "node")
    pol = _policy(CARD)
    _warm(pol)
    chain = [(math.log(0.8 ** d), 1) for d in range(1, 8)]
    sib = [(math.log(0.05), 0)]
    nodes = {CH8: chain, T8: chain[:6] + sib, T12: chain + sib * 4, T16: chain + sib * 8}
    gains = {s: sum(math.exp(q) for q, _ in v) for s, v in nodes.items()}
    assert pol.choose(gains, nodes) == CH8
    for _ in range(60):  # synthetic: the chain's first 2 nodes and half of the 5%-priced siblings verify
        pol.choose(gains, nodes)
        pol.last = dict(shape=T16, reason="model", gain=gains[T16], timed=True, nodes=nodes[T16])
        pol.finish(T16, 49.6, 338.1, 2, hits=[1, 2, 8, 9, 10, 11])
    assert pol.node_cal.ratio(pol.node_cal.bin(math.log(0.05), 0)) > 4
    assert pol.calibrated(gains, nodes)[T16] > gains[T16]
    assert pol.choose(gains, nodes) != CH8
    tree = [(-1, 0, 0, 0.0), (0, 1, 0, -1.0), (0, 1, 1, -9.0), (1, 2, 0, -2.0), (2, 2, 0, -10.0), (1, 2, 3, -12.0)]
    assert da.on_chain(tree, [0, 0, 5]) == [1, 1, 0, 1, 0, 0]


def test_force_and_ladder_checks():
    pol = _policy(CARD, force="tree12")
    _warm_free = [pol.choose(_gains(9, 9, 9, 9)) for _ in range(3)]
    assert _warm_free == [T12] * 3
    with pytest.raises(ValueError):
        da.ShapePolicy(LADDER, n_max=12, block=8, form="node")
    with pytest.raises(ValueError):
        da.ShapePolicy((da.Shape("chain", 12),), n_max=16, block=8, form="node")


def test_cost_tables_per_gdn_form(tmp_path, monkeypatch):
    for k in ("SPYRE_GDN_TREE_DELTA", "SPYRE_GDN_TREE_DELTA_DEFER", "SPYRE_GDN_TREE_LEVELS", "SPYRE_GDN_TREE_FUSED"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("SPYRE_GDN_DEVICE", "1")
    assert da.gdn_form() == "node"
    node = da.ShapePolicy(LADDER, n_max=16, block=8, cache_dir=str(tmp_path), seed=1)
    _warm(node)
    for s in LADDER:
        node.costs.record(s, 45.0, 200.0 + s.n)
    node.costs.save()
    monkeypatch.setenv("SPYRE_GDN_TREE_DELTA", "1")
    assert da.gdn_form() == "delta"
    monkeypatch.setenv("SPYRE_GDN_TREE_DELTA_DEFER", "1")
    assert da.gdn_form() == "delta-fold2"
    delta = da.ShapePolicy(LADDER, n_max=16, block=8, cache_dir=str(tmp_path), seed=1)
    assert delta.form == "delta-fold2" and all(len(c) == 0 for c in delta.costs.cells.values()), \
        "the delta form must re-price, not reuse node-path costs"
    monkeypatch.delenv("SPYRE_GDN_TREE_DELTA")
    monkeypatch.delenv("SPYRE_GDN_TREE_DELTA_DEFER")
    again = da.ShapePolicy(LADDER, n_max=16, block=8, cache_dir=str(tmp_path), seed=1)
    assert again.costs.cost(T16) == (45.0, 216.0)
    assert sorted(os.listdir(tmp_path)) == ["dflash-adaptive-node.json"]


def test_extra_verify_rows(monkeypatch):
    class A:
        speculative_algorithm = "DFLASH"

    monkeypatch.delenv(da.ENV, raising=False)
    assert da.extra_verify_rows(A()) == ()
    monkeypatch.setenv(da.ENV, "1")
    assert da.extra_verify_rows(A()) == (8, 12, 16)


def _lattice(seed, E=7, K=16, sharp=3.0):
    g = torch.Generator().manual_seed(seed)
    return torch.arange(1000, 1000 + E * K).reshape(1, E, K), sharp * torch.randn(1, E, K, K, generator=g)


def test_gains_from_lattice_path_scores():
    from sglang_spyre_backend import stf_resident as S

    ids, scores = _lattice(0)
    path, cum = da.chain_path(scores[0])
    lq = S.quantize_edge_scores(torch.log_softmax(scores[0].float(), dim=-1)).float()
    prev, total = 0, 0.0
    for e, c in enumerate(path):
        total += float(lq[e, prev if e else 0, c])
        assert cum[e] == total
        prev = c
    g = da.chain_gains(cum, 8)
    assert g[0] == 0 and abs(g[7] - sum(math.exp(c / 8) for c in cum)) < 1e-9
    assert all(b >= a for a, b in zip(g, g[1:]))
    t = da.tree_gains([0.0, -8.0, -16.0, -800.0], 6)
    assert t[:4] == [0.0, math.exp(-1), math.exp(-1) + math.exp(-2), t[3]] and t[5] == t[4] == t[3]


def test_slice_is_the_best_first_tree_and_chain_is_the_greedy_walk():
    from sglang_spyre_backend import stf_dflash_tree as sdt
    from sglang_spyre_backend.dflash_spyre import greedy_walk

    for seed in range(12):
        ids, scores = _lattice(seed, sharp=1.0 + seed / 3)
        wide = sdt.build_tree(ids, scores, [7], n=16)
        for n in (8, 12):
            want, got = sdt.build_tree(ids, scores, [7], n=n), da.slice_tree(wide, n)
            assert got.parents == want.parents
            for f in ("tokens", "depth", "cand", "score", "tree_mask", "retrieve_index", "retrieve_next_token",
                      "retrieve_next_sibling"):
                assert torch.equal(getattr(got, f), getattr(want, f)), (seed, n, f)
            # a tree's E(n) is the cut of the widest tree's cumulative path probabilities
            assert abs(da.tree_gains(wide.score[0].tolist(), 16)[n - 1]
                       - da.tree_gains(want.score[0].tolist(), n)[n - 1]) < 1e-9
        # the worker prices trees from the host best-first scores (no tree built): equal to the adapter's
        assert da.tree_scores(scores[0], 16) == wide.score[0].tolist()
        path, cum = da.chain_path(scores[0])
        chain = da.chain_tree(ids, path, cum, 7, 8)
        assert chain.tokens[0].tolist() == [7] + greedy_walk(ids, scores)[0].tolist()
        assert chain.parents == [list(range(-1, 7))] and chain.depth[0].tolist() == list(range(8))
        assert torch.equal(chain.tree_mask[0], torch.tril(torch.ones(8, 8, dtype=torch.bool)))


def test_tp_pack_round_trip():
    """The TP > 1 handoff: rank 0's shape and tree through the fixed-size int64 broadcast tensor."""
    from sglang_spyre_backend import stf_dflash_tree as sdt

    ids, scores = _lattice(3)
    path, cum = da.chain_path(scores[0])
    for shape, tree in ((CH8, da.chain_tree(ids, path, cum, 9, 8)), (T12, sdt.build_tree(ids, scores, [9], n=12)),
                        (T16, sdt.build_tree(ids, scores, [9], n=16))):
        packed = da.pack_tree(shape, tree, 16)
        assert packed.shape == (da.packed_size(16),) and packed.dtype == torch.int64
        got_shape, got = da.unpack_tree(packed.clone(), 16)
        assert got_shape == shape and got.n == shape.n and got.parents == tree.parents
        for f in ("tokens", "depth", "tree_mask"):
            assert torch.equal(getattr(got, f), getattr(tree, f)), (shape, f)


# ----------------------------------------------------------------------------------------------- end to end
# Multi-request, as the card bench: one scheduler serves a warm-up prompt, then 2 cases; every output is compared with
# spec-free of the same prompt. The policy, the predictor history and the delta runner carry across requests.

from test_dflash_worker_e2e import PROMPT, write_dflash_draft  # noqa: E402

TREE = 16
NEW = 64
PROMPT_W = [3, 9, 27, 81 % 120, 11, 33, 99, 5, 15, 45, 7, 21, 63, 2, 6, 18, 54, 4, 12, 36]
PROMPT2 = list(reversed(PROMPT))
PROMPTS = (PROMPT_W, PROMPT, PROMPT2)  # warm-up, case 1, case 2
PREDICTOR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "lattice_predictor_lse16.pt")
DELTA_MODES = {
    "delta": {"SPYRE_GDN_DEVICE": "1", "SPYRE_GDN_TREE_DELTA": "1"},
    "fold2": {"SPYRE_GDN_DEVICE": "1", "SPYRE_GDN_TREE_DELTA": "1", "SPYRE_GDN_TREE_DELTA_DEFER": "1"},
}
_SPEC_FREE: dict = {}


def _spec_free(target, prompt):
    key = (target, tuple(prompt))
    if key not in _SPEC_FREE:
        cpu.load_plugins()
        with cpu.host_spyre_kernels():
            _SPEC_FREE[key] = cpu.generate(cpu.build_scheduler(cpu.server_args(target, None)), prompt, NEW)
    return _SPEC_FREE[key]


@pytest.fixture(scope="module")
def models(tmp_path_factory):
    root = str(tmp_path_factory.mktemp("dflash-adaptive"))
    return cpu.write_target(os.path.join(root, "target")), write_dflash_draft(os.path.join(root, "draft"))


def _plant(tree, reference, base, k):
    """Plant the target's continuation on the last-children chain of ``tree`` for ``k`` steps (deep accepts and
    off-leftmost KV moves); siblings never carry the planted token."""
    n, par, cur, d = tree.n, tree.parents[0], 0, 0
    while d < k:
        kids = [i for i in range(1, n) if par[i] == cur]
        if not kids or base + 1 + d >= len(reference):
            break
        cur = kids[-1]
        tree.tokens[0, cur] = reference[base + 1 + d]
        for s in kids[:-1]:
            if int(tree.tokens[0, s]) == int(tree.tokens[0, cur]):
                tree.tokens[0, s] = (int(tree.tokens[0, s]) + 1) % cpu.VOCAB
        d += 1
    return tree


def _run(models, env, tmp_path, seed=11, tree=None):
    """Serve PROMPTS on one adaptive DFLASH scheduler with the oracle; returns (outputs, wants, stats)."""
    target, draft = models
    wants = [_spec_free(target, p) for p in PROMPTS]
    refs = [p + w for p, w in zip(PROMPTS, wants)]
    g = torch.Generator().manual_seed(seed)
    stats = {"n": None, "ref": 0, "rounds": [], "late": [], "tags": set(), "pols": []}
    from sglang_spyre_backend import dflash_spyre as ds
    from sglang_spyre_backend import gdn_tree_delta
    from sglang_spyre_backend import stf_dflash_tree as sdt

    orig_propose, orig_build, orig_chain = ds.SpyreDFlash2Drafter.propose, sdt.build_tree, da.chain_tree
    orig_edges, orig_choose, orig_fn = da.build_tree_edges, da.ShapePolicy.choose, gdn_tree_delta.DeltaTreeRunner._fn
    from sglang_spyre_backend import dflash_ngram

    orig_ng = dflash_ngram.tree_from_nodes

    def propose_hook(self, anchors, new_features, embeds=None):
        out = orig_propose(self, anchors, new_features, embeds)
        stats["n"] = self.n[0]
        return out

    def plant(tree):
        return _plant(tree, refs[stats["ref"]], stats["n"], int(torch.randint(0, 9, (1,), generator=g)))

    def choose_hook(self, gains, nodes=None, boundary=False):
        if not stats["pols"]:
            stats["pols"].append(self)
        shape = orig_choose(self, gains, nodes, boundary)
        stats["rounds"].append((shape, self.last["reason"], self.last["timed"], boundary, stats["ref"],
                                self.rates(gains, nodes)))
        return shape

    def fn_hook(self, store, which, tag):
        if tag not in stats["tags"]:
            stats["tags"].add(tag)
            last = stats["pols"][0].last if stats["pols"] else None
            if last is not None and last["timed"]:
                stats["late"].append((tag, len(stats["rounds"])))
        return orig_fn(self, store, which, tag)

    log = str(tmp_path / "rounds.jsonl")
    tree = tree or TREE
    env = {"SPYRE_DFLASH_TREE": str(tree), "SPYRE_DFLASH_ADAPTIVE": "1", "SPYRE_GDN_DEVICE": "1",
           "SPYRE_DFLASH_ADAPTIVE_SEED": "1", "SPYRE_EAGLE_ROUND_LOG": log, **env}
    gdn_tree_delta._RUNNER = None
    cpu.load_plugins()
    with patch.dict(os.environ, env), cpu.host_spyre_kernels(), \
            patch.object(ds.SpyreDFlash2Drafter, "propose", propose_hook), \
            patch.object(sdt, "build_tree", lambda *a, **kw: plant(orig_build(*a, **kw))), \
            patch.object(da, "chain_tree", lambda *a, **kw: plant(orig_chain(*a, **kw))), \
            patch.object(da, "build_tree_edges", lambda *a, **kw: plant(orig_edges(*a, **kw))), \
            patch.object(dflash_ngram, "tree_from_nodes", lambda *a, **kw: plant(orig_ng(*a, **kw))), \
            patch.object(da.ShapePolicy, "choose", choose_hook), \
            patch.object(gdn_tree_delta.DeltaTreeRunner, "_fn", fn_hook), cpu.kv_move_spy() as moved:
        sched = cpu.build_scheduler(cpu.server_args(
            target, None, speculative_algorithm="DFLASH", speculative_draft_model_path=draft,
            speculative_draft_attention_backend="spyre_paged", speculative_num_draft_tokens=tree))
        got = []
        for i, p in enumerate(PROMPTS):
            stats["ref"] = i
            out = cpu.generate(sched, p, NEW, rid=f"r{i}")
            # a last round may commit past max_new_tokens: sglang cuts the emitted output at finished_len
            # (Req._cap_finished_len_at_max_new_tokens); cpu.generate returns the raw output_ids
            assert len(out) >= NEW
            got.append(out[:NEW])
        stats["runner"] = gdn_tree_delta.runner()
        stats["moved"] = moved[0]
    gdn_tree_delta._RUNNER = None
    stats["log"] = [json.loads(line) for line in open(log)]
    return got, wants, stats


def _check_rounds(stats, ladder=LADDER):
    rounds = stats["rounds"]
    assert {r[4] for r in rounds} == {0, 1, 2}, "every request must run speculative rounds"
    assert {s for s, *_ in rounds} == set(ladder)
    for s, why, _, _, _, rates in rounds:
        if why == "model":
            priced = {x: v for x, v in rates.items() if v is not None}
            assert s == max(priced, key=lambda x: (priced[x], -x.n)), (s, rates)
    assert [r["shape"] for r in stats["log"]] == [s.name for s, *_ in rounds]
    assert all(r["width"] == da.Shape.parse(r["shape"]).n for r in stats["log"])
    assert stats["moved"] > 0
    print(" ".join(f"{s.name}/{why}" for s, why, *_ in rounds))


INJECTED = {
    "chain": {s.name: [5.0, 50.0 if s == CH8 else 500.0] for s in LADDER},
    "tree16": {s.name: [5.0, 50.0 if s == T16 else 500.0] for s in LADDER},
    "card": CARD,
    "live": None,
}


@pytest.mark.parametrize("costs", list(INJECTED))
def test_adaptive_is_lossless_and_follows_costs(models, costs, tmp_path):
    """Node-path GDN: token-equal to spec-free on every request; the shape of every model-priced round is the
    argmax of the policy's values (injected tables pin it: chain-cheap -> chain8, tree16-cheap -> tree16)."""
    env = {} if INJECTED[costs] is None else {"SPYRE_DFLASH_ADAPTIVE_COSTS": json.dumps(INJECTED[costs])}
    got, wants, stats = _run(models, env, tmp_path)
    assert got == wants, f"adaptive DFLASH ({costs}) differs from spec-free"
    _check_rounds(stats)
    reasons = [r[1] for r in stats["rounds"]]
    assert reasons[:4] == ["warm"] * 4
    model = [s for s, why, *_ in stats["rounds"] if why == "model"]
    assert model
    if costs == "chain":
        assert set(model) == {CH8}
    if costs == "tree16":
        assert set(model) == {T16}
    if costs == "live":
        assert "seed" in reasons


@pytest.mark.parametrize("gdn", list(DELTA_MODES))
def test_adaptive_delta_is_lossless_and_prewarmed(models, gdn, tmp_path):
    """Delta-form GDN verify (and its fold2 deferred commit) at every ladder shape, warm-up + 2 cases on one
    scheduler (request boundaries: materialize + a null-commit round): token-equal to spec-free, the delta runner
    served every verify, the commit depth is one fixed bucket, and no delta graph (verify / commit / fold2 tag) is
    first used in a timed round."""
    got, wants, stats = _run(models, DELTA_MODES[gdn], tmp_path, seed=5)
    assert got == wants, f"adaptive DFLASH ({gdn}) differs from spec-free"
    _check_rounds(stats)
    r = stats["runner"]
    assert r.fold_depth == 8
    assert (r.deferred_verifies if gdn == "fold2" else r.verifies) > 0, "the delta form did not run"
    assert not stats["late"], f"delta graphs first used in timed rounds: {stats['late']}"
    widths = {8, 12, 16}
    if gdn == "fold2":
        want = {f"g1x{w}c4p{p}d8" for w in widths for p in widths}
        bounds = [x for x in stats["rounds"] if x[3]]
        assert len(bounds) >= 3 and all(x[0] == T16 for x in bounds), "every request starts with a boundary round"
    else:
        want = {f"v1x{w}c4" for w in widths}
    # commit tags may carry a self-test suffix (gdn_tree_delta 0da74d8f: c1x8d8sV1 / sG1): match by prefix
    # and the canonical-input suffix (SPYRE_GDN_DELTA_CANON_COMMIT, default on: ...C / ...Ca)
    base = {t if not t.startswith("c1x") else t[: t.index("d8") + 2] for t in map(_uncanon, stats["tags"])}
    assert want | {f"c1x{w}d8" for w in widths} <= base, sorted(stats["tags"])
    print(f"[{gdn}] tags {sorted(stats['tags'])}")


@pytest.mark.parametrize("pred_tree", [False, True])
def test_adaptive_predictor_is_lossless(models, pred_tree, tmp_path):
    """The H100 lattice acceptance predictor as the estimate (and, with PRED_TREE, as the tree selection): token-equal
    on every request, the per-request history feeds it, and fold2 delta still pre-warms."""
    if not os.path.exists(PREDICTOR):
        pytest.skip(f"no predictor weights at {PREDICTOR}")
    env = {**DELTA_MODES["fold2"], "SPYRE_DFLASH_ADAPTIVE_PREDICTOR": PREDICTOR,
           "SPYRE_DFLASH_ADAPTIVE_PRED_TREE": "1" if pred_tree else "0"}
    got, wants, stats = _run(models, env, tmp_path, seed=9)
    assert got == wants, f"adaptive DFLASH (predictor, pred_tree={pred_tree}) differs from spec-free"
    _check_rounds(stats)
    pol = stats["pols"][0]
    assert pol.predictor is not None and pol.pred_tree == pred_tree
    assert {f"r{i}" for i in range(3)} <= set(pol._hist), sorted(map(str, pol._hist))
    assert not stats["late"]


def test_predictor_estimate_and_tree():
    """Predictor estimate: node log-probs are sums of the predictor's edge log-probs along each node's path; the
    PRED_TREE tree equals the host best-first reference on the predictor's quantized table."""
    if not os.path.exists(PREDICTOR):
        pytest.skip(f"no predictor weights at {PREDICTOR}")
    from sglang_spyre_backend import stf_resident as S

    for pt in (False, True):
        with patch.dict(os.environ, {"SPYRE_DFLASH_ADAPTIVE_PREDICTOR": PREDICTOR,
                                     "SPYRE_DFLASH_ADAPTIVE_PRED_TREE": "1" if pt else "0"}):
            pol = da.ShapePolicy(LADDER, n_max=16, block=8, form="node")
        ids, scores = _lattice(2, sharp=2.0)
        unary = torch.randn(7, 16).sort(-1, descending=True).values * 3
        est = pol.estimate(scores[0], 4, unary=unary, rid="x")
        logp = pol.edge_logp(scores[0], unary, "x")
        path = est.path
        want, acc, prev = [], 0.0, 0
        for e, c in enumerate(path):
            acc += float(logp[e, prev if e else 0, c])
            want.append(acc)
            prev = c
        assert [q for q, _ in est.nodes[CH8]] == pytest.approx(want[:7])
        assert all(0 < est.gains[s] <= s.n - 1 for s in LADDER)
        if pt:
            tree = da.build_tree_edges(ids[0], est.edges, 7, 16, 4)
            lq = est.edges.clone()
            lq[..., 4:] = -1e4
            ref = S.ref_adaptive_tree(lq, 16)
            assert tree.parents[0] == [r[0] for r in ref]
            assert [int(c) for c in tree.cand[0, 1:]] == [r[2] for r in ref[1:]]
        pol.finish(CH8, 1, 2, 5, rid="x")
        assert pol.history("x") == (5 / 7, 1 / 8)


def test_fold2_warm_walk_covers_every_width_pair():
    """fold2 graphs depend on (previous width, width): the warm walk runs every ordered pair and the boundary
    (null-commit) key before any timed round, and later boundary rounds take the warm widest shape."""
    pol = da.ShapePolicy(LADDER, n_max=16, block=8, form="delta-fold2", seed=1)
    assert pol.pairs
    seq = []
    for r in range(30):
        s = pol.choose({x: 1.0 for x in LADDER}, boundary=r in (0, 20))
        seq.append((s, pol.last["reason"], pol.last["timed"], pol.last["key"]))
        pol.finish(s, 40.0, 300.0 + s.n, 1)
    widths = (8, 12, 16)
    assert pol.warm_keys == {("b", 16)} | {(a, b) for a in widths for b in widths}
    last_cold = max(i for i, (_, _, timed, _) in enumerate(seq) if not timed)
    assert all(r == "warm" for _, r, _, _ in seq[: last_cold + 1])
    assert seq[20][0] == T16 and seq[20][1] == "boundary" and seq[20][2]
    assert pol.warm == set(LADDER)




# ------------------------------------------------------------- N5 cost model, wall-clock throughput, DForkTree, block 16

MEASURED_DELTA = {"chain8": [45.7, 197.0], "tree8": [46.1, 202.1], "tree12": [47.2, 218.9], "tree16": [48.1, 239.4]}


def test_spyre_cost_model_fits_the_card_and_prices_new_shapes():
    m = da.SpyreCostModel.for_form("delta-fold2")
    raw = {n: m.verify(n) for n in (8, 12, 16)}
    assert all(abs(raw[int(k[4:]) if k.startswith("tree") else 8] - v[1]) < 12 for k, v in MEASURED_DELTA.items())
    res = m.calibrate(MEASURED_DELTA)
    assert max(abs(r) for r in res.values()) < 6, res  # the uncalibrated row structure already fits within 6 ms
    v = {n: m.cost(da.Shape("tree", n))[1] for n in (8, 12, 16, 24, 32, 64)}
    assert v[8] < v[12] < v[16] < v[24] < v[32] < v[64]
    assert 270 < v[24] < 300 and 300 < v[32] < 340  # delta rows ~5 ms each + the dense knee at 16
    assert m.step(16) == 1.0 and m.step(17) > 1.0 and 1.3 <= m.step(64) <= 1.6
    node = da.SpyreCostModel.for_form("node")
    res = node.calibrate({"chain8": [44.7, 240.1], "tree16": [49.6, 288.5]})
    assert max(abs(r) for r in res.values()) < 12, res
    assert node.verify(32) - node.verify(16) > m.verify(32) - m.verify(16)  # per-node launches: steeper
    # the policy prices unmeasured shapes from the model and corrects measured ones by their offset
    ladder = da.parse_shapes("chain8,tree16,tree32")
    pol = da.ShapePolicy(ladder, n_max=32, block=8, form="delta-fold2", seed=1, cost_model=m)
    t32 = pol.costs.cost(da.Shape("tree", 32))
    assert t32 == pytest.approx(m.cost(da.Shape("tree", 32)))
    for _ in range(9):
        pol.costs.record(T16, 48.0, 260.0)
    d, vv = pol.costs.cost(T16)
    assert m.cost(T16)[1] < vv < 260.0  # shrunk toward the model
    assert pol.costs.cost(da.Shape("tree", 32))[1] > t32[1]  # unmeasured shapes take the mean offset


def test_wall_clock_throughput_buys_bigger_trees():
    """The card's E2-adaptive priced lam from draft + verify only (299 ms of a 406 ms round): too high, so the
    marginal rule refused tree16's extra 39 ms. With the measured wall (overhead) lam drops and tree16 wins."""
    table = {"chain8": [46.0, 199.0], "tree16": [47.0, 237.0]}
    ladder = da.parse_shapes("chain8,tree16")
    gains = {CH8: 4.0, T16: 4.6}

    def run(walls):
        pol = da.ShapePolicy(ladder, n_max=16, block=8, form="node", seed=1, fixed=table)
        for s in ladder:  # warm
            pol.choose(gains)
            pol.finish(pol.last["shape"], 1, 2, 0)
        for _ in range(16):  # history: 5.74 tokens per round
            pol.choose(gains)
            if walls:
                pol.amend_wall(284.0 + 107.0)
            pol.finish(T16, 47.0, 284.0, 4)
        return pol.choose(gains), pol.throughput()

    s_old, lam_old = run(False)
    s_new, lam_new = run(True)
    assert lam_new < lam_old
    assert s_old == CH8 and s_new == T16, (lam_old, lam_new)


def _ngram_tables(tmp_path, vocab=128, seed=3):
    from sglang_spyre_backend import dflash_ngram as ng

    g = torch.Generator().manual_seed(seed)
    seqs = [torch.randint(0, vocab, (200,), generator=g).tolist() for _ in range(30)]
    seqs += [[5, 6, 7, 8] * 40]  # one strong pattern: after (5, 6) comes 7
    path = str(tmp_path / "ng.npz")
    ng.build_counts(seqs, vocab, path)
    return path


def test_dforktree_rescoring(tmp_path):
    from sglang_spyre_backend import dflash_ngram as ng
    from sglang_spyre_backend import stf_resident as S

    tab = ng.NgramPMI(_ngram_tables(tmp_path))
    assert tab.pmi(5, 6, [7])[0] > 2 and abs(tab.pmi(5, 6, [100])[0]) < 3
    # lam = 0 (or no tables): exactly the selector's best-first tree (= the host reference on float scores)
    for seed in range(6):
        ids, scores = _lattice(seed, sharp=1.0 + seed / 2)
        lq = torch.log_softmax(scores[0], -1)
        lq[..., 4:] = -1e4
        ref = S.ref_adaptive_tree(lq, 16)
        for nodes in (ng.pmi_tree_nodes(ids[0], scores[0], 9, None, 16, None, 4),
                      ng.pmi_tree_nodes(ids[0], scores[0], 9, None, 16, tab, 4, lam_spine=0, lam_fork=0)):
            assert [r[:3] for r in nodes] == [r[:3] for r in ref]
        wide = ng.pmi_tree_nodes(ids[0], scores[0], 9, None, 32, tab, 8)
        assert ng.pmi_tree_nodes(ids[0], scores[0], 9, None, 12, tab, 8) == wide[:12]  # prefix-closed
        assert all(p < i for i, (p, *_) in enumerate(wide) if i)
    # a corpus-favored continuation climbs: anchor 5, slot 0 candidate 6 (top), slot 1: token 7 at a low lane
    ids = torch.arange(20, 20 + 7 * 16).reshape(7, 16)
    ids[0, 0], ids[1, 3] = 6, 7
    scores = torch.zeros(7, 16, 16)
    scores[0, 0, 0] = 5.0
    scores[1, 0, :4] = torch.tensor([2.0, 1.9, 1.8, 1.0])
    plain = ng.pmi_tree_nodes(ids, scores, 5, None, 4, None, 4)
    resc = ng.pmi_tree_nodes(ids, scores, 5, None, 4, tab, 4)
    assert (1, 2, 3) not in [r[:3] for r in plain] and (1, 2, 3) in [r[:3] for r in resc]
    # the chain's rescored path log-probs: position 0 unchanged
    cl = ng.chain_logq(ids, scores, 5, tab, 4)
    assert cl[0] == pytest.approx(float(torch.log_softmax(scores[0, 0], -1)[0]))


def test_block16_shapes(tmp_path):
    """A block-16 drafter (15 draft positions): chain16 and 32-node trees up to depth 15, priced by the model."""
    ladder = da.parse_shapes("chain8,chain16,tree16,tree32")
    m = da.SpyreCostModel.for_form("delta-fold2")
    pol = da.ShapePolicy(ladder, n_max=32, block=16, form="delta-fold2", seed=1, cost_model=m)
    ids, scores = _lattice(4, E=15, sharp=4.0)
    est = pol.estimate(scores[0], 4, cand_ids=ids[0], anchor=3)
    assert len(est.nodes[da.Shape("chain", 16)]) == 15 and len(est.nodes[da.Shape("tree", 32)]) == 31
    path, cum = da.chain_path(scores[0])
    tree = da.chain_tree(ids, path, cum, 3, 16)
    assert tree.depth[0].tolist() == list(range(16))
    from sglang_spyre_backend import stf_dflash_tree as sdt

    t32 = sdt.build_tree(ids, scores, [3], n=32)
    assert int(t32.depth.max()) <= 15
    with pytest.raises(ValueError):
        da.ShapePolicy(da.parse_shapes("chain16"), n_max=16, block=8, form="node")
    assert pol.costs.cost(da.Shape("chain", 16))[0] == m.draft_ms(16)


@pytest.mark.parametrize("ladder", ["chain8,tree8,tree12,tree16,tree24,tree32"])
def test_adaptive_ngram_model_wide_ladder_is_lossless(models, ladder, tmp_path):
    """Everything on: the N5 cost model, DForkTree PMI trees, a 24/32-node ladder (TREE=32), fold2 delta GDN,
    warm-up + 2 requests: token-equal, every shape served, every (width, width) fold2 graph warm before timing."""
    shapes = da.parse_shapes(ladder)
    env = {**DELTA_MODES["fold2"], "SPYRE_DFLASH_ADAPTIVE_SHAPES": ladder, "SPYRE_DFLASH_ADAPTIVE_MODEL": "1",
           "SPYRE_DFLASH_ADAPTIVE_NGRAM": _ngram_tables(tmp_path), "SPYRE_DFLASH_ADAPTIVE_NGRAM_K": "8"}
    got, wants, stats = _run(models, env, tmp_path, seed=13, tree=32)
    assert got == wants, "adaptive DFLASH (ngram + model + wide ladder) differs from spec-free"
    _check_rounds(stats, shapes)
    pol = stats["pols"][0]
    assert pol.ngram is not None and pol.costs.model is not None
    assert not stats["late"], stats["late"]
    widths = sorted({s.n for s in shapes})
    assert {f"g1x{w}c4p{p}d8" for w in widths for p in widths} <= set(map(_uncanon, stats["tags"]))
