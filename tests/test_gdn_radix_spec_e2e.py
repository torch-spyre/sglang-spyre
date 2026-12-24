"""Card-free: DFLASH (DFlash2 draft, chain and 16-node tree) on the hybrid Qwen3.5 target with the radix prefix
cache ON (mamba extra_buffer track), through an in-process sglang ``Scheduler`` (tests/eagle_harness_cpu.py).

The verify step must snapshot the GDN state at the track boundary its accepted tokens cross
(``mamba_steps_to_track``), and a later hit must restore it. Checks, with an oracle that plants the target's
continuation (deep accepts that cross boundaries mid-round):

1. Radix ON output == spec-free radix OFF output, token for token (shared-prefix workload and multi-turn).
2. Multi-turn: turn 2 hits past turn 1's prompt, i.e. a state tracked during spec verify was restored.

Needs the drafter tap store of finish/radix-spec (a hit rebuilds the drafter context of the cached prefix).
Card safety: eagle_harness_cpu blocks ``torch_spyre._C.start_runtime``; nothing asks for ``device="spyre"``.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ["SPYRE_DFLASH"] = "1"
import eagle_harness_cpu as cpu  # noqa: E402  (sglang first, card guard)

import tempfile  # noqa: E402
from unittest.mock import patch  # noqa: E402

import pytest  # noqa: E402
import torch  # noqa: E402

import test_dflash_worker_e2e as td  # noqa: E402
from test_gdn_radix_e2e import _prompts, _run  # noqa: E402

BLOCK, TREE = 8, 16
RADIX = dict(chunked_prefill_size=128, max_mamba_cache_size=8, mamba_track_interval=128)
MODES = {
    "chain": ({}, BLOCK),
    "chain_device": ({"SPYRE_GDN_DEVICE": "1"}, BLOCK),
    "tree_node": ({"SPYRE_GDN_DEVICE": "1", "SPYRE_DFLASH_TREE": str(TREE)}, TREE),
    "tree_delta": ({"SPYRE_GDN_DEVICE": "1", "SPYRE_GDN_TREE_DELTA": "1", "SPYRE_DFLASH_TREE": str(TREE)}, TREE),
}


@pytest.fixture(scope="module")
def models():
    root = tempfile.mkdtemp(prefix="gdn-radix-spec-e2e-")
    return cpu.write_target(os.path.join(root, "target")), td.write_dflash_draft(os.path.join(root, "draft"))


def _oracle(reference_of, stats, tree):
    """Patches planting reference tokens on a random-length draft prefix (chain) / first-child chain (tree)."""
    from sglang_spyre_backend import dflash_spyre as ds
    from sglang_spyre_backend import stf_dflash_tree as sdt

    g = torch.Generator().manual_seed(11)
    orig_propose, orig_tree = ds.SpyreDFlash2Drafter.propose, sdt.build_tree

    def propose(self, anchors, new_features, embeds=None):
        tokens = orig_propose(self, anchors, new_features, embeds)
        n, ref = self.n[0], reference_of()
        stats["n"], stats["rounds"] = n, stats.get("rounds", 0) + 1
        k = int(torch.randint(0, BLOCK, (1,), generator=g))
        if not tree:
            for j in range(min(k, BLOCK - 1)):
                if ref is not None and n + 1 + j < len(ref):
                    tokens[0, j] = ref[n + 1 + j]
        return tokens

    def build_tree(cand_ids, scores, anchors, n=16, k_use=4, **kw):
        tree = orig_tree(cand_ids, scores, anchors, n=n, k_use=k_use, **kw)
        base, ref = stats["n"], reference_of()
        k = int(torch.randint(0, 8, (1,), generator=g))
        par, cur, d = tree.parents[0], 0, 0
        while ref is not None and d < k:
            kids = [i for i in range(1, n) if par[i] == cur]
            if not kids or base + 1 + d >= len(ref):
                break
            cur = kids[0]
            tree.tokens[0, cur] = ref[base + 1 + d]
            for s in kids[1:]:
                if int(tree.tokens[0, s]) == int(tree.tokens[0, cur]):
                    tree.tokens[0, s] = (int(tree.tokens[0, s]) + 1) % cpu.VOCAB
            d += 1
        return tree

    return [patch.object(ds.SpyreDFlash2Drafter, "propose", propose), patch.object(sdt, "build_tree", build_tree)]


def _serve(target, draft, mode, radix, jobs):
    """jobs: [(rid, prompt_fn(outputs), new)], served in order on one scheduler. Returns {rid: (out, cached)}."""
    env, ntok = MODES[mode] if mode else ({}, 0)
    spec = {} if mode is None else dict(
        speculative_algorithm="DFLASH", speculative_draft_model_path=draft,
        speculative_draft_attention_backend="spyre_paged", speculative_num_draft_tokens=ntok)
    stats, current = {}, {"ref": None}
    cpu.load_plugins()
    with patch.dict(os.environ, env), cpu.host_spyre_kernels(), torch.no_grad():
        patches = _oracle(lambda: current["ref"], stats, tree="tree" in mode) if mode else []
        for p in patches:
            p.start()
        try:
            sched = cpu.build_scheduler(cpu.server_args(target, None, disable_radix_cache=not radix, **RADIX, **spec))
            assert sched.server_args.disable_radix_cache == (not radix)
            res = {}
            for rid, prompt_fn, new, ref in jobs:
                prompt = prompt_fn(res)
                current["ref"] = None if ref is None else prompt + ref[rid]
                res[rid] = _run(sched, rid, prompt, new)
        finally:
            for p in patches:
                p.stop()
    return res, stats


def _jobs(ref=None):
    g = torch.Generator().manual_seed(9)
    p1 = [int(x) for x in torch.randint(3, cpu.VOCAB, (100,), generator=g)]
    q2 = [int(x) for x in torch.randint(3, cpu.VOCAB, (9,), generator=g)]
    jobs = [(rid, (lambda p: lambda res: p)(p), 24, ref) for rid, p in _prompts()]
    jobs += [("t1", lambda res: p1, 180, ref), ("t2", lambda res: p1 + res["t1"][0] + q2, 24, ref)]
    return jobs


@pytest.mark.parametrize("mode", list(MODES))
def test_spec_radix_on_equals_spec_free_off(models, mode):
    target, draft = models
    want, _ = _serve(target, draft, None, False, _jobs())
    ref = {rid: out for rid, (out, _) in want.items()}
    got, stats = _serve(target, draft, mode, True, _jobs(ref))
    for rid in ref:
        assert got[rid][0] == ref[rid], f"{mode} {rid}: radix ON spec {got[rid][0]} != spec-free OFF {ref[rid]}"
    hits = {rid: c for rid, (_, c) in got.items()}
    assert hits["a1"] >= 128 and hits["a0r"] >= 128 and hits["b1"] >= 128, hits
    # turn 1 ends at 280: spec verify crossed 128 and 256; turn 2 restores the verify-time snapshot at 256
    assert hits["t2"] >= 256, hits
    assert stats["rounds"] > 0
