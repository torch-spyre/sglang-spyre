"""Card-free, multi-request: SPYRE_DFLASH (E2 tree16 + fold2) with cand_cutter's drafter flags is token-equal to the
spec-free run, request after request in ONE scheduler (tests/eagle_harness_cpu.py's tiny Qwen3.5 target, the tiny
random DFlash2 of test_dflash_worker_e2e).

* ``fp8``: SPYRE_DFLASH_FP8=1 (the drafter's linears W8A8, fp8_linear's host emulation). The tiny drafter's width is
  64, so SPYRE_DFLASH_FP8_ALIGN=64 lets it qualify on the host (the card always needs 128). The draft changes; the
  output must not.
* ``sync``: SPYRE_DFLASH_SYNC_TIMING=1 + SPYRE_EAGLE_ROUND_LOG (the fence / md5 logging paths run).

Card safety: eagle_harness_cpu blocks ``torch_spyre._C.start_runtime``; nothing asks for ``device="spyre"``.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ["SPYRE_DFLASH"] = "1"
import eagle_harness_cpu as cpu  # noqa: E402  (sglang first, card guard)

import json  # noqa: E402
import tempfile  # noqa: E402
from unittest.mock import patch  # noqa: E402

import pytest  # noqa: E402

import test_dflash_worker_e2e as base  # noqa: E402

PROMPTS = [base.PROMPT, [9, 4, 77, 31, 8, 100, 2 + 40, 13, 56, 6, 90, 21], [3, 3, 3, 64, 12, 7, 99, 45, 18, 70, 5, 26, 81, 11]]
NEW = 32
FOLD2 = {"SPYRE_GDN_DEVICE": "1", "SPYRE_GDN_TREE_DELTA": "1", "SPYRE_GDN_TREE_DELTA_DEFER": "1",
         "SPYRE_DFLASH_TREE": str(base.TREE)}
FLAGS = {
    "fp8": {"SPYRE_DFLASH_FP8": "1", "SPYRE_DFLASH_FP8_ALIGN": "64"},
    "sync": {"SPYRE_DFLASH_SYNC_TIMING": "1"},
    # STF Q01 with FOLD=0 (pf3 2026-12-14: the deferred G3 fold graph lowers wrongly on torch-spyre 57f6bd95): the
    # delta form with SPLIT3 + DROP_STALE and the fp8 drafter, no deferred commit (SPYRE_GDN_TREE_DELTA_DEFER unset).
    "q01_nofold": {"SPYRE_DFLASH_FP8": "1", "SPYRE_DFLASH_FP8_ALIGN": "64", "SPYRE_GDN_TREE_DELTA_SPLIT3": "1",
                   "SPYRE_GDN_DROP_STALE_DEFERRED": "1", "SPYRE_GDN_TREE_DELTA_DEFER": "0"},
    # q01_nofold + canonical-layout commit inputs (the pf3 delta:c1x16d8sV3 candidate fix; host tensors pass through,
    # so this checks the commit call path with the flag on)
    "q01_nofold_canon": {"SPYRE_DFLASH_FP8": "1", "SPYRE_DFLASH_FP8_ALIGN": "64", "SPYRE_GDN_TREE_DELTA_SPLIT3": "1",
                         "SPYRE_GDN_DROP_STALE_DEFERRED": "1", "SPYRE_GDN_TREE_DELTA_DEFER": "0",
                         "SPYRE_GDN_DELTA_CANON_COMMIT": "1"},
    # + the accepted path committed in depth-4 chunks (the pf3 alternative commit form)
    "q01_nofold_chunk4": {"SPYRE_DFLASH_FP8": "1", "SPYRE_DFLASH_FP8_ALIGN": "64", "SPYRE_GDN_TREE_DELTA_SPLIT3": "1",
                          "SPYRE_GDN_DROP_STALE_DEFERRED": "1", "SPYRE_GDN_TREE_DELTA_DEFER": "0",
                          "SPYRE_GDN_DELTA_CANON_COMMIT": "1", "SPYRE_GDN_DELTA_COMMIT_CHUNK": "4"},
}


@pytest.fixture(scope="module")
def models():
    root = tempfile.mkdtemp(prefix="dflash-cand-")
    return cpu.write_target(os.path.join(root, "target")), base.write_dflash_draft(os.path.join(root, "draft"))


def _spec_free(target):
    cpu.load_plugins()
    with cpu.host_spyre_kernels():
        sched = cpu.build_scheduler(cpu.server_args(target, None))
        return [cpu.generate(sched, p, NEW) for p in PROMPTS]


@pytest.mark.parametrize("flag", list(FLAGS))
def test_multi_request_token_equal(models, flag, tmp_path):
    target, draft = models
    want = _spec_free(target)
    from sglang_spyre_backend import dflash_spyre as ds

    seen = {}
    orig = ds.SpyreDFlash2Drafter.propose

    def propose(self, anchors, new_features, embeds=None):
        seen["fp8_weights"] = sum(isinstance(v, ds.Fp8W) for L in self.layers if L for v in L.values())
        seen["rounds"] = seen.get("rounds", 0) + 1
        return orig(self, anchors, new_features, embeds)

    log = tmp_path / "rounds.jsonl"
    env = {**FOLD2, **FLAGS[flag], "SPYRE_EAGLE_ROUND_LOG": str(log)}
    cpu.load_plugins()
    with patch.dict(os.environ, env), cpu.host_spyre_kernels(), patch.object(ds.SpyreDFlash2Drafter, "propose", propose):
        sched = cpu.build_scheduler(base._tree_args(target, draft))
        got = [cpu.generate(sched, p, NEW) for p in PROMPTS]
    for i, (g, w) in enumerate(zip(got, want)):
        assert g == w, f"request {i} ({flag}): DFLASH output differs from spec-free:\n{g}\n{w}"
    assert seen["rounds"] > len(PROMPTS)
    if flag == "fp8":
        parts = os.environ.get("SPYRE_DFLASH_FP8_PARTS", "mlp,fc")
        want = (4 if "attn" in parts else 0) + (3 if "mlp" in parts else 0)  # q k v o / gate up down, per layer
        assert seen["fp8_weights"] >= want, (seen, parts)
    if log.exists():
        recs = [json.loads(line) for line in log.read_text().splitlines() if line.strip()]
        assert recs and all("draft_ids_md5" in r for r in recs if "draft_forward_ms" in r)
