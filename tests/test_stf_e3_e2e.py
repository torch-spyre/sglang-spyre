"""Card-free E3: the resident segment (``stf_e3_worker``, ``SPYRE_STF_RESIDENT=1``) inside the Spyre DFlash worker,
end to end through the in-process sglang scheduler (tests/eagle_harness_cpu.py: tiny random Qwen3.5 target with GDN
+ gated full attention on the Spyre backends' host code, fp32; tiny random DFlash2 draft).

Greedy output == the spec-free run of the same target, token for token, 5 prompts x 128 new tokens at B=1, with
N = 8 rounds per segment and the delta-form GDN on the device plan (hooks: embeddings, RoPE rows, mask stacks,
DevicePlan). Two drafts: the random drafter (mostly rejected) and an oracle that plants the target's continuation on
a random-length chain of the device tree (deep accepts: KV compaction, the GDN commit selectors, the drafter carry).
"""

import os
import sys

os.environ["SPYRE_STF_RESIDENT"] = "1"  # before any stf_hooks import (read once)
os.environ["SPYRE_DFLASH"] = "1"
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import eagle_harness_cpu as cpu  # noqa: E402

from unittest.mock import patch  # noqa: E402

import pytest  # noqa: E402
import torch  # noqa: E402

from test_dflash_worker_e2e import models, write_dflash_draft  # noqa: E402,F401

torch.set_num_threads(int(os.environ.get("STF_TEST_THREADS", "2")))
N_ROUNDS = 8
NEW = int(os.environ.get("STF_E3_NEW", "128"))
PROMPTS = [
    [5, 17, 33, 9, 71, 12, 3, 44, 101, 7, 60, 22, 88, 15, 4, 39, 120, 6, 25, 11],
    [9, 9, 31, 64, 2 + 70, 18, 40],
    [100, 3, 3, 3, 55, 77, 12, 90, 91, 92, 1, 45],
    [11, 23, 35, 47, 59, 71, 83, 95, 107, 119, 6, 18, 30, 42, 54, 66, 78, 90, 102, 114, 126, 13, 25],
    [64, 32, 16, 8, 4, 2 + 60],
]
GDN = {"SPYRE_GDN_DEVICE": "1", "SPYRE_GDN_TREE_DELTA": "1"}


def _spec_free(target, prompt):
    cpu.load_plugins()
    with cpu.host_spyre_kernels():
        sched = cpu.build_scheduler(cpu.server_args(target, None))
        return cpu.generate(sched, prompt, NEW)


def _resident_args(target, draft):
    return cpu.server_args(target, None, speculative_algorithm="DFLASH", speculative_draft_model_path=draft,
                           speculative_draft_attention_backend="spyre_paged",
                           speculative_num_draft_tokens=16)


@pytest.mark.parametrize("oracle", [False, True])
def test_e3_resident_is_lossless(models, oracle):  # noqa: F811
    from sglang_spyre_backend import stf_resident as S

    target, draft = models
    holder = {}
    g = torch.Generator().manual_seed(3)
    orig_tokens = S.adaptive_tree_tokens

    def oracle_tokens(cands, rec, dep, cand, *a, **kw):
        out = orig_tokens(cands, rec, dep, cand, *a, **kw)
        w = holder.get("worker")
        if not oracle or w is None or w._stf is None:
            return out
        stf = w._stf
        prog, st = stf["prog"], stf["st"]
        par = prog.round_ctx["par"][0]
        base = stf["p0"] + int(st.delta[0, 0])
        ref = holder["reference"]
        shard = prog.v[0].shard
        k = int(torch.randint(0, 8, (1,), generator=g))
        cur, d = 0, 0
        while d < k and base + 1 + d < len(ref):
            kids = [i for i in range(1, 16) if int(par[i]) == cur]
            if not kids:
                break
            cur = kids[-1]
            tok = ref[base + 1 + d]
            out[0, :3, cur] = torch.tensor(S.encode_token(tok, shard), dtype=out.dtype)
            for s_ in kids[:-1]:  # siblings must differ from the planted token
                r_, c_, o_ = (int(x) for x in out[0, :3, s_])
                if r_ * shard + 64 * c_ + o_ == tok:
                    out[0, :3, s_] = torch.tensor(S.encode_token((tok + 1) % cpu.VOCAB, shard), dtype=out.dtype)
            d += 1
        return out

    cpu.load_plugins()
    env = {"SPYRE_DFLASH_TREE": "16", "SPYRE_STF_ROUNDS": str(N_ROUNDS), **GDN}
    stats = []
    for prompt in PROMPTS:
        want = _spec_free(target, prompt)
        holder["reference"] = prompt + want
        with patch.dict(os.environ, env), cpu.host_spyre_kernels(), patch.object(S, "adaptive_tree_tokens",
                                                                                 oracle_tokens):
            sched = cpu.build_scheduler(_resident_args(target, draft))
            holder["worker"] = getattr(sched, "draft_worker", None)
            got = cpu.generate(sched, prompt, NEW)
            w = holder["worker"]
        assert type(w).__name__ == "SpyreDFlashResidentWorker"
        assert got == want, f"E3 resident output differs from spec-free (oracle={oracle}):\n{got}\n{want}"
        stats.append(dict(w.stf_stats))
    print(f"E3 oracle={oracle}: " + "; ".join(
        f"segments {s['segments']} rounds {s['rounds']} committed {s['committed']} host reads {s['host_reads']}"
        for s in stats))
