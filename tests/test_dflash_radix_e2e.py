"""Card-free: ``--speculative-algorithm DFLASH`` (XPress draft, the Qwen3-8B recipe's worker) with the radix
prefix cache ON, end to end through an in-process sglang ``Scheduler`` on the Spyre paged attention backend's host
code (fp32), tiny random models of tests/test_xpress_worker_e2e.py.

Workload (one scheduler, requests in order): a shared 150-token system prefix + different questions, a repeated
request, and a request sharing a whole earlier output (prefix = an earlier prompt + its generated tokens). Checks:

1. Lossless: every output equals the spec-free greedy output (radix OFF), token for token, for the drafter's own
   proposals and an oracle draft (accepts 0..15: commits into fresh pages after a cached prefix).
2. Hits are real: ``cached_tokens`` > 0 (page-granular, 64 here), and the drafter rebuilt the cached prefix's
   context rows from the tap store (``radix_hit_rows``).
3. Draft quality holds on hits: every round's drafts with radix ON equal the radix-OFF spec run's drafts (the
   rebuilt context = the one a full prefill writes), so the acceptance length cannot drop.
4. Spec-free radix ON == radix OFF (the target side of the hits).
5. The tap store refuses a hit over slots written at another position.

Card safety: eagle_harness_cpu blocks ``torch_spyre._C.start_runtime``; nothing asks for ``device="spyre"``.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ["SPYRE_DFLASH"] = "1"
os.environ["SPYRE_XPRESS_TOPC"] = "16"
import eagle_harness_cpu as cpu  # noqa: E402  (sglang first, card guard)

import tempfile  # noqa: E402
from unittest.mock import patch  # noqa: E402

import pytest  # noqa: E402
import torch  # noqa: E402

import test_xpress_worker_e2e as tx  # noqa: E402

BLOCK = tx.BLOCK
NEW = 40
g = torch.Generator().manual_seed(7)
SYSTEM = [int(x) for x in torch.randint(3, cpu.VOCAB - 1, (150,), generator=g)]
QUESTIONS = [[int(x) for x in torch.randint(3, cpu.VOCAB - 1, (n,), generator=g)] for n in (9, 23, 40)]


def workload(first_outputs=None):
    """(name, prompt) in serving order. The last prompt continues request q0's output (multi-turn shape)."""
    out = [("q0", SYSTEM + QUESTIONS[0]), ("q1", SYSTEM + QUESTIONS[1]), ("q0-again", SYSTEM + QUESTIONS[0]),
           ("q2", SYSTEM + QUESTIONS[2])]
    if first_outputs is not None:
        out.append(("q0-turn2", SYSTEM + QUESTIONS[0] + first_outputs + QUESTIONS[1][:5]))
    return out


@pytest.fixture(scope="module")
def models():
    import test_dflash_worker_e2e as td

    root = tempfile.mkdtemp(prefix="dflash-radix-e2e-")
    return (tx.write_target(os.path.join(root, "target")), tx.write_xpress_draft(os.path.join(root, "draft")),
            td.write_dflash_draft(os.path.join(root, "dflash2")))


def _run(target, draft, radix: bool, oracle: bool = False, refs=None, dflash2: bool = False, tree: int = 0,
         chunk: int = 256):
    """Serve the workload on one scheduler; returns outputs, cached tokens, the drafts of every round, the worker.
    ``dflash2``: the DFlash2 selector drafter (block 8; ``tree`` = SPYRE_DFLASH_TREE nodes) instead of XPress."""
    from sglang_spyre_backend import dflash_spyre as ds
    from sglang_spyre_backend import xpress_spyre as xs

    block = (tree or 8) if dflash2 else BLOCK
    kw = dict(disable_radix_cache=not radix, chunked_prefill_size=chunk)
    if draft is not None:
        kw.update(speculative_algorithm="DFLASH", speculative_draft_model_path=draft,
                  speculative_draft_attention_backend="spyre_paged", speculative_num_draft_tokens=block)
    args = cpu.server_args(target, None, **kw)
    cls = ds.SpyreDFlash2Drafter if dflash2 else xs.SpyreXPressDrafter
    original = cls.propose
    state = {"drafts": [], "ref": None, "g": torch.Generator().manual_seed(4)}

    def propose(self, anchors, new_features, embeds=None):
        tokens = original(self, anchors, new_features, embeds)
        state["drafts"].append((state["name"], self.n[0], tokens.reshape(-1).tolist()))
        ref = state["ref"]
        if oracle and ref is not None and not tree:
            n = self.n[0]
            k = int(torch.randint(0, tokens.shape[-1] + 1, (1,), generator=state["g"]))
            for j in range(min(k, tokens.shape[-1])):
                if n + 1 + j < len(ref):
                    tokens[0, j] = ref[n + 1 + j]
        return tokens

    outs, cached = {}, {}
    cpu.load_plugins()
    env = {"SPYRE_DFLASH_TREE": str(tree)} if tree else {}
    with patch.dict(os.environ, env), cpu.host_spyre_kernels(), patch.object(cls, "propose", propose):
        sched = cpu.build_scheduler(args)
        worker = getattr(sched, "draft_worker", None)
        items = workload()
        i = 0
        while i < len(items):
            name, prompt = items[i]
            state["name"] = name
            state["ref"] = None if refs is None else prompt + refs[name]
            info = {}
            outs[name] = cpu.generate(sched, prompt, NEW, rid=f"{name}-{i}", info=info)
            cached[name] = info["cached_tokens"]
            if i == len(items) - 1 and name != "q0-turn2":
                items = workload(outs["q0"])
            i += 1
    return outs, cached, state["drafts"], worker


@pytest.fixture(scope="module")
def reference(models):
    target = models[0]
    outs, cached, _, _ = _run(target, None, radix=False)
    assert all(v == 0 for v in cached.values())
    return outs


def test_spec_free_radix_on_equals_off(models, reference):
    target = models[0]
    outs, cached, _, _ = _run(target, None, radix=True)
    assert outs == reference
    assert cached["q1"] >= 128 and cached["q0-again"] >= 128 and cached["q0-turn2"] >= 192, cached


@pytest.mark.parametrize("oracle,chunk", [(False, 256), (True, 256), (True, 64)])
def test_dflash_xpress_radix_is_lossless(models, reference, oracle, chunk):
    """chunk 64: chunked prefill continues after the cached prefix (several extends of one request)."""
    target, draft, _ = models
    off, cached_off, drafts_off, _ = _run(target, draft, radix=False, oracle=oracle, refs=reference, chunk=chunk)
    on, cached_on, drafts_on, worker = _run(target, draft, radix=True, oracle=oracle, refs=reference, chunk=chunk)
    assert off == reference, "radix OFF DFLASH/XPress differs from spec-free"
    assert on == reference, "radix ON DFLASH/XPress differs from spec-free"
    assert all(v == 0 for v in cached_off.values())
    assert cached_on["q0"] == 0 and cached_on["q1"] >= 128 and cached_on["q0-again"] >= 128, cached_on
    assert cached_on["q0-turn2"] >= 192, cached_on
    assert type(worker).__name__ == "SpyreDFlashWorker" and worker.xpress and worker.radix
    assert worker.radix_hit_rows == sum(cached_on.values())
    # the drafter's rebuilt context drafts what the radix-OFF prefill's context drafts, round for round
    assert len(drafts_on) == len(drafts_off)
    assert drafts_on == drafts_off
    print(f"XPRESS radix oracle={oracle} chunk={chunk}: cached {cached_on}, rounds {len(drafts_on)}, "
          f"hit rows {worker.radix_hit_rows}")


@pytest.mark.parametrize("tree", [0, 16])
def test_dflash2_radix_is_lossless(models, reference, tree):
    """The DFlash2 selector drafter on the dense target: block-8 chain, and the 16-node tree verify (accepted-path
    KV moves into this request's fresh slots after the cached prefix)."""
    target, _, draft = models
    off, cached_off, drafts_off, _ = _run(target, draft, radix=False, dflash2=True, tree=tree)
    on, cached_on, drafts_on, worker = _run(target, draft, radix=True, dflash2=True, tree=tree)
    assert off == reference and on == reference
    assert cached_on["q1"] >= 128 and cached_on["q0-turn2"] >= 192, cached_on
    assert worker.radix_hit_rows == sum(cached_on.values())
    assert drafts_on == drafts_off
    print(f"DFLASH2 radix tree={tree}: cached {cached_on}, rounds {len(drafts_on)}")


def test_tap_store_refuses_stale_slots():
    from sglang_spyre_backend.dflash_worker import TapStore

    st = TapStore()
    rows = torch.randn(6, 8)
    st.put(torch.tensor([10, 11, 12, 3, 4, 5]), rows, 0)
    assert torch.equal(st.get(torch.tensor([10, 11, 12]), 0), rows[:3])
    st.put(torch.tensor([11]), rows[:1], 40)  # slot 11 reused by another request at position 40
    with pytest.raises(RuntimeError, match="without this request's taps"):
        st.get(torch.tensor([10, 11, 12]), 0)
    with pytest.raises(RuntimeError):
        st.get(torch.tensor([2000]), 0)
