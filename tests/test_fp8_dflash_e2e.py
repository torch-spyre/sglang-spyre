"""Card-free: the STF stack's target in fp8 (``SPYRE_FP8=1``, default parts: linears only, fp16 LM head) under
``--speculative-algorithm DFLASH`` (``SPYRE_DFLASH=1``, sglang_spyre_backend.dflash_worker), end to end through an
in-process sglang ``Scheduler`` (tests/eagle_harness_cpu.py: tiny random Qwen3.5 target, GDN + gated attention).

The target's linears (GDN in_proj_qkvz / out_proj, attention qkv / o, MLP gate_up / down) take the card form of
``custom_ops.fp8_linear`` (host emulation: fp16 activation scale and codes, exact fp8 products, fp32 sums, the raw
sum rounded to fp16). The LM head stays fp16 (the default ``SPYRE_FP8_PARTS``), so the DFlash2 selector's exact
rescore reads the target's own fp16 head rows. Checks:

1. the default parts convert every target linear and leave the head fp16 (its source weight is kept);
2. DFLASH greedy on the fp8 target equals the fp8 target's own spec-free greedy run token for token, with the
   drafter's own proposals and with an oracle that forces accept lengths 0..7 (the GDN commit, the bonus and the
   tap handoff all run on fp8 linears). Per-token activation scales make every row independent of the others, so
   the 8-row verify block and the decode row (padded to 8) quantize a row identically;
3. the drafter stays fp16 (its graphs are not sglang linears; SPYRE_FP8_DRAFT covers EAGLE-4 drafts only).

Card safety: eagle_harness_cpu blocks ``torch_spyre._C.start_runtime``; nothing asks for ``device="spyre"``.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ["SPYRE_DFLASH"] = "1"
import eagle_harness_cpu as cpu  # noqa: E402  (sglang first, card guard)

import tempfile  # noqa: E402
from contextlib import contextmanager  # noqa: E402
from unittest.mock import patch  # noqa: E402

import pytest  # noqa: E402
import torch  # noqa: E402

from sglang_spyre_backend.custom_ops import fp8_linear as f8  # noqa: E402
from sglang_spyre_backend.custom_ops import weight_placement as wp  # noqa: E402
from test_dflash_worker_e2e import BLOCK, NEW, PROMPT, _args, write_dflash_draft  # noqa: E402

HOST = torch.device("cpu")


@contextmanager
def host_fp8_target():
    """After each scheduler builds, its TARGET's linears take ``maybe_install`` (default parts) and the head
    ``SpyreLMHead(fp8=lm_head_enabled())``, on the host, as ``move_model_to_spyre`` does on the card."""
    from sglang.srt.layers.linear import LinearBase
    from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod

    from sglang_spyre_backend.custom_ops.utils import convert as real_convert

    info = []
    build = cpu.build_scheduler

    def build_scheduler(args):
        sched = build(args)
        model = sched.tp_worker.model_runner.model
        converted, fp16_left = [], []
        for name, mod in model.named_modules():
            if isinstance(mod, LinearBase) and isinstance(getattr(mod, "quant_method", None), UnquantizedLinearMethod):
                if f8.maybe_install(name, mod, HOST):
                    converted.append(name)
                elif f8.part_of(name) is not None:
                    fp16_left.append(name)
        head = wp.SpyreLMHead(getattr(model.lm_head, "quant_method", None), fp8=f8.lm_head_enabled())
        head.process_weights_after_loading(model.lm_head)
        model.lm_head.quant_method = head
        info.append(dict(model=model, sched=sched, converted=converted, fp16_left=fp16_left))
        return sched

    env = {"SPYRE_FP8": "1"}
    with (
        patch.dict(os.environ, env),
        patch.object(f8, "FP8_STICK", 16),  # the tiny model's widths; the card needs 128
        patch.object(wp, "_SPYRE", HOST),
        patch.object(wp, "convert", real_convert),
        patch.object(cpu, "build_scheduler", build_scheduler),
    ):
        os.environ.pop("SPYRE_FP8_PARTS", None)
        yield info


@pytest.fixture(scope="module")
def models():
    root = tempfile.mkdtemp(prefix="fp8-dflash-e2e-")
    cpu.load_plugins()
    return cpu.write_target(os.path.join(root, "target")), write_dflash_draft(os.path.join(root, "draft"))


def _spec_free_fp8(target, n=NEW):
    with cpu.host_spyre_kernels(), torch.no_grad(), host_fp8_target() as info:
        sched = cpu.build_scheduler(cpu.server_args(target, None))
        out = cpu.generate(sched, PROMPT, n)
    return out, info[0]


def _spec_free_fp16(target):
    with cpu.host_spyre_kernels(), torch.no_grad():
        sched = cpu.build_scheduler(cpu.server_args(target, None))
        return cpu.generate(sched, PROMPT, NEW)


def test_default_parts_keep_the_head_fp16(models):
    target, _ = models
    out, info = _spec_free_fp8(target)
    model = info["model"]
    kinds = {n.rsplit(".", 1)[-1] for n in info["converted"]}
    assert kinds >= {"in_proj_qkvz", "out_proj", "qkv_proj", "o_proj", "gate_up_proj", "down_proj"}, kinds
    assert not info["fp16_left"], info["fp16_left"]
    for name in info["converted"]:
        mod = model.get_submodule(name)
        assert mod.weight.dtype is f8.FP8 and "weight" not in mod._parameters
    assert not getattr(model.lm_head, "spyre_fp8", False)
    assert model.lm_head.weight.numel() > 0 and model.lm_head.weight.dtype is not f8.FP8
    ref = _spec_free_fp16(target)
    n = 0
    while n < len(ref) and ref[n] == out[n]:
        n += 1
    print(f"\n[fp8 dflash e2e] fp8-linears vs fp16 spec-free greedy agreed prefix {n}/{len(ref)}")
    assert len(out) == NEW and all(0 <= t < cpu.VOCAB for t in out)


@pytest.mark.parametrize("oracle", [False, True])
def test_dflash_lossless_on_the_fp8_target(models, oracle):
    target, draft = models
    # A spec round may commit past max_new_tokens (as in test_fp8_e2e): compare against a longer spec-free run.
    want, _ = _spec_free_fp8(target, NEW + BLOCK)
    reference = PROMPT + want
    g = torch.Generator().manual_seed(4)
    stats = {"rounds": 0, "accepted": 0}
    from sglang_spyre_backend import dflash_spyre as ds

    original = ds.SpyreDFlash2Drafter.propose

    def propose(self, anchors, new_features, embeds=None):
        tokens = original(self, anchors, new_features, embeds)
        stats["rounds"] += 1
        if oracle:
            n = self.n[0]
            k = int(torch.randint(0, BLOCK, (1,), generator=g))
            for j in range(min(k, BLOCK - 1)):
                if n + 1 + j < len(reference):
                    tokens[0, j] = reference[n + 1 + j]
        return tokens

    with (
        cpu.host_spyre_kernels(),
        torch.no_grad(),
        host_fp8_target() as info,
        patch.object(ds.SpyreDFlash2Drafter, "propose", propose),
    ):
        sched = cpu.build_scheduler(_args(target, draft))
        worker = getattr(sched, "draft_worker", None)
        got = cpu.generate(sched, PROMPT, NEW)
    assert info[0]["converted"] and not info[0]["fp16_left"]
    assert len(got) >= NEW and got == want[: len(got)], f"DFLASH on the fp8 target differs from its spec-free run:\n{got}\n{want}"
    assert stats["rounds"] > 0
    if oracle:
        assert stats["rounds"] < NEW, "the oracle's accepted drafts should shorten the run"
    if worker is not None:
        assert type(worker).__name__ == "SpyreDFlashWorker"
        drafter = getattr(worker, "_drafter", None)
        if drafter is not None:
            fp8_params = [n for n, t in vars(drafter).items() if isinstance(t, torch.Tensor) and t.dtype is f8.FP8]
            assert not fp8_params, fp8_params
