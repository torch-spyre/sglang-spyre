"""Card-free: ``SPYRE_FP8=1`` through a real in-process sglang scheduler (host pages, ``eagle_harness_cpu``).

The tiny Qwen3.5 target (GDN + gated full attention) gets the fp8 linears (``custom_ops.fp8_linear``) on every
target linear and the fp8 LM head (host emulation of the card form), both through the plain SGLang head and
through ``DeviceLMHead``. Checked:

1. every target linear and the head converted (no fp16 target weight left; the head's source weight dropped);
2. the fp8 greedy text is reported against fp16 (lossy: not gated here);
3. EAGLE-4 static on the fp8 target is lossless against the fp8 target's own spec-free greedy run (the
   Phase-2 rule: EAGLE-4 stays exact relative to its own target). Per-token activation scales make every row
   independent of the others, so verify (16 rows) and decode (1 row padded to 8) quantize a row identically.

Card safety: eagle_harness_cpu blocks ``torch_spyre._C.start_runtime``; nothing asks for ``device="spyre"``.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import eagle_harness_cpu as cpu  # noqa: E402  (sglang first, card guard)

from contextlib import contextmanager  # noqa: E402
from unittest.mock import patch  # noqa: E402

import pytest  # noqa: E402
import torch  # noqa: E402

from sglang_spyre_backend.custom_ops import fp8_linear as f8  # noqa: E402
from sglang_spyre_backend.custom_ops import weight_placement as wp  # noqa: E402

HOST = torch.device("cpu")


@contextmanager
def host_fp8(fp8: bool, device_head: bool):
    """After each scheduler builds, the target's linears and LM head take the Spyre methods on the host:
    fp8 (``maybe_install`` / ``SpyreLMHead(fp8=True)``) or the fp16 ``SpyreLMHead``."""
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
                if fp8 and f8.maybe_install(name, mod, HOST):
                    converted.append(name)
                elif f8.part_of(name) is not None:
                    fp16_left.append(name)
        head = wp.SpyreLMHead(getattr(model.lm_head, "quant_method", None), fp8=fp8)
        head.process_weights_after_loading(model.lm_head)
        model.lm_head.quant_method = head
        dev = wp.install_device_lm_head(model, device=HOST) if device_head else None
        info.append(dict(model=model, converted=converted, fp16_left=fp16_left, head=dev))
        return sched

    env = {"SPYRE_FP8": "1"} if fp8 else {}
    with (
        patch.dict(os.environ, env),
        patch.object(f8, "FP8_STICK", 16),  # the tiny model's widths; the card needs 128
        patch.object(wp, "_SPYRE", HOST),
        patch.object(wp, "convert", real_convert),
        patch.object(cpu, "build_scheduler", build_scheduler),
    ):
        yield info


@pytest.fixture(scope="module")
def setup(tmp_path_factory):
    root = tmp_path_factory.mktemp("fp8-e2e")
    cpu.load_plugins()
    prompt = torch.randint(3, cpu.VOCAB, (37,), generator=torch.Generator().manual_seed(5)).tolist()
    yield dict(qwen=cpu.write_target(str(root / "qwen")), draft=cpu.write_draft(str(root / "draft")), prompt=prompt)
    cpu.teardown_scheduler()


def _greedy(setup, n, *, fp8, device_head):
    with cpu.host_spyre_kernels(), torch.no_grad(), host_fp8(fp8, device_head) as info:
        sched = cpu.build_scheduler(cpu.server_args(setup["qwen"], None))
        out = cpu.generate(sched, setup["prompt"], n)
    return out, info[0]


@pytest.mark.parametrize("device_head", [False, True])
def test_fp8_target_converts_and_generates(setup, device_head):
    ref, _ = _greedy(setup, 40, fp8=False, device_head=device_head)
    out, info = _greedy(setup, 40, fp8=True, device_head=device_head)
    model = info["model"]
    kinds = {n.rsplit(".", 1)[-1] for n in info["converted"]}
    assert kinds >= {"in_proj_qkvz", "out_proj", "qkv_proj", "o_proj", "gate_up_proj", "down_proj"}, kinds
    assert not info["fp16_left"], info["fp16_left"]
    assert getattr(model.lm_head, "spyre_fp8", False) and model.lm_head.weight.numel() == 0
    assert model.lm_head.padded_weight_t.dtype is f8.FP8
    for name in info["converted"]:
        mod = model.get_submodule(name)
        assert mod.weight.dtype is f8.FP8 and "weight" not in mod._parameters
    if device_head:
        assert info["head"].stats["device_rows"] >= 39, info["head"].stats
    n = 0
    while n < len(ref) and ref[n] == out[n]:
        n += 1
    print(f"\n[fp8 e2e device_head={device_head}] fp8 vs fp16 greedy agreed prefix {n}/{len(ref)}")
    assert len(out) == 40 and all(0 <= t < cpu.VOCAB for t in out)


def test_eagle_static_lossless_on_the_fp8_target(setup):
    ref, _ = _greedy(setup, 120, fp8=True, device_head=True)
    full = setup["prompt"] + ref
    with (
        cpu.host_spyre_kernels(),
        torch.no_grad(),
        host_fp8(True, True) as info,
        cpu.oracle_draft(full, lambda _r: 0.9),
        cpu.kv_move_spy() as moved,
    ):
        sched = cpu.build_scheduler(cpu.server_args(setup["qwen"], setup["draft"], harness_config={"mode": "static"}))
        out = cpu.generate(sched, setup["prompt"], 64)
    assert info[0]["converted"]
    assert len(out) >= 64 and out == ref[: len(out)]
    assert moved[0] > 0
