"""Card-free e2e of SPYRE_GDN_DEVICE=1 at real Qwen3.8-27B GDN shapes.

The SGLang path of the TP4 run, minus the card: a real-config
``Qwen3_5GatedDeltaNet`` per TP4 rank (real layer weights when the checkpoint
is present), fp16 like serving, the Spyre linear methods of
``move_model_to_spyre`` (``SpyrePaddedRowsLinearMethod`` on the merged-column
``in_proj_qkvz`` / ``in_proj_ba``, ``SpyreUnquantizedLinearMethod`` on
``out_proj``) installed on CPU after ``post_load`` (as in serving), a real
``HybridReqToTokenPool``. Host prefill, then bs=1 decodes on the device path
(``DeviceGDNStates`` on CPU), a second request reusing the slot: every output
must equal host mode. Also records what the opaque op receives at decode.
"""

import sglang.srt.utils.common  # noqa: F401  isort: skip

import glob
import os

import pytest
import torch

import test_qwen3_5_sglang as T  # noqa: E402  (blocks torch_spyre start_runtime)
from sglang.srt.configs.qwen3_5 import Qwen3_5TextConfig as SglCfg  # noqa: E402
from sglang.srt.model_executor.forward_batch_info import ForwardMode  # noqa: E402

from sglang_spyre_backend import gdn_backend, qwen3_5  # noqa: E402
from sglang_spyre_backend.custom_ops.linear import (  # noqa: E402
    SpyrePaddedRowsLinearMethod,
    SpyreUnquantizedLinearMethod,
)

SNAP = glob.glob("/home/galbloch/hub/models--Qwen--Qwen3.8-27B/snapshots/*/")
ACTS = os.path.join(os.path.dirname(__file__), "..", "study", "acts.pt")
LAYER = 0
H, HK, HV, D = 5120, 16, 48, 128


@pytest.fixture(scope="module", autouse=True)
def _installed():
    qwen3_5.install()
    yield


def _real_cfg():
    kw = T._cfg_kwargs()
    kw.update(hidden_size=H, linear_num_key_heads=HK, linear_num_value_heads=HV,
              linear_key_head_dim=D, linear_value_head_dim=D, num_attention_heads=24,
              num_key_value_heads=4, head_dim=256)
    cfg = SglCfg(**kw, partial_rotary_factor=0.25, rope_parameters=dict(T.ROPE),
                 torch_dtype=torch.float16)
    cfg.model_type = "qwen3_5_text"
    return cfg


def _weights():
    names = ["in_proj_qkv.weight", "in_proj_z.weight", "in_proj_b.weight", "in_proj_a.weight",
             "conv1d.weight", "A_log", "dt_bias", "norm.weight", "out_proj.weight"]
    if SNAP:
        import json

        from safetensors import safe_open

        idx = json.load(open(SNAP[0] + "model.safetensors.index.json"))["weight_map"]
        out = {}
        for n in names:
            key = f"model.language_model.layers.{LAYER}.linear_attn.{n}"
            with safe_open(SNAP[0] + idx[key], framework="pt") as f:
                out[n] = f.get_tensor(key).float()
        return out, True
    g = torch.Generator().manual_seed(0)
    shapes = {"in_proj_qkv.weight": (2 * HK * D + HV * D, H), "in_proj_z.weight": (HV * D, H),
              "in_proj_b.weight": (HV, H), "in_proj_a.weight": (HV, H),
              "conv1d.weight": (2 * HK * D + HV * D, 1, 4), "A_log": (HV,), "dt_bias": (HV,),
              "norm.weight": (D,), "out_proj.weight": (H, HV * D)}
    return {n: torch.randn(s, generator=g) * 0.02 for n, s in shapes.items()}, False


def _hidden(n):
    if os.path.exists(ACTS):
        return torch.load(ACTS)["acts"][LAYER][:n].float()
    return torch.randn(n, H, generator=torch.Generator().manual_seed(1))


def _build(tp, rank, sd):
    from sglang.srt.models.qwen3_5 import Qwen3_5GatedDeltaNet

    cfg = _real_cfg()
    with T._host_device_module():
        m = Qwen3_5GatedDeltaNet(cfg, layer_id=0).half().eval()
    qkvz = m.in_proj_qkvz.weight
    qkvz.weight_loader(qkvz, sd["in_proj_qkv.weight"].half(), (0, 1, 2))
    qkvz.weight_loader(qkvz, sd["in_proj_z.weight"].half(), 3)
    ba = m.in_proj_ba.weight
    ba.weight_loader(ba, sd["in_proj_b.weight"].half(), 0)
    ba.weight_loader(ba, sd["in_proj_a.weight"].half(), 1)
    m.conv1d.weight.weight_loader(m.conv1d.weight, sd["conv1d.weight"].half())
    m.A_log.weight_loader(m.A_log, sd["A_log"])
    m.dt_bias.weight_loader(m.dt_bias, sd["dt_bias"])
    m.norm.weight.data.copy_(sd["norm.weight"])
    m.out_proj.weight.weight_loader(m.out_proj.weight, sd["out_proj.weight"].half())
    qwen3_5.prepare_gdn_layer(m)  # post_load (pads in_proj_ba in device mode)
    # move_model_to_spyre's methods, on CPU, after post_load (serving order)
    for lin, method in ((m.in_proj_qkvz, SpyrePaddedRowsLinearMethod()),
                        (m.in_proj_ba, SpyrePaddedRowsLinearMethod()),
                        (m.out_proj, SpyreUnquantizedLinearMethod())):
        method.process_weights_after_loading(lin)
        lin.quant_method = method
    pool = T._make_pool(cfg, size=2)
    return cfg, m, pool


def _run(m, backend, pool, hs, prefill, steps):
    outs = []
    with torch.no_grad():
        for req, h in enumerate(hs):  # request 1 reuses request 0's slot (freed, re-prefilled)
            fb = T._batch(ForwardMode.EXTEND, [0], lens=[prefill], prefix=[0])
            backend.init_forward_metadata(fb)
            outs.append(m(h[:prefill].half(), fb))
            for t in range(prefill, prefill + steps):
                fb = T._batch(ForwardMode.DECODE, [0])
                backend.init_forward_metadata(fb)
                outs.append(m(h[t : t + 1].half(), fb))
    return torch.cat(outs).float()


@pytest.mark.parametrize("rank", [0, 1, 2, 3])
def test_device_mode_e2e_real_shapes(rank, monkeypatch):
    sd, real = _weights()
    prefill, steps = 37, 12
    h = _hidden(2 * (prefill + steps))
    hs = [h[: prefill + steps], h[prefill + steps :]]
    seen = []
    orig = gdn_backend.SpyreGDNAttnBackend.run_gdn_device

    def spy(self, p, dp, qkvz, ba):
        base = qkvz._base if qkvz._base is not None else qkvz
        seen.append((tuple(qkvz.shape), tuple(base.shape), qkvz.untyped_storage().nbytes()
                     // qkvz.element_size() // qkvz.shape[-1]))
        return orig(self, p, dp, qkvz, ba)

    monkeypatch.setattr(gdn_backend.SpyreGDNAttnBackend, "run_gdn_device", spy)
    res = {}
    for mode in ("0", "1"):
        monkeypatch.setenv("SPYRE_GDN_DEVICE", mode)
        with T.sglang_rank(4, rank) as server:
            cfg, m, pool = _build(4, rank, sd)
            assert getattr(m, "_spyre_ba_padded", False) == (mode == "1")
            backend = T._make_backend(pool, server)
            res[mode] = _run(m, backend, pool, hs, prefill, steps)
            if mode == "1":
                assert backend.dev_states is not None and backend.dev_states.uploads == 2
    y0, y1 = res["0"], res["1"]
    rel = ((y1 - y0).norm() / y0.norm()).item()
    print(f"\n[rank {rank} real={real}] device-mode vs host-mode layer output rel {rel:.2e}; "
          f"op inputs at decode (shape, base shape, storage rows): {sorted(set(seen))}")
    assert rel < 3e-3
    # Root cause of the TP4 e2e garbage: without the fix, decode handed the op
    # a (1, 4096) VIEW of the merged projection's (8, 4096) padded output
    # (SpyrePaddedRowsLinearMethod). Device mode now pads the block itself, so
    # the device path only ever gets whole [8, W] tensors.
    decode_inputs = [s for s in seen if s[0][0] <= 8]
    assert decode_inputs and all(s == ((8, 4096), (8, 4096), 8) for s in decode_inputs)
