# DFlash2: the replicated drafter's block graph fences the card

- **Status:** open. Not caused by the SGLang 1.0.0 port: origin/main's code fences the same way.
- **Found:** 2026-12-16, x86 dev pod `ritik-spyre-tp`, PR #9 validation (DFlash2 TP4 chain leg)
- **Affects:** DFlash2 with the drafter replicated on each card, i.e. `SPYRE_DFLASH=1` without
  `SPYRE_DFLASH_TP_MLP=1`. This includes TP1 and the `tests/run_dflash_tp4.sh` defaults.
  Not tested: the documented recipe with `SPYRE_DFLASH_TP_MLP=1`, whose block graphs go through
  `spyre_selftest.compile_verified`, and the XPress drafter, which passes TP1.

## Symptom

The first draft round after prefill kills every process that runs the drafter:

```
RAS::PCI::BusFence  code 0xa35e  "PCIe bus master fence"  action reset, threshold 20 / 1440 min -> deconfigure
terminate called after throwing an instance of 'std::runtime_error'
```

The card recovers on its own. After the fence, the matmul check and every TP4 collective test in
torch-spyre pass on all 4 cards: `all_reduce` compiled and eager, `all_gather` compiled and eager,
and `broadcast`.

## Where

Instrumented runs drain the card queue after every drafter op. Everything up to the block graph
drains:
- target prefill;
- `reset`;
- the five `append` layer graphs (two 64-row chunks);
- `forward_block`'s `_write` and its input H2Ds.

The fence comes from the first execution of `SpyreDFlash2Drafter._fn("block", 0)`, the compiled
layer-0 block graph (`_Body.layer`). It holds:
- the grouped convolutions (`conv_taps` 2, `conv_group` 16);
- four `index_copy_` into the position-first K/V cache (`_cache_position_first`, 2112 + 64 rows):
  the context rows at `c_idx`, and the block rows at `block_index` 2112..2119;
- GQA `scaled_dot_product_attention` over the whole cache, with an additive mask (window 2048);
- the MLP.

The graph is built with a plain `torch.compile` (no self-test) because `_host_weights` is `None` when
TP_MLP and fp8 are off.

| run | cards | code | result |
|---|---|---|---|
| step-4 chain, Qwen3.8-27B TP4, `--draft-tokens 8` | 4 | this branch | fence on all ranks in the first `forward_block` |
| same, a drain after every op | 4 | this branch | last drained op: `fb h2d`; fence after `fb L0` |
| single card, no target, random weights at the real config | 1 | this branch | host run OK; card append OK; fence at block layer 0 |
| same single-card script | 1 | origin/main 55c4138 | fence in `forward_block` after append drained |

`dflash_spyre.py`, `ops/layout.py` and `custom_ops/utils.py` are byte-identical between this branch and
origin/main.

## Environment

torch-spyre 76623811 (0.6.0.dev917), RPM bundle `main_snap_2026_12_12_13` (ibm-senlib-core
2.0.0_rc.5 main.78), torch 2.14.1, SGLang 1.0.0, Spyre PFs on `p1-worker-78`.

The documented DFlash2 results (`docs/speculative-decoding.md`) were measured on torch-spyre 57f6bd95
with `main_snap_2026_12_03_01`, and only with `SPYRE_DFLASH_TP_MLP=1`. Neither the old stack nor the
replicated drafter on the old stack was re-run here, so whether the replicated block graph ever ran on
a card is unknown.

## Reproduce (one card; expect one fence on that card)

```python
import sglang.srt.utils.common  # noqa: F401  (SGLang first)
import json, torch, torch_spyre  # noqa: F401
from sglang_spyre_backend import dflash_spyre as ds

DRF = ".../models--z-lab--Qwen3.8-27B-DFlash2/snapshots/50307d4c4cde6860d4eee73e2547cd786fe8e8a4"
cfg = ds.DFlash2Config.from_hf(json.load(open(f"{DRF}/config.json")))
w = ds.random_weights(cfg, seed=0)
g = torch.Generator().manual_seed(1)
H, V = cfg.hidden, 256
head_t = (torch.randn(H, V, generator=g) * 0.02).half()
d = ds.SpyreDFlash2Drafter(cfg, w, embed=None, lm_head=None, head_t=head_t.to("spyre"), device=torch.device("spyre", 0),
                           dtype=torch.float16, compile=True, block=8, vocab_valid=V)
d.reset(1, 2048)                                                    # capacity 2112
d.append([torch.randn(68, cfg.taps * H, generator=g)])              # drains fine
h = d.forward_block([11], [torch.randn(1, cfg.taps * H, generator=g)],
                    embeds=torch.randn(8, H, generator=g))
h.to("cpu")                                                         # 0xa35e here
```

Run it through `tests/pinguard.sh <card>` with `TORCH_DEVICE_BACKEND_AUTOLOAD=0 RANK=0 WORLD_SIZE=1
LOCAL_RANK=0 LOCAL_WORLD_SIZE=1` and `source ~/spyre-libs/env.sh`. The same script with `device="cpu"`
(`lm_head` set, `head_t=None`) runs clean.

## Next steps

1. Bisect `_Body.layer` on one card, stopping at the first fence (each step costs one):
   - convolution only;
   - `index_copy_` of the block rows at 2112..2119 only;
   - SDPA over the position-first cache only.
2. Run the documented recipe (`SPYRE_DFLASH_TP_MLP=1 SPYRE_DFLASH_TP_MLP_COMM=ar`) on this stack.
3. If the first step isolates one op, file it against torch-spyre with that op's graph and the
   inductor output code.
