# Speculative decoding on Spyre

Three speculative-decoding paths run on Spyre through SGLang's own speculative-decoding flags. All three are
greedy and lossless: the target verifies every drafted token, and the served output is the spec-free greedy output.

| path | target | draft | flags | launcher | test (card-free) |
|---|---|---|---|---|---|
| DFlash/XPress (spyre-inference port) | Qwen/Qwen3-8B, TP 1 or 4 | UIUC-SSAIL/Qwen3-8B-XPress-b16 | `--speculative-algorithm DFLASH --speculative-draft-model-path <XPress> --speculative-num-draft-tokens 16` | `tests/run_xpress.sh` | `tests/test_xpress_spyre.py`, `tests/test_xpress_worker_e2e.py` |
| DFlash2 (+ STF tree verify) | Qwen/Qwen3.8-27B, TP 4 | z-lab/Qwen3.8-27B-DFlash2 | `--speculative-algorithm DFLASH --speculative-num-draft-tokens 16`, tree/GDN flags in the launcher | `tests/run_dflash_tp4.sh` | `tests/test_dflash_worker_e2e.py` |
| EAGLE-4 harness | Qwen/Qwen3.8-27B, TP 4 | EAGLE-Corp/Qwen3.8-27B-EAGLE4 | `--speculative-algorithm EAGLE_HARNESS` (eagle-harness 0.1.5 plugin, eagle-venv) | `tests/run_eagle4_tp4.sh` | `tests/test_eagle_harness_e2e.py` |

Measured results (each re-measured once on the finish/spec tree, pod pf2) are in the table at the end.

## DFlash/XPress: Qwen3-8B (port of spyre-inference's XPress recipe)

spyre-inference's recipe (`docs/user_guide/speculative_decoding.md`) serves Qwen3-8B @b968826 with the XPress draft
UIUC-SSAIL/Qwen3-8B-XPress-b16 @f098ab5: `num_speculative_tokens 15`, `xpress_topc 128`, fp16, prefix caching off.
In SGLang terms:

```bash
python -m sglang.launch_server --model-path Qwen/Qwen3-8B --revision b968826d9c46dd6066d109eabc6255188de91218 \
  --device cpu --attention-backend spyre_paged --dtype float16 --context-length 512 --disable-radix-cache \
  --disable-decode-cuda-graph --disable-prefill-cuda-graph --disable-overlap-schedule --tp-size 1 \
  --speculative-algorithm DFLASH --speculative-draft-model-path UIUC-SSAIL/Qwen3-8B-XPress-b16 \
  --speculative-draft-model-revision f098ab5bbe4fce37c4a1093266bcd8ad15df5cb5 --speculative-num-draft-tokens 16
```

with `SPYRE_DEVICE_LM_HEAD=1` (the draft's base logits come from the target's LM head on the card, as upstream's
`compute_device_logits`). `--speculative-num-draft-tokens 16` is the verify block: the anchor plus spyre-inference's
15 speculative tokens. `xpress_topc` has no SGLang flag: `SPYRE_XPRESS_TOPC` (default 128, the recipe's) sets it;
the checkpoint sets the pass count (6). The checks of spyre-inference's `validate_dflash_config` /
`validate_dflash_weights` run when the worker loads the draft.

What runs where (`sglang_spyre_backend/xpress_spyre.py`, `dflash_worker.py`):

- Target verify, greedy accept and commit: SGLang's own `DFlashWorkerV2` (unchanged), on the Spyre paged attention
  backend (TARGET_VERIFY over the 16-row block).
- Draft backbone (fc over the 5 target taps, hidden_norm, context K/V with k_norm + RoPE, non-causal block attention,
  final norm): on the card, one compiled graph per draft layer, a dense per-layer draft K/V cache written inside the
  layer graphs (sglang-spyre's DFlash backbone; the math is vLLM's `DFlashQwen3Model`).
- XPress refiner: spyre-inference's `xpress_head.py` step helpers verbatim (`project_hidden_cache`,
  `prepare_feedback`, `refine_feedback`, `select_feedback`), each compiled and self-tested on the card; the
  vocabulary argmax and the top-128 shortlist on the host after one D2H of the base logits, as upstream's
  `propose_block`.

Every card run goes through `tests/pinguard.sh` (pins SPYRE_DEVICES, AIU_WORLD_SIZE = card count, its own
spyre-comms session dir; refuses unless the locked cards' sysfs `enable` reads 0). Run the bench (both stacks, same 13 cases: spyre-inference's 4 XPress quality prompts + HumanEval 0-4 + SPEED-Bench
first turns that fit in 512 tokens; greedy, 128 new tokens, ignore EOS, bs 1):

```bash
tests/run_xpress.sh sgl xpress-tp1 1                     # sglang-spyre, DFLASH + XPress, TP 1 on card 1
NOSPEC=1 LOGPROBS=1 tests/run_xpress.sh sgl nospec-tp1 1   # the spec-free reference with top-2 logprobs
tests/run_xpress.sh si si-xpress-tp1 1                     # spyre-inference (vllm.LLM, the recipe verbatim)
NOSPEC=1 tests/run_xpress.sh si si-nospec-tp1 1
python tests/xpress_compare.py results/nospec-tp1.json results/xpress-tp1.json   # token-exact + near-tie report
```

### Radix (prefix cache) ON with DFLASH / XPress

Drop `--disable-radix-cache` to serve DFLASH (XPress or DFlash2 drafts) with SGLang's prefix cache. A prefix hit reuses
the target's cached KV pages (page-granular, 128 tokens) and the drafter's context for the cached prefix:

- Upstream SGLang's `DFlashWorkerV2` keeps the draft KV in a pool that aliases the target's KV slot space, so a hit
  reuses it directly. The Spyre drafter keeps a dense per-request context cache instead, so the worker keeps the DFlash
  target taps of every KV slot a request wrote in a host store keyed by that slot (`dflash_worker.TapStore`). The store
  is filled from the prefill rows and the committed verify rows (chain and tree).
- On a hit, the worker rebuilds the drafter from row 0: the cached prefix's taps from the store, then the extend's
  taps, through the same append graphs a radix-OFF prefill uses. A context row depends only on its token's taps and
  position, so the rebuilt context is the one a full prefill writes, and the drafts (and the acceptance length) do not
  change. If a slot was written at another position, or never written, the worker raises an error instead of drafting
  from a wrong context.
- Host memory: one row of taps per KV slot (Qwen3-8B: 5 x 4096 fp16 = 40 KiB per token), bounded by
  `--max-total-tokens`. With the radix cache off, nothing is stored and the code path does not change.
- bs 1 chain and tree workers only. `SPYRE_STF_RESIDENT` and `SPYRE_DFLASH_FOREST` refuse to run with the radix cache.
  spyre-inference refuses prefix caching for DFlash/XPress (`validate_dflash_config`).

Card-free test: `tests/test_dflash_radix_e2e.py`. Card bench (shared system prompt + questions + repeats):
`tests/run_radix_spec.sh <tag> <card> [--radix] [--no-spec] [--logprobs]` (`tests/radix_spec_bench.py`,
`tests/data/radix_spec_cases.json`).

## DFlash2 / STF: Qwen3.8-27B TP 4

`tests/run_dflash_tp4.sh` (SPYRE_DFLASH worker with sglang-spyre's DFlash2 drafter, the device-adaptive tree verify
and the GDN delta form). Recommended config on torch-spyre 57f6bd95 (RPM bundle main_snap_2026_12_03_01), the STF
planner pick Q01 with the per-round commit (FOLD=0): split3 tree16 + TP_MLP drafter + fp8 drafter (mlp, fc):

```bash
TREE=16 DELTA=1 FOLD=0 SPYRE_GDN_TREE_DELTA_SPLIT3=1 SPYRE_GDN_DROP_STALE_DEFERRED=1 \
SPYRE_DFLASH_TP_MLP=1 SPYRE_DFLASH_TP_MLP_COMM=ar SPYRE_DFLASH_FP8=1 SPYRE_DFLASH_FP8_PARTS=mlp,fc \
KEPT=/nonexistent CASES=10 WARMUPS=2 BENCH=realistic tests/pinguard.sh 0,1,2,3 bash tests/run_dflash_tp4.sh
```

Plain DFlash2 (the upstream recipe from the model card: block size 8 = 7 draft tokens per step, chain verify, no
tree or delta GDN, the published drafter weights) is the same runner with `TREE`, `DELTA`, `FOLD` and the fp8 drafter
unset (`--draft-tokens 8`); the TP_MLP drafter is kept, because it is parallelization only:

```bash
SPYRE_DFLASH_TP_MLP=1 SPYRE_DFLASH_TP_MLP_COMM=ar KEPT=/nonexistent CASES=10 WARMUPS=2 BENCH=realistic \
tests/pinguard.sh 0,1,2,3 bash tests/run_dflash_tp4.sh
```

Canonical commit inputs (`SPYRE_GDN_DELTA_CANON_COMMIT`, default `1` = auto; `0` opts out, `all` copies every
input). On 57f6bd95 the depth-8 delta commit (`delta:c1x16d8sV3`, FOLD=0) lowers wrong when it reads the verify
graph's outputs directly: the k scratch (`k_hi`, `k_lo`) arrives with element
arrangement `FP32_TO_DL16` (the in-graph fp32 -> hi/lo split), while every other input has the upload layout. In
auto mode the commit inputs whose device layout differs from a fresh upload's are copied into
upload-layout tensors first. The copy is exact: 2 eager copies per layer commit, and nothing is copied when the
layouts already agree. The graphs get their own tags, e.g. `c1x16d8sV3C`. With `=0` the serving self-test FAILs on
57f6bd95 (rel 0.48-0.74).

Other switches:
- `SPYRE_GDN_DELTA_LAYOUT_LOG=1` prints the layouts (`GDN_DELTA_COMMIT_LAYOUTS`).
- `SPYRE_GDN_DELTA_COMMIT_CHUNK=4` is an alternative form: it commits the accepted path as depth-4 chunk launches
  (`tree_delta_commit_chunk_graph`). It needs the canonical inputs.
- `tests/spyre_gdn_tree_delta_probe.py --part dcommit_serving` replays serving's dataflow (card verify -> commit) on
  one card. Its raw-layout arm (`=0`) needs `--allow-known-wrong`.

Results: Qwen3.8-27B TP4, stock torch-spyre 57f6bd95, pre-warmed (WARMUPS=2), bs 1, greedy, 128 new tokens. STF and
DFlash2 ran on pod pf2 (2026-12-14/15); EAGLE-4 and spec-free ran on pf3 (same image, RPMs and venv, other cards).
Every run had its graph self-tests PASS and 0 ERRR. The lossless gate is `gate.py` (fp16 4-ULP near-tie rule) against the spec-free run.
MMLU has text-only references, so it is checked by prefix and answer letter.

| workload | STF Q01 (recommended) | plain DFlash2 (upstream recipe) | EAGLE-4 it02-rcanon | spec-free |
|---|---|---|---|---|
| BENCH=realistic (5 HumanEval + 5 SPEED-Bench, EOS stop) | **14.28** tok/s, accept 5.49, gate PASS 10/10 | 13.40, accept 4.56, gate PASS 10/10 | 8.63, accept 5.17, gate PASS 10/10 | 7.02 |
| legacy MMLU (5 items, ignore EOS) | **10.38**, accept 3.24, answers 5/5, prefix-exact 4/5 (1 diverges after the answer) | 9.85, accept 2.65, answers 5/5, prefix-exact 4/5 (same post-answer divergence) | 10.05, accept 3.06, prefix-exact 5/5 | - |

On realistic, STF is 2.03x spec-free and 1.65x EAGLE-4, but only 1.07x plain DFlash2. The width-16 tree with the
delta GDN verify accepts more per round (5.49 vs 4.56 tokens). On the card, though, its round costs about the same as the width-8 chain's (median 279 ms = draft 31 + verify 162 +
commit 85, against 263 ms = draft 31 + verify 219 + 12), so most of the speedup over EAGLE-4 comes from the DFlash2
drafter itself. On MMLU, STF is 1.05x DFlash2. STF runs the fp8 drafter (mlp, fc) and plain DFlash2 runs the
published weights. With the fp8 drafter off as well, STF realistic is 14.09 tok/s (accept 5.45, gate PASS 10/10; round
284 ms = draft 36 + verify 163 + commit 82), i.e. 1.05x plain DFlash2 like for like. The fp8 drafter adds ~1.4%.
With `SPYRE_GDN_DELTA_CANON_COMMIT` unset (the default), STF realistic measured 14.02 with identical
rounds and accepts (run-to-run noise). The deferred fold (FOLD=1) needs canonical inputs for the folded commit too
(not on this branch). With them it is lossless on 57f6bd95 but slower (12.72 realistic), so FOLD=0 is recommended
there. The historical 15.51 was FOLD=1 on the older cab4721 stack.

## EAGLE-4 harness: Qwen3.8-27B TP 4

`tests/run_eagle4_tp4.sh` (eagle-venv: the eagle-hq SGLang fork with the eagle-harness plugin; the Spyre forms of its
kernels are in `sglang_spyre_backend/eagle_harness_port.py`).

## Results (finish/spec, pod pf2, 2026-12-13)

Qwen3-8B, 13 cases, 128 tokens, greedy, bs 1, decode tok/s = (N-1)/(t(N) - t(1)), every case warmed first.
spyre-inference = 3dfe784 (the newest commit that runs on the pods' RPMs), its recipe verbatim.

| stack | TP | spec | decode tok/s | accept len (tok/round) | token-exact vs own spec-free |
|---|---|---|---|---|---|
| spyre-inference | 1 | none | 7.69 | - | - |
| spyre-inference | 1 | XPress (dflash, 15, topc 128) | 27.66 | 3.95 | 5/13 |
| sglang-spyre | 1 | none | 6.80 | - | - |
| sglang-spyre | 1 | DFLASH + XPress | 24.94 (3.67x) | 4.13 | 8/13 |

Losslessness: the sglang-spyre output is token-exact on the CPU (tests/test_xpress_worker_e2e.py, own drafts and an
oracle with accepts 0..15). On the card every divergence is an fp16 near-tie between the 16-row verify and the 1-row
decode (spec-free with top-2 logprobs; spec-free itself is deterministic, 13/13 identical across runs): three 1-ULP gaps
(0.0625 nats) where the spec output is spec-free's 2nd choice, two exact ties. spyre-inference documents the same
limitation for its block verification.

Per round (TP 1): 215 ms, of which the XPress draft (backbone + 6 refine passes + host top-128) is 49 ms.

TP (pod pf3, torch-spyre 57f6bd95, finish/spec-pf3 = finish/perf + finish/spec + the Qwen3 plain decoder, 2026-12-14):

| TP | spec-free tok/s | DFLASH + XPress tok/s | accept len | token-exact vs own spec-free |
|---|---|---|---|---|
| 2 | 14.43 | 39.22 (2.72x) | 4.10 | 6/13 |
| 4 | 20.32 | 47.79 (2.35x) | 4.00 | 8/13 |

The drafter runs replicated on every rank; its base logits come from the target's on-card head with the TP all-gather
inside the head graph. (On pod pf2, with its older RPMs, a TP 4 run hung in comms and 4-card collectives are banned
there.) TP 1 after the Qwen3 plain decoder (pf2): spec-free 7.88, XPress 26.81 tok/s = 0.97x spyre-inference's 27.66.

The DFlash2/STF and EAGLE-4 launchers (`tests/run_dflash_tp4.sh`, `tests/run_eagle4_tp4.sh`) take all four cards: run
them as `tests/pinguard.sh 0,1,2,3 bash tests/run_dflash_tp4.sh` (with the flags above), never unpinned on a shared pod.
Their best known results (STF Q01 15.51 tok/s, EAGLE-4 it02-rcanon 10.65 tok/s, Qwen3.8-27B TP 4 bs 1) were measured
on the pre-integration trees on pod pf; the re-measure on finish/spec is pending a pf2 card health check.
