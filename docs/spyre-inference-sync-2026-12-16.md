# spyre-inference sync, 2026-12-16

| | From (main 55c4138) | To |
|---|---|---|
| spyre-inference | `4a7d21d` (pins), `3e880fc` (attention port) | `3d196a50` |
| torch-spyre | `cab4721d`, `57f6bd95` on the new-RPM pods | `76623811` |
| Spyre RPM bundle | `main_snap_2026_11_11_09`, `main_snap_2026_12_03_01` | `main_snap_2026_12_12_13` |
| vLLM (reference leg) | 0.33.0 | 0.34.0 |
| SGLang | 0.5.23 | 1.0.0 |

`spyre-rpms.lock` is copied unchanged from `3d196a50`. The older stack
(`cab4721d`, bundle `main_snap_2026_11_11_09`) stays served through
`attn_select.py`; `compatibility.toml` lists it as `[legacy_rpm_stack]`.

## spyre-inference 3e880fc..dd9d5d1a

| PR | Change | Here |
|---|---|---|
| #1880 | A prefill query too wide to group pages (`num_heads * head_size > 1024`) walks its own page count instead of a multiple of 8 | Ported: `spyre_attention.py` (`_groups_prefill_pages`), `spyre_attn_bucketer.py` (`prefill_granularity`) |
| #1995, #2003 | Pixtral budgets, `vision_embed` in the blocks' layout | Already on main (`vision/pixtral_vision.py`) |
| #1914 | FP8 activations quantized without the scale==0 guard | Not applicable: `custom_ops/fp8_linear.py` is its own opt-in design and floors the scale at `SCALE_EPS` |
| #1963, #1970, #2023 | torch-spyre `af3ec04a` → `8308ccb` → `92954c6d`, bundle `main_snap_2026_12_08_04` | Pins only; no code hunks |
| #1818, #1873, #1941, #2024, #2025 | Make, skills, microbench, CI | Not applicable |

`ops/` is unchanged in this range.

## spyre-inference dd9d5d1a..3d196a50

| PR | Change | Here |
|---|---|---|
| #2049, #2071 | torch-spyre `92954c6d` → `cc7e983e` → `76623811`, bundle `main_snap_2026_12_12_13`; the fp8 KV store compiles without SDSC reuse (torch-spyre#7169) | Pins, and `spyre_attention.py` (`_without_sdsc_reuse`) |
| #2022 | Prefill QK through `spyre.batched_matmul` | `ops/page_attn_prefill.py` |
| #1896 | `SPYRE_ATTN_NUM_SEQS_BUCKETS` removed; setting it only warns | `spyre_attn_bucketer.py`. `envs.py` keeps it for `_attn_legacy/` |
| #1912, #1793 | Gemma-4's RMSNorms in the activation dtype | `device_ops.py`, set per norm in `models.post_load` |
| #2008 | Default `max_num_seqs` 4 → 32 | Not applicable: vLLM engine default; SGLang's `max_running_requests` is the user's |
| #1917, #1891 | vLLM 0.35 prep, MRv2 kernels | Not applicable: vLLM builder, spec-config and model-runner API |
| #1729 | Opt-in parallel warmup precompile | Not applicable: vLLM worker warmup |
| #1422, #2078 | Transformers encoder backend; Model Registry revert | Not applicable: vLLM model registry (#1023 was never ported) |
| #1732, #1964, #2037, #2005, #2090, #1846, #2091, #1611, #1416 | Docs, bench, microbench, tests, CI | Not applicable |

After this range `ops/` differs from `3d196a50` only in import paths,
provenance docstrings and the `layout.py` torch-spyre shim.

## Earlier ports main did not carry

| PR | Change | Where |
|---|---|---|
| #1698 | MKL warmed with a one-element fp32 `cos()` so host vector math is the same in every process | `__init__.py` `activate()` |
| #1915 | GC heap frozen once the model is on Spyre; SGLang freezes it only after CUDA graph capture, which Spyre skips | `custom_ops/__init__.py` (post-load hook) |

Deferred: #1609 (MoE layers prepared on threads during load). Main's expert
staging goes through `dma_moe_expert_weight_to_spyre`, not the chunked copy
#1609 threads over; it affects load time only.

## Fixes

- `SpyreDeviceMixin.synchronize` called `torch.spyre.synchronize`, which is the
  no-op stub `_install_device_module_stubs` installs for SGLang's stream calls.
  It now calls `torch_spyre.streams.synchronize`.

## SGLang 1.0.0

SGLang 1.0.0 pins torch 2.14.1, the same as spyre-inference 3d196a50, so it
moves with this sync (from 0.5.23, rev 168f85b3).

Plain serving:

- `sglang.srt.utils.hf_transformers` moved to `sglang.srt.hf_transformers`.
  The config hook installed in `activate()` and the import in `models.py`
  follow it. Under the old name the hook never fired, which silently dropped
  the Gemma-4 head_dim repair and the text-only overrides.
- `SGLANG_EXACT_CHUNK_FILL` is gone. `_install_exact_chunk_fill` returns
  `True`, still gated by `SGLANG_SPYRE_EXACT_CHUNK_FILL`. Otherwise every
  prefill would fail with an AttributeError.
- `enable_dp_attention` was replaced by `attn_dp_size`, and the TP>1 check
  now rejects `attn_dp_size > 1`.
- `_patch_flash_attn_availability` was removed from SGLang, so
  `_flash_attn_probe_compat` is gone.

`sglang_oot_patches/apply.py`:

- The `support_triton` and Gemma-4 allowlist patches are dropped.
  `support_triton` follows the platform capability (off on Spyre), and Gemma-4
  accepts the out-of-tree platform's default backend, `spyre_paged`.
- The image-processor and Transformers-factory patches keep their anchors.

Tests:

- `test_tp.py` uses `attn_dp_size`.
- The CPU-pinning helpers moved from `utils.common` to `utils.device`.
- `get_processor` moved to `hf_transformers.processor`.
- The vision scripts' in-process Gemma-4 allowlist patch is removed.

### Speculative decoding

The DFlash workers are re-ported against 1.0.0's `dflash_worker_v2.py`:

- `dflash_worker.py`, `stf_e3_worker.py`: the KV plan goes through
  `runner_ids.plan(...)`, and `DFlashVerifyInput` takes its `IterationIds`.
  `_Sampler` carries `max_bs`.
- `dflash_forest.py`: `_accept_block` returns 1.0.0's 6-tuple; the draft
  runner exposes `runner_ids`.
- `gdn_backend.py`: Mamba state is read through `mamba_pool` / `mamba_map`.
- `gdn_tree_delta.reset()`: the delta-tree runner is a process singleton,
  and a scheduler torn down with an accepted but uncommitted verify handed
  that state to the next one (`test_dflash_cand_e2e[sync]` diverged at token 1
  after `[fp8]`). The in-process test harness calls it on teardown.
- Tests: the Qwen3.5 router mocks use `runner_ids`; `test_dflash_spyre.py`
  follows 1.0.0's moved `compute_dflash_correct_drafts_and_bonus` and
  `_flashinfer_top_k`.

EAGLE-4 needs no SGLang-side change, but is not run: `eagle-harness` 0.1.5
targets the eagle-hq SGLang fork and refuses to register on stock 1.0.0.
`test_eagle_harness_e2e.py` now skips when the package is unusable.

## Validation

x86 dev pod `ritik-spyre-tp`, 2026-12-16, on the target stack (torch-spyre
`76623811`, bundle `main_snap_2026_12_12_13`). Environment: `uv sync --frozen --group dev`, then
`python -m sglang_oot_patches.apply` (all patches `[ok]`), SGLang 1.0.0, torch 2.14.1+cpu.

`uv.lock` takes `torchcodec` from the pytorch-cpu index. SGLang 1.0.0 imports it at startup
(`utils/video_decoder.py`), and the PyPI wheel is a CUDA build that fails to load without
`libnvrtc.so.13`. pytest moves to a `dev` dependency group.

| Check | Result |
|---|---|
| `pytest -q tests/ --ignore=tests/legacy_attn` (one process per file) | 745 passed, 258 skipped, 1 failed: `test_reuse_structure.py::test_no_bespoke_graph_runner`. Pre-existing on main: `get_graph_runner_cls` returns `None`, and the test expects `NotImplementedError`. The EAGLE-harness tests skip. |
| `pytest -q tests/legacy_attn` | 73 passed, 24 skipped, 1 failed: the same test. |
| `test_tp.py::test_spyre_collectives_on_gloo` | Failed 4 of 5 runs, with `ConnectionResetError` or `EOFError` in `q.get`. The workers queued tensors, which go by file descriptor, then exited before the parent fetched them. They now queue the results pickled by value: 8 of 8 runs pass. |
| Granite-3.3-8B-instruct TP1 serve (`spyre_paged`) | rc=0. 0 `FallbackWarning`, 0 tracebacks, 0 RAS events. |
| MMLU 5 letters | 5/5 match the `dd9d5d1a` run. Against the 2026-12-10 run, 4/5: `abstract_algebra` D→B, a known near tie (−0.762 vs −0.824) that first flipped at `dd9d5d1a`. |
| Chat probe | 5/5 identical to the `dd9d5d1a` run. Against the 2026-12-10 run, `explain` differs by one comma. |
| XPress TP1, Qwen3-8B, 13 cases × 128 tokens, greedy vs a spec-free run | Lossless: 7/13 token-exact. The 6 divergences each pick the spec-free run's 2nd choice: one at an exact tie, five at fp16 gaps of 0.031-0.125 nats, within the 4-ULP near-tie rule. Acceptance 3.90 over 427 rounds. |
| DFlash2 TP4, Qwen3.8-27B, spec-free reference | rc=0, 5/5 cases. |
| DFlash2 TP4 chain, replicated drafter (`SPYRE_DFLASH_TP_MLP` unset) | Not validated. The first draft round fences the cards (`RAS::PCI::BusFence` 0xa35e) in the drafter's compiled block graph. origin/main's code fails the same way on this stack, so it is not a port regression. See `docs/issues/dflash2-replicated-drafter-busfence.md`. |

Not run: DFlash2 with `SPYRE_DFLASH_TP_MLP=1` and STF (same drafter, held back after the fence),
EAGLE-4 (`eagle-harness` 0.1.5 does not register on stock SGLang 1.0.0), Gemma-4, plain TP>1,
IBM Z, performance.
