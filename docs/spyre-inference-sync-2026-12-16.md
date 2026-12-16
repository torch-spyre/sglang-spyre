# spyre-inference sync, 2026-12-16

| | From (main 55c4138) | To |
|---|---|---|
| spyre-inference | `4a7d21d` (pins), `3e880fc` (attention port) | `dd9d5d1a` |
| torch-spyre | `cab4721d`, `57f6bd95` on the new-RPM pods | `92954c6d` |
| Spyre RPM bundle | `main_snap_2026_11_11_09`, `main_snap_2026_12_03_01` | `main_snap_2026_12_08_04` |
| vLLM (reference leg) | 0.33.0 | 0.34.0 |
| SGLang | 0.5.23 | 1.0.0 |

`spyre-rpms.lock` is copied unchanged from `dd9d5d1a`. The older stack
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

`ops/` is unchanged in the range: it still differs from `dd9d5d1a` only in
import paths, provenance docstrings and the `layout.py` torch-spyre shim.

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

SGLang 1.0.0 pins torch 2.14.1, the same as spyre-inference dd9d5d1a, so it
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

Not ported, follow-up:

- The DFlash/EAGLE speculative workers (`dflash_worker.py`,
  `stf_e3_worker.py`, `dflash_forest.py`) still use SGLang 0.5.23's
  `kv_index_translator` / `kv_loc_plan`, which 1.0.0 replaced with
  `RaggedVerifyLayout` / `IterationIds`. Speculative decoding fails on the
  first verify until they are re-ported against 1.0.0's `dflash_worker_v2.py`.
  Plain decoding is not affected.

## Validation

x86 dev pod `ritik-spyre-tp`, 2026-12-16. Environment: `uv sync --frozen --group dev`, then `python -m sglang_oot_patches.apply`, giving all 3 patches `[ok]`, SGLang 1.0.0 and torch 2.14.1+cpu.

`uv.lock` takes `torchcodec` from the pytorch-cpu index. SGLang 1.0.0 imports it at startup (`utils/video_decoder.py`), and the PyPI wheel is a CUDA build that fails to load without `libnvrtc.so.13`. pytest moves to a `dev` dependency group.

| Check | Result |
|---|---|
| `pytest -q tests/` | 218 passed, 5 skipped, 1 failed: `test_reuse_structure.py::test_no_bespoke_graph_runner`. Pre-existing on main: `get_graph_runner_cls` returns `None`, and the test expects `NotImplementedError`. |
| Granite-3.3-8B-instruct TP1 serve (`spyre_paged`) | rc=0. 0 `FallbackWarning`, 0 tracebacks. |
| MMLU 5 letters vs the 2026-12-10 run | 4/5 match. `abstract_algebra` D→B, a known near tie (−0.762 vs −0.824) that already flipped at `dd9d5d1a` on the old base. |
| Chat probe vs the 2026-12-10 run | 4/5 identical. `explain` differs by a single comma. |

Not run: Gemma-4, TP>1, IBM Z, performance.
