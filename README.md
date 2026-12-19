# SGLang Spyre backend

An experimental [SGLang](https://github.com/sgl-project/sglang) backend for
[IBM Spyre Accelerator](https://www.ibm.com/products/spyre-accelerator), built
on [torch-spyre](https://github.com/torch-spyre/torch-spyre). The device kernel
path is synchronized from
[spyre-inference](https://github.com/torch-spyre/spyre-inference), while SGLang
continues to own scheduling and its RadixAttention cache semantics.

> [!IMPORTANT]
> This repository is a working prototype. It is not yet a production-supported
> backend, but its dependency set and benchmark baseline are intentionally
> reproducible.

## Compatibility baseline

The exact machine-readable baseline is in [`compatibility.toml`](compatibility.toml).

| Component | Pin |
|---|---|
| spyre-inference reference | `4a7d21df4627eca90b7e4e57a596d3ea82d61119` (main, 2026-11-16, #1594; the Spyre pods' checkout) |
| torch-spyre | `cab4721d4a3ff111338cc3edce0d495edb979012` |
| vLLM (spyre-inference's reference leg) | `0.33.0` (`4ba787ec9959e566d3b587a796dff07673324da5`) |
| PyTorch / torchvision | `2.14.1` (CPU build) / `0.29.1` |
| Transformers / tokenizers | `5.23.0` / `0.23.2` |
| SGLang | `0.5.23` (`297e54fd105e974cdf401e5b4d20253a22c16f90`), installed `--no-deps` |
| Spyre system RPMs | bundle `main_snap_2026_11_11_09`, [`spyre-rpms.lock`](spyre-rpms.lock) |
| Python | 3.12 |

These are the versions the Spyre dev pods run (read from the venv's pip metadata).
spyre-inference pins torch 2.14.1 and caps transformers below 5.17; SGLang 0.5.23
pins transformers 5.19.0. This backend runs transformers 5.23.0 through the
`[tool.uv] override-dependencies` in `pyproject.toml`, and SGLang is installed with
`--no-deps` because its CUDA-side torch pins conflict with the CPU torch build.
`spyre-rpms.lock` is spyre-inference's generated lock for the same bundle, copied
from the reference revision.

The new-RPM pods (Dec-3 image, bundle `main_snap_2026_12_03_01`) run the same Python stack with torch-spyre
`57f6bd95` (0.6.0.dev765). The attention implementation follows the installed torch-spyre
(`sglang_spyre_backend/attn_select.py`, `SPYRE_ATTN_IMPL=auto|port|legacy`): from dev765 on, the spyre-inference
3e880fc paged-attention port; on older builds such as `cab4721d`, the previous 0ccdbf6 port kept under
`sglang_spyre_backend/_attn_legacy/` (its tests are in `tests/legacy_attn/`, run in their own pytest process).

Latest spyre-inference upstream is `dd9d5d1` (2026-12-12). Since `9c00d2b`
(2026-12-03) it needs the RPM bundle `main_snap_2026_12_0x`; the pods' image
(2026-11-23, 2.0.0_rc RPMs) does not have it, so the reference stays at `4a7d21d`
until the RPMs are updated.

## Supported models

### Text generation

| Model | Tensor parallel |
|---|---|
| `ibm-granite/granite-3.3-8b-instruct` | 1, 2, 4 |
| `ibm-granite/granite-4.1-8b` | 4 |
| `google/gemma-4-26B-A4B-it` | 1, 2, 4 |
| `google/gemma-3-1b-it` | 1 |
| `Qwen/Qwen3-8B` | 1, 2, 4 |
| `Qwen/Qwen3.8-27B` | 4 |

### Vision (image + text)

| Model | Tensor parallel |
|---|---|
| `google/gemma-4-26B-A4B-it` | 1, 2, 4 |
| `mistralai/Ministral-3-14B-Instruct-2512` | 1, 2, 4 |

### Embedding and reranking

| Model | Task |
|---|---|
| `intfloat/multilingual-e5-large` | Embedding |
| `sentence-transformers/all-roberta-large-v1` | Embedding |
| `ibm-granite/granite-embedding-125m-english` | Embedding |
| `ibm-granite/granite-embedding-278m-multilingual` | Embedding |
| `BAAI/bge-reranker-large` | Reranking |
| `BAAI/bge-reranker-v2-m3` | Reranking |

### Speculative decoding

| Method | Target / drafter |
|---|---|
| DFlash (XPress drafter) | `Qwen/Qwen3-8B` / `UIUC-SSAIL/Qwen3-8B-XPress-b16` |
| DFlash2 | `Qwen/Qwen3.8-27B` / `z-lab/Qwen3.8-27B-DFlash2` |
| STF (Spyre tree speculation: DFlash2 drafter, tree verify with delta-GDN) | `Qwen/Qwen3.8-27B` / `z-lab/Qwen3.8-27B-DFlash2` |
| EAGLE-4 | `Qwen/Qwen3.8-27B` |

### Serving features

- Tensor parallelism (TP 1, 2, 4).
- RadixAttention prefix caching on the card (128-token pages).
- Chunked prefill with mixed prefill/decode batches.

The experimental [HF-adapters backend](docs/hf-adapters.md) extends SGLang's
Transformers wrappers for text generation and embeddings. The unified guide
covers model preparation, paged and cache-free attention, pooling, setup and
usage. [Weekly causal coverage](docs/weekly-causal.md) checks serving and
compares generated tokens with a stock HF CPU reference.

## What is synchronized

The device code is spyre-inference's, ported as directly as each framework
boundary allows. Kernels are vendored unchanged; framework glue is rewritten
only where vLLM types are involved.

- **Attention** (`sglang_spyre_backend/ops/`, unchanged copies of
  `spyre_inference/v1/attention/ops/` at spyre-inference 3e880fc): the head-major
  paged KV cache, the per-sequence prefill kernel with page groups, and the one
  batched decode kernel every decode batch takes (shared block slots for up to
  `max_num_seqs` sequences, grouped calls for jagged batches), both walking a
  dynamic page / chunk count so one compiled kernel serves every context length.
  `spyre_attention.py` ports the metadata builder (causal and padding masks,
  sliding-window block skipping, logit soft-capping, sinks, page-index and
  query-row tables, batched-decode metadata) and the warmup recorder;
  `spyre_attn_bucketer.py` is the query/batch bucketer and page/chunk ranges.
  `attention.py` turns SGLang's `ForwardBatch` into the builder's input and
  keeps one builder per layer group (sliding window, KV heads, head size).
  Needs torch-spyre 57f6bd95 or newer (dynamic `for_each_tile` trip counts).
- **MoE** (`moe.py`, from `spyre_inference/moe.py`): the gathered and
  persistent expert kernels, fp32 routing reductions, one shared expert-weight
  copy for both, and the token-count switch between them. `models.py` ports the
  Gemma-4 recipe and its startup repairs.
- **Compile and startup** (`model_wrapper.py`): per-block compile with one graph
  shared by identical blocks (attention and MoE stay opaque ops, named by a
  hoisted `LayerName` as vLLM does), body token buckets, and attention graph
  recording at the first forward.
- **Linear and LM head** (`custom_ops/linear.py`): transposed weights with a
  blocked host transpose, short-row padding of merged gate/up projections, and
  a row-padded, tie-safe LM head returning host logits.
- **Norms, activations and RoPE** (`device_ops.py`): fp32 native RMSNorm,
  Gemma-4 norms, device-resident 2x2 RoPE with its split-free form, and
  Gemma-4's proportional RoPE.

[`docs/spyre-inference-sync-2026-11-01.md`](docs/spyre-inference-sync-2026-11-01.md)
lists every runtime change in the synced spyre-inference range as ported, not
applicable (vLLM scheduler or runner plumbing) or out of scope.

## Current scope

- Decoder-only text generation, tensor parallel size 1, FP16.
- SGLang RadixCache with 128-token pages (spyre-inference's default block size).
- `max_running_requests=1` is the validated configuration; the builder and the
  batched decode kernel accept several sequences, as in spyre-inference.
- No CUDA graphs; decoder blocks and attention kernels are compiled with
  `torch.compile(dynamic=False)`.

## Installation

Use a Spyre runtime image containing the RPM versions in `spyre-rpms.lock`.
The normal development flow uses `uv` so the torch-spyre source revision and
its build-time Torch version remain locked:

```bash
git clone https://github.com/torch-spyre/sglang-spyre.git
cd sglang-spyre
uv sync --frozen
source .venv/bin/activate
python -m sglang_oot_patches.apply
```

`torch-spyre` must be built on a supported Spyre host with the IBM runtime and
compiler available. Set the rank variables before importing torch-spyre:

```bash
export TORCH_DEVICE_BACKEND_AUTOLOAD=0
export RANK=0 WORLD_SIZE=1 LOCAL_RANK=0 LOCAL_WORLD_SIZE=1
```

## Run

```python
import sglang as sgl

engine = sgl.Engine(
    model_path="ibm-granite/granite-3.3-8b-instruct",
    device="cpu",
    attention_backend="spyre_paged",
    dtype="float16",
    page_size=128,
    context_length=2048,
    chunked_prefill_size=512,
    max_running_requests=1,
    disable_cuda_graph=True,
)

result = engine.generate(
    "What are IBM's main businesses?",
    sampling_params={"max_new_tokens": 32, "temperature": 0.0},
)
print(result["text"])
engine.shutdown()
```

Set `SGLANG_FORCE_DEVICE_SPYRE=1` to place supported model-body operations on
Spyre while SGLang keeps host-side scheduling tensors on CPU.

## Verification and benchmark

CPU tests (no card, but torch-spyre importable; the attention and bucketer test
files are ported from spyre-inference 3e880fc):

```bash
pytest -q tests/test_spyre_attn_bucketer.py tests/test_decode_grouping.py \
  tests/test_batched_decode_entry_local.py tests/test_spyre_attention_builder.py \
  tests/test_moe_routing.py tests/test_reuse_structure.py
```

The SGLang-vs-vLLM comparison runs each framework in its own environment and
combines the records:

```bash
python tests/mmlu_sglang_vs_vllm_bench.py sglang --model M --output sg.json
python tests/mmlu_sglang_vs_vllm_bench.py vllm --model M --output vl.json
python tests/mmlu_sglang_vs_vllm_bench.py compare sg.json vl.json --output out.json
```

See [`BENCHMARK.md`](BENCHMARK.md) for the measured results and the
machine-readable records.

## License

Licensed under the [Apache License 2.0](LICENSE). Code ported from
spyre-inference retains its upstream copyright and license notice.
