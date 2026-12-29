# SGLang Spyre backend

An [SGLang](https://github.com/sgl-project/sglang) backend for
[IBM Spyre Accelerator](https://www.ibm.com/products/spyre-accelerator), built
on [torch-spyre](https://github.com/torch-spyre/torch-spyre). The device kernel
path is synchronized from
[spyre-inference](https://github.com/torch-spyre/spyre-inference)
([details](docs/spyre-inference-sync.md)), while SGLang continues to own
scheduling and its
[RadixAttention](https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/mem_cache/radix_cache.py)
prefix cache, which runs on the card.

The [HF-adapters backend](docs/hf-adapters.md) also serves Hugging Face
Transformers models on Spyre through SGLang's Transformers wrappers, for text
generation and embeddings. [Weekly causal coverage](docs/weekly-causal.md)
checks serving and compares generated tokens with a stock HF CPU reference.

The pinned dependency versions are in [`docs/compatibility.md`](docs/compatibility.md).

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
    device="spyre",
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

`device="spyre"` runs the model body and keeps the KV cache on the Spyre card.
SGLang's scheduling and index tensors stay on the host, so SGLang itself runs
its CPU device path and the server reports `device: cpu`. The older form,
`device="cpu"` with `SGLANG_FORCE_DEVICE_SPYRE=1`, still works but is
deprecated and logs a warning.

To serve over HTTP, start the plugin's launcher with the same flag:

```bash
python -m sglang_spyre_backend.launch_server \
    --model-path ibm-granite/granite-3.3-8b-instruct --device spyre \
    --dtype float16 --page-size 128 --context-length 2048 \
    --chunked-prefill-size 512 --max-running-requests 1 --disable-cuda-graph
```

It takes SGLang's usual server arguments and defaults to the `spyre_paged`
attention backend. The stock `python -m sglang.launch_server` rejects
`--attention-backend spyre_paged`, because it checks the name before the Spyre
platform registers it.

### KV cache memory

The backend sizes the KV cache from the card once the weights are loaded. It
takes `mem_fraction_static` of the card's memory, subtracts what the weights
and anything else already use and a small reserve for staging buffers, and
packs pages so that none crosses one of the card's 16 GiB memory regions. The
KV cache then lives only on the card; no host copy is kept. The startup log
gives the result. For Granite 3.3 8B on one card, with 32 running requests and
a 4,096-token context:

```
Spyre KV budget: 3,583 pages = 458,496 tokens (69.98 GiB, 20.00 MiB/page, 40 layers), limited by the budget: budget 3,583 pages, regions 3,854 pages. Card 80.30 GiB free of 96.00 GiB after load, mem_fraction_static=0.896, staging 321 MiB.
```

- To use less of the card, lower `mem_fraction_static`.
- `max_total_tokens` caps the cache. A value above what the card holds is
  lowered to the budget, with a warning.
- If the card has no room for the cache, the engine stops at startup with an
  error that gives the free memory, the fraction and the most tokens that fit.
- Host memory does not limit the cache: SGLang's memory profile, which on its
  CPU device path measures the host, reports the budget instead.
- The attention staging buffers grow with `--chunked-prefill-size`, which
  defaults to 512, spyre-inference's prefill bucket.
- The card total in the log is what the Spyre runtime reports: 96 GiB with
  SDK 2.0 and 80 GiB with SDK 2.1.
- The budget covers models whose attention layers all run `spyre_paged`.
  Layers may differ in shape, as Gemma-4's sliding-window and full-attention
  layers do. Other models keep SGLang's own sizing, so set `max_total_tokens`
  for them as before: hybrid linear-attention and MLA models, models on
  SGLang's hybrid sliding-window pool, and a draft model with its own
  attention backend (the log says why), and embedding, reranking and
  HF-adapter models.

## Supported models

### Text generation

- `ibm-granite/granite-3.3-8b-instruct`
- `ibm-granite/granite-4.1-8b`
- `google/gemma-4-26B-A4B-it`
- `google/gemma-3-1b-it`
- `Qwen/Qwen3-8B`
- `Qwen/Qwen3.8-27B`

### Vision (image + text)

- `google/gemma-4-26B-A4B-it`
- `mistralai/Ministral-3-14B-Instruct-2512`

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
| XPress | `Qwen/Qwen3-8B` / `UIUC-SSAIL/Qwen3-8B-XPress-b16` |
| DFlash2 | `Qwen/Qwen3.8-27B` / `z-lab/Qwen3.8-27B-DFlash2` |
| STF (Spyre tree speculation: DFlash2 drafter, tree verify with delta-GDN) | `Qwen/Qwen3.8-27B` / `z-lab/Qwen3.8-27B-DFlash2` |
| EAGLE-4 | `Qwen/Qwen3.8-27B` |

### Serving features

- Tensor parallelism (TP 1, 2, 4).
- RadixAttention prefix caching on the card (128-token pages).
- Chunked prefill with mixed prefill/decode batches.

The [HF-adapters backend guide](docs/hf-adapters.md) covers the models served through it.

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
