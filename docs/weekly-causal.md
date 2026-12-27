# Weekly HF adapter serving coverage

[Weekly causal serving](../.github/workflows/weekly-causal.yaml) runs every
Tuesday at 02:17 UTC and on manual dispatch only. It does not run on PRs.
In Actions, choose **Run workflow** and select:

- `weekly` (default): manual runs include curated and registered checkpoints
  plus the top 4 by downloads and top 4 by trending score before deduplication.
  Set both limits to `1000` to match the Tuesday schedule. Set either to `0`
  to disable that ranking.
- `all`: the three [pinned smoke cases](../tests/weekly_causal.json).
- `qwen3`, `granite` or `opt`: one pinned smoke case.

## Discovery and execution

The [planner](../tests/weekly_causal_catalog.py) runs on GitHub-hosted Ubuntu.
Only serving needs access to the HF adapters Spyre runners. The planner
checks out HF adapters `main` once per run for discovery, using that
checkout's lock, weekly shard generator,
CSV sink and generative batch helper. The optional `HF_TOKEN` repository
secret raises Hub rate limits during discovery. No ClickHouse setup is needed.

HF weekly routes checkpoints by host memory needs. Each serving job uses one
Spyre device (TP=PP=DP=1), including on runners with more cards.

| Parameters | Runner | Max concurrent jobs |
| --- | --- | ---: |
| Unknown or below 7B | `spyre_pf_x1` | 10 |
| 7B through 12B | `spyre_pf_x2` | 2 |
| Above 12B through 60B | `spyre_pf_x4` | 1 |
| Above 60B | Skipped as `model_too_large` | 0 |

Discovery checks metadata and configs before scheduling hardware. It also records
skips for architecture exclusions, gated or missing weights, and unsupported configs
or adapters. After excluding quantized and encoder-decoder checkpoints,
the planner resolves the outer adapter (`no_adapter`), checks its external
execution support (`no_external_execution`), then checks the text decoder's
attention and RoPE settings. For resolved configs, `multimodal` is a boolean
in the report, not a skip reason. Both serving and the stock HF reference
load the full checkpoint and receive only text tokens.
Each eligible public checkpoint is pinned to a Hub commit. An entirely skipped
catalog produces a report without launching any Spyre jobs.

Within each tier, each batch of up to ten checkpoints gets one
`image_torch_spyre` runner. [Setup](../.github/scripts/weekly-causal.sh)
installs the locked SGLang stack and HF adapters extra, builds the image's
torch-spyre revision against its RPMs, and applies the SGLang patches. All
runners install HF adapters at the exact commit discovered by the planner,
recorded as `scanner_revision` in the catalog and report. Setup honors that
revision's Transformers requirement on top of the locked serving environment,
keeps the CPU PyTorch build fixed, and checks the registry import before
building torch-spyre.

The `resolve_checkpoint` stage checks HF adapters' shared Hub cache at
`/storage-1/hf-adapters/.cache/huggingface/hub`. The batch summary and
`snapshot.json` show how each pinned revision was resolved:

- `shared_hit`: the exact snapshot was available offline.
- `shared_fill`: the Hub filled a missing or incomplete snapshot in the shared cache.
- `temporary`: the shared directory was unavailable or could not accept a
  download. The runner removes the temporary copy after this checkpoint.

Both serving and CPU scoring use the same snapshot offline. Local invocations
use the normal Hub cache unless `HF_ADAPTERS_HUB_CACHE` is set.

## How to read a run

Each checkpoint gets a fresh SGLang engine and 20 minutes including download.
The engine serves prompts of 120 and 200 tokens through the HF adapters
Transformers wrapper and Spyre paged attention. The probe requires a worker
forward after warmup, 16 greedy tokens per request with finite log probabilities,
prefix reuse and identical token IDs on repeat, reorder, cache flush and
individual requests. It tests the engine API, not HTTP.

A green weekly job means the scan completed. The shard and aggregate report
record validation failures (`fail`) and per-checkpoint execution errors
(`error`) without failing the job. These include missing checkpoint files,
engine startup failures, per-model timeouts and CPU reference errors. The
standalone serving probe still exits nonzero on a failed check.

- **Serving consistency:** the first token that differs from the original
  batch is shown for each affected request and phase. Reordered responses
  are matched to the original prompt order.
- **Numerical agreement:** a separate stock HF FP32 process scores every
  distinct continuation given its actual prefix, even if serving consistency
  failed. A passing checkpoint must match all 32 top-1 choices in every
  phase. Short or non-finite generations fail validation without CPU scoring.

The summary shows the first CPU mismatch, the served token's CPU rank
(1 is best) and the logit gap (CPU best minus served token). Requests and
token positions start at 1 in Actions and 0 in JSON. One checkpoint can
have several failure reasons but contributes only once to the failure count.

Setup failures, device loss, failed worker cleanup and broken reporting still
fail the run. The aggregate report also fails if a planned checkpoint was
not attempted, its result is missing or its revision differs from the plan.

Actions retains these artifacts for 35 days:

- `causal-catalog`: the full plan in `catalog.json`, skip reasons, the weekly
  prefilter CSV and one JSON input per batch.
- `causal-serving-generative-<tier>-shard-NNN` (`x1`, `x2`, or `x4`): batch results, numbered case
  directories with logs and responses, and runner and package versions.
- `weekly-causal-report`: combined `summary.json` with every catalog entry,
  status counts, overlapping reasons and per-phase `scores` for scored models.

## Reproduce

From the SGLang-Spyre repository root, use a separate checkout of HF adapters
for CPU discovery and a fresh output directory. The example reduces the
rankings for a local check:

```bash
git clone https://github.com/torch-spyre/hf-adapters.git /tmp/hf-scan
export HF_SCANNER_REVISION=$(git -C /tmp/hf-scan rev-parse HEAD)
uv sync --project /tmp/hf-scan --python 3.12 --frozen --no-install-project --no-default-groups
PYTHONPATH=/tmp/hf-scan HF_CATALOG_MAX_WORKERS=2 /tmp/hf-scan/.venv/bin/python \
  tests/weekly_causal_catalog.py --output /tmp/shards --top-k-downloads 4 --top-k-trending 4
```

In a [prepared Spyre environment](hf-adapters.md#installation-and-process-setup)
with the SGLang project venv active, run one generated batch or a pinned case:

```bash
python tests/weekly_causal.py --model-list-file /tmp/shards/generative-x1-shard-000.json --output /tmp/batch-check
python tests/weekly_causal.py --family qwen3 --output /tmp/qwen3-check
```

To replay a run, use the shard JSON from its `causal-catalog`
artifact and check out HF adapters at the recorded `scanner_revision`.
For CPU harness tests, install pytest, torch and transformers and run
`PYTHONPATH=/tmp/hf-scan python -m pytest -q tests/test_weekly_causal.py`.
