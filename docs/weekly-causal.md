# Weekly HF adapter serving coverage

[Weekly causal serving](../.github/workflows/weekly-causal.yaml) runs every
Tuesday at 02:17 UTC and on manual dispatch only. It does not run on PRs.
In Actions, choose **Run workflow** and select:

- `weekly` (default): HF adapters' generative catalog, including curated and
  registered checkpoints plus the top 1,000 by downloads and top 1,000 by
  trending score. The two limits apply before deduplication. Set either to
  zero to disable that ranking; with both zero the named checkpoints still run.
- `all`: the three [pinned smoke cases](../tests/weekly_causal.json).
- `qwen3`, `granite` or `opt`: one pinned smoke case.

## Discovery and execution

The repository needs access to both existing HF adapters runner groups.
The [planner](../tests/weekly_causal_catalog.py) runs on the cardless
`spyre_pf_x0, image_spyre_backend` runner. It checks out HF adapters at
`HF_SCANNER_REVISION` and uses that checkout's lock, weekly `fetch_and_filter`,
CSV sink and generative batch helper. The optional `HF_TOKEN` repository
secret raises Hub rate limits during discovery. No ClickHouse setup is needed.

Discovery checks metadata and configs before scheduling hardware. It records
skips for known sizes of 7B parameters or more (HF weekly's multi-card tiers),
architecture exclusions, MoE, gated or missing weights, and unsupported
configs or adapters. Unknown sizes follow HF weekly's single-card routing.
Each eligible public checkpoint is pinned to a Hub commit. An entirely skipped
catalog produces a report without launching any Spyre jobs.

Each batch of up to ten checkpoints gets one `spyre_pf_x1, image_torch_spyre`
runner, with up to ten jobs in parallel. [Setup](../.github/scripts/weekly-causal.sh)
installs the locked SGLang stack and HF adapters extra, builds the image's
torch-spyre revision against its RPMs, and applies the SGLang patches. The
serving environment uses the HF adapters pin in `pyproject.toml`, independently
of the scanner. When updating either pin, check that the scanner's external
execution flags and config checks still match the serving runtime.

## How to read a run

Each checkpoint gets a fresh SGLang engine and 20 minutes including download.
The engine serves prompts of 120 and 200 tokens through the HF adapters
Transformers wrapper and Spyre paged attention. The probe requires a worker
forward after warmup, 16 greedy tokens per request with finite log probabilities,
prefix reuse and identical token IDs on repeat, reorder, cache flush and
individual requests. It tests the engine API, not HTTP. A separate stock HF
FP32 process scores each served token given its actual prefix. All 32 top-1
choices must match.

A failed checkpoint leaves the remaining cases running. Device loss or a
worker group that cannot be cleaned up stops that batch. The report checks
returned model IDs and revisions against the plan. Failures and unattempted
cases (including missing batches) fail the run; discovery skips do not.

Actions retains these artifacts for 35 days:

- `causal-catalog`: the full plan in `catalog.json`, skip reasons, the weekly
  prefilter CSV and one JSON input per batch.
- `causal-serving-generative-x1-shard-NNN`: batch results, numbered case
  directories with logs and responses, and runner and package versions.
- `weekly-causal-report`: combined `summary.json` with every catalog entry,
  status counts and a breakdown by reason.

## Reproduce

From the SGLang-Spyre repository root, use a separate checkout of HF adapters
for CPU discovery and a fresh output directory. The example reduces the
rankings for a local check:

```bash
git clone https://github.com/torch-spyre/hf-adapters.git /tmp/hf-scan
git -C /tmp/hf-scan checkout e65f089a4a418167d35b0d80b68ed224c06304d7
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

To replay a run, use the shard JSON from its `causal-catalog` artifact so the
checkpoint revisions stay fixed. For CPU harness tests, install pytest, torch
and transformers and run `python -m pytest -q tests/test_weekly_causal.py`.
