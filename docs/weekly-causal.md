# Weekly HF adapter serving coverage

[Weekly causal serving](../.github/workflows/weekly-causal.yaml) runs on Tuesdays at
02:17 UTC. In Actions, choose **Run workflow** to run all checkpoints or one family.
Same-repository PRs that change the scan also exercise it before merge.

The job uses one existing HF adapters runner (`x86_64, spyre_pf_x1, linux,
image_torch_spyre`). The repository must have access to that runner group.
It uses a job-local Hub cache and public snapshots, with no database or gated
model credentials. [Setup](../.github/scripts/weekly-causal.sh) installs the
locked SGLang stack and HF adapters extra in a project venv, builds torch-spyre
against the runner RPMs, and applies the SGLang patches to that venv.
The CI torch-spyre SHA comes from [HF weekly's x1 run](https://github.com/torch-spyre/hf-adapters/actions/runs/49031736086);
the development lock targets older RPMs. When changing the image, check
`runner.txt` and `packages.txt` and validate the CI pin with a manual run.

## What passes

Each [manifest entry](../tests/weekly_causal.json) names one immutable Hub
revision. A fresh SGLang engine serves two prompts (120 and 200 tokens) through
the HF adapters Transformers wrapper and Spyre paged attention. The test requires
a worker forward after warmup, 16 greedy tokens per request with finite log
probabilities, prefix reuse, and the same token IDs on repeat, reorder, cache
flush and individual requests. This covers the engine API, not the HTTP layer.

A separate stock HF FP32 process scores each served token given its actual
prefix. All 32 top-1 choices must match. The job summary separates serving
failures from numerical disagreements. Download the `causal-serving-*` artifact
(within 35 days) for the first disagreement, maximum logit gap, per-phase logs,
full responses, checkpoint revisions and package versions.

One failed model fails the job but does not stop the other cases. Each case
has 20 minutes including download. Device loss or a stuck process group stops
the sweep and leaves remaining cases unattempted. A setup failure produces
runner diagnostics instead of checkpoint verdicts.

## Reproduce

In a [prepared Spyre environment](hf-adapters.md#installation-and-process-setup)
with the project venv active, use a fresh output directory per invocation:

```bash
python tests/weekly_causal.py --family qwen3 --output /tmp/qwen3-check
python tests/weekly_causal.py --output /tmp/weekly-check
```

For CPU-only harness tests, install pytest, torch and transformers and run
`python -m pytest -q tests/test_weekly_causal.py`. When adding checkpoints,
update the manifest and the workflow's family choices together. Keep one entry
per family and check that the full serial run fits the job budget.
