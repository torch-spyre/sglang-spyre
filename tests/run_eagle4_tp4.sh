#!/bin/bash
# EAGLE-4 harness (EAGLE_HARNESS) on Spyre: Qwen3.8-27B TP4 + EAGLE-Corp/Qwen3.8-27B-EAGLE4, 5 pinned MMLU items.
# Env: TAG (record name), GDN (SPYRE_GDN_DEVICE, default 1), HCFG (--speculative-algorithm-config JSON,
# default static), CASES (items), NEW (max new tokens), NOSPEC=1 (spec-free run, same engine), TMO (seconds),
# LOGPROBS=1 (top-2 logprobs per output token), PHASES (per-round phase times, default 1),
# PROF=<skip>:<count> (torch profiler over those decode rounds on rank 0, into results/prof-$TAG),
# DT (alias DTOK) / STEPS / TOPK: --speculative-num-draft-tokens / -num-steps / -eagle-topk (default 16 / 12 / 4;
# DT=32 serves verify widths {32, 16, 8, 1}). WARMUPS (per item, default 1). CASES_FILE (MMLU item list, eat/quality.py).
# SPYRE_FP8=1 (+ SPYRE_FP8_PARTS / SPYRE_FP8_ACT_MAX / SPYRE_FP8_DRAFT) passes through the environment.
# Policy fixes (eagle_harness_port, iters/01/policy.md §4.3), each its own flag:
#   TURNOVER=0|1 -> SPYRE_EAGLE_TURNOVER_FIX (P1, port default 1)   SPEC_ONLY=1 -> SPYRE_EAGLE_SPEC_ONLY (P2)
#   FOLD=1 -> SPYRE_EAGLE_FOLD_ROUND (P3)                           NOLAG=1 -> SPYRE_EAGLE_NO_LAG (P4)
#   KVW=<n> -> SPYRE_KV_MOVE_WIDTH (default: follows DT and STEPS)
# Cost cache (P6): HCFG without "cost_cache" gets $CACHE_ROOT/$TAG (one dir per variant); FRESH_CACHE=1 (default)
# empties it first; the stale default cache ($DEFAULT_CACHE/*.json, unfolded seed-only cells and any *-tree.json
# native-decode decision) is deleted unless KEEP_DEFAULT_CACHE=1.
source /etc/bashrc >/dev/null 2>&1
W=/home/galbloch/sgl-tp; SRC=${SRC:-$W/agent-harness}; O=$SRC/results; TAG=${TAG:-static}
PY=${PY:-$W/eagle-venv/bin/python}
CACHE_ROOT=${CACHE_ROOT:-$W/eat/cost-cache}; DEFAULT_CACHE=${DEFAULT_CACHE:-$HOME/.cache/eagle-harness/costs}
mkdir -p $O
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONNOUSERSITE=1 TORCH_DEVICE_BACKEND_AUTOLOAD=0 HF_HOME=/home/galbloch/ SPYRE_GDN_DEVICE=${GDN:-1} PYTHONPATH=$SRC
unset SPYRE_KERNEL_CACHE
export SPYRE_EAGLE_PHASES=${PHASES:-1}
[ -n "${PROF:-}" ] && export SPYRE_EAGLE_TORCH_PROF=$O/prof-$TAG:$PROF
[ -n "${TURNOVER:-}" ] && export SPYRE_EAGLE_TURNOVER_FIX=$TURNOVER
[ -n "${SPEC_ONLY:-}" ] && export SPYRE_EAGLE_SPEC_ONLY=$SPEC_ONLY
[ -n "${FOLD:-}" ] && export SPYRE_EAGLE_FOLD_ROUND=$FOLD
[ -n "${NOLAG:-}" ] && export SPYRE_EAGLE_NO_LAG=$NOLAG
[ -n "${KVW:-}" ] && export SPYRE_KV_MOVE_WIDTH=$KVW
DT=${DT:-${DTOK:-16}}
cd $SRC
HCFG=${HCFG:-'{"mode": "static"}'}
if [ "${NOSPEC:-0}" != 1 ]; then
  CC=$CACHE_ROOT/$TAG
  HCFG=$($PY -c 'import json,sys; c=json.loads(sys.argv[1]); c.setdefault("cost_cache", sys.argv[2]); print(json.dumps(c))' "$HCFG" "$CC") || exit 2
  CC=$($PY -c 'import json,sys; print(json.loads(sys.argv[1])["cost_cache"])' "$HCFG")
  if [ "${FRESH_CACHE:-1}" = 1 ] && [ "$CC" = "$CACHE_ROOT/$TAG" ]; then rm -rf "$CC"; fi
  mkdir -p "$CC"
  if [ "${KEEP_DEFAULT_CACHE:-0}" != 1 ] && [ "$CC" != "$DEFAULT_CACHE" ]; then
    for f in "$DEFAULT_CACHE"/*.json; do [ -e "$f" ] && echo "run_eagle4_tp4: deleting stale default cost cache $f" && rm -f "$f"; done
  fi
fi
echo "run_eagle4_tp4: TAG=$TAG DT=$DT STEPS=${STEPS:-12} TOPK=${TOPK:-4} HCFG=$HCFG $(env | grep -E '^SPYRE_(EAGLE|KV)_' | grep -v ROUND_LOG | sort | tr '\n' ' ')"
EXTRA=""; [ "${NOSPEC:-0}" = 1 ] && EXTRA="--no-spec"
[ "${LOGPROBS:-0}" = 1 ] && EXTRA="$EXTRA --logprobs"
[ -n "${BENCH:-}" ] && EXTRA="$EXTRA --bench $BENCH"  # BENCH=realistic: HumanEval + SPEED-Bench, chat template, stop at EOS (default: legacy raw MMLU)
# Pre-warm (2026-12-14): WARM_PASSES full passes over every item before timing, and fail the run if a timed round
# exceeds MAX_TIMED_ROUND_MS (a compile in the timed pass). Defaults: 2 passes, 2000 ms.
EXTRA="$EXTRA --warm-passes ${WARM_PASSES:-2} --max-timed-round-ms ${MAX_TIMED_ROUND_MS:-2000}"
# CASES_FILE=<json [[subject, index], ...]> (eat/quality.py): that MMLU item list instead of the 5 pinned ones.
[ -n "${CASES_FILE:-}" ] && EXTRA="$EXTRA --cases-file $CASES_FILE" && CASES=${CASES:-1000}
timeout ${TMO:-14400} $PY tests/mmlu_sglang_vs_vllm_bench_eagle4.py --tp-size 4 \
  --max-new-tokens ${NEW:-16} --warmups ${WARMUPS:-1} --iterations 1 --context-length 2048 --cases ${CASES:-5} \
  --draft-tokens $DT --steps ${STEPS:-12} --topk ${TOPK:-4} \
  --harness-config "$HCFG" --reference ${REF:-$W/results/qwen-tp4-gdndev2.json} $EXTRA \
  --output $O/eagle-tp4-$TAG.json > $O/eagle-tp4-$TAG.log 2>&1
echo "EAGLE_DONE rc=$?"
