#!/bin/bash
# DFLASH + XPress on Spyre (sglang_spyre_backend.xpress_spyre): Qwen/Qwen3-8B @b968826 + UIUC-SSAIL/Qwen3-8B-XPress-b16
# @f098ab5, spyre-inference's speculative_decoding.md recipe in SGLang flags (--speculative-algorithm DFLASH,
# --speculative-num-draft-tokens 16 = anchor + num_speculative_tokens 15, SPYRE_XPRESS_TOPC=128, fp16, context 512,
# radix cache off). Bench: tests/data/xpress_cases.json (13 cases), greedy, NEW (default 128) tokens, ignore EOS, bs 1.
#   tests/run_xpress.sh <sgl|si> <tag> <cards: 1 | 0,1,2,3>     (TP = number of cards; each card's flock is held)
#   NOSPEC=1: the spec-free run of the same engine; LOGPROBS=1: top-2 logprobs per token (sgl leg, near-tie evidence).  si: the spyre-inference reference (vllm.LLM, the recipe verbatim;
#   SI=<checkout with .venv>, default the perf stream's 3dfe784).  Results: $OUT/<tag>.{json,log,rounds.jsonl}.
#   Losslessness: python tests/xpress_compare.py $OUT/<spec-free>.json $OUT/<tag>.json (token-exact per case).
set +u; source /etc/bashrc >/dev/null 2>&1
# Every card run is pinned (SPYRE_DEVICES) and watched by tests/pinguard.sh (RULES: hold only the locked cards' vfio).
LEG=$1; TAG=$2; CARDS=${3:-1}
SRC=$(cd "$(dirname "$0")/.." && pwd); OUT=${OUT:-$SRC/results}; mkdir -p $OUT
SI=${SI:-/home/galbloch/sgl-tp/fin-perf/si-base}; PY=${PY:-/home/galbloch/sgl-tp/sgl-venv/bin/python}
TP=$(echo $CARDS | tr ',' '\n' | wc -l)
export PYTHONNOUSERSITE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HOME=${HF_HOME:-/home/galbloch/} DTLOG_LEVEL=error
export SPYRE_DEVICES=$CARDS AIU_WORLD_SIZE=$TP
unset SPYRE_KERNEL_CACHE SPYRE_KERNEL_CACHE_DIR
EXTRA="--new ${NEW:-128}"; [ "${NOSPEC:-0}" = 1 ] && EXTRA="$EXTRA --no-spec"; [ "${LOGPROBS:-0}" = 1 ] && EXTRA="$EXTRA --logprobs"
CASES=${CASES:-$SRC/tests/data/xpress_cases.json}
if [ "$LEG" = si ]; then
  export SPYRE_ATTN_QUERY_BUCKETS=1,16,64 VLLM_CACHE_ROOT=${VLLM_CACHE_ROOT:-/tmp/xpress-vllm}
  CMD="$SI/.venv/bin/python $SRC/tests/xpress_bench_spyre_inference.py $CASES $OUT/$TAG.json --tp $TP $EXTRA"
else
  export TORCH_DEVICE_BACKEND_AUTOLOAD=0 PYTHONPATH=$SRC SPYRE_DEVICE_LM_HEAD=1 SPYRE_XPRESS_TOPC=${TOPC:-128}
  CMD="$PY $SRC/tests/xpress_bench.py $CASES $OUT/$TAG.json --tp $TP $EXTRA"
fi
# pf2 cannot be recreated (unpullable image): refuse to load a model when host RAM is short (PLAN.md 2026-12-13).
AVAIL=$(free -g | awk '/^Mem:/{print $7}'); [ "${AVAIL:-0}" -lt ${MIN_FREE_GB:-120} ] && { echo "REFUSED: only ${AVAIL} GB available"; exit 4; }
LOCKS=$(for c in ${CARDS//,/ }; do echo /tmp/spyre-card$c.lock; done | sort)
wrap=""; for l in $LOCKS; do wrap="$wrap flock -w ${LOCK_WAIT:-14400} $l"; done
echo "run_xpress: LEG=$LEG TAG=$TAG CARDS=$CARDS TP=$TP CMD=$CMD"
$wrap bash -c "cd $SRC && $SRC/tests/pinguard.sh $CARDS timeout ${TMO:-14400} $CMD > $OUT/$TAG.log 2>&1; echo rc=\$?"
grep -h SUMMARY $OUT/$TAG.log | tail -1
