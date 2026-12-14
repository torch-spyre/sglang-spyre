#!/bin/bash
# DFLASH on Spyre (SPYRE_DFLASH=1, sglang_spyre_backend.dflash_worker): Qwen3.8-27B TP4 + z-lab/Qwen3.8-27B-DFlash2,
# bs1 greedy, block-8 chain verify, the MMLU items of the EAGLE-4 eval (tests/mmlu_sglang_vs_vllm_bench_eagle4.py).
# Card owner only (pf). Env: TAG (record name, default dflash), NEW (max new tokens, default 128), CASES (default 5),
# WARMUPS (default 1), TMO (s, default 14400), GDN (SPYRE_GDN_DEVICE, default 1), KEPT (kept.env, default the eval's),
# RESIDENCY=1 (SPYRE_RESIDENCY_REPORT=1: per-rank card residency, to check that the rescore reuses the target's
# lm_head and adds no second copy), LOGPROBS=1, CASES_FILE (eat/quality.py list). Writes results/dflash-tp4-$TAG.{json,log}
# and the per-round log results/dflash-tp4-$TAG.rounds.jsonl (width, committed tokens, round / draft ms).
# E2 (tree): TREE=16 -> SPYRE_DFLASH_TREE=16 and --draft-tokens 16 (the verify width); DELTA=1 -> SPYRE_GDN_TREE_DELTA=1;
# FOLD=1 -> SPYRE_GDN_TREE_DELTA_DEFER=1 (fold2 deferred commit). SRC selects the source tree (E2: agent-e2/src).
set +u
source /etc/bashrc >/dev/null 2>&1
set -u
W=/home/galbloch/sgl-tp; SRC=${SRC:-$W/agent-harness}; O=$SRC/results; TAG=${TAG:-dflash}
PY=${PY:-$W/eagle-venv/bin/python}
DRAFT=${DRAFT:-/home/galbloch/hub/models--z-lab--Qwen3.8-27B-DFlash2/snapshots/50307d4c4cde6860d4eee73e2547cd786fe8e8a4}
KEPT=${KEPT:-$W/eat/iters/02/lander/kept.env}
mkdir -p $O
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONNOUSERSITE=1 TORCH_DEVICE_BACKEND_AUTOLOAD=0 HF_HOME=/home/galbloch/ \
  SPYRE_GDN_DEVICE=${GDN:-1} PYTHONPATH=$SRC SPYRE_DFLASH=1
unset SPYRE_KERNEL_CACHE SPYRE_KERNEL_CACHE_DIR
if [ -f "$KEPT" ]; then for kv in $(cat "$KEPT"); do export "$kv"; done; fi
[ "${RESIDENCY:-0}" = 1 ] && export SPYRE_RESIDENCY_REPORT=1
DT=8
if [ -n "${TREE:-}" ]; then export SPYRE_DFLASH_TREE=$TREE; DT=$TREE; fi
# E3 (STF-R resident segments, stf_e3_worker.py): STF=1 -> SPYRE_STF_RESIDENT=1, ROUNDS rounds per segment
# (default 8); --draft-tokens stays TREE (16); the worker reserves the segment's 16 * ROUNDS KV slots itself.
if [ "${STF:-0}" = 1 ]; then export SPYRE_STF_RESIDENT=1 SPYRE_STF_ROUNDS=${ROUNDS:-8}; fi  # the worker reserves 16*ROUNDS KV slots
[ "${DELTA:-0}" = 1 ] && export SPYRE_GDN_TREE_DELTA=1
[ "${FOLD:-0}" = 1 ] && export SPYRE_GDN_TREE_DELTA_DEFER=1
EXTRA=""
[ "${LOGPROBS:-0}" = 1 ] && EXTRA="$EXTRA --logprobs"
[ -n "${BENCH:-}" ] && EXTRA="$EXTRA --bench $BENCH"  # BENCH=realistic: HumanEval + SPEED-Bench, chat template, stop at EOS (default: legacy raw MMLU)
[ "${CHAT:-0}" = 1 ] && EXTRA="$EXTRA --chat-template"  # CHAT=1: the tokenizer chat template (default: raw prompts, the EAGLE-4 baseline format)
[ -n "${CASES_FILE:-}" ] && EXTRA="$EXTRA --cases-file $CASES_FILE" && CASES=${CASES:-1000}
cd $SRC
echo "run_dflash_tp4: TAG=$TAG NEW=${NEW:-128} DRAFT=$DRAFT kept=$(cat $KEPT 2>/dev/null) $(env | grep -E '^SPYRE_(DFLASH|GDN|RESIDENCY|STF)' | sort | tr '\n' ' ')"
timeout ${TMO:-14400} $PY tests/mmlu_sglang_vs_vllm_bench_eagle4.py --algorithm DFLASH --tp-size 4 \
  --draft "$DRAFT" --draft-tokens $DT --max-new-tokens ${NEW:-128} --warmups ${WARMUPS:-1} --iterations 1 \
  --context-length 2048 --cases ${CASES:-5} --reference ${REF:-$W/results/qwen-tp4-gdndev2.json} $EXTRA \
  --output $O/dflash-tp4-$TAG.json > $O/dflash-tp4-$TAG.log 2>&1
echo "DFLASH_DONE rc=$?"
