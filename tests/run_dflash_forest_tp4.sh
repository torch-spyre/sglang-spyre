#!/bin/bash
# E4: the STF bs16 forest on Spyre (SPYRE_DFLASH=1 SPYRE_DFLASH_FOREST=1, sglang_spyre_backend.dflash_forest).
# Qwen3.8-27B TP4 + z-lab/Qwen3.8-27B-DFlash2, adaptive 8-node trees, split drafting, delta-form forest GDN verify.
# The bench is tests/dflash_forest_bench.py. Card owner only (pf).
# Env:
#   TAG (default forest); BS (default "1,16"); NEW (default 128); WAVES (default 2); CASES (default 5)
#   DELTA (SPYRE_GDN_TREE_DELTA, default 1); FOLD (default 1: SPYRE_GDN_TREE_DELTA_DEFER=1, the fold2 deferred commit at B=1; B>1 then takes the node path); GDN (SPYRE_GDN_DEVICE, default 1); KEPT (the bs1 stack's kept.env)
#   REF (B=1 spec-free record with output_ids, default agent-harness/results/eagle-tp4-img93-nospeclp.json)
#   NOSPEC=1 (the same waves spec-free); LOGPROBS=1; TMO (s, default 14400)
#   ARGMAX (default 1 since 2026-11-26; 0 = the full-logits verify): SPYRE_DFLASH_FOREST_DEVICE_ARGMAX=1 + SPYRE_DEVICE_LM_HEAD=1 (verify ids from 16-row chunk-stats pieces,
#     no full-logits D2H; LOGPROBS=1 rounds keep the logits path by design)
#   SRC (default agent-b16/src); KV_MULT (default 1: max_total_tokens = (B+1) x ctx x KV_MULT; 2 faulted forest NOSPEC on the card)
#   REFILL=N: after the waves, N requests kept B in flight (serving throughput without the per-wave drain tail)
# Writes $SRC/results/forest-tp4-$TAG.{json,log,rounds.jsonl}.
set +u
source /etc/bashrc >/dev/null 2>&1
set -u
W=/home/galbloch/sgl-tp; SRC=${SRC:-$W/agent-b16/src}; O=$SRC/results; TAG=${TAG:-forest}
PY=${PY:-$W/eagle-venv/bin/python}
DRAFT=${DRAFT:-/home/galbloch/hub/models--z-lab--Qwen3.8-27B-DFlash2/snapshots/50307d4c4cde6860d4eee73e2547cd786fe8e8a4}
KEPT=${KEPT:-$W/eat/iters/02/lander/kept.env}
REF=${REF:-$W/agent-harness/results/eagle-tp4-img93-nospeclp.json}
mkdir -p $O
[ -f $SRC/tests/dflash_forest_bench.py ] || { echo "run_dflash_forest_tp4: bench missing in $SRC"; exit 2; }
[ -f $SRC/sglang_spyre_backend/dflash_forest.py ] || { echo "run_dflash_forest_tp4: dflash_forest.py missing"; exit 2; }
[ -f "$REF" ] || { echo "run_dflash_forest_tp4: reference $REF missing"; exit 2; }
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONNOUSERSITE=1 TORCH_DEVICE_BACKEND_AUTOLOAD=0 HF_HOME=/home/galbloch/ \
  SPYRE_GDN_DEVICE=${GDN:-1} PYTHONPATH=$SRC:$SRC/tests
unset SPYRE_KERNEL_CACHE SPYRE_KERNEL_CACHE_DIR SPYRE_DFLASH_TREE SPYRE_GDN_TREE_DELTA_DEFER
[ "${FOLD:-1}" = 1 ] && export SPYRE_GDN_TREE_DELTA_DEFER=1  # default 1 (2026-11-26): B=1 fold2 deferred commit; the explicit V1 + c1x8d* path is wrong on the card
if [ -f "$KEPT" ]; then for kv in $(cat "$KEPT"); do export "$kv"; done; fi
[ "${DELTA:-1}" = 1 ] && export SPYRE_GDN_TREE_DELTA=1
[ "${ARGMAX:-1}" = 1 ] && export SPYRE_DFLASH_FOREST_DEVICE_ARGMAX=1 SPYRE_DEVICE_LM_HEAD=1
EXTRA=""
[ "${NOSPEC:-0}" = 1 ] && EXTRA="$EXTRA --no-spec"
[ "${LOGPROBS:-0}" = 1 ] && EXTRA="$EXTRA --logprobs"
[ "${LOGPROBS_PASS:-0}" = 1 ] && EXTRA="$EXTRA --logprobs-pass"  # untimed top-2 reference waves after the timed ones
[ -n "${BENCH:-}" ] && EXTRA="$EXTRA --bench $BENCH"  # batch_scaler: BENCH=realistic (SPAB K1)
cd $SRC
echo "run_dflash_forest_tp4: TAG=$TAG BS=${BS:-1,16} NEW=${NEW:-128} REF=$REF kept=$(cat $KEPT 2>/dev/null) $(env | grep -E '^SPYRE_(DFLASH|GDN|DEVICE)' | sort | tr '\n' ' ')"
timeout ${TMO:-14400} $PY tests/dflash_forest_bench.py --tp-size 4 --draft "$DRAFT" --batch-sizes ${BS:-1,16} \
  --max-new-tokens ${NEW:-128} --waves ${WAVES:-2} --context-length 2048 --cases ${CASES:-5} --draft-tokens 8 \
  --kv-mult ${KV_MULT:-1} --refill ${REFILL:-0} --reference "$REF" $EXTRA --output $O/forest-tp4-$TAG.json > $O/forest-tp4-$TAG.log 2>&1
echo "FOREST_DONE rc=$?"
