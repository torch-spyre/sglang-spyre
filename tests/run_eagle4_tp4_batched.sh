#!/bin/bash
# Batched EAGLE-4 serve bench (iter 03): B concurrent requests through sgl.Engine (EAGLE_HARNESS on sglang-spyre),
# Qwen3.8-27B TP4 + EAGLE-Corp/Qwen3.8-27B-EAGLE4, the pinned MMLU items (request i takes item i % CASES).
# Reports aggregate and per-user tok/s per batch size (tests/eagle4_batched_bench.py).
# Env: TAG, BS (batch sizes, default "1,4,8"; the engine admits max(BS)), NEW (tokens, default 128), WAVES (timed
# waves per B, default 2), HCFG (default serve), NOSPEC=1 (batched spec-free decode), REF (B=1 record of the same
# stack, default results/eagle-tp4-$REFTAG.json), GDN (SPYRE_GDN_DEVICE, default 1), DT/STEPS/TOPK, TMO,
# FRESH_CACHE (default 1). The SPYRE_* flags of the bs1 stack (kept.env) pass through the environment unchanged.
source /etc/bashrc >/dev/null 2>&1
W=/home/galbloch/sgl-tp; SRC=${SRC:-$W/agent-harness}; O=$SRC/results; TAG=${TAG:-batched}
PY=${PY:-$W/eagle-venv/bin/python}
CACHE_ROOT=${CACHE_ROOT:-$W/eat/cost-cache}; DEFAULT_CACHE=${DEFAULT_CACHE:-$HOME/.cache/eagle-harness/costs}
mkdir -p $O
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONNOUSERSITE=1 TORCH_DEVICE_BACKEND_AUTOLOAD=0 HF_HOME=/home/galbloch/ SPYRE_GDN_DEVICE=${GDN:-1} PYTHONPATH=$SRC
unset SPYRE_KERNEL_CACHE
export SPYRE_EAGLE_PHASES=${PHASES:-1}
cd $SRC
# Validate before any model load (TP harness rule): the client, the reference.
[ -f tests/eagle4_batched_bench.py ] || { echo "run_eagle4_tp4_batched: tests/eagle4_batched_bench.py missing in $SRC"; exit 2; }
REF=${REF:-$O/eagle-tp4-${REFTAG:-nospec128}.json}
[ -f "$REF" ] || { echo "run_eagle4_tp4_batched: reference $REF missing (set REF= or REFTAG=)"; exit 2; }
HCFG=${HCFG:-'{"mode": "serve"}'}
if [ "${NOSPEC:-0}" != 1 ]; then
  CC=$CACHE_ROOT/$TAG
  HCFG=$($PY -c 'import json,sys; c=json.loads(sys.argv[1]); c.setdefault("cost_cache", sys.argv[2]); print(json.dumps(c))' "$HCFG" "$CC") || exit 2
  CC=$($PY -c 'import json,sys; print(json.loads(sys.argv[1])["cost_cache"])' "$HCFG")
  if [ "${FRESH_CACHE:-1}" = 1 ] && [ "$CC" = "$CACHE_ROOT/$TAG" ]; then rm -rf "$CC"; fi
  mkdir -p "$CC"
  if [ "${KEEP_DEFAULT_CACHE:-0}" != 1 ] && [ "$CC" != "$DEFAULT_CACHE" ]; then
    for f in "$DEFAULT_CACHE"/*.json; do [ -e "$f" ] && echo "run_eagle4_tp4_batched: deleting stale default cost cache $f" && rm -f "$f"; done
  fi
fi
echo "run_eagle4_tp4_batched: TAG=$TAG BS=${BS:-1,4,8} NEW=${NEW:-128} HCFG=$HCFG REF=$REF $(env | grep -E '^SPYRE_' | grep -v ROUND_LOG | sort | tr '\n' ' ')"
EXTRA=""; [ "${NOSPEC:-0}" = 1 ] && EXTRA="--no-spec"
[ "${LOGPROBS:-0}" = 1 ] && EXTRA="$EXTRA --logprobs"
[ -n "${BENCH:-}" ] && EXTRA="$EXTRA --bench $BENCH"  # realistic / realistic16 (rotating waves)
timeout ${TMO:-14400} $PY tests/eagle4_batched_bench.py --tp-size 4 --batch-sizes ${BS:-1,4,8} \
  --max-new-tokens ${NEW:-128} --waves ${WAVES:-2} --context-length 2048 --cases ${CASES:-5} \
  --draft-tokens ${DT:-16} --steps ${STEPS:-12} --topk ${TOPK:-4} \
  --harness-config "$HCFG" --reference "$REF" $EXTRA \
  --output $O/eagle-tp4-$TAG.json > $O/eagle-tp4-$TAG.log 2>&1
echo "EAGLE_BATCHED_DONE rc=$?"
