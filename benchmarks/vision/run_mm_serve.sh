#!/bin/bash
# Upstream multimodal-serve-tests.yaml serve_gemma4-26b-a4b-it_tp4_mm_random, one leg.
# usage: run_mm_serve.sh <sglang|vllm> <tp> <cards e.g. 2,3 | 0,1,2,3> <num_prompts> <tag>
# Client is the SAME for both legs: si-base (spyre-inference 3dfe784) `vllm bench serve`, seed 0,
# random-mm 1 image 2048x2048, input-len 8192, output-len 128, ignore-eos, max-concurrency 4.
set +u; source /etc/bashrc >/dev/null 2>&1
LEG=$1; TP=$2; CARDS=$3; NP=${4:-200}; TAG=${5:-run}
HERE=$(cd $(dirname $0); pwd)
W=${W:-/home/galbloch/sgl-tp/fin-vision}; SRC=${SRC:-$W/src}; SI=${SI:-/home/galbloch/sgl-tp/fin-perf/si-base}
M=google/gemma-4-26B-A4B-it; PORT=$((31000 + RANDOM % 1000)); OUT=$W/results/serve-$LEG-tp$TP-$TAG
mkdir -p $OUT
export PYTHONNOUSERSITE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HOME=/home/galbloch/ DTLOG_LEVEL=error
export SPYRE_DEVICES=$CARDS SPYRE_REQUIRE_PINNED_CARDS=1
unset SPYRE_KERNEL_CACHE
export VLLM_CACHE_ROOT=/tmp/fin-vision-vllm-$LEG
[ "$LEG" = vllm ] && export TORCHINDUCTOR_CACHE_DIR=/tmp/fin-vision-ind-vllm
if [ "$LEG" = sglang ]; then
  export TORCH_DEVICE_BACKEND_AUTOLOAD=0 SGLANG_SPYRE_VISION=1 PYTHONPATH=$SRC:$PYTHONPATH
  SERVER="/home/galbloch/sgl-tp/sgl-venv/bin/python $HERE/launch_sglang_spyre.py --model-path $M --device cpu --attention-backend spyre_paged --dtype float16 --page-size 128 --context-length 32768 --tp-size $TP --max-running-requests 4 --max-total-tokens 65536 --chunked-prefill-size 512 --disable-radix-cache --disable-cuda-graph --host 127.0.0.1 --port $PORT --log-level warning"
else
  SERVER="$SI/.venv/bin/vllm serve $M --load-format auto --tensor-parallel-size $TP --max-model-len 32768 --host 127.0.0.1 --port $PORT"
fi
LOCKS=$(for c in ${CARDS//,/ }; do echo /tmp/spyre-card$c.lock; done | sort)
wrap=""; for l in $LOCKS; do wrap="$wrap flock $l"; done
# pf2 cannot be recreated (unpullable image): refuse to start a model load with < 300 GB host RAM available.
avail=$(free -g | awk "/Mem:/{print \$7}"); echo "host avail ${avail} GB"; [ "$avail" -ge 300 ] || { echo "LOW HOST MEMORY, not starting"; exit 4; }
echo "server: $SERVER"; date
$wrap bash -c "
  setsid $SERVER > $OUT/server.log 2>&1 &
  SP=\$!
  # The device selection line prints before the card opens: verify the pinning, kill on a mismatch.
  want=\$(for c in ${CARDS//,/ }; do v=AIU_WORLD_RANK_\$c; echo \${!v}; done | sort | tr '\\n' ' ')
  for i in \$(seq 120); do n=\$(grep -c 'device selection' $OUT/server.log); [ \$n -ge $TP ] && break; sleep 2; done
  got=\$(grep -o 'pcie_address=[^ ]*' $OUT/server.log | cut -d= -f2 | sort | tr '\\n' ' ')
  echo "pinning: want [\$want] got [\$got]"
  [ "\$want" = "\$got" ] || { echo PINNING_MISMATCH; kill -9 -- -\$SP; exit 6; }
  for i in \$(seq 720); do curl -sf http://127.0.0.1:$PORT/health >/dev/null && break; kill -0 \$SP 2>/dev/null || break; sleep 5; done
  echo health after \$((i*5))s; date
  grep "device selection" $OUT/server.log
  curl -sf http://127.0.0.1:$PORT/health >/dev/null || { echo SERVER_NOT_HEALTHY; tail -20 $OUT/server.log; kill -9 -- -\$SP 2>/dev/null; exit 5; }
  $SI/.venv/bin/vllm bench serve --backend openai-chat --endpoint /v1/chat/completions --base-url http://127.0.0.1:$PORT \
    --model $M --tokenizer $M --dataset-name random-mm --seed 0 --ignore-eos \
    --percentile-metrics ttft,tpot,itl,e2el --metric-percentiles 99,100 --max-concurrency 4 --num-prompts $NP \
    --random-input-len 8192 --random-output-len 128 \
    --random-mm-limit-mm-per-prompt '{\"image\": 1, \"video\": 0}' --random-mm-bucket-config '{(2048, 2048, 1): 1}' \
    --save-result --result-dir $OUT --result-filename bench.json > $OUT/bench.log 2>&1
  echo bench rc=\$?; date
  kill -- -\$SP; sleep 20; kill -9 -- -\$SP 2>/dev/null
"
echo SERVE_DONE
