#!/bin/bash
# Upstream multimodal-serve-tests.yaml serve_gemma4-26b-a4b-it_tp4_mm_random, one leg.
# usage: run_mm_serve.sh <sglang|vllm> <tp> <cards e.g. 2,3 | 0,1,2,3> <num_prompts> <tag>
# Client is the SAME for both legs: si-base (spyre-inference 3dfe784) `vllm bench serve`, seed 0,
# random-mm 1 image 2048x2048, input-len 8192, output-len 128, ignore-eos, max-concurrency 4.
# Card safety (pf2 is multi-tenant): flocks of exactly the pinned cards; SPYRE_DEVICES +
# AIU_WORLD_SIZE + own SPYRE_COMMS_SESSION_DIR (spyre-inference parallel.py job_env); every
# senlib "Opened:" line is checked against AIU_WORLD_RANK_<card>, the group killed on a mismatch.
set +u; source /etc/bashrc >/dev/null 2>&1
LEG=$1; TP=$2; CARDS=$3; NP=${4:-200}; TAG=${5:-run}
HERE=$(cd $(dirname $0); pwd)
W=${W:-/home/galbloch/sgl-tp/fin-vision}; SRC=${SRC:-$W/src}; SI=${SI:-/home/galbloch/sgl-tp/fin-perf/si-base}
# pf runs the new-RPM stack (pf3 venvs); pf2 the legacy sgl-venv
if [ "${HOSTNAME:-}" = galbloch-spyre-dev-pf ]; then DEF_SGLPY=/home/galbloch/sgl-tp/pf3/sgl-venv/bin/python; DEF_VLLM=/home/galbloch/sgl-tp/pf3/si-venv/bin/vllm
else DEF_SGLPY=/home/galbloch/sgl-tp/sgl-venv/bin/python; DEF_VLLM=$SI/.venv/bin/vllm; fi
SGLPY=${SGLPY:-$DEF_SGLPY}; VLLM=${VLLM:-$DEF_VLLM}
M=${MODEL:-google/gemma-4-26B-A4B-it}; PORT=$((31000 + RANDOM % 1000)); OUT=$W/results/serve-$LEG-tp$TP-$TAG
mkdir -p $OUT
[ "${HOSTNAME:-}" = galbloch-spyre-dev-pf ] && { for i in $(seq 240); do [ -e /home/galbloch/sgl-tp/QUIET_PF3 ] || [ -e /home/galbloch/sgl-tp/QUIET_PF2 ] || break; sleep 30; done; }  # QUIET_PF3/QUIET_PF2: timing on the same node
ncards=$(echo $CARDS | tr ',' '\n' | grep -c .); [ "$ncards" = "$TP" ] || { echo "CARDS must name $TP cards"; exit 2; }
export PYTHONNOUSERSITE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HOME=/home/galbloch/ DTLOG_LEVEL=info
export SPYRE_DEVICES=$CARDS SPYRE_REQUIRE_PINNED_CARDS=1 AIU_WORLD_SIZE=$TP
export SPYRE_COMMS_SESSION_DIR=ibm.spyrecomms.$(id -u).vision-$$-cards-${CARDS//,/-}
unset SPYRE_KERNEL_CACHE
export VLLM_CACHE_ROOT=/tmp/fin-vision-vllm-$LEG
[ "$LEG" = vllm ] && export TORCHINDUCTOR_CACHE_DIR=/tmp/fin-vision-ind-vllm
if [ "$LEG" = sglang ]; then
  # Prefix cache ON by default, as vLLM/spyre-inference (prefix caching on); RADIX=0 = the old --disable-radix-cache.
  [ "${RADIX:-1}" = 1 ] && RADIX_FLAG="" || RADIX_FLAG="--disable-radix-cache"
  export TORCH_DEVICE_BACKEND_AUTOLOAD=0 SGLANG_SPYRE_VISION=1 PYTHONPATH=$SRC:$PYTHONPATH
  SERVER="$SGLPY $HERE/launch_sglang_spyre.py --model-path $M --device cpu --attention-backend spyre_paged --dtype float16 --page-size 128 --context-length 32768 --tp-size $TP --max-running-requests 4 --max-total-tokens 65536 --chunked-prefill-size 512 $RADIX_FLAG --disable-decode-cuda-graph --disable-prefill-cuda-graph --host 127.0.0.1 --port $PORT --log-level warning --skip-server-warmup ${EXTRA_SERVER:-}"
else
  SERVER="$VLLM serve $M --load-format auto --tensor-parallel-size $TP --max-model-len 32768 --host 127.0.0.1 --port $PORT"
fi
want=$(for c in ${CARDS//,/ }; do v=AIU_WORLD_RANK_$c; echo ${!v}; done | sort -u | tr '\n' ' ')
avail=$(free -g | awk '/Mem:/{print $7}'); echo "host avail ${avail} GB"; [ "$avail" -ge 300 ] || { echo "LOW HOST MEMORY, not starting"; exit 4; }
fd=10; for c in $(echo ${CARDS//,/ } | tr ' ' '\n' | sort -n); do eval "exec $fd>/tmp/spyre-card$c.lock"; flock $fd; fd=$((fd+1)); done
sysfs() { for b in $(for c in 0 1 2 3; do v=AIU_WORLD_RANK_$c; echo ${!v}; done); do echo -n "$b=$(cat /sys/bus/pci/devices/$b/enable) "; done; echo; }
for b in $want; do [ "$(cat /sys/bus/pci/devices/$b/enable)" = 0 ] || { echo "card $b already held (enable=1)"; exit 7; }; done
echo "sysfs enable before: $(sysfs)"
echo "locked cards $CARDS; want BDFs [$want]"; echo "server: $SERVER"; date
setsid $SERVER > $OUT/server.log 2>&1 < /dev/null &
SP=$!
bad_open() {  # any card opened that is not ours?
  for b in $(grep -ao 'Opened: SEN:VFIO:TYPE1:[0-9a-f:.]*' $OUT/server.log | awk -F: '{print $(NF-2)":"$(NF-1)":"$NF}' | sort -u); do
    case " $want " in *" $b "*) ;; *) echo "$b";; esac
  done
}
for i in $(seq ${READY_POLLS:-5400}); do  # 2 s polls: up to 3 h of startup compile
  b=$(bad_open); [ -n "$b" ] && { echo "WRONG CARD OPENED: $b"; kill -9 -- -$SP; exit 6; }
  curl -sf -m 10 http://127.0.0.1:$PORT/v1/models >/dev/null && break
  kill -0 $SP 2>/dev/null || break
  sleep 2
done
# /v1/models, not /health: SGLang's /health runs a generation and fails after 20 s while it compiles.
echo "ready after $((i*2))s"; date
echo "sysfs enable after open: $(sysfs)"
# (rank env: see the "device selection" lines; /proc/<pid>/environ of a setproctitle-renamed
#  process like sglang::scheduler_TP0 is overwritten by the title and does not show it)
grep -a "device selection" $OUT/server.log; grep -ao 'Opened: SEN:VFIO:TYPE1:[0-9a-f:.]*' $OUT/server.log | sort | uniq -c
curl -sf -m 30 http://127.0.0.1:$PORT/v1/models >/dev/null || { echo SERVER_NOT_HEALTHY; tail -20 $OUT/server.log; kill -9 -- -$SP 2>/dev/null; exit 5; }
$VLLM bench serve --backend openai-chat --endpoint /v1/chat/completions --base-url http://127.0.0.1:$PORT \
  --model $M --tokenizer $M --dataset-name random-mm --seed 0 --ignore-eos \
  --percentile-metrics ttft,tpot,itl,e2el --metric-percentiles 99,100 --max-concurrency 4 --num-prompts $NP --num-warmups ${WARMUPS:-8} \
  --random-input-len 8192 --random-output-len 128 \
  --random-mm-limit-mm-per-prompt '{"image": 1, "video": 0}' --random-mm-bucket-config '{(2048, 2048, 1): 1}' \
  --save-result --result-dir $OUT --result-filename bench.json > $OUT/bench.log 2>&1
echo "bench rc=$?"; date
b=$(bad_open); [ -n "$b" ] && echo "WRONG CARD OPENED (late): $b"
kill -- -$SP; sleep 20; kill -9 -- -$SP 2>/dev/null
echo "sysfs enable after exit: $(sysfs)"
echo SERVE_DONE
