#!/bin/bash
# SGLang parity leg: sglang serve (Spyre backend) + the SAME vllm bench serve client as the vLLM leg.
# The vLLM leg is spyre-inference's own `make perf-tests BENCH_TYPES=serve BENCH_CONFIGS_DIR=<dir with
# serve-tests.yaml from this directory>` (serve_granite33-8b_tp4_cics). Both legs replay one trace
# (SPYRE_CICS_DATASET, or make_cics_like_trace.py's stand-in) at concurrency 4 with identical client flags.
# logprob_probe.py (PROBE=1) checks greedy outputs against the vLLM server's (run-vllm-probe.sh) with a near-tie rule.
# usage: run-sgl.sh <tag>   env: SGLVENV SRC CLIENT_PY OUT NUM (100) WARM (1: warm-up pass + /flush_cache)
#        RADIX (1) BTEMP ("" = recipe default; 0 = greedy+save-detailed) EXTRA_SERVER, PORT (30000)
set +u; source /etc/bashrc >/dev/null 2>&1
HERE=$(cd $(dirname $0) && pwd)
TAG=$1; : ${SGLVENV:?} ${SRC:?} ${CLIENT_PY:?} ${OUT:?}
NUM=${NUM:-100}; WARM=${WARM:-1}; RADIX=${RADIX:-1}; PORT=${PORT:-30000}
MODEL=ibm-granite/granite-3.3-8b-instruct; REV=51dd4bc2ade4059a6bd87649d68aa11e4fb2529b
TRACE=${TRACE:-/home/galbloch/sgl-tp/fin-perf/cics_like_100.jsonl}
export PYTHONNOUSERSITE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HOME=/home/galbloch/ PYTHONPATH=$SRC
export TORCH_DEVICE_BACKEND_AUTOLOAD=0 SGLANG_FORCE_DEVICE_SPYRE=1 DTLOG_LEVEL=error
unset SPYRE_KERNEL_CACHE
mkdir -p $OUT; cd $OUT
# card occupancy via PCI enable of this pod's own vfio groups (RULES.md: /proc fds do not show it)
cards_held() { for g in $(ls /dev/vfio | grep -v vfio); do cat /sys/bus/pci/devices/$(ls /sys/kernel/iommu_groups/$g/devices)/enable; done | grep -c 1; }
n=$(cards_held)
echo "own cards held before: $n load: $(cat /proc/loadavg)"; [ "$n" = 0 ] || { echo "CARDS BUSY"; exit 3; }
$SGLVENV/bin/python -c "import sglang_spyre_backend as m, sglang; print('backend', m.__file__, 'sglang', sglang.__version__)"
( cd $SRC && find sglang_spyre_backend -name "*.py" | sort | xargs md5sum ) > $TAG-src.md5
RFLAG=""; [ "$RADIX" = 1 ] || RFLAG="--disable-radix-cache"
env | grep -E "^SPYRE_|^SGLANG_" | sort > $TAG-env.txt
SCMD="$SGLVENV/bin/python -m sglang_spyre_backend.launch_server --model-path $MODEL --revision $REV --served-model-name $MODEL \
 --tp-size 4 --max-running-requests 4 --chunked-prefill-size 512 --context-length 8192 \
 --device cpu $RFLAG \
 --host 127.0.0.1 --port $PORT --log-level info --skip-server-warmup --max-total-tokens ${MAXTOK:-131072} $EXTRA_SERVER"
echo "$SCMD" > $TAG-server.cmd
t0=$(date +%s)
setsid $SCMD > $TAG-server.log 2>&1 < /dev/null &
SPID=$!
cleanup() { kill -TERM -$SPID 2>/dev/null; sleep 5; kill -9 -$SPID 2>/dev/null; pkill -9 -f "sglang::" 2>/dev/null; }
trap cleanup EXIT
# memory guard: pods have no memory limit, so a runaway host allocation OOMs the node (pf, 2026-12-13)
( while kill -0 $SPID 2>/dev/null; do a=$(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo)
  [ "$a" -lt 150 ] && { echo "MEMGUARD: MemAvailable ${a}G, killing server" >> $TAG-server.log; kill -9 -$SPID; }
  sleep 2; done ) &
until curl -s -m 5 http://127.0.0.1:$PORT/v1/models | grep -q "$MODEL"; do
  sleep 10; kill -0 $SPID 2>/dev/null || { echo "SERVER DIED"; tail -30 $TAG-server.log; exit 4; }
  [ $(( $(date +%s) - t0 )) -gt 7200 ] && { echo "SERVER TIMEOUT"; exit 5; }
done
echo "server up after $(( $(date +%s) - t0 )) s"
BENCH="env VLLM_PLUGINS=none $CLIENT_PY -m vllm.entrypoints.cli.main bench serve --backend openai --base-url http://127.0.0.1:$PORT \
 --model $MODEL --tokenizer $MODEL --dataset-name custom --dataset-path $TRACE --custom-output-len -1 --ignore-eos \
 --disable-shuffle --endpoint /v1/completions --percentile-metrics ttft,tpot,itl,e2el --metric-percentiles 99,100 \
 --max-concurrency 4 --skip-chat-template --save-result --result-dir $OUT"
[ -n "$BTEMP" ] && BENCH="$BENCH --temperature $BTEMP --save-detailed"
if [ "$WARM" = 1 ]; then
  echo "== warm-up pass $(date +%T)"
  $BENCH --num-prompts $NUM --result-filename $TAG-warm.json > $TAG-warm.log 2>&1
  tail -30 $TAG-warm.log | grep -E "Successful|Failed|Output token throughput"
  curl -s -X POST http://127.0.0.1:$PORT/flush_cache; echo " flushed"
  sleep 5
fi
echo "$BENCH --num-prompts $NUM --result-filename $TAG.json" > $TAG-bench.cmd
echo "== measured pass $(date +%T)"
mark=$(wc -l < $TAG-server.log)
$BENCH --num-prompts $NUM --result-filename $TAG.json > $TAG-bench.log 2>&1
echo "bench rc=$?"
tail -n +$mark $TAG-server.log > $TAG-server-measured.log
sed -n '/Serving Benchmark Result/,$p' $TAG-bench.log
python3 - $TAG-server-measured.log <<'PY'
import re,sys
new=cached=0
for l in open(sys.argv[1]):
    m=re.search(r"#new-token: (\d+), #cached-token: (\d+)", l)
    if m: new+=int(m.group(1)); cached+=int(m.group(2))
tot=new+cached
print(f"prefill tokens computed={new} cached={cached} hit_rate={cached/tot if tot else 0:.3f}")
PY
if [ "${PROBE:-0}" = 1 ]; then
  curl -s -X POST http://127.0.0.1:$PORT/flush_cache; echo
  python3 $HERE/logprob_probe.py http://127.0.0.1:$PORT $TRACE $OUT/$TAG-lp.json ${PROBE_N:-20} ${PROBE_TOK:-64} > $TAG-lp.log 2>&1
  echo "probe rc=$? -> $OUT/$TAG-lp.json"
fi
echo RUN_DONE
