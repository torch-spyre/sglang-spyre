#!/bin/bash
# Radix ON vs OFF for image serving: one SGLang server leg + benchmarks/vision/radix_mm_client.py.
# usage: run_radix_mm.sh <on|off> <tp> <cards e.g. 0,1> <tag>
# env: MODEL (default google/gemma-4-26B-A4B-it), REF (HF reference dir for the e2e phase), PHASES,
#      EXTRA_SERVER (default --enable-mixed-chunk, the vision serve config), W (work dir), SRC (snapshot).
# Card safety (shared pod): all-or-nothing flock -n of exactly the pinned cards (retry every 3 min),
# SPYRE_DEVICES + AIU_WORLD_SIZE + own SPYRE_COMMS_SESSION_DIR, sysfs enable checks before/after, every
# senlib "Opened:" checked against AIU_WORLD_RANK_<card> (group killed on a mismatch), QUIET_PF3 / QUIET_PF2 honored.
set +u; source /etc/bashrc >/dev/null 2>&1
RADIX=$1; TP=$2; CARDS=$3; TAG=${4:-run}
HERE=$(cd $(dirname $0); pwd)
W=${W:-/home/galbloch/sgl-tp/fin-radix-vision}; SRC=${SRC:-$W/src}
SGLPY=${SGLPY:-/home/galbloch/sgl-tp/pf3/sgl-venv/bin/python}
M=${MODEL:-google/gemma-4-26B-A4B-it}; PORT=$((32000 + RANDOM % 1000)); OUT=$W/results/radix-$TAG-$RADIX
mkdir -p $OUT $W/logs
ncards=$(echo $CARDS | tr ',' '\n' | grep -c .); [ "$ncards" = "$TP" ] || { echo "CARDS must name $TP cards"; exit 2; }
export PYTHONNOUSERSITE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HOME=/home/galbloch/ DTLOG_LEVEL=info
export SPYRE_DEVICES=$CARDS SPYRE_REQUIRE_PINNED_CARDS=1 AIU_WORLD_SIZE=$TP
export SPYRE_COMMS_SESSION_DIR=ibm.spyrecomms.$(id -u).rv$$  # short: spyre-comms puts unix sockets under $TMPDIR/<session>/wireup (88-byte budget)
export TORCH_DEVICE_BACKEND_AUTOLOAD=0 SGLANG_SPYRE_VISION=1 PYTHONPATH=$SRC:$PYTHONPATH
export TMPDIR=/tmp/rv$$; mkdir -p $TMPDIR
unset SPYRE_KERNEL_CACHE SPYRE_GUARD_SKIP
case $RADIX in on) RFLAG="";; off) RFLAG="--disable-radix-cache";; *) echo "on|off"; exit 2;; esac
SERVER="$SGLPY $HERE/launch_sglang_spyre.py --model-path $M --device cpu --attention-backend spyre_paged --dtype float16 --page-size 128 --context-length 8192 --tp-size $TP --max-running-requests 4 --max-total-tokens 65536 --chunked-prefill-size 512 $RFLAG --enable-cache-report --disable-decode-cuda-graph --disable-prefill-cuda-graph --host 127.0.0.1 --port $PORT --log-level info --skip-server-warmup ${EXTRA_SERVER---enable-mixed-chunk}"
want=$(for c in ${CARDS//,/ }; do v=AIU_WORLD_RANK_$c; echo ${!v}; done | sort -u | tr '\n' ' ')
sysfs() { for c in 0 1 2 3; do v=AIU_WORLD_RANK_$c; echo -n "${!v}=$(cat /sys/bus/pci/devices/${!v}/enable) "; done; echo; }
quiet_wait() { while [ -e /home/galbloch/sgl-tp/QUIET_PF3 ] || [ -e /home/galbloch/sgl-tp/QUIET_PF2 ]; do sleep 60; done; }  # pf, pf2, pf3 share a node
quiet_wait
avail=$(free -g | awk '/Mem:/{print $7}'); echo "host avail ${avail} GB"; [ "$avail" -ge 300 ] || { echo "LOW HOST MEMORY, not starting"; exit 4; }
while :; do  # all-or-nothing, ascending, never block on one lock while holding another
  ok=1; fd=10; opened=""
  for c in $(echo ${CARDS//,/ } | tr ' ' '\n' | sort -n); do
    eval "exec $fd>/tmp/spyre-card$c.lock"; opened="$opened $fd"
    flock -n $fd || { ok=0; break; }; fd=$((fd+1))
  done
  [ $ok = 1 ] && break
  for f in $opened; do eval "exec $f>&-"; done
  echo "card locks busy, retry in 180 s"; sleep 180; quiet_wait
done
for b in $want; do [ "$(cat /sys/bus/pci/devices/$b/enable)" = 0 ] || { echo "card $b already held (enable=1)"; exit 7; }; done
echo "sysfs enable before: $(sysfs)"; echo "locked cards $CARDS; want BDFs [$want]"; cat $SRC/COMMIT
md5sum $SRC/sglang_spyre_backend/vision/*.py $SRC/sglang_spyre_backend/model_wrapper.py | sed "s#$SRC/##"
echo "server: $SERVER"; date -u
setsid $SERVER > $OUT/server.log 2>&1 < /dev/null &
SP=$!
bad_open() {
  for b in $(grep -ao 'Opened: SEN:VFIO:TYPE1:[0-9a-f:.]*' $OUT/server.log | awk -F: '{print $(NF-2)":"$(NF-1)":"$NF}' | sort -u); do
    case " $want " in *" $b "*) ;; *) echo "$b";; esac
  done
}
watch_cards() { while kill -0 $SP 2>/dev/null; do b=$(bad_open); [ -n "$b" ] && { echo "WRONG CARD OPENED: $b"; kill -9 -- -$SP; }; sleep 2; done; }
watch_cards & WP=$!
for i in $(seq 2700); do
  curl -sf -m 10 http://127.0.0.1:$PORT/v1/models >/dev/null && break
  kill -0 $SP 2>/dev/null || break
  sleep 2
done
echo "ready after $((i*2))s"; date -u; echo "sysfs enable after open: $(sysfs)"
grep -a "device selection" $OUT/server.log; grep -ao 'Opened: SEN:VFIO:TYPE1:[0-9a-f:.]*' $OUT/server.log | sort | uniq -c
if curl -sf -m 30 http://127.0.0.1:$PORT/v1/models >/dev/null; then
  $SGLPY $HERE/radix_mm_client.py --url http://127.0.0.1:$PORT --model $M --out $OUT/client.json \
    --phases ${PHASES:-e2e,seq,conc} ${REF:+--ref-dir $REF} --images ${IMAGES:-$W/images/coco_000000039769.jpg $W/images/coco_000000000139.jpg $W/images/coco_000000005529.jpg $W/images/coco_000000001000.jpg} \
    > $OUT/client.log 2>&1
  echo "client rc=$?"
else
  echo SERVER_NOT_HEALTHY; tail -30 $OUT/server.log
fi
date -u
b=$(bad_open); [ -n "$b" ] && echo "WRONG CARD OPENED (late): $b"
kill -- -$SP 2>/dev/null; sleep 30; kill -9 -- -$SP 2>/dev/null; kill $WP 2>/dev/null
grep -ac 'cached-token' $OUT/server.log | sed 's/^/prefill log lines: /'
sleep 5; echo "sysfs enable after exit: $(sysfs)"
grep -aE 'Traceback|Error' $OUT/server.log | head -5
echo RADIX_LEG_DONE
