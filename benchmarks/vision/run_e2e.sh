#!/bin/bash
# Image-conditioned generation vs the HF fp32 references (tests/sglang_vision_e2e.py), pinned to cards.
# usage: run_e2e.sh <tag> <tp> <cards e.g. 2 or 2,3> [model] [ref dir]
set +u; source /etc/bashrc >/dev/null 2>&1
TAG=$1; TP=$2; CARDS=$3; MODEL=${4:-google/gemma-4-26B-A4B-it}; REF=${5:-ref}
W=${W:-/home/galbloch/sgl-tp/fin-vision}; cd $W
export PYTHONNOUSERSITE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TORCH_DEVICE_BACKEND_AUTOLOAD=0 HF_HOME=/home/galbloch/ DTLOG_LEVEL=info
export SPYRE_DEVICES=$CARDS SPYRE_REQUIRE_PINNED_CARDS=1 AIU_WORLD_SIZE=$TP E2E_TP=$TP SGLANG_SPYRE_VISION=1
export SPYRE_COMMS_SESSION_DIR=ibm.spyrecomms.$(id -u).vision-e2e-$$-cards-${CARDS//,/-}
unset SPYRE_KERNEL_CACHE
export PYTHONPATH=$W/src:$PYTHONPATH
want=$(for c in ${CARDS//,/ }; do v=AIU_WORLD_RANK_$c; echo ${!v}; done | sort -u | tr '\n' ' ')
fd=10; for c in $(echo ${CARDS//,/ } | tr ' ' '\n' | sort -n); do eval "exec $fd>/tmp/spyre-card$c.lock"; flock $fd; fd=$((fd+1)); done
echo "locked $CARDS want [$want]"; cat $W/src/COMMIT 2>/dev/null
LOG=$W/logs/e2e-$TAG.full.log
setsid timeout 7200 /home/galbloch/sgl-tp/sgl-venv/bin/python tests/sglang_vision_e2e.py $MODEL $REF results/e2e-$TAG.json \
  images/coco_000000039769.jpg images/coco_000000000139.jpg images/coco_000000005529.jpg images/coco_000000001000.jpg > $LOG 2>&1 &
SP=$!
while kill -0 $SP 2>/dev/null; do
  for b in $(grep -ao 'Opened: SEN:VFIO:TYPE1:[0-9a-f:.]*' $LOG | awk -F: '{print $(NF-2)":"$(NF-1)":"$NF}' | sort -u); do
    case " $want " in *" $b "*) ;; *) echo "WRONG CARD OPENED: $b"; kill -9 -- -$SP; exit 6;; esac
  done
  sleep 2
done
grep -ao 'Opened: SEN:VFIO:TYPE1:[0-9a-f:.]*' $LOG | sort | uniq -c
grep -aE '^\{"image|E2E_DONE|Error' $LOG | cut -c1-400
echo "E2E_EXIT"
