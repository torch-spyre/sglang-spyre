#!/bin/bash
# Run one card job pinned to <cards> on a shared pod: flock -n of exactly those cards, SPYRE_DEVICES +
# AIU_WORLD_SIZE + own spyre-comms session (spyre-inference parallel.py job_env), sysfs enable checks,
# and a kill of the job on any senlib "Opened:" outside AIU_WORLD_RANK_<cards>.
# usage: run_pinned.sh <tag> <cards e.g. 1 or 2,3> <cmd...>
set +u; source /etc/bashrc >/dev/null 2>&1
TAG=$1; CARDS=$2; shift 2
W=${W:-/home/galbloch/sgl-tp/fin-vision}; cd $W
n=$(echo $CARDS | tr ',' '\n' | grep -c .)
export PYTHONNOUSERSITE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TORCH_DEVICE_BACKEND_AUTOLOAD=0 HF_HOME=/home/galbloch/ DTLOG_LEVEL=info
export SPYRE_DEVICES=$CARDS SPYRE_REQUIRE_PINNED_CARDS=1 AIU_WORLD_SIZE=$n E2E_TP=$n
export SPYRE_COMMS_SESSION_DIR=ibm.spyrecomms.$(id -u).vision$$cards${CARDS//,/-}
export PYTHONPATH=$W/src:$PYTHONPATH
unset SPYRE_KERNEL_CACHE
want=$(for c in ${CARDS//,/ }; do v=AIU_WORLD_RANK_$c; echo ${!v}; done | sort -u | tr '\n' ' ')
sysfs() { for c in 0 1 2 3; do v=AIU_WORLD_RANK_$c; echo -n "${!v}=$(cat /sys/bus/pci/devices/${!v}/enable) "; done; }
# pf shares a node with perf's pf3: wait out a QUIET window (PLAN.md) before starting anything.
if [ "${HOSTNAME:-}" = galbloch-spyre-dev-pf ]; then
  q() { [ -e /home/galbloch/sgl-tp/QUIET_PF3 ] || [ -e /home/galbloch/sgl-tp/QUIET_PF2 ]; }  # pf2/pf3 timing on the same node
  for i in $(seq ${QUIET_WAIT_POLLS:-240}); do q || break; [ $i = 1 ] && echo "QUIET_PF3/QUIET_PF2 set: waiting"; sleep 30; done
  q && { echo "QUIET_PF3/QUIET_PF2 still set: not starting"; exit 8; }
fi
avail=$(free -g | awk '/Mem:/{print $7}'); [ "$avail" -ge 300 ] || { echo "LOW HOST MEMORY ($avail GB)"; exit 4; }
fd=10; for c in $(echo ${CARDS//,/ } | tr ' ' '\n' | sort -n); do eval "exec $fd>/tmp/spyre-card$c.lock"; flock -n $fd || { echo "card$c lock busy"; exit 3; }; fd=$((fd+1)); done
for b in $want; do [ "$(cat /sys/bus/pci/devices/$b/enable)" = 0 ] || { echo "card $b already held"; exit 7; }; done
echo "sysfs before: $(sysfs)"; echo "want [$want]"; cat $W/src/COMMIT 2>/dev/null
LOG=$W/logs/pinned-$TAG.log
setsid "$@" > $LOG 2>&1 < /dev/null &
SP=$!
while kill -0 $SP 2>/dev/null; do
  for b in $(grep -ao 'Opened: SEN:VFIO:TYPE1:[0-9a-f:.]*' $LOG | awk -F: '{print $(NF-2)":"$(NF-1)":"$NF}' | sort -u); do
    case " $want " in *" $b "*) ;; *) echo "WRONG CARD OPENED: $b"; kill -9 -- -$SP; exit 6;; esac
  done
  sleep 2
done
wait $SP; echo "rc=$?"
grep -ao 'Opened: SEN:VFIO:TYPE1:[0-9a-f:.]*' $LOG | sort | uniq -c
sleep 5; echo "sysfs after: $(sysfs)"
