#!/bin/bash
# One level-batched GDN tree probe per invocation (one graph per process), card 0, kernel cache off, 900 s cap (TIMEOUT overrides).
# Refuses to start if another process holds a Spyre VFIO device.
#   tests/run_spyre_gdn_tree_levels_probe.sh level --k 1
#   tests/run_spyre_gdn_tree_levels_probe.sh level --k 4 --form fanout
#   tests/run_spyre_gdn_tree_levels_probe.sh tree --width 16
# PY overrides the interpreter (default: the eagle venv). ACTS: real activations.
source /etc/bashrc >/dev/null 2>&1
set -u
DIR=$(cd "$(dirname "$0")/.." && pwd)
PART=${1:?part}; shift
HOLDERS=$(ls -l /proc/[0-9]*/fd 2>/dev/null | grep -cE '/dev/vfio/|vfio-device')
if [ "$HOLDERS" != "0" ]; then
  echo "PROBE_REFUSED: $HOLDERS open Spyre VFIO fds (another Spyre process is running)"; exit 3
fi
PY=${PY:-/home/galbloch/sgl-tp/eagle-venv/bin/python}
ACTS=${ACTS:-/home/galbloch/sgl-tp/agent-gdn/study/acts.pt}
mkdir -p "$DIR/probe"
LOG="$DIR/probe/treelevels-$PART-$(date +%H%M%S).log"
cd "$DIR"
export PYTHONPATH=$DIR:$DIR/tests:${PYTHONPATH:-} PYTHONNOUSERSITE=1 TORCH_DEVICE_BACKEND_AUTOLOAD=0 \
  SPYRE_KERNEL_CACHE=0 HF_HUB_OFFLINE=1
timeout "${TIMEOUT:-900}" "$PY" -u tests/spyre_gdn_tree_levels_probe.py --part "$PART" --acts "$ACTS" "$@" > "$LOG" 2>&1
RC=$?
echo "PROBE_EXIT rc=$RC log=$LOG"
grep -E "PROBE_MARK|PROBE_RESULT|FallbackWarning|Error|error:" "$LOG" | tail -40
