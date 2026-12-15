#!/bin/bash
# Radix ON vs OFF with DFLASH + XPress on Spyre (tests/radix_spec_bench.py, tests/data/radix_spec_cases.json).
#   tests/run_radix_spec.sh <tag> <card> [bench args: --radix --no-spec --logprobs ...]
# Pinned and watched by tests/pinguard.sh (flock of the card, SPYRE_DEVICES, sysfs enable checks).
set +u; source /etc/bashrc >/dev/null 2>&1
TAG=$1; CARDS=$2; shift 2
SRC=$(cd "$(dirname "$0")/.." && pwd); OUT=${OUT:-$SRC/results}; mkdir -p $OUT
PY=${PY:-/home/galbloch/sgl-tp/pf3/sgl-venv/bin/python}
TP=$(echo $CARDS | tr ',' '\n' | wc -l)
export PYTHONNOUSERSITE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HOME=${HF_HOME:-/home/galbloch/} DTLOG_LEVEL=error
unset SPYRE_KERNEL_CACHE SPYRE_KERNEL_CACHE_DIR
export TORCH_DEVICE_BACKEND_AUTOLOAD=0 PYTHONPATH=$SRC SPYRE_DEVICE_LM_HEAD=1 SPYRE_XPRESS_TOPC=${TOPC:-128}
AVAIL=$(free -g | awk '/^Mem:/{print $7}'); [ "${AVAIL:-0}" -lt ${MIN_FREE_GB:-120} ] && { echo "REFUSED: only ${AVAIL} GB available"; exit 4; }
CMD="$PY $SRC/tests/radix_spec_bench.py ${CASES:-$SRC/tests/data/radix_spec_cases.json} $OUT/$TAG.json --tp $TP $*"
bash -c "cd $SRC && $SRC/tests/pinguard.sh $CARDS timeout ${TMO:-10800} $CMD > $OUT/$TAG.log 2>&1; echo rc=\$?"
grep -h SUMMARY $OUT/$TAG.log | tail -1
