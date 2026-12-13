#!/bin/bash
# vLLM (pf3 si-venv, spyre-inference 3e880fc) server with the recipe's flags + logprob probe. usage: run-vllm-probe.sh <out.json>
set +u; source /etc/bashrc >/dev/null 2>&1
export PYTHONNOUSERSITE=1 HF_HUB_OFFLINE=1 HF_HOME=/home/galbloch/ DTLOG_LEVEL=error SPYRE_DEVICES=0,1,2,3 AIU_WORLD_SIZE=4
export TORCHINDUCTOR_CACHE_DIR=/tmp/pf3-ind-si VLLM_CACHE_ROOT=/tmp/pf3-vllm-si; unset SPYRE_KERNEL_CACHE
n=$(for g in $(ls /dev/vfio | grep -v vfio); do cat /sys/bus/pci/devices/$(ls /sys/kernel/iommu_groups/$g/devices)/enable; done | grep -c 1); [ "$n" = 0 ] || { echo "CARDS BUSY"; exit 3; }
cd /home/galbloch/sgl-tp/pf3/si-src
setsid /home/galbloch/sgl-tp/pf3/si-venv/bin/python -m vllm.entrypoints.cli.main serve ibm-granite/granite-3.3-8b-instruct \
  --load-format auto --max-num-seqs 4 --max-num-batched-tokens 512 --enable-prefix-caching --tensor-parallel-size 4 \
  --max-model-len 8192 --revision 51dd4bc2ade4059a6bd87649d68aa11e4fb2529b --port 8011 > $1.server.log 2>&1 < /dev/null &
SPID=$!; trap 'kill -TERM -$SPID; sleep 8; kill -9 -$SPID 2>/dev/null' EXIT
until curl -s -m 5 http://127.0.0.1:8011/health >/dev/null; do sleep 10; kill -0 $SPID || { echo DIED; exit 4; }; done
python3 /home/galbloch/sgl-tp/pf3/logprob_probe.py http://127.0.0.1:8011 /home/galbloch/sgl-tp/fin-perf/cics_like_100.jsonl $1 ${PROBE_N:-20} ${PROBE_TOK:-64}
echo PROBE_DONE
