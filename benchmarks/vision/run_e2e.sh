#!/bin/bash
# usage: run_e2e.sh <tag> <tp> <cards e.g. 2 or 2,3>
set +u; source /etc/bashrc >/dev/null 2>&1
export PYTHONNOUSERSITE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TORCH_DEVICE_BACKEND_AUTOLOAD=0 HF_HOME=/home/galbloch/ DTLOG_LEVEL=error
export SPYRE_DEVICES=$3 SPYRE_REQUIRE_PINNED_CARDS=1 E2E_TP=$2 SGLANG_SPYRE_VISION=1
W=${W:-/home/galbloch/sgl-tp/fin-vision}; cd $W
export PYTHONPATH=$W/src:$PYTHONPATH
LOCKS=""; for c in ${3//,/ }; do LOCKS="$LOCKS /tmp/spyre-card$c.lock"; done
# nest flocks ascending
cmd="timeout 5400 /home/galbloch/sgl-tp/sgl-venv/bin/python tests/sglang_vision_e2e.py google/gemma-4-26B-A4B-it ref results/e2e-$1.json images/coco_000000039769.jpg images/coco_000000000139.jpg images/coco_000000005529.jpg images/coco_000000001000.jpg"
for l in $(echo $LOCKS | tr ' ' '\n' | sort -r); do cmd="flock $l $cmd"; done
echo "$cmd"; md5sum src/sglang_spyre_backend/vision/*.py src/sglang_spyre_backend/models.py src/sglang_spyre_backend/model_wrapper.py
eval $cmd
echo "E2E_EXIT rc=$?"
