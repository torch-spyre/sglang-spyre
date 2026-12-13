#!/bin/bash
# SGLang leg of a spyre-inference pooling serve entry (vllm-benchmarks/benchmarks/spyre/serve-tests.yaml),
# replaying the exact `vllm bench serve` client command the upstream harness recorded (<entry>_bench.cmd).
#
# usage: run_serve_leg.sh <tag> <model> <upstream max-model-len> <upstream _bench.cmd> [extra sglang args]
#
# Upstream entry -> SGLang flags:
#   max-num-seqs 4               -> --max-running-requests 4
#   max-num-batched-tokens 512   -> --max-prefill-tokens 513 --page-size 1 (SGLang rejects a prefill that
#                                   reaches the remaining budget and charges page-ceiled lengths; this
#                                   admits exactly vLLM's sum <= 512 set; the encoder body R stays 512)
#   max-model-len L              -> --context-length L+6 (SGLang admits context_len-6 input tokens)
#   truncate_prompt_tokens=-1    -> --allow-auto-truncate (the client asks the server to truncate to L)
#   /rerank (vllm-rerank)        -> /v1/rerank
# Card safety on multi-tenant pods: pin with SPYRE_DEVICES (default 0), AIU_WORLD_SIZE=1, an own
# spyre-comms session name (SPYRE_COMMS_SESSION_DIR is a single path component), the card's flock, and the sysfs PCI enable count before/after.
set -u
tag=$1; model=$2; mlen=$3; cmdfile=$4; shift 4
CARD=${SPYRE_DEVICES:-0}; BDF=${CARD_BDF:-0000:9d:00.0}; PORT=${PORT:-31890}
OUT=${OUT:-$PWD/res-sgl}; mkdir -p "$OUT"
export SPYRE_DEVICES=$CARD AIU_WORLD_SIZE=1 SPYRE_COMMS_SESSION_DIR=${SPYRE_COMMS_SESSION_DIR:-ibm.spyrecomms.$(id -u).sglang-embed-card$CARD}
export SGLANG_ALLOW_OVERWRITE_LONGER_CONTEXT_LEN=1
# fetch step N's pooled rows during step N+1 under SGLang's overlap scheduler (encoder.py)
export SGLANG_SPYRE_ENCODER_OVERLAP=${SGLANG_SPYRE_ENCODER_OVERLAP:-1}
unset SPYRE_KERNEL_CACHE
exec 9>/tmp/spyre-card$CARD.lock
flock -w 7200 9 || { echo "card lock timeout"; exit 3; }
for i in $(seq 1 60); do [ "$(cat /sys/bus/pci/devices/$BDF/enable)" = 0 ] && break; sleep 2; done
[ "$(cat /sys/bus/pci/devices/$BDF/enable)" = 0 ] || { echo "card $BDF busy"; exit 6; }
python -m sglang.launch_server --model-path "$model" --is-embedding --device cpu --dtype float16 \
  --context-length $((mlen + 6)) --max-running-requests 4 --max-prefill-tokens 513 --page-size 1 --max-total-tokens 8192 \
  --allow-auto-truncate --host 127.0.0.1 --port $PORT "$@" > "$OUT/$tag.server.log" 2>&1 &
SP=$!
for i in $(seq 1 360); do curl -sf http://127.0.0.1:$PORT/health >/dev/null && break; kill -0 $SP 2>/dev/null || break; sleep 5; done
curl -sf http://127.0.0.1:$PORT/health >/dev/null || { echo "server failed"; kill -9 $SP; exit 4; }
[ "$(cat /sys/bus/pci/devices/$BDF/enable)" = 1 ] || { echo "server is not on $BDF"; kill -9 $SP; exit 5; }
args=$(sed -e "s#^.*bench serve ##" -e "s# --save-result.*##" -e "s#--endpoint /rerank#--endpoint /v1/rerank#" "$cmdfile")
# The client runs from the spyre-inference venv (VLLM_VENV), as upstream's harness does.
eval "${VLLM_VENV:?set VLLM_VENV}/bin/vllm" bench serve --base-url http://127.0.0.1:$PORT $args \
  --save-result --result-dir "$OUT" --result-filename "$tag.json" > "$OUT/$tag.bench.log" 2>&1
echo "bench rc=$?"; tail -15 "$OUT/$tag.bench.log"
kill $SP; wait $SP 2>/dev/null
