#!/usr/bin/env bash
# Run in the repository root on an image_torch_spyre runner.
set -eo pipefail
source /etc/bashrc
source "$HOME/.bashrc"
source /etc/profile.d/ibm-aiu-setup.sh
set -u

export HF_HOME="$RUNNER_TEMP/weekly-hf"
# Share only the Hub model files. The job's other HF state stays local.
export HF_ADAPTERS_HUB_CACHE=/storage-1/hf-adapters/.cache/huggingface/hub
export UV_PROJECT_ENVIRONMENT="$GITHUB_WORKSPACE/.venv"
export OMP_NUM_THREADS=4 TORCHINDUCTOR_COMPILE_THREADS=4 SPYRE_NUM_CPUS=4
export RANK=0 LOCAL_RANK=0 WORLD_SIZE=1 LOCAL_WORLD_SIZE=1
# Larger runners supply host memory. Serve on the first assigned device only.
devices=${SPYRE_DEVICES:-0}
export SPYRE_DEVICES="${devices%%,*}" AIU_WORLD_SIZE=1
export TORCH_DEVICE_BACKEND_AUTOLOAD=0
cd "$GITHUB_WORKSPACE"
mkdir -p "$RESULTS"

if [[ "$1" == run ]]; then
    exec .venv/bin/python tests/weekly_causal.py --model-list-file "$MODEL_LIST_FILE" --output "$RESULTS"
fi

# Follow the image's exact source/RPM pair, not a moving branch. The
# development lock targets older RPMs with a different header layout.
baked=/home/senuser/torch-spyre
revision=$(git -c safe.directory="$baked" -C "$baked" rev-parse --verify HEAD)
{
    echo "run=$GITHUB_RUN_ID attempt=$GITHUB_RUN_ATTEMPT sha=$GITHUB_SHA"
    echo "runner=$RUNNER_NAME image=image_torch_spyre torch-spyre=$revision"
    echo "hf-adapters=$HF_SCANNER_REVISION"
    date -u
    uv --version
    sha256sum uv.lock
    rpm -qa 'ibm-*' | sort
    ls -l /dev/vfio
    df -h .
    if [[ -d "$HF_ADAPTERS_HUB_CACHE" ]]; then
        echo "HF adapters Hub cache: $HF_ADAPTERS_HUB_CACHE"
        df -h "$HF_ADAPTERS_HUB_CACHE"
    else
        echo "HF adapters Hub cache unavailable; using temporary storage"
    fi
} | tee "$RESULTS/runner.txt"

uv lock --check --python 3.12
# The compatibility patches edit installed files; avoid hard links to uv's cache.
# Text-only serving does not use video. The torchcodec wheel loads an image
# library absent on PF runners at import; SGLang supports it being uninstalled.
uv sync --locked --python 3.12 --extra hf-adapters --link-mode copy \
    --no-install-package torch-spyre --no-install-package torchcodec \
    --no-install-package hf-adapters-spyre
# Let the scanned revision bring its required Transformers version. Keep
# the CPU torch build used by the image's torch-spyre extension.
echo 'torch==2.14.1+cpu' > "$RUNNER_TEMP/build-constraints.txt"
uv pip install --python .venv/bin/python --constraint "$RUNNER_TEMP/build-constraints.txt" \
    "git+https://github.com/torch-spyre/hf-adapters.git@$HF_SCANNER_REVISION"
# Import the registry before building torch-spyre or scheduling any models.
.venv/bin/python -c 'import hf_adapters._adapter_registry'
# The baked source belongs to the image builder. Let uv fetch this SHA into
# runner-owned storage so the build never has to modify that checkout.
USE_SPYRE_PROFILER=0 uv pip install --python .venv/bin/python --no-deps \
    --build-constraints "$RUNNER_TEMP/build-constraints.txt" \
    "git+https://github.com/torch-spyre/torch-spyre.git@$revision"

.venv/bin/python -m sglang_oot_patches.apply
.venv/bin/python - <<'PY' | tee "$RESULTS/packages.txt"
import sys
from importlib.metadata import entry_points, version
import torch
import torch_spyre
torch_spyre._autoload()
from hf_adapters.execution import prepare_adapter_execution
from sglang_spyre_backend.attn_select import impl_name
import sglang

print(sys.version)
for name in ("sglang", "torch", "torch-spyre", "transformers", "hf-adapters-spyre", "triton", "tokenizers"):
    print(name, version(name))
if not entry_points(group="sglang.srt.platforms", name="spyre"):
    raise RuntimeError("Spyre platform plugin missing")
print("device:", torch.device("spyre"), "attention:", impl_name())
PY
