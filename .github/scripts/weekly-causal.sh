#!/usr/bin/env bash
# Run in the repository root on the standing image_torch_spyre x1 runner.
set -eo pipefail
source /etc/bashrc
source "$HOME/.bashrc"
source /etc/profile.d/ibm-aiu-setup.sh
set -u

export HF_HOME="$RUNNER_TEMP/weekly-hf"
export UV_PROJECT_ENVIRONMENT="$GITHUB_WORKSPACE/.venv"
export OMP_NUM_THREADS=4 TORCHINDUCTOR_COMPILE_THREADS=4 SPYRE_NUM_CPUS=4
export RANK=0 LOCAL_RANK=0 WORLD_SIZE=1 LOCAL_WORLD_SIZE=1
export TORCH_DEVICE_BACKEND_AUTOLOAD=0
cd "$GITHUB_WORKSPACE"
mkdir -p "$RESULTS"

if [[ "$1" == run ]]; then
    exec .venv/bin/python tests/weekly_causal.py --family "$FAMILY" --output "$RESULTS"
fi

# The Dec 12 HF weekly x1 run used this commit with the image's 2.1.0_rc RPMs.
# The development lock targets older RPMs. Build only this extension separately.
revision=688e6b923166b167b14bc15de349095d13ed6881
{
    echo "run=$GITHUB_RUN_ID attempt=$GITHUB_RUN_ATTEMPT sha=$GITHUB_SHA"
    echo "runner=$RUNNER_NAME image=image_torch_spyre torch-spyre=$revision"
    date -u
    uv --version
    sha256sum uv.lock
    rpm -qa 'ibm-*' | sort
    ls -l /dev/vfio
    df -h .
} | tee "$RESULTS/runner.txt"

uv lock --check --python 3.12
# The compatibility patches edit installed files; avoid hard links to uv's cache.
uv sync --locked --python 3.12 --extra hf-adapters --no-install-package torch-spyre --link-mode copy
src=/home/senuser/torch-spyre
git -C "$src" fetch origin "$revision"
git -C "$src" checkout --detach "$revision"
git -C "$src" submodule update --init --recursive
test "$(git -C "$src" rev-parse HEAD)" = "$revision"
echo 'torch==2.14.1+cpu' > "$RUNNER_TEMP/build-constraints.txt"
USE_SPYRE_PROFILER=0 uv pip install --python .venv/bin/python --no-deps \
    --index https://download.pytorch.org/whl/cpu \
    --build-constraints "$RUNNER_TEMP/build-constraints.txt" "$src"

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
