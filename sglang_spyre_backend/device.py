"""Spyre device mixin — device identity and basic operations."""

import os
from contextlib import contextmanager
from typing import Iterator, Optional

import torch

from sglang.srt.platforms.device_mixin import DeviceMixin, PlatformEnum

# libspyre_comms reads these at dlopen, so each TP rank's process must inherit its
# own values at spawn (spyre-inference's TorchSpyreWorker.init_device sets them the
# same way, spyre_worker.py:168-171).
_COMMS_ENV = ("RANK", "WORLD_SIZE", "LOCAL_RANK", "LOCAL_WORLD_SIZE")
# The parent records the TP size here in apply_server_args_defaults; spawned
# scheduler processes inherit it.
TP_SIZE_ENV = "SGLANG_SPYRE_TP_SIZE"


def spyre_tp_size() -> int:
    return int(os.environ.get(TP_SIZE_ENV, "1"))


@contextmanager
def comms_env_for_rank(rank: int, world_size: int) -> Iterator[None]:
    """Set the libspyre_comms env for one rank while its process is spawned.

    The child copies os.environ at ``Process.start()``; the parent's values are
    restored afterwards so the next rank (and the parent itself) are unaffected.
    """
    saved = {k: os.environ.get(k) for k in _COMMS_ENV}
    os.environ["RANK"] = os.environ["LOCAL_RANK"] = str(rank)
    os.environ["WORLD_SIZE"] = os.environ["LOCAL_WORLD_SIZE"] = str(world_size)
    try:
        yield
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v

# Off-chip memory per Spyre chip (128 GB on 1.0, 96 GB per chip on 1.5).
# We report the 1.5 single-chip value as a conservative default; the
# allocator will discover available memory at runtime via the Spyre C runtime.
_SPYRE_TOTAL_MEMORY_BYTES = 96 * (1 << 30)


class SpyreDeviceMixin(DeviceMixin):
    """Device identity and operations for IBM Spyre AIU."""

    _enum = PlatformEnum.OOT
    device_name = "spyre"
    device_type = "spyre"

    # ------------------------------------------------------------------
    # Active methods — called by SGLang core through current_platform
    # ------------------------------------------------------------------

    def get_device_total_memory(self, device_id: int = 0) -> int:
        """Return total off-chip memory in bytes."""
        return _SPYRE_TOTAL_MEMORY_BYTES

    def get_current_memory_usage(self, device: Optional[torch.device] = None) -> float:
        """Return current peak memory usage in bytes (best effort)."""
        return 0.0

    # ------------------------------------------------------------------
    # [Planned] overrides — base DeviceMixin currently raises NotImplementedError
    # for these (core still uses hardcoded torch.cuda.* paths), so they only
    # become load-bearing once SGLang migrates the call sites. We keep the ones
    # that do *real* Spyre work and let the base provide the rest:
    #   - empty_cache():            base default is already a no-op → omitted.
    #   - get_device_capability():  base raise is fine (no Spyre capability) → omitted.
    #   - get_available_memory():   derived from get_device_total_memory above → omitted.
    # ------------------------------------------------------------------

    @contextmanager
    def reindex_device_id(self, device_id: int) -> Iterator[int]:
        """Wraps each scheduler ``Process.start()`` (utils/common.py
        maybe_reindex_device_id, enabled by SGLANG_ONE_VISIBLE_DEVICE_PER_PROCESS).

        Spyre keeps every card visible and selects one by LOCAL_RANK, so the id is
        not remapped to 0; only the per-rank comms env is set for the child.
        apply_server_args_defaults guarantees gpu_id == tp_rank.
        """
        with comms_env_for_rank(device_id, spyre_tp_size()):
            yield device_id

    def get_device(self, device_id: Optional[int] = None) -> str:
        """The device string, as SGLang's in-tree ``utils.common.get_device`` returns it: ``--device`` left unset
        resolves to "spyre" (then ``device_select`` hands SGLang its CPU path with the body on the card)."""
        return "spyre" if device_id is None else f"spyre:{device_id}"

    def set_device(self, device) -> None:
        # After torch_spyre._autoload(), torch.spyre is the device module.
        if hasattr(torch, "spyre"):
            torch.spyre.set_device(torch.device(device).index or 0)

    def get_device_name(self, device_id: int = 0) -> str:
        return f"IBM Spyre AIU {device_id}"

    def synchronize(self) -> None:
        # Real work (not the base no-op): flush the Spyre command queue.
        if hasattr(torch, "spyre"):
            try:
                torch.spyre.synchronize()
            except Exception:
                pass

    def get_torch_profiler_activity_str(self) -> str:
        # torch-spyre reports device kernels under PrivateUse1.
        return "PrivateUse1"

    def get_torch_profiler_activity(self) -> torch.profiler.ProfilerActivity:
        return torch.profiler.ProfilerActivity.PrivateUse1

    def get_torch_distributed_backend_str(self) -> str:
        # spyreccl for Spyre tensors; gloo for CPU coordination tensors.
        return "cpu:gloo,spyre:spyreccl"
