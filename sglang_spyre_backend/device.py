"""Spyre device mixin — device identity and basic operations."""

import os
from contextlib import contextmanager
from typing import Iterator, Optional

import torch

from sglang.srt.platforms.device_mixin import DeviceMixin, PlatformEnum

from sglang_spyre_backend import card_memory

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

# Off-chip memory per Spyre chip (96 GB per chip on 1.5): what the memory hooks report where the card is not
# open (the parent process). A worker reports its card's own numbers (card_memory.py).
_SPYRE_TOTAL_MEMORY_BYTES = card_memory.NOMINAL_TOTAL_BYTES


class SpyreDeviceMixin(DeviceMixin):
    """Device identity and operations for IBM Spyre AIU."""

    _enum = PlatformEnum.OOT
    device_name = "spyre"
    device_type = "spyre"

    # ------------------------------------------------------------------
    # Active methods — called by SGLang core through current_platform
    # ------------------------------------------------------------------

    def get_device_total_memory(self, device_id: int = 0) -> int:
        """The card's total memory in a worker (``torch.accelerator.get_memory_info``); the nominal 96 GiB in the
        parent, which never opens the card. SGLang sizes an out-of-tree device's KV pool as this minus
        :meth:`get_current_memory_usage` (``utils/common.py`` ``get_available_gpu_memory``)."""
        info = card_memory.card_memory_info()
        return info[1] if info is not None else _SPYRE_TOTAL_MEMORY_BYTES

    def get_current_memory_usage(self, device: Optional[torch.device] = None) -> float:
        """Bytes in use on the card (total minus free) in a worker; 0 in the parent."""
        info = card_memory.card_memory_info()
        return float(info[1] - info[0]) if info is not None else 0.0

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

    def get_device(self, local_rank: int) -> torch.device:
        return torch.device("spyre", local_rank)

    def set_device(self, device: torch.device) -> None:
        # After torch_spyre._autoload(), torch.spyre is the device module.
        if hasattr(torch, "spyre"):
            torch.spyre.set_device(device.index or 0)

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
