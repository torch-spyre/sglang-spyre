"""The Spyre card's free and total memory.

Read only in a worker that has the card open: the card is a single-tenant VFIO device, and the parent process
("MainProcess") must never open it (``platform.init_backend``). Everywhere else the reads answer None, and callers
fall back to the nominal size.
"""

from __future__ import annotations

import multiprocessing
import sys

# Off-chip memory per Spyre chip (128 GB on 1.0, 96 GB per chip on 1.5): the nominal size reported where the card
# is not open.
NOMINAL_TOTAL_BYTES = 96 * (1 << 30)


def card_is_open() -> bool:
    """Whether this process may read the card: a worker in which ``init_backend`` loaded torch-spyre."""
    if multiprocessing.current_process().name == "MainProcess":
        return False
    torch = sys.modules.get("torch")
    return torch is not None and hasattr(torch, "spyre")


def memory_device():
    """The card this worker opened. The runtime checks the index against it: LOCAL_RANK under TP, not spyre:0
    (spyre-inference ``_spyre_memory_device``)."""
    import torch

    return torch.device("spyre", torch.accelerator.current_device_index())


def card_memory_info() -> tuple[int, int] | None:
    """``(free, total)`` bytes of this worker's card, or None where the card is not open."""
    if not card_is_open():
        return None
    import torch

    free, total = torch.accelerator.get_memory_info(memory_device())
    return int(free), int(total)


__all__ = ["NOMINAL_TOTAL_BYTES", "card_is_open", "card_memory_info", "memory_device"]
