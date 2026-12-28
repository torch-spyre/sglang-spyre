"""``device="spyre"``: the model body and the KV cache on the card.

SGLang's index tensors (``req_to_token``, the allocator's free pages, ``ForwardBatch``) stay on the host, as
spyre-inference's platform reports device_type "cpu" to vLLM: SGLang's Spyre-device path would put them on the card,
where its allocator falls back and its scheduler needs stream APIs torch-spyre does not have. So for
``device="spyre"`` the platform hands SGLang ``device="cpu"`` (with the CPU path's ``sampling_backend="pytorch"``)
and marks the process with :data:`BODY_ENV`, which the scheduler processes inherit; the load hook then places the
body on the card.

``device="cpu"`` with ``SGLANG_FORCE_DEVICE_SPYRE=1`` is the older spelling of the same thing. It keeps working and
logs a deprecation warning.
"""

from __future__ import annotations

import logging
import os

logger = logging.getLogger(__name__)

BODY_ENV = "SGLANG_SPYRE_BODY_ON_CARD"
LEGACY_ENV = "SGLANG_FORCE_DEVICE_SPYRE"
_warned = [False]


def apply(server_args) -> None:
    """Resolve ``device`` for SGLang. Runs in ``apply_server_args_defaults`` (the launching process)."""
    if os.environ.get(LEGACY_ENV) == "1" and not _warned[0]:
        _warned[0] = True
        logger.warning("%s=1 is deprecated; pass device=\"spyre\" (--device spyre) instead.", LEGACY_ENV)
    device = str(getattr(server_args, "device", None) or "")
    if device.split(":", 1)[0] == "spyre":
        server_args.device = "cpu"
        # SGLang's CPU hook (handle_cpu_backends) ran before this one and skipped a "spyre" device.
        if getattr(server_args, "sampling_backend", None) is None:
            server_args.sampling_backend = "pytorch"
        os.environ[BODY_ENV] = "1"
    else:
        # A later device="cpu" engine in the same process runs its body on the host.
        os.environ.pop(BODY_ENV, None)


def body_on_card() -> bool:
    return os.environ.get(BODY_ENV) == "1" or os.environ.get(LEGACY_ENV) == "1"


__all__ = ["BODY_ENV", "LEGACY_ENV", "apply", "body_on_card"]
