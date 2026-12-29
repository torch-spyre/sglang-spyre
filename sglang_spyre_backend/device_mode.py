"""Where the model body runs: ``device="spyre"``.

``device="spyre"`` (``--device spyre``) puts the model body and the KV cache on the card, and keeps SGLang's own
index tensors (``req_to_token``, the allocator's free pages, the ``ForwardBatch``) on the host, as spyre-inference
does: its platform reports device_type "cpu" to vLLM. So the platform's server-args defaults declare
``device="cpu"`` to SGLang, and set :data:`BODY_ON_CARD_ENV` in the launching process; the scheduler processes it
spawns inherit the environment, and the load hook moves the body to the card when the variable is set.

Why the index tensors stay on the host: with SGLang's device set to "spyre", the
allocator's ``arange`` falls back to the CPU, its int64 tensors are downcast to int32 on the card, and the
scheduler stops at ``torch.spyre.StreamContext``, which torch-spyre does not provide.

``SGLANG_FORCE_DEVICE_SPYRE=1`` is the older switch for the same path. It still works, and logs a deprecation
warning.
"""

from __future__ import annotations

import logging
import os

logger = logging.getLogger(__name__)

BODY_ON_CARD_ENV = "SGLANG_SPYRE_BODY_ON_CARD"
LEGACY_ENV = "SGLANG_FORCE_DEVICE_SPYRE"


def apply_device_default(server_args) -> None:
    """Hand SGLang the host device for ``device="spyre"`` and mark the model body for the card.

    Called from ``apply_server_args_defaults``, in the process that resolves the server arguments, before the
    scheduler processes spawn. ``server_args`` is SGLang's stand-in there: the assignment is declared, and the
    record keeps the operator's input."""
    if os.environ.get(LEGACY_ENV) == "1":
        logger.warning('%s=1 is deprecated: pass device="spyre" (--device spyre) instead.', LEGACY_ENV)
    requested = str(getattr(server_args, "device", None) or "")
    if requested.split(":", 1)[0] == "spyre":
        server_args.device = "cpu"
        os.environ[BODY_ON_CARD_ENV] = "1"
    else:
        # One process can build engines one after another (tests): a later device="cpu" engine runs on the host.
        os.environ.pop(BODY_ON_CARD_ENV, None)


def body_on_card(server_args=None) -> bool:
    """Whether this process places the model body on the card: ``device="spyre"`` on the ServerArgs record (it
    keeps the operator's input; the platform declared "cpu" to SGLang), the variable the platform set, or the
    deprecated one. The record is checked too because a record SGLang already resolved skips the platform hook when
    it is reused, so after a ``device="cpu"`` engine cleared the variable its body would run on the host."""
    requested = str(getattr(server_args, "device", None) or "")
    return (
        requested.split(":", 1)[0] == "spyre"
        or os.environ.get(BODY_ON_CARD_ENV) == "1"
        or os.environ.get(LEGACY_ENV) == "1"
    )
