"""Attention implementation gate: the spyre-inference 3e880fc port (default) or the 0ccdbf6 legacy path.

The 3e880fc paged-attention port (``spyre_attention`` / ``spyre_attn_bucketer`` / ``ops``) needs a
torch-spyre whose ``for_each_tile`` runs over a dynamic tile count (torch-spyre#6066, ``pass_utils.declared_dims``;
torch-spyre >= 57f6bd95, the RPM bundle of spyre-inference 51cf3c5). Older torch-spyre builds (cab4721d, the
pre-2026-12 pods) run the previous port, kept verbatim under ``_attn_legacy/``.

``SPYRE_ATTN_IMPL``: ``port`` | ``legacy`` | ``auto`` (default: ``port`` on torch-spyre >= 57f6bd95 (dev765), else
``legacy``). The choice is made once per process, at the first import of a gated module, and the legacy files
are then loaded under the canonical module names (``sglang_spyre_backend.attention`` etc.), so every importer sees
one consistent implementation. Modules outside the gate (eagle_harness_port, opaque, tests) branch on
:func:`legacy`.
"""

from __future__ import annotations

import importlib.abc
import importlib.util
import os
import sys

ENV = "SPYRE_ATTN_IMPL"
_PKG = "sglang_spyre_backend"
_LEGACY_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "_attn_legacy")
# Canonical module -> legacy source (relative to _attn_legacy/). Modules that only the port has (ops.sinks,
# ops.page_attn_prefill) or that both share (ops.layout, envs) are not gated.
GATED = {
    f"{_PKG}.attention": "attention.py",
    f"{_PKG}.spyre_attention": "spyre_attention.py",
    f"{_PKG}.spyre_attn_bucketer": "spyre_attn_bucketer.py",
    f"{_PKG}.attn_dynamic_kv": "attn_dynamic_kv.py",
    f"{_PKG}.ops.batched_decode": "ops/batched_decode.py",
    f"{_PKG}.ops.batched_decode_head_major": "ops/batched_decode_head_major.py",
    f"{_PKG}.ops.page_attn": "ops/page_attn.py",
    f"{_PKG}.ops.page_attn_head_major_decode": "ops/page_attn_head_major_decode.py",
    f"{_PKG}.ops.page_attn_head_major_prefill": "ops/page_attn_head_major_prefill.py",
    f"{_PKG}.ops.reshape_and_cache": "ops/reshape_and_cache.py",
    f"{_PKG}.ops.reshape_and_cache_head_major": "ops/reshape_and_cache_head_major.py",
    f"{_PKG}.ops.tile_loop": "ops/tile_loop.py",
}
_choice: list = []  # [bool legacy], set once


# torch-spyre 57f6bd95 (spyre-inference 51cf3c5's pin) is 0.6.0.dev765 on master; cab4721d (the pre-2026-12
# pods) is 0.6.0.dev505. The 3e880fc port was validated from dev765 on (finish/perf, pf/pf3).
PORT_MIN_TORCH_SPYRE_DEV = 765


def torch_spyre_dev_number():
    """The ``.devN`` of the installed torch-spyre's version, or None (not installed / not a dev build)."""
    import re
    from importlib.metadata import PackageNotFoundError, version

    for name in ("torch_spyre", "torch-spyre"):
        try:
            m = re.search(r"\.dev(\d+)", version(name))
        except PackageNotFoundError:
            continue
        return int(m.group(1)) if m else None
    return None


def torch_spyre_runs_port() -> bool:
    """Whether the installed torch-spyre is new enough for the 3e880fc port (>= 57f6bd95, dev765). The bucketer's
    own ``pass_utils.declared_dims`` probe is not enough: cab4721d (dev505) already has that symbol."""
    dev = torch_spyre_dev_number()
    if dev is not None:
        return dev >= PORT_MIN_TORCH_SPYRE_DEV
    try:
        from torch_spyre._inductor import pass_utils
    except Exception:  # no torch-spyre: neither path can reach a card; keep the default port
        return True
    return hasattr(pass_utils, "declared_dims")


def legacy() -> bool:
    """True when this process runs the legacy (0ccdbf6) attention path."""
    if not _choice:
        mode = os.environ.get(ENV, "auto").strip().lower() or "auto"
        if mode not in ("auto", "port", "legacy"):
            raise ValueError(f"{ENV}={mode!r}: expected port, legacy or auto")
        _choice.append(mode == "legacy" or (mode == "auto" and not torch_spyre_runs_port()))
    return _choice[0]


def impl_name() -> str:
    return "legacy" if legacy() else "port"


class _LegacyFinder(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path, target=None):
        if fullname not in GATED or not legacy():
            return None
        return importlib.util.spec_from_file_location(fullname, os.path.join(_LEGACY_DIR, GATED[fullname]))


def install() -> None:
    """Install the import gate (idempotent). Called from the package __init__ before any gated import."""
    if not any(isinstance(f, _LegacyFinder) for f in sys.meta_path):
        sys.meta_path.insert(0, _LegacyFinder())


def reshape_and_cache_kv_kernel():
    """The traced KV-write kernel of the active path: (k, v, k_rows, v_rows, slots_or_index)."""
    if legacy():
        from sglang_spyre_backend.ops.reshape_and_cache_head_major import reshape_and_cache_head_major_kernel

        return reshape_and_cache_head_major_kernel
    from sglang_spyre_backend.ops.reshape_and_cache import reshape_and_cache_kernel

    return reshape_and_cache_kernel
