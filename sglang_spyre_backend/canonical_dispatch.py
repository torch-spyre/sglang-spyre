# Copyright 2026 The Spyre-Inference Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

"""One dispatch state for every eager call of a compiled kernel (``SPYRE_CANONICAL_DISPATCH=1``).

Dynamo's tensor guards compare each input's dispatch key set *as seen through the thread-local dispatch state*:
``(tensor keys | TLS include) - TLS exclude``. So the same compiled function, called with the same tensors, gets
a separate cache entry (a full Spyre compile) for each TLS state its callers run under:

- inside an opaque custom op body (the attention core, ``gdn_core``): autograd and ADInplaceOrView are excluded,
  keys ``(PrivateUse1, BackendSelect)``;
- plain eager code under ``no_grad`` (the warmup recorder, the draft's eager paths): keys
  ``(PrivateUse1, BackendSelect, ADInplaceOrView, AutogradPrivateUse1)``;
- ``inference_mode`` (a third state).

The it01-z16w recompile log shows this split for every attention kernel: the target's recorded variants were
recorded eagerly (autograd keys), the target's runtime calls come from the opaque op (no autograd keys), so none of
the 16 recorded prefill variants served the target; the draft's variants were recorded from inside the op and its
measured-prompt calls came eagerly, which is how the num_blocks=1 (S1), 512-row KV write (S2) and num_blocks=4
draft-head (S4) compiles landed in measured prompts although those shapes had been compiled in prompt 1.

:func:`canonical_dispatch` runs the wrapped call under ``no_grad`` with autograd and ADInplaceOrView excluded,
i.e. exactly the state of an opaque op body, whatever the caller's state. Every caller then shares one entry. The
kernels already run in that state on the card (every runtime call from inside the opaque ops), so it changes which
cache entry is taken, not what any kernel computes. Under tracing (a caller being compiled) the wrapper is a no-op.
"""

from __future__ import annotations

import functools
import os

import torch

ENV = "SPYRE_CANONICAL_DISPATCH"


def enabled() -> bool:
    return os.environ.get(ENV, "0") == "1"


def canonical_dispatch(fn, *, on: bool | None = None):
    """``fn`` called under the opaque-op dispatch state (see the module doc). Returns ``fn`` itself when off
    (``on=None`` reads ``SPYRE_CANONICAL_DISPATCH`` now), so the default path costs nothing; on, ~1.5 us per call."""
    if not (enabled() if on is None else on):
        return fn
    below = torch._C._AutoDispatchBelowADInplaceOrView
    is_compiling = torch.compiler.is_compiling

    @functools.wraps(fn)
    def call(*args, **kwargs):
        if is_compiling():
            return fn(*args, **kwargs)
        with torch.no_grad(), below():
            return fn(*args, **kwargs)

    call.__wrapped__ = fn
    call._spyre_canonical = True
    return call


__all__ = ["ENV", "canonical_dispatch", "enabled"]
