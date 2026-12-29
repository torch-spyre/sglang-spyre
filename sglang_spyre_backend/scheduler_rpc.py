# Copyright 2026 The Spyre-Inference Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Register one named scheduler method for ``Engine.collective_rpc``.

SGLang 0.5.23 dispatches ``collective_rpc(method, **params)`` to
``getattr(scheduler, method)(**params)``. SGLang 1.0 only accepts names in
``scheduler_components.weight_updater.RPC_METHODS`` and calls
``scheduler.weight_updater.<method>(params)``. ``register_scheduler_rpc`` adds
one name to that tuple and one adapter method to
``SchedulerWeightUpdaterManager``, so the allowlist still rejects every other
name. Call it in each scheduler process (for example from ``__mp_main__``).
"""

from __future__ import annotations

from typing import Any, Callable


def register_scheduler_rpc(name: str, fn: Callable[..., Any]) -> None:
    """Make ``fn(scheduler, **params)`` the handler of ``collective_rpc(name)``."""
    from sglang.srt.managers import scheduler as scheduler_module

    if not hasattr(scheduler_module, "RPC_METHODS"):
        # SGLang 0.5.23: any scheduler attribute is callable.
        setattr(scheduler_module.Scheduler, name, fn)
        return

    from sglang.srt.managers.scheduler_components import weight_updater

    manager = weight_updater.SchedulerWeightUpdaterManager
    existing = getattr(manager, name, None)
    if existing is not None and getattr(existing, "_spyre_rpc", None) is not fn:
        raise ValueError(f"{name!r} is already a SchedulerWeightUpdaterManager attribute")

    def method(self, parameters):
        return fn(self.scheduler, **(parameters or {}))

    method.__name__ = method.__qualname__ = name
    method._spyre_rpc = fn
    setattr(manager, name, method)
    # scheduler.py binds the tuple by name at import, so extend both copies.
    for module in (weight_updater, scheduler_module):
        if name not in module.RPC_METHODS:
            module.RPC_METHODS = (*module.RPC_METHODS, name)
