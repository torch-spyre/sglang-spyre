"""Tensor-parallel collectives for Spyre tensors, ported from spyre-inference.

Ported from ``spyre_inference/distributed/spyre_communicator.py`` at
``4a7d21d``. vLLM plugs that class in as the group's device communicator; SGLang
0.5.23 has no such hook (``DeviceMixin.get_communicator_class`` is unused), so
``install()`` wraps the two ``GroupCoordinator`` methods the TP path calls.

- Process groups are built with ``cpu:gloo,spyre:spyreccl`` (``device.py``).
  SGLang runs with ``device="cpu"``, so ``get_default_distributed_backend``
  would pick gloo alone; ``init_parallel_runtime`` is wrapped to pass the Spyre
  backend string instead.
- ``all_reduce`` on a Spyre tensor is the functional, out-of-place collective,
  which torch-spyre lowers into the compiled block graph (spyre-inference's
  ``use_custom_op_collectives() -> False``). SGLang's own compiled path emits an
  opaque custom op that declares a mutation, the pattern spyre-inference removed.
- ``all_gather`` keeps the list-form eager path with 64-element padding and the
  compiled ``all_gather_into_tensor`` path that requires an aligned shard.
- CPU tensors keep SGLang's gloo path (embedding all-reduce, logits gather).

``SPYRE_AR_ROTATE=1`` (prototype, iter 03 comms_async; off by default): the
MLP all-reduce of decoder layer i runs as the FIRST op of layer i+1's compiled
block instead of the LAST op of layer i's (:func:`plan_ar_rotation`). Why:
``allreduce_run`` blocks the host until the card reaches the collective
(spyre-comms ``LaunchAll`` calls ``RuntimeStream::synchronize()`` between the
schedule's segments). At the end of a block that is the worst place: the host
then crosses the block boundary (``wait_work``, graph return, dynamo lookup,
prologue) while the card sits idle after the AR. Rotated, the block returns
right after enqueuing the MLP, the host crosses the boundary while the card
runs the MLP, and the AR blocks inside the next graph (a mid-graph AR: ~80 us
gap instead of ~324 us). Same kernels, same reduction, so bit-identical.
"""

from __future__ import annotations

import functools
import logging
import os

import torch
import torch.distributed as dist

from sglang_spyre_backend.custom_ops.utils import convert

logger = logging.getLogger(__name__)

SPYRE_DIST_BACKEND = "cpu:gloo,spyre:spyreccl"
# libspyre_comms transfers each rank's buffer in 64-element chunks along the
# gathered dim; an unaligned shard lands shifted, and on comms build 121 faults
# the card. Do not drop the padding without re-checking on hardware.
_GATHER_ALIGN = 64


def _is_spyre(t: torch.Tensor) -> bool:
    return t.device.type == "spyre"


def _resolve_name(coord) -> str | None:
    # Resolved once per coordinator, outside any trace: a ProcessGroup object in
    # dynamo's path breaks the trace; a str attribute does not.
    if getattr(coord, "_spyre_group_name", None) is None and coord.device_group is not None:
        from torch.distributed._functional_collectives import _resolve_group_name

        coord._spyre_group_name = _resolve_group_name(coord.device_group)
    return coord._spyre_group_name


def _group_name(coord) -> str | None:
    # Inside a trace this must be a plain attribute read (no dict access, no
    # ProcessGroup); _check_groups_span_world resolves it at startup.
    if torch.compiler.is_compiling():
        return coord._spyre_group_name
    return _resolve_name(coord)


def spyre_all_reduce(coord, input_: torch.Tensor) -> torch.Tensor:
    name = _group_name(coord)
    out = torch.ops._c10d_functional.all_reduce(input_, "sum", name)
    return torch.ops._c10d_functional.wait_tensor(out)


def _all_gather_compiled(coord, input_: torch.Tensor, dim: int) -> torch.Tensor:
    if input_.numel() % _GATHER_ALIGN:
        raise ValueError(
            f"compiled all_gather needs a shard numel divisible by {_GATHER_ALIGN} "
            f"(got {input_.numel()}); pad the vocab-parallel layer to a 64 multiple."
        )
    world = coord.world_size
    size = input_.shape
    out = torch.ops._c10d_functional.all_gather_into_tensor(input_, world, _group_name(coord))
    out = torch.ops._c10d_functional.wait_tensor(out)
    out = out.reshape((world, *size)).movedim(0, dim)
    return out.reshape((*size[:dim], world * size[dim], *size[dim + 1 :]))


def spyre_all_gather(coord, input_: torch.Tensor, dim: int = -1) -> torch.Tensor:
    dim = dim % input_.dim()
    if torch.compiler.is_compiling():
        return _all_gather_compiled(coord, input_, dim)
    world = coord.world_size
    orig = input_.shape[dim]
    pad = (-orig) % _GATHER_ALIGN
    if not pad:
        if not input_.is_contiguous():
            input_ = input_.contiguous()
        outs = [torch.empty_like(input_) for _ in range(world)]
        dist.all_gather(outs, input_, group=coord.device_group)
        return torch.cat(outs, dim=dim)
    # Padded and stripped on CPU: an on-device tail offset inside a stick has no
    # layout, and Spyre narrow corrupts memory (spyre-inference spyre_attn.py).
    pad_spec = [0, 0] * (input_.dim() - dim - 1) + [0, pad]
    padded = convert(
        torch.nn.functional.pad(convert(input_, device="cpu"), pad_spec), device=input_.device
    )
    outs = [torch.empty_like(padded) for _ in range(world)]
    dist.all_gather(outs, padded, group=coord.device_group)
    stripped = [convert(o, device="cpu").narrow(dim, 0, orig) for o in outs]
    return convert(torch.cat(stripped, dim=dim), device=input_.device)


AR_ROTATE_ENV = "SPYRE_AR_ROTATE"
DEFER_ATTR = "_spyre_defer_ffn_reduce"  # layer i: return the MLP partial unreduced
REDUCE_INPUT_ATTR = "_spyre_reduce_input"  # layer i+1: all-reduce the incoming hidden first


def ar_rotate_enabled() -> bool:
    return os.environ.get(AR_ROTATE_ENV, "0") == "1"


def plan_ar_rotation(layers, tp_size: int) -> tuple:
    """Mark which decoder layers hand their MLP partial to the next layer's block.

    Layer i defers its MLP all-reduce when TP > 1, a next layer exists (the last
    layer's output feeds the final norm, which may not be a compiled graph, and
    an eager Spyre collective costs ~190 ms) and the next layer is not an EAGLE
    capture layer (the decoder loop reads ``hidden + residual`` between those
    two layers, so the hidden must be reduced there). Returns the plan
    signature (tuple of deferred flags); the caller freezes it, because blocks
    compile against these attributes and ``SPYRE_GUARD_SKIP`` would not notice
    a later change.
    """
    layers = list(layers)
    flags = []
    for i, layer in enumerate(layers):
        nxt = layers[i + 1] if i + 1 < len(layers) else None
        defer = bool(tp_size > 1 and nxt is not None and not getattr(nxt, "_is_layer_to_capture", False))
        setattr(layer, DEFER_ATTR, defer)
        if nxt is not None:
            setattr(nxt, REDUCE_INPUT_ATTR, defer)
        flags.append(defer)
    if layers:
        setattr(layers[0], REDUCE_INPUT_ATTR, False)
    return tuple(flags)


def ensure_ar_rotation(model, layers, tp_size: int) -> None:
    """Plan once per model (outside any trace) and refuse a changed plan later."""
    capture = tuple(bool(getattr(layer, "_is_layer_to_capture", False)) for layer in layers)
    frozen = getattr(model, "_spyre_ar_rotation", None)
    if frozen is None:
        sig = plan_ar_rotation(layers, tp_size)
        model._spyre_ar_rotation = (capture, sig)
        logger.info("Spyre AR rotation: %d of %d MLP all-reduces moved to the next block's head.", sum(sig), len(sig))
    elif frozen[0] != capture:
        raise RuntimeError(
            "SPYRE_AR_ROTATE: the EAGLE capture layers changed after the rotation plan was frozen; the compiled "
            "blocks were traced against the old plan (and SPYRE_GUARD_SKIP would reuse them). Set the capture "
            "layers before the first forward, or run without SPYRE_AR_ROTATE."
        )


def _no_spyre(method: str):
    def fail(self, *args, **kwargs):
        raise NotImplementedError(
            f"GroupCoordinator.{method} has no Spyre implementation "
            f"(world_size={self.world_size}); spyre-inference raises here too."
        )

    return fail


def _install_group_coordinator() -> None:
    from sglang.srt.distributed import parallel_state as ps

    gc = ps.GroupCoordinator
    if getattr(gc, "_spyre_patched", False):
        return

    orig_all_reduce = gc.all_reduce
    orig_all_gather = gc.all_gather
    orig_init = gc.__init__

    @functools.wraps(orig_init)
    def __init__(self, *args, **kwargs):
        orig_init(self, *args, **kwargs)
        # The name must exist before any compiled block reads it.
        if self.world_size > 1 and self.device_group is not None:
            _resolve_name(self)
            logger.info(
                "Spyre TP group %s: %d ranks, backend %s",
                self.unique_name,
                self.world_size,
                dist.get_backend(self.device_group),
            )

    gc.__init__ = __init__

    @functools.wraps(orig_all_reduce)
    def all_reduce(self, input_):
        if self.world_size > 1 and _is_spyre(input_):
            return spyre_all_reduce(self, input_)
        return orig_all_reduce(self, input_)

    @functools.wraps(orig_all_gather)
    def all_gather(self, input_, dim=-1, output_tensor_list=None):
        if self.world_size > 1 and _is_spyre(input_) and output_tensor_list is None:
            return spyre_all_gather(self, input_, dim)
        return orig_all_gather(self, input_, dim, output_tensor_list)

    gc.all_reduce = all_reduce
    gc.all_gather = all_gather
    for method in ("reduce_scatter", "reduce_scatter_tensor", "reduce_scatter_along_dim"):
        orig = getattr(gc, method, None)
        if orig is None:
            continue
        fail = _no_spyre(method)

        def guarded(self, *args, _orig=orig, _fail=fail, **kwargs):
            tensors = [a for a in args if isinstance(a, torch.Tensor)]
            if self.world_size > 1 and any(_is_spyre(t) for t in tensors):
                return _fail(self, *args, **kwargs)
            return _orig(self, *args, **kwargs)

        setattr(gc, method, functools.wraps(orig)(guarded))
    gc._spyre_patched = True


def _check_groups_span_world() -> None:
    """spyre-inference's rule: lowered collectives reduce over the whole comms
    world, so any group with more than one rank must be the world."""
    from sglang.srt.distributed import parallel_state as ps

    world = dist.get_world_size()
    for ref in list(getattr(ps, "_groups", {}).values()):
        coord = ref() if callable(ref) else ref
        if coord is None or coord.world_size <= 1:
            continue
        if coord.world_size != world:
            raise RuntimeError(
                f"Spyre TP: group {coord.unique_name} has {coord.world_size} of "
                f"{world} ranks; Spyre collectives need groups that span the world."
            )
        _resolve_name(coord)


def _install_backend_selection() -> None:
    from sglang.srt.distributed import bootstrap

    if getattr(bootstrap, "_spyre_patched", False):
        return
    orig_resolve = bootstrap._resolve_backend
    orig_init = bootstrap.init_parallel_runtime

    def _resolve_backend(*, device: str) -> str:
        from sglang_spyre_backend.device import spyre_tp_size

        # TP1 keeps SGLang's own choice, so its startup path is unchanged.
        return SPYRE_DIST_BACKEND if spyre_tp_size() > 1 else orig_resolve(device=device)

    @functools.wraps(orig_init)
    def init_parallel_runtime(*args, **kwargs):
        bootstrap._resolve_backend = _resolve_backend
        try:
            out = orig_init(*args, **kwargs)
        finally:
            bootstrap._resolve_backend = orig_resolve
        if dist.is_initialized() and dist.get_world_size() > 1:
            _check_groups_span_world()
        return out

    # scheduler.py calls it as bootstrap.init_parallel_runtime(...).
    bootstrap.init_parallel_runtime = init_parallel_runtime
    bootstrap._spyre_patched = True


def _silence_deprecated_getters() -> None:
    # SGLang 0.5.23 wraps get_tp_group() & co. in a warn-once shim that calls
    # sys._getframe until the name is in _ALREADY_WARNED. RowParallelLinear's
    # all-reduce reaches get_tp_group() inside the compiled block, and dynamo
    # cannot trace sys._getframe, so every block broke at its all-reduce.
    from sglang.srt.distributed import parallel_state as ps

    names = getattr(ps, "_CONTEXT_NAME_OF", None)
    warned = getattr(ps, "_ALREADY_WARNED", None)
    if names is not None and warned is not None:
        warned.update(names)


def install() -> None:
    """Idempotent. Runs in every process as soon as SGLang's distributed
    bootstrap is imported (activate()), and again from init_backend."""
    _install_group_coordinator()
    _install_backend_selection()
    _silence_deprecated_getters()
