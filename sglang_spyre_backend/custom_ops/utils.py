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

"""Utility functions for Spyre custom operations.

Ported from ``spyre_inference/custom_ops/utils.py`` at
``0ccdbf6ac2da7faacf98db93464b274fb8f40126``: the device/dtype conversion behind
an opaque custom op, and the row-outermost layouts gathers need. The custom-op
registration helper below mirrors vLLM's ``direct_register_custom_op``, which
spyre-inference uses, on a ``sglang_spyre`` library.
"""

import logging
from functools import lru_cache
from typing import Callable, Sequence

import torch
from torch.library import Library, infer_schema
from torch.utils._pytree import tree_map

logger = logging.getLogger(__name__)

# Lifetime of every registered op is tied to this library object.
sglang_spyre_lib = Library("sglang_spyre", "FRAGMENT")  # noqa: TOR901


def direct_register_custom_op(
    op_name: str,
    op_func: Callable,
    mutates_args: list[str] | None = None,
    fake_impl: Callable | None = None,
    dispatch_key: str = "CompositeExplicitAutograd",
) -> None:
    """Register ``op_func`` as ``torch.ops.sglang_spyre.<op_name>``.

    Same contract as vLLM's helper of the same name: the schema is inferred from
    the annotations, and ``fake_impl`` gives torch.compile the output shapes.
    """
    schema_str = infer_schema(op_func, mutates_args=mutates_args or [])
    sglang_spyre_lib.define(op_name + schema_str)
    sglang_spyre_lib.impl(op_name, op_func, dispatch_key=dispatch_key)
    if fake_impl is not None:
        sglang_spyre_lib._register_fake(op_name, fake_impl)


def row_outermost_layout(shape: Sequence[int], dtype: torch.dtype):
    """Layout with dim 0 whole at device position 0, last dim as the stick axis.

    Spyre needs an indexed dim outermost; the default tiled layout places it
    second-innermost, so a gather or scatter relayouts the whole tensor instead.
    None when the last dim is not a whole number of sticks, where a padded tiling
    would not describe the tensor (32-element head sizes on some encoders).
    """
    from torch_spyre._C import get_device_dtype, get_elem_in_stick

    eps = get_elem_in_stick(dtype)
    *lead, width = shape
    if width % eps:
        return None
    dims = [*lead, width // eps, eps]
    strides = [1]
    for d in reversed(dims[1:]):
        strides.append(strides[-1] * d)
    strides.reverse()
    valid_elements = {(i,): d for i, d in enumerate(lead)}
    valid_elements[(len(lead), len(lead) + 1)] = width
    from sglang_spyre_backend.ops.layout import device_layout as make_layout

    return make_layout(dims, strides, get_device_dtype(dtype), valid_elements)


def _convert_op_func(
    tensor: torch.Tensor,
    device: torch.device | None = None,
    dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Opaque-op body: device/dtype conversion with the Spyre dtype detour.

    Hidden behind `torch.ops.sglang_spyre.spyre_convert` so the device transfers and
    the spyre `torch.Tensor.to` monkey-patch are not traced into outer
    torch.compile graphs (no DeviceCopy nodes leak into the Inductor IR).
    """
    target_device = device if device is not None else tensor.device
    target_dtype = dtype if dtype is not None else tensor.dtype

    if tensor.device.type == target_device.type and tensor.dtype == target_dtype:
        raise RuntimeError(
            f"Trying to convert a tensor to the same device ({tensor.device.type}) "
            + f"and same dtype ({tensor.dtype}), should never happen!"
        )

    # Spyre requires CPU for dtype changes
    if tensor.device.type == "spyre" and tensor.dtype != target_dtype:
        tensor = tensor.to(device="cpu")

    if tensor.dtype != target_dtype:
        tensor = tensor.to(dtype=target_dtype)

    if tensor.device.type != target_device.type:
        # torch-spyre finishes reading a pageable source before a non-blocking upload
        # returns, so the caller may reuse it at once.
        tensor = tensor.to(device=target_device, non_blocking=tensor.device.type == "cpu")

    return tensor


def _convert_op_fake(
    tensor: torch.Tensor,
    device: torch.device | None = None,
    dtype: torch.dtype | None = None,
) -> torch.Tensor:
    target_device = device if device is not None else tensor.device
    target_dtype = dtype if dtype is not None else tensor.dtype
    return torch.empty(tensor.shape, dtype=target_dtype, device=target_device)


def convert(tensor, device=None, dtype=None, device_layout=None, dynamic=None):
    """Convert tensor device and/or dtype. No-op when both are None.

    Normal transfers route through the opaque custom op
    `torch.ops.sglang_spyre.spyre_convert` so the transfer is invisible to torch.compile
    / Dynamo. A device layout bypasses that op because ``SpyreTensorLayout`` is
    not representable in the custom-op schema. None tensors are short-circuited
    at the Python boundary because `infer_schema` does not accept
    Optional[Tensor] returns.

    Args:
        tensor: Input tensor, or None (passed through as None).
        device: Target device as `str` or `torch.device` (None = keep current).
        dtype: Target dtype (None = keep current).
        device_layout: Optional physical Spyre tensor layout to place the result in.
        dynamic: Optional torch-spyre reservation (``{0: {"min", "max", "granularity"}}``)
            for a host-to-Spyre upload whose dim 0 varies between calls.

    Uploads to Spyre do not wait for the copy to finish (spyre-inference 3e880fc
    ``custom_ops/utils.py``, #1682/#1759; torch-spyre#6573 makes a non-blocking upload finish
    reading a pageable source before it returns).

    Returns:
        Converted tensor, or None if input is None.
    """
    if tensor is None:
        return None
    if isinstance(device, str):
        device = torch.device(device)
    if device_layout is not None or dynamic is not None:
        # `Tensor.to` is the only entry point that takes a layout, and it covers
        # both a host->device placement and a same-device relayout (copy_from_d2d),
        # so a layout-aware conversion must not insist on a device transfer: a
        # cache already moved to Spyre still needs its rows placed outermost.
        spyre_kwargs = {"device_layout": device_layout} if device_layout is not None else {}
        if dynamic is not None:
            spyre_kwargs["dynamic"] = dynamic
        return tensor.to(  # ty: ignore[no-matching-overload]
            tensor.device if device is None else device,
            dtype=tensor.dtype if dtype is None else dtype,
            non_blocking=True,
            **spyre_kwargs,
        )
    # Short-circuit a true no-op at the call site so Inductor never emits a
    # same-device/dtype spyre_convert FallbackKernel into the graph.
    target_device = device if device is not None else tensor.device
    target_dtype = dtype if dtype is not None else tensor.dtype
    if tensor.device.type == target_device.type and tensor.dtype == target_dtype:
        return tensor
    return torch.ops.sglang_spyre.spyre_convert(
        tensor,
        device,  # ty: ignore[invalid-argument-type]
        dtype,  # ty: ignore[invalid-argument-type]
    )


def convert_tensor_tree(value, *, device=None, dtype=None, predicate=None):
    """Convert matching tensors throughout a nested value."""

    def _convert(item):
        if isinstance(item, torch.Tensor) and (predicate is None or predicate(item)):
            return convert(item, device=device, dtype=dtype)
        return item

    return tree_map(_convert, value)


@lru_cache(maxsize=1)
def register():
    """Register the spyre_convert custom op (``torch.ops.sglang_spyre.spyre_convert``)."""
    # CompositeExplicitAutograd so the op dispatches regardless of input device
    # (convert is called with both CPU and Spyre input tensors).
    direct_register_custom_op(
        op_name="spyre_convert",
        op_func=_convert_op_func,
        fake_impl=_convert_op_fake,
        dispatch_key="CompositeExplicitAutograd",
    )


def place_row_gathered(src: torch.Tensor, fn, name: str) -> torch.Tensor:
    """Move a 2D gather source to device with its rows outermost."""
    # TODO(tdoublep): can this be moved upstream?
    from torch_spyre._C import get_device_dtype, get_elem_in_stick

    from sglang_spyre_backend.ops.layout import device_layout as make_layout

    # fn cannot carry a device_layout, so probe it on one row to learn the destination.
    probe = fn(src[:1])
    if probe.device.type != "spyre":
        return fn(src)

    num_rows, row_width = src.shape
    # Spyre needs a gather's indexed dim at device position 0, and a row must fill
    # whole sticks: 64 elements for fp16 (128-byte stick / 2 bytes per element).
    elems_per_stick = get_elem_in_stick(probe.dtype)
    if row_width % elems_per_stick:
        logger.warning(
            "%s: row width %d is not a multiple of %d, keeping the default layout (slower gather).",
            name,
            row_width,
            elems_per_stick,
        )
        return fn(src)

    return convert(
        src,
        device=probe.device,
        dtype=probe.dtype,
        device_layout=make_layout(
            [num_rows, row_width // elems_per_stick, elems_per_stick],
            [row_width, elems_per_stick, 1],
            get_device_dtype(probe.dtype),
            {(0,): num_rows, (1, 2): row_width},
        ),
    )


# Registered on import: ``convert`` is reached from attention metadata and model
# boundaries alike, and the op must exist before the first trace.
register()
