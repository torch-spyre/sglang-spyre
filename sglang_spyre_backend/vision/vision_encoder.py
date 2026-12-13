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

"""Compiled, bucketed vision encoders for SGLang on Spyre.

Ported from ``spyre_inference/models/_vision_encoder.py`` at ``dd9d5d1e`` (spyre-inference
origin/main). The Spyre side is unchanged: the encoder runs in three graphs, compiled once
per token budget, plus the embedding merge:

    host:   vision_inputs     items -> buffers, one entry per patch
    graph:  vision_embed      patches -> the blocks' input embeddings
    graph:  vision_blocks     the repeated encoder layers
    graph:  vision_project    merge or pool (projection into the text space where the model
                              does it on the card)
    graph:  vision_merge      text + image rows -> the prompt embeddings, per token bucket

What changes is the vLLM glue. Upstream implements vLLM's ``SupportsEncoderCudaGraph``
protocol and lets ``EncoderCudaGraphManager`` pack items into budgets; SGLang has no such
manager, so :class:`VisionEncoder` carries the manager's part itself: the budget list
(``vision_token_budgets``, the same defaults upstream derives), the greedy packing of
``EncoderCudaGraphManager._execute_local`` (sort by tokens, pack while the largest budget
and the per-call item cap allow, defer an item whose own budget outweighs the batch), the
group padding (``_pad_groups``) and the warmup of every budget.

Units follow upstream: an *image token* is one position of ``vision_project``'s output, the unit
of the token budgets, and every image token is ``patches_per_token`` patches.
"""

from __future__ import annotations

import bisect
import logging
import math
from dataclasses import dataclass
from typing import Any, ClassVar

import torch
import torch.nn as nn
import torch.nn.functional as F

from sglang_spyre_backend.custom_ops.utils import convert, place_row_gathered
from sglang_spyre_backend.vision.multimodal_utils import STICK, align_up

logger = logging.getLogger(__name__)


@dataclass
class VisionBuffer:
    """One encoder input, ``[P]`` or ``[P, width]`` over ``P`` patch slots.

    ``pad`` is the value of the slots a budget adds: a scalar, or one ``[width]`` row.
    ``dtype`` is fp16 for activations; integer buffers carry indices (e.g. positions).
    """

    width: int | None
    pad: float | torch.Tensor = 0.0
    dtype: torch.dtype = torch.float16


@dataclass
class VisionEncodeState:
    """One packed batch part-way through the encoder, its activations left on the card."""

    x: torch.Tensor
    block_kwargs: dict[str, Any]
    wanted: frozenset[int]
    hidden: dict[int, torch.Tensor]
    done: int = 0


class GatherTable(nn.Module):
    """A ``[rows, width]`` lookup table that a vision graph gathers rows from by index.

    Stays on the host until the model moves to the card, then is placed with its rows
    outermost, the layout torch-spyre's gather needs.
    """

    def __init__(self, table: torch.Tensor) -> None:
        super().__init__()
        self.table = table

    def _apply(self, fn, recurse=True):
        self.table = place_row_gathered(self.table, fn, type(self).__name__)
        return self

    def gather(self, index: torch.Tensor) -> torch.Tensor:
        """The rows at ``index``."""
        return self.table.index_select(0, index)


def unbind_items(value: Any) -> list[torch.Tensor]:
    """An item field as one tensor per item, whether batched in one tensor or a list."""
    return list(value.unbind(0)) if isinstance(value, torch.Tensor) else list(value)


def offset_major(t: torch.Tensor, merge: int) -> torch.Tensor:
    """``[hp, wp, ...]`` -> ``[merge**2, tokens, ...]``: one group per offset in a merge window."""
    hp, wp = t.shape[:2]
    t = t.reshape(hp // merge, merge, wp // merge, merge, *t.shape[2:])
    t = t.permute(1, 3, 0, 2, *range(4, t.dim()))
    return t.reshape(merge * merge, (hp // merge) * (wp // merge), *t.shape[4:])


# Half of fp16's most negative value: a full `finfo.min` saturates to -inf and NaNs SDPA.
MASK_MIN = torch.finfo(torch.float16).min / 2
# Most items per call with `segment_buffer`: the one-hot is a stick wide, its last column padding.
SEGMENT_ITEMS = STICK - 1


def segment_buffer() -> VisionBuffer:
    """Each patch's item as a one-hot row; padding slots take the last column."""
    return VisionBuffer(STICK, pad=F.one_hot(torch.tensor(STICK - 1), STICK).half())


def one_hot_segments(item_ids: torch.Tensor) -> torch.Tensor:
    return F.one_hot(item_ids, STICK).to(torch.float16)


def segment_mask(segments: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    """Additive `[1, 1, P, P]` mask keeping each patch to its own item."""
    # A matmul: Spyre cannot lay out a column-minus-row broadcast.
    segments = segments.to(dtype)
    return ((1.0 - torch.matmul(segments, segments.t())) * MASK_MIN)[None, None]


def _pad_groups(dst: torch.Tensor, src: torch.Tensor, pad: float | torch.Tensor, groups: int) -> None:
    """Copy ``src`` into the larger ``dst`` group by group, padding each group's tail."""
    d = dst.view(groups, -1, *dst.shape[1:])
    s = src.view(groups, -1, *src.shape[1:])
    d[:] = pad
    d[:, : s.shape[1]].copy_(s)


class VisionEncoder(nn.Module):
    """Upstream's ``SpyreVisionEncoderMixin`` as a module SGLang's model holds.

    A model subclass implements the hooks of section 1; budgets, packing, compile and the
    merge are shared. Items are plain dicts of host tensors (the processor output of one
    image), not vLLM ``mm_kwargs``.
    """

    # --- 1. What a model provides ---
    vision_buffers: dict[str, VisionBuffer]
    patches_per_token: int
    out_hidden_size: int

    def vision_item_tokens(self, items: list[dict[str, Any]]) -> list[int]:
        raise NotImplementedError

    def vision_inputs(self, items: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        raise NotImplementedError

    def vision_embed(self, values: dict[str, torch.Tensor]) -> tuple[torch.Tensor, dict[str, Any]]:
        raise NotImplementedError

    def vision_blocks(self) -> nn.ModuleList:
        raise NotImplementedError

    def vision_project(self, x: torch.Tensor, taps: list[torch.Tensor]) -> torch.Tensor:
        raise NotImplementedError

    def postprocess_encoder_output(self, output: torch.Tensor, tokens: list[int]) -> list[torch.Tensor]:
        """Upstream's default: slice the host output, one item at a time."""
        return list(torch.split(output[: sum(tokens)], tokens))

    # --- 2. Optional overrides ---
    vision_taps: ClassVar[tuple[int, ...]] = ()
    vision_max_items_per_call: ClassVar[int | None] = None

    @property
    def vision_pad_groups(self) -> int:
        return self.patches_per_token

    @property
    def vision_patch_multiple(self) -> int:
        return math.lcm(STICK, self.vision_pad_groups, self.patches_per_token)

    def vision_call_block(self, block: nn.Module, x: torch.Tensor, block_kwargs: dict[str, Any]) -> torch.Tensor:
        return block(x, **block_kwargs)

    def vision_merge(self, text: torch.Tensor, image: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """Graph 4: the image rows where ``mask`` is set (upstream's default)."""
        return torch.where(mask, image, text)

    # --- 3. Budgets (upstream: the manager + get_encoder_cudagraph_budget_range) ---

    # Image tokens of the largest item, from the processor's max_soft_tokens.
    max_tokens_per_item: int
    # Token budgets; set by :meth:`set_token_budgets`.
    token_budgets: list[int]

    def default_budget_range(self, max_model_len: int) -> tuple[int, int]:
        """Upstream ``get_encoder_cudagraph_budget_range``: one patch multiple, and the largest
        item, capped at ``max_model_len``."""
        largest = min(self.max_tokens_per_item, max_model_len)
        return self.vision_patch_multiple // self.patches_per_token, largest

    def set_token_budgets(self, budgets: list[int] | None, max_model_len: int) -> list[int]:
        """``encoder_cudagraph_token_budgets`` when given, else the model's range (upstream's
        manager generates powers of two between them); each rounded up to a whole patch group."""
        unit = self.vision_patch_multiple // self.patches_per_token
        if budgets:
            raw = sorted(budgets)
        else:
            lo, hi = self.default_budget_range(max_model_len)
            raw, b = [], lo
            while b <= hi:
                raw.append(b)
                b *= 2
            if not raw or raw[-1] < hi:
                raw.append(hi)
        self.token_budgets = sorted({align_up(b, unit) for b in raw})
        return self.token_budgets

    @property
    def max_items_per_call(self) -> int:
        cap = self.vision_max_items_per_call
        return cap if cap is not None else max(1, self.token_budgets[-1] // self.token_budgets[0])

    def _fitting_budget(self, tokens: int) -> int | None:
        i = bisect.bisect_left(self.token_budgets, tokens)
        return self.token_budgets[i] if i < len(self.token_budgets) else None

    def pack(self, tokens: list[int]) -> list[tuple[list[int], int]]:
        """``EncoderCudaGraphManager._execute_local``'s greedy packing (one path)."""
        if any(self._fitting_budget(t) is None for t in tokens):
            raise ValueError(
                f"an image of {max(tokens)} tokens exceeds the largest vision budget "
                f"{self.token_budgets[-1]}; list a larger one"
            )
        order = sorted(range(len(tokens)), key=lambda i: tokens[i])
        batches: list[tuple[list[int], int]] = []
        cur: list[int] = []
        cur_tokens = 0
        top = self.token_budgets[-1]
        for i in order:
            t = tokens[i]
            fits = len(cur) < self.max_items_per_call and cur_tokens + t <= top
            defer = False
            if cur and fits:
                b_cur, b_alone = self._fitting_budget(cur_tokens), self._fitting_budget(t)
                b_merged = self._fitting_budget(cur_tokens + t)
                defer = b_cur + b_alone < b_merged and b_alone >= b_cur
            if cur and (not fits or defer):
                batches.append((cur, self._fitting_budget(cur_tokens)))
                cur, cur_tokens = [], 0
            cur.append(i)
            cur_tokens += t
        if cur:
            batches.append((cur, self._fitting_budget(cur_tokens)))
        return batches

    # --- 4. Compile and run ---

    def compile_vision_graphs(self) -> None:
        """Compile ``vision_embed``, every layer, ``vision_project`` and ``vision_merge`` with
        static shapes (upstream ``compile_vision_graphs``). A repeat call is a no-op."""
        if hasattr(self, "_spyre_vision_embed"):
            return
        compile_kwargs: dict[str, Any] = dict(backend="inductor", fullgraph=True, dynamic=False)
        self._spyre_vision_embed = torch.compile(self.vision_embed, **compile_kwargs)
        self._spyre_vision_project = torch.compile(self.vision_project, **compile_kwargs)
        self._spyre_vision_merge = torch.compile(self.vision_merge, **compile_kwargs)
        for block in self.vision_blocks():
            block.compile(**compile_kwargs)

    def vision_start(self, inputs: dict[str, torch.Tensor]) -> VisionEncodeState:
        embed = getattr(self, "_spyre_vision_embed", self.vision_embed)
        depth = len(self.vision_blocks()) + 1
        wanted = frozenset(t % depth for t in self.vision_taps)
        x, block_kwargs = embed(inputs)
        return VisionEncodeState(x, block_kwargs, wanted, {0: x} if 0 in wanted else {})

    def vision_advance(self, state: VisionEncodeState, num_blocks: int | None = None) -> None:
        blocks = self.vision_blocks()
        stop = len(blocks) if num_blocks is None else min(len(blocks), state.done + num_blocks)
        for i in range(state.done, stop):
            state.x = self.vision_call_block(blocks[i], state.x, state.block_kwargs)
            if i + 1 in state.wanted:
                state.hidden[i + 1] = state.x
        state.done = stop

    def vision_finish(self, state: VisionEncodeState) -> torch.Tensor:
        """Remaining blocks, then graph 3; one copy to the host (torch-spyre#3770)."""
        self.vision_advance(state)
        project = getattr(self, "_spyre_vision_project", self.vision_project)
        depth = len(self.vision_blocks()) + 1
        taps = [state.hidden[t % depth] for t in self.vision_taps]
        return convert(project(state.x, taps), device="cpu")

    def encoder_forward(self, inputs: dict[str, torch.Tensor]) -> torch.Tensor:
        return self.vision_finish(self.vision_start(inputs))

    def _device(self) -> torch.device:
        return next(self.vision_blocks().parameters()).device

    def _upload(self, padded: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        device = self._device()
        return {key: convert(value, device=device) for key, value in padded.items()}

    def _padded(self, values: dict[str, torch.Tensor], num_patches: int) -> dict[str, torch.Tensor]:
        padded = self._vision_empty(num_patches)
        for key, src in values.items():
            _pad_groups(padded[key], src, pad=self.vision_buffers[key].pad, groups=self.vision_pad_groups)
        return padded

    @torch.inference_mode()
    def encode(self, items: list[dict[str, Any]]) -> list[torch.Tensor]:
        """Every item's ``[tokens, out_hidden_size]`` host embedding, packed into budgets."""
        tokens = self.vision_item_tokens(items)
        if not tokens:
            return []
        out: list[torch.Tensor | None] = [None] * len(tokens)
        for indices, budget in self.pack(tokens):
            batch = [items[i] for i in indices]
            values = self._checked_inputs(batch)
            output = self.encoder_forward(self._upload(self._padded(values, budget * self.patches_per_token)))
            for i, emb in zip(indices, self.postprocess_encoder_output(output, [tokens[i] for i in indices])):
                out[i] = emb
        return out  # type: ignore[return-value]

    @torch.inference_mode()
    def warmup(self) -> None:
        """Compile every budget once (upstream: the manager's capture), padding-filled inputs."""
        self.compile_vision_graphs()
        for budget in sorted(self.token_budgets, reverse=True):
            logger.info("Spyre vision: warming budget %d", budget)
            self.encoder_forward(self._upload(self._vision_empty(budget * self.patches_per_token)))

    def merge(self, text: torch.Tensor, rows: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """Upstream ``embed_input_ids``' merge: image rows placed on the host at the text's
        ``[T, H]``, combined on the card by ``vision_merge``."""
        mask = convert(mask, device="cpu").bool()
        rows = convert(rows, device="cpu")
        if rows.shape[0] != int(mask.sum()):
            raise ValueError(f"Attempted to assign {rows.shape[0]} multimodal tokens to {int(mask.sum())} placeholders")
        image = torch.zeros(text.shape, dtype=text.dtype)
        image[mask] = rows.to(text.dtype)
        merge = getattr(self, "_spyre_vision_merge", self.vision_merge)
        return merge(text, convert(image, device=text.device), convert(mask[:, None], device=text.device))

    # --- Private helpers ---

    def _vision_empty(self, num_patches: int) -> dict[str, torch.Tensor]:
        out = {}
        for key, buf in self.vision_buffers.items():
            shape = (num_patches,) if buf.width is None else (num_patches, buf.width)
            out[key] = torch.empty(shape, dtype=buf.dtype)
            out[key][:] = buf.pad
        return out

    def _checked_inputs(self, items: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        values = self.vision_inputs(items)
        if set(values) != set(self.vision_buffers):
            raise ValueError(
                f"{type(self).__name__}.vision_inputs returned {sorted(values)}, but "
                f"vision_buffers declares {sorted(self.vision_buffers)}"
            )
        counts = {v.shape[0] for v in values.values()}
        wrong = [k for k, v in values.items() if v.dtype != self.vision_buffers[k].dtype]
        if len(counts) != 1 or wrong:
            raise ValueError(
                f"vision_inputs must return one patch count and the declared dtypes; got "
                f"counts {sorted(counts)}, wrong dtype for {wrong}"
            )
        return values
