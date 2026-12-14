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

"""Pixtral (Ministral-3) vision tower on Spyre, compiled per token budget, for SGLang.

Ported from ``spyre_inference/models/pixtral.py`` at ``dd9d5d1e`` (spyre-inference origin/main),
including #2003 (``vision_embed`` returns the blocks' layout: batched patch matmul, ``ln_pre``
with only the statistics in fp32, so layer 0 shares the block graph) and #1995 (default budgets
``[2048, 3040]`` at 1540 px). Upstream's hooks, unchanged in effect:

- inputs: one image per call, its patches offset-major on the host (``(c, py, px)`` per patch,
  like the conv weight), each with its RoPE position ``row * max_side + col``;
- patch embedding: the conv folded into a ``[patch width, D]`` matrix at load;
- blocks: attention with RoPE as one ``x @ M`` permutation matmul and the stick-aligned SDPA
  (``padded_sdpa``) under a ``[P]`` key-pad row;
- RoPE: ``[cos | sin]`` per position gathered on the card from a ``GatherTable``;
- merge: the patch merger as a batched matmul over the offset groups (merging weight
  ``[merge**2, D, D_out]``), then the projector MLP.

What differs is the checkpoint format. Upstream serves the Mistral-native checkpoint (vLLM's
``pixtral.VisionTransformer``, complex "pair" RoPE on interleaved q/k). SGLang serves the HF
checkpoint (``Mistral3ForConditionalGeneration``), whose conversion permuted q/k for
``rotate_half``: the same rotation is then the "half" permutation with HF's axial cos/sin
tables. The tower here is transformers' ``PixtralVisionModel`` + ``Mistral3MultiModalProjector``,
q/k/v fused into one projection as upstream's ``qkv_proj``.

Tensor parallel as upstream's blocks (vLLM's ``pixtral.Attention`` / ``FeedForward`` with
``disable_tp=is_vit_use_data_parallel()``, False at the default ``mm_encoder_tp_mode="weight"``):
:meth:`SpyrePixtralVisionEncoder.shard_for_tp` keeps this rank's heads of ``qkv_proj``
(``QKVParallelLinear``), the matching input columns of ``o_proj`` and ``down_proj`` (``RowParallelLinear``,
reduced) and its rows of ``gate_proj``/``up_proj`` (``MergedColumnParallelLinear``). Patch embedding, norms and
the projector stay replicated, as upstream's.
"""

from __future__ import annotations

import copy
import logging
from typing import Any, cast

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers.models.mistral3 import modeling_mistral3
from transformers.models.pixtral import modeling_pixtral

from sglang_spyre_backend.custom_ops.utils import convert
from sglang_spyre_backend.vision.multimodal_utils import (
    align_up,
    padded_sdpa,
    rope_perm_matrix,
    rope_rotate_matmul,
)
from sglang_spyre_backend.vision.vision_encoder import (
    MASK_MIN,
    GatherTable,
    VisionBuffer,
    VisionEncoder,
    offset_major,
)

logger = logging.getLogger(__name__)


class SpyrePixtralAttention(nn.Module):
    """Upstream ``SpyrePixtralAttention``: one qkv matmul, RoPE as a matmul, ``padded_sdpa``."""

    rope_perm: torch.Tensor

    def __init__(self, stock: modeling_pixtral.PixtralAttention, dtype: torch.dtype) -> None:
        super().__init__()
        self.n_heads = stock.num_heads
        self.head_dim = stock.head_dim
        self.scaling = stock.scaling
        d = stock.embed_dim
        self.qkv_proj = nn.Linear(d, 3 * d, bias=False, dtype=dtype)
        self.o_proj = stock.o_proj
        self.tp_size = 1
        # Kept until load_weights fills qkv_proj; then dropped.
        self._stock = [stock]
        self.register_buffer("rope_perm", rope_perm_matrix("half", self.head_dim, torch.device("cpu"), dtype),
                             persistent=False)

    def fuse_qkv(self) -> None:
        stock = self._stock[0]
        with torch.no_grad():
            self.qkv_proj.weight.copy_(torch.cat([stock.q_proj.weight, stock.k_proj.weight, stock.v_proj.weight]))
        self._stock = []

    def forward(self, x: torch.Tensor, mask: torch.Tensor, freqs_cis: tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
        cos, sin = freqs_cis
        batch, patches, _ = x.shape
        qkv = self.qkv_proj(x)
        q, k, v = (
            t.reshape(batch, patches, self.n_heads, self.head_dim).transpose(1, 2) for t in qkv.chunk(3, dim=-1)
        )
        q = rope_rotate_matmul(q, cos, sin, self.rope_perm)
        k = rope_rotate_matmul(k, cos, sin, self.rope_perm)
        out = padded_sdpa(q, k, v, mask, scale=float(self.scaling))
        out = out.transpose(1, 2).reshape(batch, patches, self.n_heads * self.head_dim)
        return self.o_proj(out)


class SpyrePixtralBlock(nn.Module):
    """Upstream ``SpyrePixtralTransformerBlock``: ``(x, mask, freqs_cis)``; HF's norms and MLP."""

    def __init__(self, stock: modeling_pixtral.PixtralAttentionLayer, dtype: torch.dtype) -> None:
        super().__init__()
        self.attention_norm = stock.attention_norm
        self.ffn_norm = stock.ffn_norm
        self.feed_forward = stock.feed_forward
        self.attention = SpyrePixtralAttention(stock.attention, dtype)
        self.tp_size = 1

    def _reduce(self, x: torch.Tensor) -> torch.Tensor:
        if self.tp_size == 1:
            return x
        reduce = getattr(self, "_tp_reduce", None)
        if reduce is None:
            from sglang_spyre_backend.qwen3_5 import _reduce as reduce
        return reduce(x)

    def forward(self, x: torch.Tensor, mask: torch.Tensor, freqs_cis: tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
        h = x + self._reduce(self.attention(self.attention_norm(x), mask, freqs_cis))
        return h + self._reduce(self.feed_forward(self.ffn_norm(h)))

    def shard_for_tp(self, rank: int, size: int) -> None:
        """Keep rank ``rank`` of ``size``'s shard (upstream's parallel linears); the block then
        all-reduces the attention and MLP outputs."""
        if size == 1:
            return
        attn = self.attention
        if attn.n_heads % size:
            raise ValueError(f"{attn.n_heads} vision heads do not split over TP {size}")
        local = attn.n_heads // size
        rows = slice(rank * local * attn.head_dim, (rank + 1) * local * attn.head_dim)
        d = attn.n_heads * attn.head_dim
        with torch.no_grad():
            w = attn.qkv_proj.weight
            qkv = torch.cat([w[i * d : (i + 1) * d][rows] for i in range(3)])
            attn.qkv_proj = _linear(qkv)
            attn.o_proj = _linear(attn.o_proj.weight[:, rows])
            ff = self.feed_forward
            inter = ff.gate_proj.weight.shape[0]
            if inter % size:
                raise ValueError(f"vision intermediate size {inter} does not split over TP {size}")
            cols = slice(rank * inter // size, (rank + 1) * inter // size)
            ff.gate_proj = _linear(ff.gate_proj.weight[cols])
            ff.up_proj = _linear(ff.up_proj.weight[cols])
            ff.down_proj = _linear(ff.down_proj.weight[:, cols])
        attn.n_heads = local
        attn.tp_size = self.tp_size = size


def _linear(weight: torch.Tensor) -> nn.Linear:
    out = nn.Linear(weight.shape[1], weight.shape[0], bias=False, dtype=weight.dtype)
    with torch.no_grad():
        out.weight.copy_(weight)
    out.weight.requires_grad_(False)
    return out


def pixtral_hf_rope_tables(rotary: modeling_pixtral.PixtralVisionRotaryEmbedding, max_side: int,
                           head_dim: int) -> tuple[torch.Tensor, torch.Tensor]:
    """fp32 ``[max_side**2, head_dim]`` cos and signed sin, indexed by ``row * max_side + col``.

    HF's axial tables (``PixtralVisionRotaryEmbedding``) for every grid position; ``rotate_half``'s
    sign is baked into the first half of ``sin`` so ``rope_rotate_matmul`` with the "half"
    permutation reproduces ``x*cos + rotate_half(x)*sin``.
    """
    rows, cols = torch.meshgrid(torch.arange(max_side), torch.arange(max_side), indexing="ij")
    pos = torch.stack([rows.flatten(), cols.flatten()], dim=-1)
    # fp32 frequencies recomputed, not the module buffer: model.to(fp16) rounded that one, and
    # the angle is position * inv_freq (spyre-inference gemma4_mm._fp32_inv_freq, same reason).
    inv_freq, scaling = rotary.compute_axial_rope_parameters(rotary.config)
    freqs = pos[..., None].float() * inv_freq.float()
    cos = rotary.recomposition_frequencies(freqs.cos() * scaling)
    sin = rotary.recomposition_frequencies(freqs.sin() * scaling)
    half = head_dim // 2
    sin = torch.cat([-sin[:, :half], sin[:, half:]], dim=-1)
    return cos.float(), sin.float()


def offset_major_merge_weight(weight: torch.Tensor, merge: int) -> torch.Tensor:
    """Upstream: the merging layer's ``[D_out, D * merge**2]`` weight (columns in ``unfold``'s
    ``(c, ki, kj)`` order) as ``[merge**2, D, D_out]``, one slice per offset group."""
    out_dim, in_dim = weight.shape
    return weight.reshape(out_dim, in_dim // merge**2, merge**2).permute(2, 1, 0).contiguous()


class SpyrePixtralVisionEncoder(VisionEncoder):
    """Upstream ``SpyrePixtralForConditionalGeneration``'s vision half, as one module.

    ``config`` is the full ``Mistral3Config``. Items: ``{"image": [C, H, W], "size": (h, w)}``,
    the processor's (possibly padded) pixels and the image's own size.
    """

    # One image per call, so attention needs a [P] key-pad row, not a dense [P, P] image mask.
    vision_max_items_per_call = 1

    def __init__(self, config, dtype: torch.dtype = torch.float16) -> None:
        super().__init__()
        vision_config = copy.deepcopy(config.vision_config)
        vision_config._attn_implementation = "sdpa"
        self.config = config
        self.dtype = dtype
        self.vision_tower = modeling_pixtral.PixtralVisionModel(vision_config).to(dtype)
        self.multi_modal_projector = modeling_mistral3.Mistral3MultiModalProjector(config).to(dtype)
        args = vision_config
        self._patch = args.patch_size
        self._merge = config.spatial_merge_size
        self.patches_per_token = self._merge**2
        self.out_hidden_size = config.text_config.hidden_size
        self._max_side = args.image_size // args.patch_size
        self._head_dim = args.hidden_size // args.num_attention_heads
        self._patch_width = align_up(args.num_channels * args.patch_size**2)
        self.vision_buffers = {
            "patches": VisionBuffer(self._patch_width),
            "key_pad": VisionBuffer(None, pad=MASK_MIN),
            "positions": VisionBuffer(None, pad=0, dtype=torch.int64),
        }
        layers = self.vision_tower.transformer.layers
        for i in range(len(layers)):
            layers[i] = SpyrePixtralBlock(layers[i], dtype)
        # Largest image: image_size (1540 px) a side.
        self.max_tokens_per_item = (self._max_side // self._merge) ** 2

    def load_weights(self, weights) -> set[str]:
        """``(name, tensor)`` past ``model.``: ``vision_tower.*`` and ``multi_modal_projector.*``."""
        stock = {}
        for i, block in enumerate(self.vision_tower.transformer.layers):
            for p in ("q_proj", "k_proj", "v_proj"):
                stock[f"vision_tower.transformer.layers.{i}.attention.{p}.weight"] = getattr(
                    block.attention._stock[0], p
                ).weight
        params = dict(self.named_parameters())
        params.update(stock)
        loaded: set[str] = set()
        for name, w in weights:
            if name.startswith("model."):
                name = name[len("model.") :]
            if name not in params:
                raise KeyError(f"Pixtral vision weight {name!r} has no parameter in the Spyre tower")
            p = params[name]
            if p.shape != w.shape:
                raise ValueError(f"{name}: checkpoint {tuple(w.shape)} vs tower {tuple(p.shape)}")
            with torch.no_grad():
                p.copy_(w.to(p.dtype))
            loaded.add(name)
        for block in self.vision_tower.transformer.layers:
            block.attention.fuse_qkv()
        return loaded

    def expected_weights(self) -> set[str]:
        names = {n for n in self.state_dict() if ".attention.qkv_proj." not in n}
        for i in range(len(self.vision_tower.transformer.layers)):
            for p in ("q_proj", "k_proj", "v_proj"):
                names.add(f"vision_tower.transformer.layers.{i}.attention.{p}.weight")
        return names

    def process_weights_after_loading(self) -> None:
        """Upstream: the patch conv as a ``[patch width, D]`` matrix and the merging weight
        offset-major, in place on the host; plus the RoPE gather table."""
        tower = self.vision_tower
        weight = tower.patch_conv.weight.detach().flatten(1).float()
        weight_t = F.pad(weight, (0, self._patch_width - weight.shape[1])).t().contiguous()
        tower.patch_conv = nn.Module()
        tower.patch_conv.weight = nn.Parameter(weight_t.to(self.dtype), requires_grad=False)
        layer = self.multi_modal_projector.patch_merger.merging_layer
        merge_weight = offset_major_merge_weight(layer.weight.detach(), self._merge)
        layer.weight = nn.Parameter(merge_weight, requires_grad=False)
        cos, sin = pixtral_hf_rope_tables(tower.patch_positional_embedding, self._max_side, self._head_dim)
        self.spyre_rope_table = GatherTable(torch.cat([cos, sin], dim=-1).to(self.dtype))
        tower.patch_positional_embedding = None

    def shard_for_tp(self, rank: int, size: int) -> None:
        """Shard every block over TP (see the module docstring); call after ``load_weights``."""
        for block in self.vision_tower.transformer.layers:
            block.shard_for_tp(rank, size)

    def set_max_soft_tokens(self, longest_edge: int | None = None) -> None:
        if longest_edge:
            self.max_tokens_per_item = (longest_edge // self._patch // self._merge) ** 2

    def default_budget_range(self, max_model_len: int) -> tuple[int, int]:
        # Upstream (#1995): each budget is an encoder compile at warmup; smaller images pad up to 2048.
        _, largest = super().default_budget_range(max_model_len)
        return min(2048, largest), largest

    # --- hooks ---

    def vision_item_tokens(self, items: list[dict[str, Any]]) -> list[int]:
        p = self._patch
        return [(int(it["size"][0]) // p) * (int(it["size"][1]) // p) // self.patches_per_token for it in items]

    def vision_inputs(self, items: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        if len(items) != 1:
            raise ValueError(f"one image per encoder call, got {len(items)}")
        (it,) = items
        p, m = self._patch, self._merge
        h, w = int(it["size"][0]), int(it["size"][1])
        img = convert(it["image"], device="cpu")[:, :h, :w]
        c = img.shape[0]
        assert h % (p * m) == 0 and w % (p * m) == 0, f"{h}x{w} is not a multiple of {p * m}"
        hp, wp = h // p, w // p
        patches = img.reshape(c, hp, p, wp, p).permute(1, 3, 0, 2, 4)
        flat = offset_major(patches.reshape(hp, wp, -1), m).flatten(0, 1).to(torch.float16)
        grid = torch.arange(hp)[:, None] * self._max_side + torch.arange(wp)[None, :]
        return {
            "patches": F.pad(flat, (0, self._patch_width - flat.shape[1])),
            "key_pad": torch.zeros(flat.shape[0], dtype=torch.float16),
            "positions": offset_major(grid, m).flatten().to(torch.int64),
        }

    def vision_embed(self, values: dict[str, torch.Tensor]) -> tuple[torch.Tensor, dict[str, Any]]:
        tower = self.vision_tower
        patch_weight_t = cast(torch.Tensor, tower.patch_conv.weight)
        # Batched, not unsqueezed after: the unsqueeze re-lays x off the blocks' layout (#2003).
        x = torch.matmul(values["patches"].unsqueeze(0).to(patch_weight_t.dtype), patch_weight_t)
        # ln_pre by hand (#2003): only the [rows, 1] statistics in fp32, the elementwise math in
        # x's dtype, two scale roundings (rsqrt, then weight), as upstream.
        norm = tower.ln_pre
        variance = x.float().pow(2).mean(dim=-1, keepdim=True)
        x = x * torch.rsqrt(variance + norm.variance_epsilon).to(x.dtype)
        x = x * norm.weight.to(x.dtype)
        mask = values["key_pad"].to(x.dtype)[None, None, None, :]
        rope = self.spyre_rope_table.gather(values["positions"])
        freqs_cis = (rope[:, : self._head_dim], rope[:, self._head_dim :])
        return x, {"mask": mask, "freqs_cis": freqs_cis}

    def vision_blocks(self) -> nn.ModuleList:
        return self.vision_tower.transformer.layers

    def vision_project(self, x: torch.Tensor, taps: list[torch.Tensor]) -> torch.Tensor:
        proj = self.multi_modal_projector
        x = proj.norm(x.squeeze(0))
        x = x.reshape(self.patches_per_token, -1, x.shape[-1])
        merge_weight = cast(torch.Tensor, proj.patch_merger.merging_layer.weight)
        x = torch.matmul(x, merge_weight).sum(dim=0)
        return proj.linear_2(proj.act(proj.linear_1(x)))
