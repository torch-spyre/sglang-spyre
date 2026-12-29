# SPDX-License-Identifier: Apache-2.0
"""Spyre encoder (BERT / RoBERTa / XLM-R) pooling path for SGLang.

SGLang builds its own BERT-family model (``sglang.srt.models.bert`` /
``roberta``) and loads the checkpoint on the host. :func:`prepare_encoder` then
moves the math to Spyre the way spyre-inference runs the same models, and
replaces the model's ``forward``. Ported from spyre-inference ``dd9d5d1`` (the
files are unchanged since ``3dfe784``, the newest commit on the pod RPMs):

- ``v1/worker/spyre_shape_bucketer.py``: the pooling body ``R`` and its tiers
  (``encoder_body_budgets`` / ``encoder_budget_rows``), the power-of-two length
  ladder (``_encoder_lengths``), the rectangles ``(L, R // L)``
  (``_encoder_shape_tables``), ``encoder_rectangle_for_batch``,
  ``expand_packed_to_encoder_grid``, ``expand_packed_token_types`` and
  ``pooling_default_max_num_seqs``.
- ``v1/attention/backends/spyre_encoder_attn.py``: ``encoder_key_pad_mask`` and
  ``_encoder_rect_kernel``. Head sizes here fill whole sticks, so upstream traces
  the rectangle into the block graph (``install_encoder``); each rectangle is a
  block graph of its own and the mask's shape carries ``(width, extent)``.
- ``models/bert.py``: ``split_bert_qkv`` -- the fused QKV projection runs as three
  matmuls on host-transposed weights (torch-spyre#6566).
- ``models/_token_type.py`` / ``models/roberta.py``: segment ids as a side input
  and one compiled embedding prologue (word + segment + position gathers and the
  LayerNorm); RoBERTa positions offset by ``padding_idx + 1`` on the host, with
  ``max_model_len`` capped to what the offset table can index.
- ``v1/pool/spyre_pooler.py``: CLS rows via ``index_select`` with the row count
  padded to a power of two (``select_rows`` / ``pad_row_count_to_bucket``), MEAN
  per rectangle lane with the fp32 round-trip reduce, then the head dtype cast and
  L2 normalisation on the host (``SpyreEmbeddingPoolerHead`` casts on the host).

SGLang glue differs from vLLM's: SGLang hands the model one packed prefill batch
(``forward_batch.extend_seq_lens_cpu``), so the step plan is built here, before
the first device op, rather than in a runner ``_preprocess``. Upstream's ragged
path (a batch wider than every rectangle) is not ported: such a batch is split
into rectangles that each run the body. With the default
``max_running_requests = pooling_default_max_num_seqs`` it is unreachable, as
upstream notes for its own default.
"""

from __future__ import annotations

import logging
import math
import os
import time
from collections.abc import Sequence
from dataclasses import dataclass

import torch
import torch.nn.functional as F

logger = logging.getLogger(__name__)

# One Spyre stick of fp16 (upstream ENCODER_SEQ_ALIGNMENT / ENCODER_LEN_ALIGNMENT).
ENCODER_SEQ_ALIGNMENT = 64
# Upstream POOLING_FAST_BODY_ROWS: measured throughput peak for a pooling body.
POOLING_FAST_BODY_ROWS = 2048


# ---------------------------------------------------------------------------
# Shape tables (spyre_shape_bucketer.py)
# ---------------------------------------------------------------------------


def _next_power_of_2(n: int) -> int:
    return 1 if n <= 1 else 1 << (n - 1).bit_length()


def _align_up_pow2(n: int) -> int:
    """A whole power-of-two number of sticks, so every length divides the body."""
    return ENCODER_SEQ_ALIGNMENT * _next_power_of_2(-(-n // ENCODER_SEQ_ALIGNMENT))


def pooling_default_max_num_seqs(max_model_len: int) -> int:
    """Max-length sequences the fast body holds; the ragged path is then unreachable."""
    return max(1, POOLING_FAST_BODY_ROWS // _align_up_pow2(max_model_len))


def _encoder_lengths(max_model_len: int, override: str | None = None) -> tuple[int, ...]:
    """Stick-aligned powers of two up to ``max_model_len`` (``SPYRE_ATTN_QUERY_BUCKETS`` overrides)."""
    limit = _align_up_pow2(max_model_len)
    if override:
        kept = sorted(
            {_align_up_pow2(int(v)) for v in override.split(",") if v.strip() and int(v) > 0}
        )
        kept = [v for v in kept if v <= limit]
        if limit not in kept:
            kept.append(limit)
        return tuple(kept)
    ladder, size = [], ENCODER_SEQ_ALIGNMENT
    while size < limit:
        ladder.append(size)
        size *= 2
    ladder.append(limit)
    return tuple(ladder)


def encoder_budget_rows(max_model_len: int, max_num_batched_tokens: int, max_num_seqs: int) -> int:
    longest = _align_up_pow2(max_model_len)
    rows = min(int(max_num_batched_tokens), max(1, int(max_num_seqs)) * longest)
    return max(longest, rows // longest * longest)


def encoder_body_budgets(
    max_model_len: int, max_num_batched_tokens: int, max_num_seqs: int
) -> tuple[int, ...]:
    full = encoder_budget_rows(max_model_len, max_num_batched_tokens, max_num_seqs)
    longest = _align_up_pow2(max_model_len)
    if full > longest:
        full = max(longest, min(full, POOLING_FAST_BODY_ROWS))
    if full <= POOLING_FAST_BODY_ROWS:
        return (full,)
    tiers, size = [], POOLING_FAST_BODY_ROWS
    while size < full:
        tiers.append(size)
        size *= 2
    tiers.append(full)
    return tuple(tiers)


@dataclass(frozen=True)
class EncoderShapeTables:
    budgets: tuple[int, ...]
    lengths: tuple[int, ...]
    rectangles: tuple[tuple[int, int], ...]  # (extent L, width B), L * B is a body


def encoder_shape_tables(
    max_model_len: int, max_num_batched_tokens: int, max_num_seqs: int
) -> EncoderShapeTables:
    lengths = _encoder_lengths(max_model_len, os.environ.get("SPYRE_ATTN_QUERY_BUCKETS"))
    budgets = encoder_body_budgets(max_model_len, max_num_batched_tokens, max_num_seqs)
    rectangles: list[tuple[int, int]] = []
    previous = 0
    for budget in budgets:
        for length in lengths:
            reaches = previous <= 0 or max_num_seqs * length > previous
            if length <= budget and budget % length == 0 and reaches:
                rectangles.append((length, budget // length))
        previous = budget
    return EncoderShapeTables(budgets, lengths, tuple(rectangles))


def encoder_rectangle_for_batch(
    num_seqs: int, max_len: int, rectangles: Sequence[tuple[int, int]]
) -> tuple[int, int] | None:
    """Shortest declared length covering ``max_len``, if the batch is no wider than its rectangle."""
    if num_seqs < 1 or max_len < 1:
        return None
    for length, batch in rectangles:
        if length >= max_len:
            return (length, batch) if num_seqs <= batch else None
    return None


def expand_packed_to_encoder_grid(
    input_ids: Sequence[int],
    positions: Sequence[int],
    query_lens: Sequence[int],
    batch_bucket: int,
    len_bucket: int,
    pad_token_id: int = 0,
    position_offset: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pad each sequence to ``L`` and the batch to ``B``; two ``[B*L]`` int64 tensors.

    Pad tokens continue positions from the true length; batch-pad lanes are
    ``pad_token_id`` at positions ``0 .. L-1``. ``position_offset`` is RoBERTa's
    ``padding_idx + 1``. Host Python lists, as upstream (#981).
    """
    if len(query_lens) > batch_bucket:
        raise ValueError(f"num_seqs={len(query_lens)} exceeds batch_bucket={batch_bucket}")
    total = batch_bucket * len_bucket
    padded_ids = [int(pad_token_id)] * total
    padded_pos = [o + position_offset for o in range(len_bucket)] * batch_bucket
    src = 0
    for seq_idx, length in enumerate(query_lens):
        dst = seq_idx * len_bucket
        padded_ids[dst : dst + length] = input_ids[src : src + length]
        padded_pos[dst : dst + length] = [
            int(p) + position_offset for p in positions[src : src + length]
        ]
        src += length
    return (
        torch.tensor(padded_ids, dtype=torch.int64),
        torch.tensor(padded_pos, dtype=torch.int64),
    )


def expand_packed_token_types(
    token_type_ids: Sequence[int], query_lens: Sequence[int], batch_bucket: int, len_bucket: int
) -> torch.Tensor:
    grid = [0] * (batch_bucket * len_bucket)
    src = 0
    for seq_idx, length in enumerate(query_lens):
        dst = seq_idx * len_bucket
        grid[dst : dst + length] = token_type_ids[src : src + length]
        src += length
    return torch.tensor(grid, dtype=torch.int64)


# ---------------------------------------------------------------------------
# Attention (spyre_encoder_attn.py)
# ---------------------------------------------------------------------------


def encoder_key_pad_mask(extent: int, kv_lens: Sequence[int], dtype: torch.dtype) -> torch.Tensor:
    """Additive key-pad ``[N, 1, 1, extent]``; ``finfo.min / 2`` keeps fp16 headroom."""
    lens = torch.tensor(list(kv_lens), dtype=torch.int32).unsqueeze(1)
    pos = torch.arange(extent, dtype=torch.int32).unsqueeze(0)
    row = torch.where(
        pos < lens,
        torch.zeros((), dtype=dtype),
        torch.tensor(torch.finfo(dtype).min / 2, dtype=dtype),
    )
    return row.view(len(lens), 1, 1, extent).contiguous()


def _encoder_rect_kernel(query, key, value, mask, scale, width, extent, num_heads, num_kv_heads, head_size):
    """Rectangular path: view ``[B*L, H, D]`` as the grid, attend, un-view (upstream verbatim)."""
    q = query.view(width, extent, num_heads, head_size).transpose(1, 2)
    k = key.view(width, extent, num_kv_heads, head_size).transpose(1, 2)
    v = value.view(width, extent, num_kv_heads, head_size).transpose(1, 2)
    attn = F.scaled_dot_product_attention(
        q, k, v, attn_mask=mask, scale=scale, is_causal=False,
        enable_gqa=(num_heads != num_kv_heads),
    )
    return attn.transpose(1, 2).reshape(width * extent, num_heads, head_size)


# ---------------------------------------------------------------------------
# Block graphs
# ---------------------------------------------------------------------------


def _linear_t(x, weight_t, bias):
    """``spyre_linear_t``: ``x @ Wᵀ (+ b)`` on a host-transposed weight."""
    out = torch.matmul(x, weight_t)
    return out + bias if bias is not None else out


def _act(x, name: str):
    if name == "gelu":
        return F.gelu(x)
    if name in ("gelu_pytorch_tanh", "gelu_new"):
        return F.gelu(x, approximate="tanh")
    if name == "relu":
        return F.relu(x)
    raise NotImplementedError(f"encoder activation {name!r}")


def _encoder_layer(h, mask, w, num_heads: int, head_size: int, scale: float, eps: float, act: str):
    """One ``BertLayer``: split QKV, traced rectangle attention, out-proj + LN, FFN + LN.

    The rectangle comes from the mask's shape, as upstream's ``EncoderGrid``: a
    static shape rather than an attribute Dynamo would guard on.
    """
    (wq, bq, wk, bk, wv, bv, wo, bo, g1, b1, wi, bi, wo2, bo2, g2, b2) = w
    width, extent = mask.shape[0], mask.shape[-1]
    hidden = h.shape[-1]
    q = _linear_t(h, wq, bq)
    k = _linear_t(h, wk, bk)
    v = _linear_t(h, wv, bv)
    a = _encoder_rect_kernel(
        q.view(-1, num_heads, head_size), k.view(-1, num_heads, head_size),
        v.view(-1, num_heads, head_size), mask, scale, width, extent,
        num_heads, num_heads, head_size,
    ).reshape(-1, num_heads * head_size)
    h1 = F.layer_norm(_linear_t(a, wo, bo) + h, (hidden,), g1, b1, eps)
    inter = _act(_linear_t(h1, wi, bi), act)
    return F.layer_norm(_linear_t(inter, wo2, bo2) + h1, (hidden,), g2, b2, eps)


# Head groups (models/bert.py ``_group_heads``): where torch-spyre's SDPA planner KV-tiles a
# rectangle's attention but runs half the heads untiled, two groups with their own Q/K/V
# matmuls and out-proj rows keep Q, K, V out of HBM (torch-spyre/torch-spyre#6567).
_GROUPS = 2


def _kv_tiled(width: int, extent: int, heads: int, kv_heads: int, head_dim: int) -> bool:
    from torch_spyre._inductor import config, decompositions

    q, kv = width * heads * extent * head_dim, width * kv_heads * extent * head_dim
    plan = decompositions._select_sdpa_tiling(
        batch_size=width, num_heads=heads, num_kvheads=kv_heads, max_seqlen_q=extent,
        max_seqlen_kv=extent, head_dim=head_dim, element_size=2, num_cores=config.sencores,
        lx_budget_bytes=decompositions._sdpa_lx_budget_bytes(),
        mask_shapes=((width, 1, 1, extent),),
        # The view(B, L, H, D).transpose(1, 2) head axis is never dense: head tiles stage via HBM.
        head_tile_staging_bytes=2 * (q + 2 * kv) * 2,
    )
    return plan.num_kv_blocks * plan.num_q_tiles * plan.num_head_tiles * plan.num_batch_tiles > 1


def grouped_rectangles(rectangles, heads: int, kv_heads: int, head_dim: int) -> frozenset[tuple[int, int]]:
    """The ``(width, extent)`` of each ``(extent, width)`` rectangle that head groups untile."""
    if heads % _GROUPS or kv_heads % _GROUPS:
        return frozenset()
    g = _GROUPS
    return frozenset(
        (width, extent)
        for extent, width in rectangles
        if _kv_tiled(width, extent, heads, kv_heads, head_dim)
        and not _kv_tiled(width, extent, heads // g, kv_heads // g, head_dim)
    )


def _encoder_layer_grouped(h, mask, w, wg, num_heads: int, head_size: int, scale: float, eps: float, act: str):
    """``_encoder_layer`` with attention as ``_GROUPS`` head groups (upstream ``_grouped_forward``)."""
    (_, _, _, _, _, _, _, bo, g1, b1, wi, bi, wo2, bo2, g2, b2) = w
    width, extent = mask.shape[0], mask.shape[-1]
    hidden = h.shape[-1]
    heads = num_heads // _GROUPS
    out = bo
    for g in range(_GROUPS):
        wq, bq, wk, bk, wv, bv, wo = wg[7 * g : 7 * g + 7]
        a = _encoder_rect_kernel(
            _linear_t(h, wq, bq).view(-1, heads, head_size),
            _linear_t(h, wk, bk).view(-1, heads, head_size),
            _linear_t(h, wv, bv).view(-1, heads, head_size),
            mask, scale, width, extent, heads, heads, head_size,
        )
        out = torch.matmul(a.reshape(-1, heads * head_size), wo) + out
    h1 = F.layer_norm(out + h, (hidden,), g1, b1, eps)
    inter = _act(_linear_t(h1, wi, bi), act)
    return F.layer_norm(_linear_t(inter, wo2, bo2) + h1, (hidden,), g2, b2, eps)


def _embed_prologue(ids, pos, types, word, pos_table, type_table, g, b, eps: float):
    """``SpyreTokenTypeEmbedding._compiled_forward``: three gathers and the LayerNorm, one graph."""
    e = F.embedding(ids, word) + F.embedding(types, type_table) + F.embedding(pos, pos_table)
    return F.layer_norm(e, (e.shape[-1],), g, b, eps)


def _mean_pool_row_mask_mul(hidden_states, row_mask):
    return (hidden_states * row_mask).contiguous()


def _mean_pool_grid_reduce(prod, lens, extent: int):
    grid = prod.view(-1, extent, prod.shape[-1])[: lens.shape[0]]
    return (grid.to(torch.float32).sum(dim=1) / lens).to(prod.dtype)


# Short-row pad of a classifier matmul (torch-spyre#4032; custom_ops/linear.py _PAD_ROWS).
_PAD_ROWS = 8


def _cls_head_kernel(x, dense_wt, dense_b, out_wt, out_b):
    """``_roberta_classifier_head_kernel`` (v1/pool/spyre_pooler.py): dense -> tanh -> out_proj
    on the CLS rows in one graph, fp16 on the card. BERT's pooler (dense + tanh) followed by
    its classifier Linear is the same chain."""
    rows = x.shape[0]
    if 0 < rows < _PAD_ROWS:
        x = F.pad(x, (0, 0, 0, _PAD_ROWS - rows))
    h = torch.tanh(torch.matmul(x, dense_wt) + dense_b)
    out = torch.matmul(h, out_wt) + out_b
    if 0 < rows < _PAD_ROWS:
        out = out[:rows]
    return out


def pad_row_count_to_bucket(rows: list[int]) -> tuple[list[int], int]:
    n = len(rows)
    if n <= 1:
        return rows, n
    target = _next_power_of_2(n)
    return rows + [rows[-1]] * (target - n), n


# ---------------------------------------------------------------------------
# Model preparation
# ---------------------------------------------------------------------------


def _verified(fn, tag: str):
    """``fn`` compiled for the card behind ``spyre_selftest.compile_verified``: the first card
    call (and the next rechecks) is compared with ``fn`` run eagerly on the host, and a
    mismatching CP-SAT plan is recompiled under the next seed (``spyre_compile_guard``)."""
    from sglang_spyre_backend import spyre_selftest
    from sglang_spyre_backend.model_wrapper import unique_code

    def make(seed, fx=False):
        t = tag if not seed else f"{tag}_s{seed}"
        # dynamic=False is mandatory: the Spyre backend rejects SymInt shapes.
        return torch.compile(unique_code(fn, t), backend="inductor", dynamic=False, fullgraph=True,
                             options={"fx_graph_cache": bool(fx)})

    verified = spyre_selftest.compile_verified(fn, "encoder:" + tag, make)
    if os.environ.get("SGLANG_SPYRE_ENCODER_GUARD_SKIP", "0") != "1":
        return verified
    return _skip_guards_when_warm(verified)


def _skip_guards_when_warm(fn, warm_calls: int = 8):
    """After ``warm_calls`` fully guarded calls (compile + the self-test rechecks), run under
    ``skip_guard_eval_unsafe``: Dynamo then evaluates only the guards that tell this code
    object's cache entries apart. Each wrapped graph serves one rectangle (its own code
    object, fixed shapes), so the per-call guard walk over the 16 weight tensors is the
    pure overhead the memory note measured (~245 us/call on shared code objects)."""
    count = [0]

    def run(*args, **kwargs):
        if count[0] < warm_calls:
            count[0] += 1
            return fn(*args, **kwargs)
        with torch.compiler.set_stance(skip_guard_eval_unsafe=True):
            return fn(*args, **kwargs)

    run.__wrapped__ = fn
    return run


def _encoder_parts(model):
    """``(base, kind)``: the module holding ``embeddings`` / ``encoder``, and the task head."""
    from sglang.srt.models.bert import BertForSequenceClassification, BertModel
    from sglang.srt.models.roberta import (
        XLMRobertaForSequenceClassification,
        XLMRobertaModel,
    )

    if isinstance(model, XLMRobertaModel):
        if getattr(model, "_is_sparse", False):
            return None
        return model.roberta, "embed"
    if isinstance(model, XLMRobertaForSequenceClassification):
        return model.roberta, "roberta_cls"
    if isinstance(model, BertForSequenceClassification):
        return model.bert, "bert_cls"
    if isinstance(model, BertModel):
        if model.use_bert_pooler:
            return None
        return model, "embed"
    return None


def is_spyre_encoder(model) -> bool:
    return _encoder_parts(model) is not None


def roberta_position_delta(hf_config) -> int:
    """``padding_idx + 1`` for absolute-position RoBERTa, else 0 (upstream ``roberta_position_delta``)."""
    archs = getattr(hf_config, "architectures", None) or []
    if not any("Roberta" in a for a in archs):
        return 0
    if getattr(hf_config, "position_embedding_type", "absolute") != "absolute":
        return 0
    pad = getattr(hf_config, "pad_token_id", None)
    return pad + 1 if isinstance(pad, int) else 0


def pooling_config(model_path: str, revision=None):
    """``(pooling, normalize)`` from a sentence-transformers checkpoint, or ``None``.

    Upstream vLLM reads the same ``modules.json`` / ``1_Pooling/config.json``;
    SGLang's BERT/XLM-R classes hardcode CLS + normalize, which is wrong for MEAN
    checkpoints (multilingual-e5, all-roberta-large-v1). Follows Ariel Gera's
    ``embedding.pooling_config`` on ``feat/hf-adapters-transformers``.
    """
    import json
    from pathlib import Path

    from transformers.utils.hub import cached_file

    def read(name):
        try:
            path = cached_file(model_path, name, revision=revision,
                               _raise_exceptions_for_missing_entries=False)
        except Exception:
            return None
        return json.loads(Path(path).read_text()) if path is not None else None

    modules = read("modules.json")
    if not isinstance(modules, list):
        return None
    pool = next((m for m in modules if m.get("type", "").endswith(".Pooling")), None)
    if pool is None:
        return None
    meta = read(f"{pool['path']}/config.json") or {}
    if meta.get("pooling_mode_cls_token"):
        mode = "CLS"
    elif meta.get("pooling_mode_mean_tokens"):
        mode = "MEAN"
    elif meta.get("pooling_mode_lasttoken"):
        mode = "LAST"
    else:
        return None
    normalize = any(m.get("type", "").endswith(".Normalize") for m in modules)
    return mode, normalize


def _resolved(args, name: str, default):
    """``name`` as SGLang resolved it (its runtime-context config), else the server_args field."""
    try:
        from sglang.srt.runtime_context import get_schedule

        value = getattr(get_schedule(), name)
        if value is not None:
            return value
    except Exception:  # noqa: BLE001 (not a schedule field / no runtime context)
        pass
    return getattr(args, name, default)


class SpyreEncoder:
    """The encoder body on Spyre, its step planner and the pooling tail."""

    def __init__(self, model, runner, device: torch.device):
        parts = _encoder_parts(model)
        assert parts is not None
        self.model = model
        self.base, self.kind = parts
        self.device = device
        cfg = self.base.config
        self.config = cfg
        self.dtype = torch.float16
        self.num_heads = int(cfg.num_attention_heads)
        self.hidden = int(cfg.hidden_size)
        self.head_size = self.hidden // self.num_heads
        if self.head_size % ENCODER_SEQ_ALIGNMENT:
            # Upstream pads sub-stick heads (bert_head_pad.py); not ported yet.
            raise NotImplementedError(
                f"Spyre encoder: head size {self.head_size} is not a whole {ENCODER_SEQ_ALIGNMENT}-element stick"
            )
        self.scale = self.head_size**-0.5
        self.eps = float(cfg.layer_norm_eps)
        self.act = cfg.hidden_act
        self.pad_token_id = int(getattr(cfg, "pad_token_id", 0) or 0)
        self.position_offset = roberta_position_delta(cfg)

        args = runner.server_args
        rows = getattr(cfg, "max_position_embeddings", None)
        # The longest prompt SGLang admits (TpModelWorker max_req_input_len): upstream's
        # max_model_len, from which the length ladder derives.
        self.max_model_len = max(1, int(runner.model_config.context_len) - _SGLANG_INPUT_RESERVE)
        if isinstance(rows, int):
            # cap_max_model_len_for_position_offset: never index past the position table.
            self.max_model_len = min(self.max_model_len, rows - self.position_offset)
        seqs = int(_resolved(args, "max_running_requests", None) or pooling_default_max_num_seqs(self.max_model_len))
        tokens = int(_resolved(args, "max_prefill_tokens", None) or POOLING_FAST_BODY_ROWS)
        self.max_num_seqs = seqs
        self.tables = encoder_shape_tables(self.max_model_len, tokens, seqs)
        logger.info(
            "Spyre encoder: bodies %s, rectangles %s (max_model_len %d, max_num_seqs %d)",
            self.tables.budgets, self.tables.rectangles, self.max_model_len, seqs,
        )

        self.pooling, self.normalize = "CLS", True
        if self.kind == "embed":
            pooler = getattr(model, "pooler", None)
            from sglang.srt.layers.pooler import PoolingType

            if pooler is not None and hasattr(pooler, "pooling_type"):
                self.pooling = PoolingType(pooler.pooling_type).name
                self.normalize = bool(pooler.normalize)
            st = pooling_config(runner.model_config.model_path, getattr(runner.model_config, "revision", None))
            if st is not None:
                self.pooling, self.normalize = st
            if self.pooling == "LAST":
                raise NotImplementedError("Spyre encoder: LAST pooling")
        logger.info("Spyre encoder: %s, pooling %s, normalize %s", self.kind, self.pooling, self.normalize)

        # Head groups need the compiled (traced-in) rectangle path; eager never inlines it.
        self.group_rects: frozenset = frozenset()
        if device.type == "spyre" and os.environ.get("SGLANG_SPYRE_ENCODER_GROUPS", "1") == "1":
            try:
                self.group_rects = grouped_rectangles(
                    self.tables.rectangles, self.num_heads, self.num_heads, self.head_size
                )
            except Exception as e:  # noqa: BLE001 (upstream: warning_once, groups disabled)
                logger.warning("Encoder head groups disabled: %r", e)
        self.grouped = bool(self.group_rects)
        if self.grouped:
            logger.info("Spyre encoder: attention runs as %d head groups on rectangles %s",
                        _GROUPS, sorted(self.group_rects))
        self._place_weights()
        # Compiled on the card (upstream STOCK_TORCH_COMPILE); one compiled object per
        # rectangle so each one's first call is self-tested on its own shape.
        self._compiled = device.type == "spyre" and os.environ.get("SGLANG_SPYRE_ENCODER_EAGER") != "1"
        self._layer_fns: dict[tuple[int, int], object] = {}
        self._embed_fn = _verified(_embed_prologue, "embed") if self._compiled else _embed_prologue
        self._mask_mul = (
            _verified(_mean_pool_row_mask_mul, "mean_mask") if self._compiled else _mean_pool_row_mask_mul
        )
        self._mean_reduce_fns: dict[tuple[int, int], object] = {}
        self._head_fns: dict[int, object] = {}
        self.stats = {"steps": 0, "rect_steps": 0, "split_steps": 0}
        # SGLANG_SPYRE_ENCODER_OVERLAP=1 (platform leaves SGLang's overlap scheduler on): the
        # pooled rows of step N are fetched while step N+1 runs (see forward / flush).
        # The resolved setting (runtime_context), not the raw server_args field: SGLang records
        # platform defaults as resolutions, so the field can still hold the user's value.
        self.overlap = not bool(_resolved(args, "disable_overlap_schedule", True))
        self._pending = None
        if self.overlap:
            install_overlap_result()
            logger.info("Spyre encoder: overlap scheduling, pooled rows fetched one step late")
        self._zero_types: dict[int, torch.Tensor] = {}
        self._pos_cache: dict = {}
        self._mask_cache: dict = {}
        self._idx_cache: dict = {}
        self._timing = (
            dict(prep=0.0, body=0.0, pool=0.0, gap=0.0, start=0.0, last_end=0.0, n=0, passes=0)
            if os.environ.get("SGLANG_SPYRE_ENCODER_TIMING") == "1" else None
        )
        if self._timing is not None:
            try:
                self._install_scheduler_timers()
            except Exception as e:  # noqa: BLE001 (diagnostics only)
                logger.warning("scheduler timers not installed: %r", e)

    # -- weights -----------------------------------------------------------

    def _to_dev(self, t: torch.Tensor | None) -> torch.Tensor | None:
        if t is None:
            return None
        from sglang_spyre_backend.custom_ops.utils import convert

        host = t.detach().to("cpu", self.dtype).contiguous()
        return convert(host, device=self.device) if self.device.type == "spyre" else host

    def _table(self, t: torch.Tensor) -> torch.Tensor:
        """A gather table, rows padded to a multiple of 64 and placed row-gathered.

        vLLM's BERT/RoBERTa build all three tables as ``VocabParallelEmbedding``,
        which ``SpyreVocabParallelEmbedding`` pads to ``64 * tp`` rows. The padding
        matters beyond alignment: a one-row segment table (``type_vocab_size=1``)
        would otherwise lower to a broadcast, which has no stick-compatible layout.
        """
        host = t.detach().to("cpu", self.dtype)
        pad = -host.shape[0] % 64
        if pad:
            host = F.pad(host, (0, 0, 0, pad))
        host = host.contiguous()
        if self.device.type != "spyre":
            return host
        from sglang_spyre_backend.custom_ops.utils import place_row_gathered

        return place_row_gathered(host, lambda x: x.to(self.device), "encoder embedding table")

    def _place_weights(self) -> None:
        emb = self.base.embeddings
        tables = [emb.word_embeddings.weight, emb.position_embeddings.weight, emb.token_type_embeddings.weight]
        self.word, self.pos_table, self.type_table = (self._table(t.data) for t in tables)
        self.emb_ln = (self._to_dev(emb.LayerNorm.weight.data), self._to_dev(emb.LayerNorm.bias.data))
        q_size = self.num_heads * self.head_size
        self.layers = []
        self.group_weights = []
        for layer in self.base.encoder.layer:
            sa = layer.attention.self_attn
            qkv_w = sa.qkv_proj.weight.data  # [3 * q_size, hidden], loaded in q, k, v order
            qkv_b = sa.qkv_proj.bias.data if sa.qkv_proj.bias is not None else None
            sizes = [q_size, q_size, q_size]
            ws = qkv_w.split(sizes, dim=0)
            bs = qkv_b.split(sizes) if qkv_b is not None else (None,) * 3
            out = layer.attention.output
            inter, outp = layer.intermediate, layer.output
            if getattr(inter, "intermediate_act_fn", None) is not None and self.act not in ("gelu", "gelu_pytorch_tanh", "gelu_new", "relu"):
                raise NotImplementedError(f"encoder activation {self.act!r}")
            w = (
                self._to_dev(ws[0].t()), self._to_dev(bs[0]),
                self._to_dev(ws[1].t()), self._to_dev(bs[1]),
                self._to_dev(ws[2].t()), self._to_dev(bs[2]),
                self._to_dev(out.dense.weight.data.t()), self._to_dev(out.dense.bias.data),
                self._to_dev(out.LayerNorm.weight.data), self._to_dev(out.LayerNorm.bias.data),
                self._to_dev(inter.dense.weight.data.t()), self._to_dev(inter.dense.bias.data),
                self._to_dev(outp.dense.weight.data.t()), self._to_dev(outp.dense.bias.data),
                self._to_dev(outp.LayerNorm.weight.data), self._to_dev(outp.LayerNorm.bias.data),
            )
            self.layers.append(w)
            if self.grouped:
                wo_t = out.dense.weight.data.t()  # [q_size, hidden]
                cols, rows = q_size // _GROUPS, q_size // _GROUPS
                wg = []
                for g in range(_GROUPS):
                    sl = slice(g * cols, (g + 1) * cols)
                    for i in range(3):
                        wg += [self._to_dev(ws[i][sl].t()), self._to_dev(bs[i][sl] if bs[i] is not None else None)]
                    wg.append(self._to_dev(wo_t[g * rows : (g + 1) * rows]))
                self.group_weights.append(tuple(wg))
        # Classifier heads run on the card in fp16 (upstream prepare_fp32_head_for_spyre +
        # SpyreRobertaClassificationHead); SGLANG_SPYRE_ENCODER_HOST_HEAD=1 keeps the host
        # fp32 head as the correctness baseline.
        self.head = None
        if self.kind != "embed" and os.environ.get("SGLANG_SPYRE_ENCODER_HOST_HEAD") != "1":
            if self.kind == "roberta_cls":
                dense, out_proj = self.model.classifier.dense, self.model.classifier.out_proj
            else:
                dense, out_proj = self.model.bert.pooler.dense, self.model.classifier
            self.head = (
                self._to_dev(dense.weight.data.t()), self._to_dev(dense.bias.data),
                self._to_dev(out_proj.weight.data.t()), self._to_dev(out_proj.bias.data),
            )

    # -- step --------------------------------------------------------------

    def plan(self, query_lens: Sequence[int]) -> list[tuple[int, int, int, int]]:
        """``[(start_req, end_req, extent, width)]``: one entry per body pass."""
        rects = self.tables.rectangles
        n, max_len = len(query_lens), max(query_lens)
        rect = encoder_rectangle_for_batch(n, max_len, rects)
        if rect is not None:
            return [(0, n, rect[0], rect[1])]
        # Not ported: upstream's ragged path. Split greedily into rectangles instead.
        out, start = [], 0
        while start < n:
            end, best = start + 1, None
            while end <= n:
                r = encoder_rectangle_for_batch(end - start, max(query_lens[start:end]), rects)
                if r is None:
                    break
                best, end = r, end + 1
            if best is None:
                raise ValueError(f"request of {query_lens[start]} tokens exceeds every encoder rectangle")
            out.append((start, end - 1, best[0], best[1]))
            start = end - 1
        return out

    def _resident(self, cache: dict, key, host: torch.Tensor) -> torch.Tensor:
        from sglang_spyre_backend.custom_ops.utils import convert

        hit = cache.get(key)
        if hit is not None and torch.equal(hit[0], host):
            return hit[1]
        if len(cache) >= 4096:
            cache.clear()
        dev = convert(host, device=self.device)
        cache[key] = (host, dev)
        return dev

    def _body(self, ids, pos, types, mask, mask_key=None):
        from sglang_spyre_backend.custom_ops.utils import convert

        dev = self.device
        if types is None:
            # Single-segment batch: one resident zeros buffer per body size (upstream's
            # ``spyre_token_type_ids_for`` all-zeros fallback), not a copy per step.
            types = self._zero_types.get(ids.numel())
            if types is None:
                types = torch.zeros_like(ids)
                if dev.type == "spyre":
                    types = convert(types, device=dev)
                self._zero_types[ids.numel()] = types
        elif dev.type == "spyre":
            types = convert(types, device=dev)
        if dev.type == "spyre":
            ids = convert(ids, device=dev)
            # Positions are the same arange per lane for every batch on a rectangle, and masks
            # repeat with the lengths: keep both resident instead of a copy-up per step (the
            # values are identical, so numerics are unchanged). The host tensor is the key check.
            pos = self._resident(self._pos_cache, (pos.numel(), mask.shape[-1]), pos)
            mask = self._resident(self._mask_cache, (mask.shape[0], mask.shape[-1], mask_key), mask)
        h = self._embed_fn(ids, pos, types, self.word, self.pos_table, self.type_table, *self.emb_ln, self.eps)
        rect = (mask.shape[-1], mask.shape[0])
        grouped = (rect[1], rect[0]) in self.group_rects
        fn = self._layer_fns.get(rect)
        if fn is None:
            base = _encoder_layer_grouped if grouped else _encoder_layer
            tag = f"layer{'_g' if grouped else ''}_{rect[0]}x{rect[1]}"
            fn = _verified(base, tag) if self._compiled else base
            self._layer_fns[rect] = fn
        for i, w in enumerate(self.layers):
            if grouped:
                h = fn(h, mask, w, self.group_weights[i], self.num_heads, self.head_size, self.scale, self.eps, self.act)
            else:
                h = fn(h, mask, w, self.num_heads, self.head_size, self.scale, self.eps, self.act)
        return h, mask

    def _select_rows(self, h, rows: list[int], to_host: bool = True):
        from sglang_spyre_backend.custom_ops.utils import convert

        idx, n = pad_row_count_to_bucket(rows)
        if h.device.type != "spyre":
            out = h.index_select(0, torch.tensor(idx, dtype=torch.long))
        else:
            out = torch.index_select(h, 0, self._resident(self._idx_cache, tuple(idx), torch.tensor(idx, dtype=torch.int32)))
        if self.head is not None:
            # The head sees the bucket-padded rows (SpyreSequencePooler), trimmed after.
            key = out.shape[0]
            fn = self._head_fns.get(key)
            if fn is None:
                fn = _verified(_cls_head_kernel, f"cls_head_{key}") if self._compiled else _cls_head_kernel
                self._head_fns[key] = fn
            out = fn(out, *self.head)
        if not to_host:
            return out, n
        return (convert(out, "cpu") if out.device.type == "spyre" else out)[:n]

    def _mean_rows(self, h, lens: list[int], extent: int, to_host: bool = True):
        from sglang_spyre_backend.custom_ops.utils import convert

        lanes = h.shape[0] // extent
        n = len(lens)
        row_idx, _ = pad_row_count_to_bucket(list(range(n)))
        bucket_lens = torch.tensor([lens[i] for i in row_idx][:lanes], dtype=torch.int64)
        lane_lens = torch.zeros(lanes, dtype=torch.int64)
        lane_lens[:n] = torch.tensor(lens)
        cols = torch.arange(extent, dtype=torch.int64)
        row_mask = (cols.unsqueeze(0) < lane_lens.unsqueeze(1)).reshape(-1, 1).to(self.dtype)
        lens_t = bucket_lens.clamp(min=1).to(torch.float32).unsqueeze(1)
        if h.device.type == "spyre":
            mkey = (extent, lanes, tuple(lens))
            row_mask = self._resident(self._mask_cache, ("mean_rows", *mkey), row_mask)
            lens_t = self._resident(self._mask_cache, ("mean_lens", *mkey), lens_t)
        prod = self._mask_mul(h, row_mask).clone()
        key = (extent, int(lens_t.shape[0]))
        reduce = self._mean_reduce_fns.get(key)
        if reduce is None:
            reduce = (
                _verified(_mean_pool_grid_reduce, f"mean_reduce_{key[0]}x{key[1]}")
                if self._compiled else _mean_pool_grid_reduce
            )
            self._mean_reduce_fns[key] = reduce
        pooled = reduce(prod, lens_t, extent)
        if not to_host:
            return pooled, n
        return convert(pooled, "cpu")[:n] if pooled.device.type == "spyre" else pooled[:n]

    @torch.no_grad()
    def run(self, input_ids: torch.Tensor, positions: torch.Tensor, query_lens: Sequence[int],
            token_type_ids: torch.Tensor | None = None, defer: bool = False):
        """Pooled ``[num_reqs, hidden]`` fp32 on the host (pre-normalisation, pre-head)."""
        t0_ = time.perf_counter()
        if self._timing is not None:
            self._timing["start"] = t0_
        ids_l = input_ids.tolist()
        pos_l = positions.tolist()
        types_l = token_type_ids.tolist() if token_type_ids is not None else None
        query_lens = [int(n) for n in query_lens]
        if any(n <= 0 or n > self.max_model_len for n in query_lens):
            # Longer prompts would index past the position table.
            raise ValueError(f"encoder prompt lengths {query_lens} exceed max_model_len {self.max_model_len}")
        starts = [0]
        for n in query_lens:
            starts.append(starts[-1] + n)
        pooled_parts = []
        steps = self.plan(query_lens)
        self.stats["steps"] += 1
        self.stats["rect_steps" if len(steps) == 1 else "split_steps"] += 1
        for r0, r1, extent, width in steps:
            lens = query_lens[r0:r1]
            t0, t1 = starts[r0], starts[r1]
            # Positions restart per request (SGLang packs each prompt from 0).
            ids, pos = expand_packed_to_encoder_grid(
                ids_l[t0:t1], pos_l[t0:t1], lens, width, extent, self.pad_token_id, self.position_offset
            )
            types = (
                expand_packed_token_types(types_l[t0:t1], lens, width, extent)
                if types_l is not None and any(types_l[t0:t1]) else None
            )
            # Batch-pad lanes get one attendable key: an all-masked row NaNs in SDPA.
            kv_lens = list(lens) + [1] * (width - len(lens))
            mask = encoder_key_pad_mask(extent, kv_lens, self.dtype)
            t1_ = time.perf_counter()
            h, _ = self._body(ids, pos, types, mask, tuple(kv_lens))
            t2_ = time.perf_counter()
            if self.pooling == "MEAN" and self.kind == "embed":
                pooled = self._mean_rows(h, lens, extent, to_host=not defer)
            else:
                pooled = self._select_rows(h, [i * extent for i in range(len(lens))], to_host=not defer)
            pooled_parts.append(pooled if defer else pooled.float())
            if self._timing is not None:
                t3_ = time.perf_counter()
                self._timing["prep"] += t1_ - t0_
                self._timing["body"] += t2_ - t1_
                self._timing["pool"] += t3_ - t2_
                t0_ = t3_
        if self._timing is not None:
            self._report_timing(len(steps))
        if defer:
            return pooled_parts  # [(device rows, real count)], fetched by _DeferredEmbeddings
        return torch.cat(pooled_parts, 0)

    def _install_scheduler_timers(self) -> None:
        """``SGLANG_SPYRE_ENCODER_TIMING=1``: time the SGLang scheduler stages between forwards."""
        import functools

        from sglang.srt.managers.scheduler import Scheduler
        from sglang.srt.model_executor.forward_batch_info import ForwardBatch
        from sglang.srt.model_executor.model_runner import ModelRunner

        from sglang.srt.managers.schedule_batch import ScheduleBatch
        from sglang.srt.managers.schedule_policies.planner import SchedulePlanner
        from sglang.srt.managers.scheduler_components.prefill_admission import PrefillAdder

        t = self._timing
        targets = [
            (Scheduler, "ingest_requests"), (Scheduler, "get_next_batch_to_run"),
            (Scheduler, "get_new_batch_prefill"), (SchedulePlanner, "calc_priority"),
            (PrefillAdder, "add_one_req"), (ScheduleBatch, "prepare_for_extend"),
            (ScheduleBatch, "filter_batch"), (Scheduler, "process_batch_result"),
            (ModelRunner, "forward"),
        ]
        targets = [(c, n) for c, n in targets if callable(getattr(c, n, None))]
        for cls, name in targets:
            fn = getattr(cls, name)
            key = f"{cls.__name__}.{name}"
            t[key] = 0.0

            def wrap(fn=fn, key=key):
                @functools.wraps(fn)
                def run(*a, **k):
                    t0 = time.perf_counter()
                    try:
                        return fn(*a, **k)
                    finally:
                        t[key] += time.perf_counter() - t0
                return run

            setattr(cls, name, wrap())
        init = ForwardBatch.init_new.__func__
        t["ForwardBatch.init_new"] = 0.0

        @functools.wraps(init)
        def init_new(cls, *a, **k):
            t0 = time.perf_counter()
            try:
                return init(cls, *a, **k)
            finally:
                t["ForwardBatch.init_new"] += time.perf_counter() - t0

        ForwardBatch.init_new = classmethod(init_new)
        self._timer_keys = [f"{c.__name__}.{n}" for c, n in targets] + ["ForwardBatch.init_new"]

    def _report_timing(self, passes: int) -> None:
        t = self._timing
        now = time.perf_counter()
        if t["last_end"]:
            t["gap"] += t["start"] - t["last_end"]
        t["last_end"] = now
        t["n"] += 1
        t["passes"] += passes
        if t["n"] % 100 == 0:
            n = t["n"]
            logger.info(
                "Spyre encoder timing over %d steps (%d body passes), ms/step: prep %.2f body %.2f "
                "pool+D2H %.2f, between forwards %.2f",
                n, t["passes"], 1e3 * t["prep"] / n, 1e3 * t["body"] / n, 1e3 * t["pool"] / n, 1e3 * t["gap"] / n,
            )
            keys = getattr(self, "_timer_keys", [])
            if keys:
                logger.info("SGLang stages ms/step: %s", ", ".join(f"{k} {1e3 * t[k] / n:.2f}" for k in keys))
            for k in ("prep", "body", "pool", "gap", *keys):
                t[k] = 0.0
            t["n"] = t["passes"] = 0

    def warmup(self) -> None:
        """Run every declared rectangle once (compiled pooling warmup, one dummy per rectangle)."""
        import time

        for extent, width in self.tables.rectangles:
            t = time.time()
            n = min(width, self.max_num_seqs)
            for count in sorted({1 << k for k in range(n.bit_length())} | {n}):
                lens = [min(extent, self.max_model_len)] * count
                total = sum(lens)
                ids = torch.full((total,), self.pad_token_id + 1, dtype=torch.int64)
                pos = torch.cat([torch.arange(x) for x in lens])
                types = torch.zeros_like(ids) if self.kind != "embed" else None
                self.run(ids, pos, lens, types)
            logger.info("Spyre encoder warmup: rectangle (%d, %d) in %.1fs", extent, width, time.time() - t)

    # -- outputs -----------------------------------------------------------

    def forward(self, input_ids, positions, forward_batch):
        from sglang.srt.layers.pooler import EmbeddingPoolerOutput

        lens = forward_batch.extend_seq_lens_cpu
        if lens is None:
            lens = forward_batch.extend_seq_lens.tolist()
        prefixes = getattr(forward_batch, "extend_prefix_lens_cpu", None)
        if prefixes is not None and any(prefixes):
            raise ValueError("Spyre encoder requires whole prompts (no cached prefix)")
        types = getattr(forward_batch, "token_type_ids", None)
        if self.overlap:
            # Overlap scheduling: fetch the previous step's rows before launching this one (a copy
            # issued after the launches would queue behind them), and hand SGLang this step's rows
            # still on the card; its copy_done.synchronize() (or the next forward) fetches them.
            self.flush()
            parts = self.run(input_ids.cpu(), positions.cpu(), lens,
                             types.cpu() if types is not None else None, defer=True)
            dims = forward_batch.dimensions
            self._pending = _DeferredEmbeddings(parts, lambda pooled: self._finish(pooled, dims))
            return EmbeddingPoolerOutput(embeddings=self._pending)
        pooled = self.run(input_ids.cpu(), positions.cpu(), lens, types.cpu() if types is not None else None)
        return EmbeddingPoolerOutput(embeddings=self._finish(pooled, forward_batch.dimensions))

    def flush(self) -> None:
        pending, self._pending = self._pending, None
        if pending is not None:
            pending.synchronize()

    def _finish(self, pooled: torch.Tensor, dimensions):
        """Host tail on the fetched fp32 rows: Matryoshka trim + L2 (embeddings) or the activation."""
        if self.kind == "embed":
            if dimensions is not None and len(set(dimensions)) == 1:
                pooled = pooled[..., : dimensions[0]]
                pooled = pooled[..., : dimensions[0]]
            elif dimensions is not None:
                pooled = [p[:d] for p, d in zip(pooled, dimensions)]
            if self.normalize:
                if isinstance(pooled, list):
                    pooled = [F.normalize(p, p=2, dim=-1) for p in pooled]
                else:
                    pooled = F.normalize(pooled, p=2, dim=-1)
            return pooled
        if self.head is not None:  # logits from the card head
            return self.model.pooler.default_activation_function(pooled).squeeze(-1)
        return self._classify(pooled)

    def _classify(self, cls_rows: torch.Tensor) -> torch.Tensor:
        """Host fp32 classification head on the CLS rows (``SGLANG_SPYRE_ENCODER_HOST_HEAD=1``,
        upstream's ``run_pooling_tail_on_cpu`` form). The activation is SGLang's cross-encoder one."""
        m = self.model
        x = cls_rows.float()
        if self.kind == "roberta_cls":
            head = m.classifier
            x = torch.tanh(F.linear(x, head.dense.weight.float(), head.dense.bias.float()))
            x = F.linear(x, head.out_proj.weight.float(), head.out_proj.bias.float())
        else:  # bert_cls: BertPooler (dense + tanh on CLS), then the classifier
            pooler = m.bert.pooler
            x = torch.tanh(F.linear(x, pooler.dense.weight.float(), pooler.dense.bias.float()))
            x = F.linear(x, m.classifier.weight.float(), m.classifier.bias.float())
        return m.pooler.default_activation_function(x).squeeze(-1)


class _DeferredEmbeddings:
    """A step's pooled rows still on the card, standing in for ``EmbeddingBatchResult.embeddings``
    and its ``copy_done`` under SGLang's overlap scheduler (``install_overlap_result``)."""

    def __init__(self, parts, finish):
        self.parts, self.finish = parts, finish
        self.value = None
        self.result = None

    def synchronize(self):
        if self.value is None:
            from sglang_spyre_backend.custom_ops.utils import convert

            rows = [
                (convert(t, "cpu") if t.device.type == "spyre" else t)[:n].float() for t, n in self.parts
            ]
            self.value = self.finish(torch.cat(rows, 0))
            self.parts = None
        if self.result is not None:
            self.result.embeddings = self.value
        return self.value

    def record(self):
        pass

    def query(self):
        return self.value is not None


def install_overlap_result() -> None:
    """``EmbeddingBatchResult.copy_to_cpu`` passes a deferred result through as its own
    ``copy_done``: ``process_batch_result`` synchronizes it, which fetches the rows."""
    from sglang.srt.managers.utils import EmbeddingBatchResult

    orig = EmbeddingBatchResult.copy_to_cpu
    if getattr(orig, "_spyre_deferred", False):
        return

    def copy_to_cpu(self):
        if isinstance(self.embeddings, _DeferredEmbeddings):
            self.embeddings.result = self
            self.copy_done = self.embeddings
            return None
        return orig(self)

    copy_to_cpu._spyre_deferred = True
    EmbeddingBatchResult.copy_to_cpu = copy_to_cpu


def prepare_encoder(model, runner, device: torch.device | None = None) -> SpyreEncoder:
    """Move a loaded SGLang BERT-family model to Spyre and route its ``forward`` there."""
    import types

    dev = device or torch.device("spyre")
    enc = SpyreEncoder(model, runner, dev)

    def forward(self, input_ids, positions, forward_batch, input_embeds=None, get_embedding=True, **kw):
        if input_embeds is not None:
            raise ValueError("Spyre encoder requires token ids")
        return self._spyre_encoder.forward(input_ids, positions, forward_batch)

    model._spyre_encoder = enc
    model.forward = types.MethodType(forward, model)
    return enc


def _usable_context(server_args) -> int | None:
    """``max_position_embeddings`` minus RoBERTa's offset (upstream
    ``cap_max_model_len_for_position_offset``): 512 for the 514-row table."""
    try:
        from transformers import AutoConfig

        cfg = AutoConfig.from_pretrained(
            server_args.model_path,
            revision=getattr(server_args, "revision", None),
            trust_remote_code=bool(getattr(server_args, "trust_remote_code", False)),
        )
    except Exception:
        return None
    rows = getattr(cfg, "max_position_embeddings", None)
    if not isinstance(rows, int):
        return None
    return rows - roberta_position_delta(cfg)


# SGLang reserves context_len - 1 - 5 for a request's input (``TpModelWorker``).
_SGLANG_INPUT_RESERVE = 6


def apply_encoder_server_defaults(server_args) -> None:
    """Pooling-model defaults, as spyre-inference's platform derives them for ``--runner pooling``.

    Whole prompts (no chunked prefill, no prefix cache: an encoder has no KV cache to
    reuse), ``max_running_requests = pooling_default_max_num_seqs(max_model_len)`` and a
    prefill budget of the pooling body ``R`` (``max_num_batched_tokens`` capped at
    2048, floored at the aligned model length).
    """
    import json

    overrides = json.loads(getattr(server_args, "json_model_override_args", None) or "{}")
    if isinstance(overrides, dict) and overrides.get("spyre_model_preparation") == "hf_adapters":
        return  # HF-adapters embeddings validate their own settings
    # SGLang's CPU-device rule (handle_cpu_backends) runs first and picks intel_amx (later torch_native).
    if getattr(server_args, "attention_backend", None) in (None, "intel_amx", "torch_native"):
        server_args.attention_backend = "spyre_encoder"
    if server_args.attention_backend != "spyre_encoder":
        return
    usable = _usable_context(server_args)
    if usable is not None:
        # SGLang admits inputs up to context_length - 6 tokens (tp_worker max_req_input_len), so
        # serving upstream's max-model-len L takes --context-length L + 6; the encoder itself
        # never indexes past the position table (SpyreEncoder.max_model_len).
        limit = usable + _SGLANG_INPUT_RESERVE
        if server_args.context_length is None:
            server_args.context_length = usable
        elif server_args.context_length > limit:
            logger.warning("Lowering context_length %d -> %d (position table)", server_args.context_length, limit)
            server_args.context_length = limit
    ctx = int(server_args.context_length or 512)
    server_args.chunked_prefill_size = -1
    server_args.disable_radix_cache = True
    if getattr(server_args, "max_running_requests", None) is None:
        server_args.max_running_requests = pooling_default_max_num_seqs(ctx)
    # The encoder keeps no KV cache, so pages only cost admission: SGLang charges each prefill
    # its page-ceiled length and rejects one that reaches the remaining budget (>=), which at
    # page 128 runs two 226/256-token prompts as two steps where vLLM batches them. Page 1 and
    # a budget of R + 1 admit exactly vLLM's set (sum <= max-num-batched-tokens).
    if getattr(server_args, "page_size", None) is None:
        server_args.page_size = 1
    budget = max(_align_up_pow2(ctx), POOLING_FAST_BODY_ROWS)
    if getattr(server_args, "max_prefill_tokens", None) in (None, 16384):
        server_args.max_prefill_tokens = budget + 1
    if getattr(server_args, "max_total_tokens", None) is None:
        server_args.max_total_tokens = 4 * budget


def register_roberta_aliases() -> None:
    """SGLang serves XLM-R only; RoBERTa checkpoints have the same module tree and weight names."""
    from sglang.srt.models.registry import ModelRegistry
    from sglang.srt.models.roberta import XLMRobertaForSequenceClassification, XLMRobertaModel

    ModelRegistry.models.setdefault("RobertaModel", XLMRobertaModel)
    ModelRegistry.models.setdefault("RobertaForSequenceClassification", XLMRobertaForSequenceClassification)
    # sentence-transformers/all-roberta-large-v1 declares RobertaForMaskedLM but ships the bare
    # encoder (no roberta. prefix, no lm_head); vLLM's pooling runner serves its base model too.
    ModelRegistry.models.setdefault("RobertaForMaskedLM", XLMRobertaModel)


__all__ = [
    "SpyreEncoder",
    "encoder_shape_tables",
    "is_spyre_encoder",
    "pooling_default_max_num_seqs",
    "prepare_encoder",
    "register_roberta_aliases",
]
