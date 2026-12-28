# Copyright 2026 The Spyre-Inference Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

"""SGLang adapter for spyre-inference's head-major paged attention.

The device kernels are ported verbatim in :mod:`sglang_spyre_backend.ops` and
driven by :mod:`sglang_spyre_backend.spyre_attention`; this module only turns
SGLang's ``ForwardBatch`` into the four tensors spyre-inference's builder reads
(query start offsets, sequence lengths, the page table and the slot mapping).
Baseline: spyre-inference 3e880fc (2026-12-09): one batched decode kernel for every
decode batch, dynamic page / chunk counts, shared-slot decode.

Layers are grouped as spyre-inference groups them (#874, #960, #1317): one
metadata builder per distinct (sliding window, KV heads, head size, query
heads), and one KV page set per layer. Gemma-4 therefore gets one group for its
sliding-window layers and one for its full-attention layers, each with its own
masks, buckets and recorded kernels. SGLang's page size is the KV block size.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
from sglang.srt.layers.attention.base_attn_backend import AttentionBackend

from sglang_spyre_backend import envs, stall_probe
from sglang_spyre_backend.custom_ops.utils import convert
from sglang_spyre_backend.spyre_attention import (
    GroupSpec,
    SeqBatch,
    SpyreAttentionMetadata,
    SpyreAttentionImpl,
    SpyreAttentionMetadataBuilder,
    SpyrePagedKVCache,
)

if TYPE_CHECKING:
    from sglang.srt.layers.radix_attention import RadixAttention
    from sglang.srt.model_executor.forward_batch_info import ForwardBatch

from sglang_spyre_backend.prefill_buckets import prefill_buckets  # noqa: E402

logger = logging.getLogger(__name__)

# SGLang reserves page 0 for padded tokens' dummy writes (PagedTokenToKVPoolAllocator
# .clear), the same role vLLM's null block plays for spyre-inference.
_NULL_SLOT = 0
# The KV pages' dtype (spyre-inference keeps the cache in the model dtype).
PAGE_DTYPE = torch.float16


def allocate_layer_pages(num_pages: int, num_kv_heads: int, block_size: int, head_size: int, device) -> SpyrePagedKVCache:
    """One layer's zeroed head-major K/V pages, in the layout this path's kernels read (the KV pool allocates its
    pages through this)."""
    return SpyreAttentionImpl.allocate_pages(num_pages, num_kv_heads, block_size, head_size, PAGE_DTYPE, device)


def envs_traced_kv() -> bool:
    """``SPYRE_TRACED_KV`` (default on): the KV write and staging copies in the block graph."""
    import os

    return os.environ.get("SPYRE_TRACED_KV", "1") != "0"


@dataclass(frozen=True)
class _BucketerConfig:
    block_size: int
    max_model_len: int
    max_num_batched_tokens: int
    max_num_seqs: int
    # Query lengths recorded besides the defaults: the speculative verify width.
    extra_query_buckets: tuple = ()


class _SlotHolder:
    """A group's KV write index for the step (one device tensor per KV head, padded to the body's token
    bucket), read by the traced KV write of every layer of the group (spyre-inference ``SlotMapping``)."""

    def __init__(self) -> None:
        self.slots: list[torch.Tensor] | None = None


def _body_buckets_of(model):
    """The model body's token bucketer (``model_wrapper._BodyBuckets``): the attribute the Spyre bodify sets, else
    the one whose pre-hook the host-only bodify (card-free runs) registered on the body."""
    buckets = getattr(model, "_spyre_body_buckets", None)
    if buckets is not None:
        return buckets
    from sglang_spyre_backend.model_wrapper import _BodyBuckets

    for module in model.modules():
        for hook in module._forward_pre_hooks.values():
            owner = getattr(hook, "__self__", None)
            if isinstance(owner, _BodyBuckets):
                return owner
    return None


def _ceil_to(value: int, alignment: int) -> int:
    return (value + alignment - 1) // alignment * alignment


class SpyreAttentionBackend(AttentionBackend):
    """spyre-inference head-major paged attention behind SGLang's backend API.

    Decoder self-attention, TP=1. Batches of several sequences are accepted by the
    builder and the batched decode kernel, as in spyre-inference; the engine
    defaults keep ``max_running_requests=1`` for the validated configuration.
    """

    needs_cpu_seq_lens: bool = True

    def __init__(self, model_runner):
        super().__init__()
        self.model_runner = model_runner
        self.device = torch.device("spyre")
        self.model_dtype = torch.float16
        pool = model_runner.token_to_kv_pool
        # Read off the full-attention backend by HybridLinearAttnBackend (qwen3_5),
        # as torch_native_backend sets them.
        self.token_to_kv_pool = pool
        self.req_to_token_pool = model_runner.req_to_token_pool
        self.data_type = model_runner.kv_cache_dtype
        self.block_size = int(pool.page_size)
        if self.block_size % 64:
            raise ValueError(
                "Spyre paged attention requires page_size to be a multiple of 64; "
                f"got {self.block_size}."
            )
        self.num_pages = _ceil_to(int(pool.size) + self.block_size, self.block_size) // (
            self.block_size
        )
        server_args = model_runner.server_args
        max_model_len = int(model_runner.model_config.context_len)
        chunk = getattr(server_args, "chunked_prefill_size", None)
        budget = chunk if chunk and chunk > 0 else max_model_len
        self.max_num_batched_tokens = int(min(budget, max_model_len))
        self.max_num_seqs = int(getattr(server_args, "max_running_requests", None) or 1)
        self._max_model_len = max_model_len
        # Constant for the run so the kernels never see the graph's token count;
        # +1 keeps every gather a strict subset (torch-spyre#4033).
        from sglang_spyre_backend.kv_on_card import staging_rows

        self.staging_rows = staging_rows(server_args, max_model_len)  # the KV plan reserves the same rows
        # Speculative verify runs N query rows per request: record N as its own
        # query bucket instead of padding it to the prefill bucket. The EAGLE-4
        # harness verifies at several widths (bs1: 16, 8, 1), each its own bucket.
        self.verify_query_len = 0
        self.verify_query_lens: tuple = ()
        if getattr(server_args, "speculative_algorithm", None):
            from sglang_spyre_backend.eagle_harness_port import spec_row_counts

            self.verify_query_len = int(getattr(server_args, "speculative_num_draft_tokens", 0) or 0)
            self.verify_query_lens = spec_row_counts(server_args)
        # A tree accept moves the accepted path's KV through the pool's
        # move_kv_cache; the pool forwards it to these pages.
        full_pool = getattr(pool, "full_kv_pool", pool)
        if hasattr(full_pool, "spyre_attention_backend"):
            full_pool.spyre_attention_backend = self
        self._groups: dict[GroupSpec, SpyreAttentionMetadataBuilder] = {}
        self._impls: dict[int, SpyreAttentionImpl] = {}
        self._layer_groups: dict[int, GroupSpec] = {}
        self._kv_caches: dict[int, SpyrePagedKVCache] = {}
        self._metadata: dict[GroupSpec, SpyreAttentionMetadata] = {}
        self._batch: SeqBatch | None = None
        self._recorded: set[tuple] = set()
        self._adapter_warmed = False
        self._adapter_mode = getattr(getattr(model_runner, "model", None), "_adapter_body", None) is not None
        from sglang_spyre_backend import opaque

        opaque.set_attention_backend(self)
        # spyre-inference's split attention forward (v1/attention/attn_layer.py): the KV write and the
        # staging copies traced into the block graph. The target model only: the EAGLE-4 draft's rows
        # write their own slots (eagle_harness_port.SpyreDraftRowAttention).
        self._slot_holders: dict[GroupSpec, _SlotHolder] = {}
        self._traced_kv = envs_traced_kv() and not getattr(model_runner, "is_draft_worker", False)
        # Prepared at the first init_forward_metadata, which precedes the first trace, as vLLM's
        # SlotMapping._resolve_device runs at the first publish: the backend's device and dtype are final by
        # then (card-free tests retarget them after construction), and so is the model's body hook.
        self._traced_prepared = False
        # SPYRE_STALL_PROBE / SPYRE_GC_FREEZE / SPYRE_GC_GEN2 (stall_probe.py), once per process.
        stall_probe.install_from_env()
        self._probe_kind = "draft" if getattr(model_runner, "is_draft_worker", False) else "target"
        # HF-adapters mode only (model._adapter_body): warm the adapter's body/head buckets on the null page.
        self._warmup_adapter()

    # ------------------------------------------------------------------
    # Per-step metadata
    # ------------------------------------------------------------------

    def init_forward_metadata(self, forward_batch: ForwardBatch):
        if stall_probe.PROBE is not None or stall_probe._FREEZE:
            mode = getattr(forward_batch.forward_mode, "name", str(forward_batch.forward_mode))
            ids = forward_batch.input_ids
            stall_probe.on_forward(
                getattr(self, "_probe_kind", "target"), mode, int(ids.shape[0]) if ids is not None else -1
            )
        self._batch = build_seq_batch(
            forward_batch,
            self.model_runner.req_to_token_pool.req_to_token,
            self.block_size,
            self._max_model_len,
        )
        self._metadata = {}
        if self._traced_kv and not self._traced_prepared:
            self._traced_prepared = True
            self.prepare_traced_layers(self.model_runner.model)
        if self._slot_holders:
            self._publish_slots(forward_batch)

    # ------------------------------------------------------------------
    # Traced KV write (spyre-inference attn_layer split)
    # ------------------------------------------------------------------

    def prepare_traced_layers(self, model) -> int:
        """Give every ``RadixAttention`` of ``model`` what its traced KV write and staging copies read
        (``opaque._traced_kv_attention``): its K / V row views, its group's slot holder, its impl's staging
        buffers. Runs before the first block is traced (backend construction follows model load)."""
        from sglang.srt.layers.radix_attention import RadixAttention

        buckets = _body_buckets_of(model)
        if buckets is None:
            logger.warning("Spyre attention: no body token buckets on the model; KV write stays eager")
            return 0
        count = 0
        for module in model.modules():
            if not isinstance(module, RadixAttention) or getattr(module, "spyre_layer_name", None) is None:
                continue
            owner = getattr(module, "_spyre_kv_owner", None)
            if owner is not None and owner != id(self):
                # A second backend over the same layers would own different pages: keep the eager write.
                logger.warning("Spyre attention: layer %s has two backends; KV write stays eager", module.layer_id)
                module.spyre_traced_kv = False
                continue
            module._spyre_kv_owner = id(self)
            # The traced write went to this backend's pages: the core must read them (opaque op).
            module._spyre_kv_backend = self
            impl = self._impl_of(module)
            spec = self._layer_groups[module.layer_id]
            holder = self._slot_holders.setdefault(spec, _SlotHolder())
            module.spyre_kv_rows = tuple(impl.kv_slot_views(self._kv_caches[module.layer_id]))
            module.spyre_slots = holder
            module.spyre_staging = impl.staging_buffers(self.device)
            module.spyre_traced_kv = True
            count += 1
        self._bucket_of = buckets.bucket
        logger.info("Spyre attention: KV write traced into the block graph for %d layers", count)
        return count

    def _publish_slots(self, forward_batch: ForwardBatch) -> None:
        """The step's write index per group, padded with the null slot to the token bucket the body runs."""
        assert self._batch is not None
        n = int(forward_batch.input_ids.shape[0]) if forward_batch.input_ids is not None else int(
            self._batch.slot_mapping.shape[0]
        )
        rows = self._bucket_of(n)
        slots = self._batch.slot_mapping.clamp(min=_NULL_SLOT)
        if slots.shape[0] < rows:
            slots = torch.nn.functional.pad(slots, (0, rows - slots.shape[0]), value=_NULL_SLOT)
        slots = slots[:rows]
        for spec, holder in self._slot_holders.items():
            impl = next(self._impls[lid] for lid, g in self._layer_groups.items() if g == spec)
            holder.slots = impl.kv_write_index(slots, self.device)

    def _forward_core(self, q_staging: torch.Tensor, out_staging: torch.Tensor, layer) -> None:
        """The attention core of a traced-KV layer: staged query rows -> ``out_staging``."""
        assert getattr(layer, "_spyre_kv_owner", None) == id(self), (
            f"layer {layer.layer_id}: traced KV pages belong to another Spyre attention backend"
        )
        impl = self._impls[layer.layer_id]
        md = self._metadata_for(self._layer_groups[layer.layer_id])
        impl.forward(q_staging, out_staging, self._kv_caches[layer.layer_id], md)

    @torch.no_grad()
    def _warmup_adapter(self) -> None:
        """Exercise adapter body/head buckets using only the allocator's null page."""
        model = getattr(self.model_runner, "model", None)
        body = getattr(model, "_adapter_body", None)
        if body is None or self._adapter_warmed:
            return
        saved_batch, saved_metadata = self._batch, self._metadata
        try:
            for tokens in body.buckets:
                if tokens > self.max_num_batched_tokens and tokens > self.max_num_seqs:
                    raise ValueError("Adapter token bucket exceeds attention staging capacity")
                # Decode buckets may contain more requests than the context length.
                decode = tokens <= self.max_num_seqs
                lengths = torch.ones(tokens, dtype=torch.int32) if decode else torch.tensor([tokens], dtype=torch.int32)
                if not decode and tokens > self._max_model_len:
                    raise ValueError("Adapter prefill bucket exceeds context length")
                starts = torch.cat((torch.zeros(1, dtype=torch.int32), lengths.cumsum(0).to(torch.int32)))
                self._batch = SeqBatch(
                    query_start_loc=starts,
                    seq_lens=lengths,
                    block_table=torch.zeros(
                        len(lengths), _ceil_to(self._max_model_len, self.block_size) // self.block_size,
                        dtype=torch.int32,
                    ),
                    slot_mapping=torch.zeros(tokens, dtype=torch.int64),
                )
                self._metadata = {}
                ids = torch.zeros(tokens, dtype=torch.int64)
                positions = torch.zeros_like(ids) if decode else torch.arange(tokens, dtype=torch.int64)
                hidden = body(ids, positions)
                model.lm_head.quant_method.apply(model.lm_head, hidden)
            self._adapter_warmed = True
        finally:
            self._batch, self._metadata = saved_batch, saved_metadata

    def init_cuda_graph_state(self, max_bs: int, max_num_tokens: int):
        pass

    def get_cuda_graph_seq_len_fill_value(self):
        return 1

    # ------------------------------------------------------------------
    # Layer groups
    # ------------------------------------------------------------------

    def _group_of(self, layer: RadixAttention) -> GroupSpec:
        spec = self._layer_groups.get(layer.layer_id)
        if spec is not None:
            return spec
        if layer.qk_head_dim != layer.v_head_dim:
            raise NotImplementedError("Spyre requires equal QK and V head dimensions")
        window = getattr(layer, "sliding_window_size", -1)
        # SGLang stores an inclusive window minus one (HF's convention); the Spyre
        # builder takes the window length a query sees, spyre-inference's convention.
        sliding_window = None if window is None or window < 0 else int(window) + 1
        spec = GroupSpec(
            num_heads=layer.tp_q_head_num,
            num_kv_heads=layer.tp_k_head_num,
            head_size=layer.qk_head_dim,
            sliding_window=sliding_window,
        )
        if spec not in self._groups:
            self._groups[spec] = SpyreAttentionMetadataBuilder(
                spec,
                _BucketerConfig(
                    block_size=self.block_size,
                    max_model_len=self._max_model_len,
                    max_num_batched_tokens=self.max_num_batched_tokens,
                    max_num_seqs=self.max_num_seqs,
                    extra_query_buckets=tuple(
                        sorted(set(getattr(self, "verify_query_lens", ()))
                               | ({self.verify_query_len} if self.verify_query_len > 1 else set())
                               | set(prefill_buckets(self.max_num_batched_tokens)))
                    ),
                ),
                self.model_dtype,
                # The shared-slot kernels need fewer block slots than the cache has pages
                # (torch-spyre#4033); upstream passes cache_config.num_gpu_blocks.
                kv_pages=self.num_pages,
            )
        self._layer_groups[layer.layer_id] = spec
        return spec

    def _impl_of(self, layer: RadixAttention) -> SpyreAttentionImpl:
        impl = self._impls.get(layer.layer_id)
        if impl is None:
            spec = self._group_of(layer)
            impl = SpyreAttentionImpl(
                num_heads=spec.num_heads,
                num_kv_heads=spec.num_kv_heads,
                head_size=spec.head_size,
                scale=float(layer.scaling),
                block_size=self.block_size,
                staging_rows=self.staging_rows,
                logits_soft_cap=float(getattr(layer, "logit_cap", 0.0) or 0.0),
                model_dtype=self.model_dtype,
            )
            self._kv_caches[layer.layer_id] = self._layer_pages(layer, spec)
            impl.staging_buffers(self.device)
            self._impls[layer.layer_id] = impl
            self._maybe_record(layer, impl, spec)
        return impl

    def _layer_pages(self, layer, spec: GroupSpec) -> SpyrePagedKVCache:
        """The layer's pages: the KV pool's own when it holds them on the card (kv_on_card), else pages of the
        pool's token count allocated here."""
        pool = getattr(self, "token_to_kv_pool", None)
        pool = getattr(pool, "full_kv_pool", pool)
        if not getattr(pool, "owns_card_pages", False):
            return SpyreAttentionImpl.allocate_pages(
                self.num_pages, spec.num_kv_heads, self.block_size, spec.head_size, self.model_dtype, self.device
            )
        k, v = pool.layer_pages(layer.layer_id)
        want = (self.num_pages, spec.num_kv_heads, self.block_size, spec.head_size)
        for t in (k, v):
            if tuple(t.shape) != want or t.dtype != self.model_dtype or t.device.type != self.device.type:
                raise RuntimeError(
                    f"layer {layer.layer_id}: the KV pool's pages are {tuple(t.shape)} {t.dtype} on {t.device}, "
                    f"the backend reads {want} {self.model_dtype} on {self.device}"
                )
        return SpyrePagedKVCache(k, v)

    def _maybe_record(self, layer, impl: SpyreAttentionImpl, spec: GroupSpec) -> None:
        """Record every attention variant of a group once, at its first layer (#707, #1381;
        spyre-inference 3e880fc ``v1/attention/warmup.py`` keys on builder, graph_key, causality)."""
        if not envs.SPYRE_ATTN_RECORD:
            return
        key = (spec, impl.graph_key())
        if key in self._recorded:
            return
        self._recorded.add(key)
        logger.info("Recording Spyre attention graphs for layer %d (%s)...", layer.layer_id, spec)
        impl.record_graphs(self._kv_caches[layer.layer_id], self._groups[spec])

    def record_fixed_variants(self, layer, pairs) -> int:
        """Pre-compile ``(num_blocks, rows)`` attention variants the bucketer does not enumerate, on ``layer``'s
        pages (the EAGLE-4 draft row forward's static page span x its tree / extend row counts; stall S4's
        family). Call once, at the draft's first row forward, under SPYRE_ATTN_RECORD."""
        if not envs.SPYRE_ATTN_RECORD:
            return 0
        impl = self._impl_of(layer)
        key = ("fixed", self._layer_groups[layer.layer_id], impl.graph_key(), tuple(sorted(set(pairs))))
        if key in self._recorded:
            return 0
        self._recorded.add(key)
        return impl.record_fixed_variants(self._kv_caches[layer.layer_id], pairs)

    def move_kv(self, src_slots: torch.Tensor, dst_slots: torch.Tensor) -> None:
        """Copy token slots ``src -> dst`` in every layer's pages (the accepted-path
        KV compaction after a tree verify, SGLang's ``move_kv_cache``)."""
        prepared = {}
        for layer_id, impl in self._impls.items():
            cache = self._kv_caches[layer_id]
            move = None
            if cache.k_pages.device.type == "spyre":
                # One upload of the index tables per cache geometry, not per layer.
                key = (impl.num_kv_heads, impl.block_size, cache.k_pages.dtype)
                move = prepared.get(key)
                if move is None:
                    move = prepared[key] = impl.prepare_move(
                        src_slots, dst_slots, cache.k_pages.dtype, cache.k_pages.device
                    )
            impl.move_slots(cache, src_slots, dst_slots, move)

    def _metadata_for(self, spec: GroupSpec) -> SpyreAttentionMetadata:
        md = self._metadata.get(spec)
        if md is None:
            assert self._batch is not None, "init_forward_metadata must run first"
            md = self._groups[spec].build(self._batch)
            from sglang_spyre_backend import stf_hooks  # STF-R E3 (SPYRE_STF_RESIDENT=1): device-built mask stacks

            stf = stf_hooks.current()
            if stf is not None and stf.mask_stacks is not None and getattr(self._groups[spec], "sliding_window", None) is None:
                stacks = stf.mask_stacks(md.attention_mask_stacks) if callable(stf.mask_stacks) else stf.mask_stacks
                if [tuple(m.shape) for m in stacks] != [tuple(m.shape) for m in md.attention_mask_stacks]:
                    raise RuntimeError("STF mask stacks do not match the host stack shapes")
                md.attention_mask_stacks_device = list(stacks)  # _mirror_mask_stack uses these as-is
            self._metadata[spec] = md
        return md

    # ------------------------------------------------------------------
    # Forward
    # ------------------------------------------------------------------

    def forward_decode(self, q, k, v, layer, forward_batch, save_kv_cache=True, **kwargs):
        return self._forward_impl(q, k, v, layer, save_kv_cache)

    def forward_extend(self, q, k, v, layer, forward_batch, save_kv_cache=True, **kwargs):
        return self._forward_impl(q, k, v, layer, save_kv_cache)

    def _forward_impl(self, q, k, v, layer, save_kv_cache: bool) -> torch.Tensor:
        adapter_mode = getattr(self, "_adapter_mode", None)
        if adapter_mode is None:  # a backend built without __init__ (tests): decide from the model now
            model = getattr(getattr(self, "model_runner", None), "model", None)
            adapter_mode = self._adapter_mode = getattr(model, "_adapter_body", None) is not None
        if adapter_mode:
            # HF-adapters mode: recording runs during the first opaque attention call. Normalize the
            # context here so warmup and serving use the same tensor dispatch keys. (Native models keep the
            # caller's grad mode: their traced-KV / spec-decode graphs were proven under it.)
            with torch.inference_mode():
                return self._forward_impl_inner(q, k, v, layer, save_kv_cache)
        return self._forward_impl_inner(q, k, v, layer, save_kv_cache)

    def _forward_impl_inner(self, q, k, v, layer, save_kv_cache: bool) -> torch.Tensor:
        impl = self._impl_of(layer)
        spec = self._layer_groups[layer.layer_id]
        md = self._metadata_for(spec)
        kv_cache = self._kv_caches[layer.layer_id]
        num_heads, num_kv_heads, head_size = spec.num_heads, spec.num_kv_heads, spec.head_size
        original_device = q.device
        # The body pads its tokens to a bucket (model_wrapper._BodyBuckets); rows past
        # the batch are written to the null slot and their outputs are discarded, as
        # spyre-inference pads its slot mapping to the body bucket.
        rows = int(q.shape[0])

        def to_dev(t, heads):
            return convert(t.reshape(rows, heads, head_size), device=self.device, dtype=self.model_dtype)

        if save_kv_cache and k is not None and v is not None:
            if md.kv_write_index is None or md.kv_write_index[0].shape[0] != rows:
                assert self._batch is not None
                slots = self._batch.slot_mapping.clamp(min=_NULL_SLOT)
                if slots.shape[0] < rows:
                    slots = torch.nn.functional.pad(slots, (0, rows - slots.shape[0]), value=_NULL_SLOT)
                md.kv_write_index = impl.kv_write_index(slots[:rows], self.device)
            impl.do_kv_cache_update(
                to_dev(k, num_kv_heads), to_dev(v, num_kv_heads), kv_cache, md.kv_write_index
            )

        q_staging, out_staging = impl.staging_buffers(self.device)
        q_staging[:rows] = to_dev(q, num_heads)
        impl.forward(q_staging, out_staging, kv_cache, md)
        # An offset-0 prefix cloned on the device, as spyre-inference reads its
        # staging buffer back (spyre_attn._run_batched_decode_dispatch); a host
        # copy of the sliced row-outermost view itself does not read back reliably.
        out = out_staging[:rows].clone().reshape(rows, num_heads * head_size)
        if original_device.type != "spyre":
            out = convert(out, device=original_device, dtype=q.dtype)
        return out


def verify_tree_masks(spec_info, seq_lens: list[int], n: int) -> list | None:
    """Per request ``[n, n]`` bool tree mask of a TARGET_VERIFY batch, or None (causal).

    ``spec_info.custom_mask`` is SGLang's flat verify mask: QLEN_ONLY (``n * n`` per
    request) or FULL_MASK (``(seq_len + n) * n`` per request, rows over the committed
    keys then the draft rows); only the draft columns are read.
    """
    mask = getattr(spec_info, "custom_mask", None)
    bs = len(seq_lens)
    if mask is None:
        return None
    mask = mask.to("cpu").reshape(-1)
    if mask.numel() == bs * n * n:
        return [m for m in mask.view(bs, n, n).to(torch.bool)]
    out, off = [], 0
    for s in seq_lens:
        rows = mask[off : off + (s + n) * n].view(n, s + n)
        out.append(rows[:, s:].to(torch.bool))
        off += (s + n) * n
    if off != mask.numel():
        raise ValueError(f"verify custom_mask has {mask.numel()} entries, expected {off}")
    return out


def page_table(
    req_to_token: torch.Tensor, req_idx: torch.Tensor, seq_lens: torch.Tensor, block_size: int, max_blocks: int
) -> torch.Tensor:
    """``[bs, max_blocks]`` int32 page ids of each request's first ``ceil(seq_len / block_size)`` pages (the slot of
    every block's first token, divided by the page size), page 0 past them: one gather for the batch instead of a
    slice per request."""
    bs = int(seq_lens.shape[0])
    table = torch.zeros(bs, max_blocks, dtype=torch.int32)
    if bs == 0:
        return table
    blocks = (seq_lens.to(torch.int64) + block_size - 1) // block_size
    width = min(max_blocks, int(blocks.max()))
    if width <= 0:
        return table
    rows = req_to_token.index_select(0, req_idx.to(device=req_to_token.device, dtype=torch.int64))
    pages = (rows[:, : width * block_size : block_size].to("cpu") // block_size).to(torch.int32)
    valid = torch.arange(width)[None, :] < blocks[:, None]
    table[:, :width] = torch.where(valid, pages, 0)
    return table


def build_seq_batch(
    forward_batch: ForwardBatch, req_to_token: torch.Tensor, block_size: int, max_model_len: int
) -> SeqBatch:
    """The builder's ``SeqBatch`` (query starts, KV lengths, page table, slots) of a step.

    TARGET_VERIFY: every request runs ``draft_token_num`` query rows at positions
    ``seq_len + depth`` written to ``out_cache_loc`` (the slots of positions
    ``[seq_len, seq_len + N)``), so the KV length is ``seq_len + N`` and the tail
    keys follow the verify tree mask.
    """
    bs = forward_batch.batch_size
    seq_lens = forward_batch.seq_lens_cpu
    if seq_lens is None:
        seq_lens = forward_batch.seq_lens.to("cpu")
    seq_lens = seq_lens[:bs].to(torch.int32)
    mode = forward_batch.forward_mode
    tree_masks = None
    if mode.is_target_verify():
        n = int(forward_batch.spec_info.draft_token_num)
        query_lens = torch.full((bs,), n, dtype=torch.int32)
        # The KV length the verify input lays out (SpecInput.attn_kv_lens_cpu): EAGLE / NGRAM carry the committed
        # length (+ n here); DFLASH's batches already carry prefix + block in seq_lens_cpu.
        kv_lens = getattr(forward_batch.spec_info, "attn_kv_lens_cpu", None)
        if kv_lens is None and type(forward_batch.spec_info).__name__ == "DFlashVerifyInput":
            # SGLang 0.5.23 dropped eagle.9's DFlashVerifyInput.attn_kv_lens_cpu; its batches still carry
            # seq_lens_cpu = prefix + verify block (dflash_worker_v2), so the KV length is seq_lens_cpu itself.
            kv_lens = lambda s: s  # noqa: E731
        kv_lens = kv_lens(seq_lens) if kv_lens is not None and forward_batch.seq_lens_cpu is not None else None
        committed = seq_lens if kv_lens is None else (kv_lens.to(torch.int32) - n)
        tree_masks = verify_tree_masks(forward_batch.spec_info, [int(x) for x in committed], n)
        seq_lens = committed + n
    elif mode.is_decode():
        query_lens = torch.ones(bs, dtype=torch.int32)
    else:
        extend = forward_batch.extend_seq_lens_cpu
        if extend is None:
            extend = forward_batch.extend_seq_lens.to("cpu").tolist()
        query_lens = torch.tensor(list(extend)[:bs], dtype=torch.int32)
    query_start_loc = torch.zeros(bs + 1, dtype=torch.int32)
    query_start_loc[1:] = torch.cumsum(query_lens, 0)

    # As wide as vLLM's block table (ceil(max_model_len / block_size)), so the
    # builder's padded block counts index real columns; padding is page 0.
    max_blocks = _ceil_to(max_model_len, block_size) // block_size
    req_idx = forward_batch.req_pool_indices.to("cpu")
    block_table = page_table(req_to_token, req_idx[:bs], seq_lens, block_size, max_blocks)
    num_tokens = int(query_start_loc[-1])
    slot_mapping = forward_batch.out_cache_loc[:num_tokens].to(device="cpu", dtype=torch.int64)
    return SeqBatch(
        query_start_loc=query_start_loc,
        seq_lens=seq_lens,
        block_table=block_table,
        slot_mapping=slot_mapping,
        tree_masks=tree_masks,
    )


__all__ = ["SpyreAttentionBackend", "build_seq_batch", "verify_tree_masks"]
