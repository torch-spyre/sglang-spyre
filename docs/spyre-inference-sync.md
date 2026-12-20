# What is synchronized from spyre-inference

The device code is spyre-inference's, ported as directly as each framework
boundary allows. Kernels are vendored unchanged; framework glue is rewritten
only where vLLM types are involved.

- **Attention** (`sglang_spyre_backend/ops/`, unchanged copies of
  `spyre_inference/v1/attention/ops/` at spyre-inference 3e880fc): the head-major
  paged KV cache, the per-sequence prefill kernel with page groups, and the one
  batched decode kernel every decode batch takes (shared block slots for up to
  `max_num_seqs` sequences, grouped calls for jagged batches), both walking a
  dynamic page / chunk count so one compiled kernel serves every context length.
  `spyre_attention.py` ports the metadata builder (causal and padding masks,
  sliding-window block skipping, logit soft-capping, sinks, page-index and
  query-row tables, batched-decode metadata) and the warmup recorder;
  `spyre_attn_bucketer.py` is the query/batch bucketer and page/chunk ranges.
  `attention.py` turns SGLang's `ForwardBatch` into the builder's input and
  keeps one builder per layer group (sliding window, KV heads, head size).
  Needs torch-spyre 57f6bd95 or newer (dynamic `for_each_tile` trip counts).
- **MoE** (`moe.py`, from `spyre_inference/moe.py`): the gathered and
  persistent expert kernels, fp32 routing reductions, one shared expert-weight
  copy for both, and the token-count switch between them. `models.py` ports the
  Gemma-4 recipe and its startup repairs.
- **Compile and startup** (`model_wrapper.py`): per-block compile with one graph
  shared by identical blocks (attention and MoE stay opaque ops, named by a
  hoisted `LayerName` as vLLM does), body token buckets, and attention graph
  recording at the first forward.
- **Linear and LM head** (`custom_ops/linear.py`): transposed weights with a
  blocked host transpose, short-row padding of merged gate/up projections, and
  a row-padded, tie-safe LM head returning host logits.
- **Norms, activations and RoPE** (`device_ops.py`): fp32 native RMSNorm,
  Gemma-4 norms, device-resident 2x2 RoPE with its split-free form, and
  Gemma-4's proportional RoPE.

[`spyre-inference-sync-2026-11-01.md`](spyre-inference-sync-2026-11-01.md)
lists every runtime change in the synced spyre-inference range as ported, not
applicable (vLLM scheduler or runner plumbing) or out of scope.
