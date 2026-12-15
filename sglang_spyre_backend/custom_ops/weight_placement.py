"""Move model weights to Spyre and install the Spyre linear methods.

Called after weights load on CPU. Every unquantized ``LinearBase`` gets
spyre-inference's transposed-weight method (``custom_ops/linear.py``): merged
gate/up projections pad short row blocks (#651), every weight is transposed on
the host in blocks (#1327) before it moves to the device, and the LM head keeps
a separate row-padded ``Wᵀ`` (#633, #784). The LM head returns its logits on the
host, as spyre-inference's ``SpyreLogitsProcessor._apply_head`` does at TP1,
so SGLang's logits post-processing and sampling stay on CPU.

Mirrors spyre-inference's ``move_model_to_spyre`` and LM-head placement at
``0ccdbf6ac2da7faacf98db93464b274fb8f40126``.
"""

from __future__ import annotations

import logging
import os

import torch
import torch.nn as nn

from sglang_spyre_backend.custom_ops.linear import (
    SpyreLMHeadMethod,
    SpyrePaddedRowsLinearMethod,
    SpyreUnquantizedLinearMethod,
)
from sglang_spyre_backend.custom_ops.utils import convert

logger = logging.getLogger(__name__)

_SPYRE = torch.device("spyre")
_DTYPE = torch.float16


class _SpyreLinear:
    """Wrap a transposed-weight method with the host-side placement of its input."""

    def __init__(self, method):
        self.method = method

    def create_weights(self, *args, **kwargs):
        pass

    def process_weights_after_loading(self, layer):
        weight = layer.weight.data.to(device="cpu", dtype=_DTYPE)
        self.method.build_weight_t(layer, weight)
        layer.weight = nn.Parameter(layer.weight.data.to(_SPYRE), requires_grad=False)
        if getattr(layer, "bias", None) is not None:
            layer.bias = nn.Parameter(
                layer.bias.data.to(device=_SPYRE, dtype=_DTYPE), requires_grad=False
            )

    def apply(self, layer, x, bias=None):
        if x.device.type != "spyre" or x.dtype != _DTYPE:
            x = convert(x, device=_SPYRE, dtype=_DTYPE)
        return self.method.apply(layer, x, bias)


class SpyreLMHead:
    """LM-head method for SGLang's logits processor, tie-safe.

    For a tied head the module is also the input embedding, so ``embedding``
    stays the original method's host gather while ``apply`` projects through the
    row-padded ``Wᵀ`` on Spyre and returns host logits.
    """

    def __init__(self, original, fp8: bool = False):
        self.original = original
        self.method = SpyreLMHeadMethod()
        # SPYRE_FP8 (custom_ops.fp8_linear): padded_weight_t holds fp8 codes + padded_weight_scale.
        self.fp8 = fp8
        self._fp8_fn = None

    def __getattr__(self, name):
        return getattr(self.original, name)

    def embedding(self, layer, input_):
        return self.original.embedding(layer, input_)

    def process_weights_after_loading(self, layer, weight=None):
        # ``weight``: the rows this rank projects when they are not ``layer.weight`` (a replicated tied
        # head made vocab-parallel, :func:`vocab_parallel_tied_shard`).
        weight = (layer.weight.data if weight is None else weight).to(device="cpu", dtype=_DTYPE)
        self.method.build_weight_t(layer, weight)
        if self.fp8:
            from sglang_spyre_backend.custom_ops import fp8_linear

            host_t = layer._parameters.pop("padded_weight_t").data
            fp8_linear.quantize_lm_head(layer, host_t, _SPYRE)
            del host_t
            # Untied head only (move_model_to_spyre): the fp16 source would otherwise follow bodify's
            # model.to(spyre) onto the card next to the fp8 head.
            k = int(weight.shape[1])
            del weight
            layer.weight = nn.Parameter(torch.empty((0, k), dtype=_DTYPE), requires_grad=False)
            return
        layer.padded_weight_t = nn.Parameter(
            layer.padded_weight_t.data.to(_SPYRE), requires_grad=False
        )

    def apply(self, layer, x, bias=None):
        if x.device.type != "spyre" or x.dtype != _DTYPE:
            x = convert(x, device=_SPYRE, dtype=_DTYPE)
        if self.fp8:
            from sglang_spyre_backend.custom_ops import fp8_linear

            if self._fp8_fn is None:
                fn = fp8_linear.fp8_matmul
                self._fp8_fn = _compile(fn) if x.device.type == "spyre" else fn
            logits = self._fp8_fn(x, layer.padded_weight_t, layer.padded_weight_scale, bias)
            padding = int(layer.spyre_row_padding)
            if padding:
                logits = logits[..., :-padding]
        else:
            logits = self.method.apply(layer, x, bias)
        return convert(logits, device="cpu")


def _is_merged_column(module) -> bool:
    from sglang.srt.layers.linear import MergedColumnParallelLinear

    return isinstance(module, MergedColumnParallelLinear)


def move_model_to_spyre(model: nn.Module) -> None:
    """Install the Spyre linear methods and move linear weights to the device."""
    from sglang.srt.layers.linear import LinearBase
    from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod

    from sglang_spyre_backend.custom_ops import fp8_linear

    n_patched = 0
    n_skipped_quant = 0
    n_fp8 = 0
    # An EAGLE-4 draft (its own candidate head) converts only with SPYRE_FP8_DRAFT=1.
    is_draft = getattr(model, "efficient_lm_head", None) is not None
    for _name, module in model.named_modules():
        if isinstance(module, LinearBase):
            if getattr(module, "_spyre_host_only", False):
                continue
            qm = getattr(module, "quant_method", None)
            if isinstance(qm, UnquantizedLinearMethod) and fp8_linear.maybe_install(
                _name, module, _SPYRE, is_draft=is_draft
            ):
                n_fp8 += 1
            elif isinstance(qm, UnquantizedLinearMethod):
                method = (
                    SpyrePaddedRowsLinearMethod()
                    if _is_merged_column(module)
                    else SpyreUnquantizedLinearMethod()
                )
                module.quant_method = _SpyreLinear(method)
                module.quant_method.process_weights_after_loading(module)
                n_patched += 1
            elif qm is not None:
                n_skipped_quant += 1

    lm_head = getattr(model, "lm_head", None)
    if lm_head is None:
        # Llava-style multimodal (Mistral3): the head belongs to the nested ForCausalLM.
        lm_head = getattr(getattr(model, "language_model", None), "lm_head", None)
    # An EAGLE-4 draft reads its LM head only through the candidate head's row gather
    # (eagle_harness_port.spyre_shard_candidates), never as a full projection.
    if getattr(model, "efficient_lm_head", None) is not None:
        lm_head = None
    if lm_head is not None and hasattr(lm_head, "weight"):
        body = _text_body(model)
        tied = body is not None and getattr(body, "embed_tokens", None) is lm_head
        head_method = SpyreLMHead(
            getattr(lm_head, "quant_method", None), fp8=fp8_linear.lm_head_enabled() and not tied
        )
        shard = vocab_parallel_tied_shard(model, lm_head) if tied else None
        head_method.process_weights_after_loading(lm_head, weight=shard)
        lm_head.quant_method = head_method

    logger.info(
        "patched %d LinearBase layers, skipped %d quantized", n_patched, n_skipped_quant
    )
    if fp8_linear.enabled():
        st = fp8_linear.STATS
        logger.warning(
            "Spyre fp8 (%s): %d linears%s fp8, %d kept fp16 (unaligned); %.1f MB fp16 -> %.1f MB fp8 per rank",
            type(model).__name__, n_fp8, " + LM head" if getattr(lm_head, "spyre_fp8", False) else "",
            st.skipped, st.fp16_bytes / 1e6, st.fp8_bytes / 1e6,
        )
    if _env_on("SPYRE_DEVICE_LM_HEAD"):
        install_device_lm_head(model)
    if _env_on("SPYRE_DEVICE_EMBED"):
        install_device_embedding(model)


def _pad_vocab(vocab: int, pad_to: int = 64) -> int:
    return -(-vocab // pad_to) * pad_to


def vocab_parallel_tied_shard(model, lm_head, world: int | None = None, rank: int | None = None):
    """This rank's rows of a REPLICATED tied head, or None to keep projecting the whole vocab.

    SGLang 0.5.23's Gemma-3/4 tie ``lm_head`` to ``embed_tokens``, a plain replicated ``nn.Embedding``
    (``Gemma3TextScaledWordEmbedding``), so at TP > 1 every rank projects all 262k columns and the logits
    processor all-gathers ``world`` full copies on the host before slicing one off. vLLM's Gemma-4 head is a
    ``VocabParallelEmbedding`` (spyre-inference ``SpyreParallelLMHead``): each rank projects
    ``pad64(vocab) / world`` columns and the gather assembles the vocab. This gives the tied head that layout:
    ``padded_weight_t`` holds rank ``r``'s rows ``[r * shard, (r + 1) * shard)`` (zeros past the vocab, sliced
    off by the logits processor's ``[:, :vocab_size]``), and the head carries ``tp_size`` /
    ``num_embeddings_per_partition`` / ``org_vocab_size`` so :class:`DeviceLMHead` serves it with its on-card
    gather. The host fallback (``SpyreLMHead.apply`` + SGLang's all-gather) gives the same layout. The
    embedding itself (``weight``, the host gather) is untouched. ``SPYRE_VOCAB_PARALLEL_HEAD=0`` opts out."""
    if os.environ.get("SPYRE_VOCAB_PARALLEL_HEAD", "1") != "1":
        return None
    if hasattr(lm_head, "num_embeddings_per_partition") or getattr(lm_head, "weight", None) is None:
        return None  # already vocab-parallel (SGLang's VocabParallelEmbedding / ParallelLMHead)
    lp = getattr(model, "logits_processor", None)
    if (
        lp is None
        or not getattr(lp, "do_tensor_parallel_all_gather", False)
        or getattr(lp, "use_attn_tp_group", False)
        or getattr(lp, "do_tensor_parallel_all_gather_dp_attn", False)
    ):
        return None
    if world is None or rank is None:
        from sglang.srt.distributed import (
            get_tensor_model_parallel_rank,
            get_tensor_model_parallel_world_size,
        )

        world, rank = get_tensor_model_parallel_world_size(), get_tensor_model_parallel_rank()
    if world <= 1:
        return None
    weight = lm_head.weight.data
    vocab = int(weight.shape[0])
    shard = -(-_pad_vocab(vocab) // world)
    lo, hi = rank * shard, min((rank + 1) * shard, vocab)
    rows = weight[lo:hi].to(device="cpu")
    if rows.shape[0] < shard:
        rows = torch.nn.functional.pad(rows, (0, 0, 0, shard - rows.shape[0]))
    lm_head.tp_size = world
    lm_head.num_embeddings_per_partition = shard
    lm_head.org_vocab_size = vocab
    lm_head.num_added_embeddings = 0
    logger.info("Spyre LM head: replicated tied head made vocab-parallel (TP %d, rank %d, rows %d..%d of %d)",
                world, rank, lo, lo + shard, vocab)
    return rows


def _env_on(name: str, default: str = "0") -> bool:
    return os.environ.get(name, default) == "1"


def _compile(fn):
    # dynamic=False is mandatory: the Spyre backend rejects SymInt shapes.
    return torch.compile(fn, backend="inductor", fullgraph=True, dynamic=False)


def _text_body(model):
    from sglang_spyre_backend.model_wrapper import _text_body as body_of

    return body_of(model)


def _tp_coordinator(world: int):
    if world <= 1:
        return None
    from sglang.srt.runtime_context import get_parallel

    try:
        return get_parallel().tp_group
    except Exception:  # no process groups (card-free unit tests); a collective without one fails loudly
        logger.debug("Spyre: no TP group for a TP %d collective", world, exc_info=True)
        return None


# ---------------------------------------------------------------------------
# graph_diff #3: final norm + LM head + vocab-parallel gather on the card
# ---------------------------------------------------------------------------


class _HeadState:
    """The body's last output on the card, for the LM head to read without a host round trip
    (spyre-inference keeps the final hidden on Spyre, ``_SpyreHiddenStates``)."""

    def __init__(self, device: torch.device):
        self.device = device
        self.device_hidden: torch.Tensor | None = None  # [bucket, H], the body's own output
        self.host_hidden: torch.Tensor | None = None  # the host tensor the body returned for it
        self.hooked = False


def _head_logits(x: torch.Tensor, weight_t: torch.Tensor, coord, world: int, scale=None) -> torch.Tensor:
    """``x @ Wᵀ`` over the row-padded per-rank shard and, at TP > 1, the shards gathered along dim 0.

    spyre-inference compiles ``SpyreUnquantizedLMHeadMethod.apply`` and ``SpyreLogitsProcessor
    ._all_gather_logits``; here they are one graph. The gather is the raw ``all_gather_into_tensor`` on the
    whole padded shard ``[R, Vs_pad]`` (``Vs_pad`` a multiple of 2048, so 64-aligned): SGLang's shards
    (``num_embeddings_per_partition``) need not be whole sticks, so the padding and the shard interleave are
    stripped on the host after the one D2H, not sliced on the card.
    """
    if scale is not None:  # SPYRE_FP8 head: fp8 codes, per-column scale (custom_ops.fp8_linear)
        from sglang_spyre_backend.custom_ops.fp8_linear import fp8_matmul

        logits = fp8_matmul(x, weight_t, scale)
    else:
        logits = torch.matmul(x, weight_t)
    if world > 1:
        from sglang_spyre_backend.distributed import _group_name

        logits = torch.ops._c10d_functional.all_gather_into_tensor(logits, world, _group_name(coord))
        logits = torch.ops._c10d_functional.wait_tensor(logits)
    return logits


def _head_argmax(x, weight_t, col_bias, coord, world: int, scale=None):
    """Per rank and row, the max logit and its column (``SPYRE_DEVICE_ARGMAX=1``): ``[world, R]`` each. The
    pad columns carry ``col_bias`` = -65504 so they never win; the host picks the best rank."""
    logits = _head_logits(x, weight_t, coord, world, scale)
    rows = x.shape[0]
    logits = logits.reshape(world, rows, logits.shape[-1]) + col_bias
    values, cols = torch.max(logits, dim=-1)
    return values, cols


def ungather_logits(gathered: torch.Tensor, world: int, rows: int, shard: int) -> torch.Tensor:
    """Host ``[world * R, Vs_pad]`` (or ``[R, Vs_pad]`` at TP 1) -> ``[rows, world * shard]``, the layout
    SGLang's all-gather of the unpadded shards has (rank r's vocab columns at ``r * shard``)."""
    pad_width = gathered.shape[-1]
    g = gathered.reshape(world, -1, pad_width)[:, :rows, :shard]
    return g.permute(1, 0, 2).reshape(rows, world * shard)


class DeviceLMHead:
    """``LogitsProcessor._get_logits`` / ``_get_greedy_tokens`` on the card for one model.

    Ports spyre-inference's head: ``SpyreParallelLMHead`` + ``SpyreUnquantizedLMHeadMethod.apply`` compiled
    (``custom_ops/parallel_lm_head.py``) and ``SpyreLogitsProcessor`` (``custom_ops/logits_processor.py``:
    ``_all_gather_logits`` compiled to ``spyre::all_gather_async``, then one D2H). The rows come from the body's
    own device output when the logits processor asks for every row of the forward (decode, TARGET_VERIFY):
    the body is padded to a token bucket, the whole padded tensor goes into the graph and the host keeps the
    real rows. Other row selections (prefill's last rows) upload the selected rows padded to the body bucket.
    SGLang's post-processing (logit scale, vocab slice, soft cap, fp32 buffer) runs on the host as before.
    """

    def __init__(self, model, lm_head, logits_processor, device: torch.device = _SPYRE):
        self.lm_head = lm_head
        self.lp = logits_processor
        self.device = device
        self.state = _HeadState(device)
        self.body = _text_body(model)
        if self.body is not None:  # model_wrapper._BodyBuckets.post copies only the rows this head reads
            self.body._spyre_device_head = self
        self.world = int(getattr(lm_head, "tp_size", 1) or 1)
        self.coord = _tp_coordinator(self.world)
        self.shard = int(lm_head.num_embeddings_per_partition)
        self.vocab = int(logits_processor.vocab_size)
        self.argmax_on_device = _env_on("SPYRE_DEVICE_ARGMAX")
        self._logits_fn = _compile(_head_logits) if device.type == "spyre" else _head_logits
        self._argmax_fn = _compile(_head_argmax) if device.type == "spyre" else _head_argmax
        self._col_bias = None
        self.stats = {"device_rows": 0, "uploaded_rows": 0}
        self._orig_get_logits = logits_processor._get_logits
        # SGLang 0.5.23's LogitsProcessor has no _get_greedy_tokens (greedy sampling reads _get_logits).
        self._orig_greedy = getattr(logits_processor, "_get_greedy_tokens", None)
        logits_processor._get_logits = self.get_logits
        if self._orig_greedy is not None:
            logits_processor._get_greedy_tokens = self.get_greedy_tokens

    # -- body hooks: the device output and the host tensor the body returned for it ----------------------
    def _hook_body(self) -> None:
        state = self.state
        if state.hooked or self.body is None:
            return
        state.hooked = True

        def first(module, args, kwargs, out):
            h = out[0] if isinstance(out, (tuple, list)) else out
            ok = isinstance(h, torch.Tensor) and h.dim() == 2 and h.device.type == self.device.type
            state.device_hidden = h if ok else None
            state.host_hidden = None

        def last(module, args, kwargs, out):
            h = out[0] if isinstance(out, (tuple, list)) else out
            state.host_hidden = h if state.device_hidden is not None else None

        # Around the bodify hook that moves the output to the host and trims it (model_wrapper._BodyBuckets.post).
        self.body.register_forward_hook(first, with_kwargs=True, prepend=True)
        self.body.register_forward_hook(last, with_kwargs=True)

    def _eligible(self, hidden, bias=None) -> bool:
        lp, head = self.lp, self.lm_head
        return (
            bias is None
            and not lp.use_attn_tp_group
            and not lp.do_tensor_parallel_all_gather_dp_attn
            and not getattr(lp, "use_fp32_lm_head", False)
            and not getattr(lp, "defer_verify_gather", False)
            and not (hasattr(head, "set_lora") and hasattr(head, "apply_lora"))
            and isinstance(getattr(head, "quant_method", None), SpyreLMHead)
            and int(getattr(head, "num_added_embeddings", 0) or 0) == 0
            and hidden.dim() == 2
            and (self.world == 1) == (not lp.do_tensor_parallel_all_gather)
        )

    def _rows_on_device(self, hidden: torch.Tensor):
        """``(x, rows)``: the device rows to project (padded to a body bucket) and the real row count."""
        self._hook_body()
        state = self.state
        rows = int(hidden.shape[0])
        dev = state.device_hidden
        if dev is not None and hidden is state.host_hidden and dev.shape[0] >= rows:
            self.stats["device_rows"] += 1
            # fp16 already on the card (the blocks run fp16); a host run's fp32 body is cast like the upload.
            return (dev if dev.dtype == _DTYPE else convert(dev, dtype=_DTYPE)), rows
        self.stats["uploaded_rows"] += 1
        bucket = rows
        from sglang_spyre_backend.attention import _body_buckets_of

        buckets = _body_buckets_of(self.body) if self.body is not None else None
        if buckets is not None:
            bucket = max(buckets.bucket(rows), rows)
        x = hidden
        if bucket > rows:
            x = torch.nn.functional.pad(x, (0, 0, 0, bucket - rows))
        return convert(x, device=self.device, dtype=_DTYPE), rows

    def _gathered_logits(self, hidden: torch.Tensor) -> torch.Tensor:
        """Host fp16 ``[rows, world * shard]``, what ``_compute_lm_head`` + the TP gather return."""
        x, rows = self._rows_on_device(hidden)
        out = self._logits_fn(x, self.lm_head.padded_weight_t, self.coord, self.world, *self._fp8_scale())
        host = convert(out, device="cpu")
        return ungather_logits(host, self.world, rows, self.shard)

    def _fp8_scale(self) -> tuple:
        """``(padded_weight_scale,)`` for an fp8 head (SPYRE_FP8), else ``()``: the fp16 graphs keep their args."""
        scale = getattr(self.lm_head, "padded_weight_scale", None)
        return () if scale is None else (scale,)

    # -- the logits processor's two head entries --------------------------------------------------------
    def get_logits(self, hidden_states, lm_head, logits_metadata, embedding_bias=None, use_logits_buffer=True):
        if lm_head is not self.lm_head or not self._eligible(hidden_states, embedding_bias):
            return self._orig_get_logits(
                hidden_states, lm_head, logits_metadata, embedding_bias, use_logits_buffer
            )
        lp = self.lp
        logits = self._gathered_logits(hidden_states)
        if lp.logit_scale is not None:
            logits.mul_(lp.logit_scale)
        logits = lp._copy_logits_to_buffer(logits, logits_metadata, use_buffer=use_logits_buffer)
        if lp.final_logit_softcapping:
            # The same branch as LogitsProcessor._get_logits (logits on the host, no fused cast).
            import sglang.srt.layers.logits_processor as lpm

            cap = lp.final_logit_softcapping
            if not (lpm._is_npu or lpm._is_cpu):
                lpm.fused_softcap(logits, cap)
            else:
                logits = cap * torch.tanh(logits / cap)
        return logits

    def get_greedy_tokens(self, hidden_states, lm_head):
        lp = self.lp
        if lm_head is not self.lm_head or lp.final_logit_softcapping or not self._eligible(hidden_states):
            return self._orig_greedy(hidden_states, lm_head)
        if self.argmax_on_device:
            return self._device_argmax(hidden_states)
        logits = self._gathered_logits(hidden_states)
        if lp.logit_scale is not None:
            logits.mul_(lp.logit_scale)
        # The original takes each shard's first max over its org vocab, then the best rank (lowest on ties):
        # the first max over the gathered row cut at the org vocab is the same id.
        org = int(getattr(lm_head, "org_vocab_size", self.vocab))
        return logits[:, :org].max(dim=-1)[1].long()

    def _device_argmax(self, hidden_states):
        x, rows = self._rows_on_device(hidden_states)
        w = self.lm_head.padded_weight_t
        if self._col_bias is None:
            pad_width = int(w.shape[-1])
            org = int(getattr(self.lm_head, "org_vocab_size", self.vocab))
            col = torch.arange(pad_width)
            bias = torch.zeros(self.world, 1, pad_width, dtype=_DTYPE)
            for r in range(self.world):
                bad = (col >= self.shard) | (r * self.shard + col >= org)
                bias[r, 0, bad] = torch.finfo(_DTYPE).min
            self._col_bias = convert(bias, device=self.device)
        values, cols = self._argmax_fn(x, w, self._col_bias, self.coord, self.world, *self._fp8_scale())
        values = convert(values, device="cpu")[:, :rows].float()  # [world, rows]
        cols = convert(cols, device="cpu")[:, :rows].long()
        best = values.argmax(dim=0)  # first (lowest) rank on ties
        ids = best * self.shard + cols.gather(0, best[None]).squeeze(0)
        return ids.long()


def _final_norm(body):
    norm = getattr(body, "norm", None) if body is not None else None
    return norm if isinstance(norm, nn.Module) else None


def install_device_lm_head(model, device: torch.device = _SPYRE) -> DeviceLMHead | None:
    """``SPYRE_DEVICE_LM_HEAD=1``: final norm compiled as its own graph (spyre-inference's
    ``SpyreRMSNorm.forward_oot`` outside the blocks, ``lazy_compile.maybe_compile``) and the logits processor's
    head on the card (:class:`DeviceLMHead`). Off: the host round trip (hidden D2H, H2D, eager matmul, per-rank
    D2H, host gloo gather). ``SPYRE_COMPILE_FINAL_NORM=0`` keeps the final norm eager."""
    lm_head = getattr(model, "lm_head", None)
    lp = getattr(model, "logits_processor", None)
    if lm_head is None or lp is None or not isinstance(getattr(lm_head, "quant_method", None), SpyreLMHead):
        logger.info("Spyre device LM head: no Spyre LM head / logits processor on %s", type(model).__name__)
        return None
    if getattr(lp, "_spyre_device_head", None) is not None:
        return lp._spyre_device_head
    head = DeviceLMHead(model, lm_head, lp, device)
    lp._spyre_device_head = head
    norm = _final_norm(head.body)
    if device.type == "spyre" and norm is not None and _env_on("SPYRE_COMPILE_FINAL_NORM", "1"):
        norm.compile(backend="inductor", fullgraph=False, dynamic=False)
    logger.info(
        "Spyre device LM head: logits on the card (TP %d, shard %d, argmax on card %s, final norm compiled %s)",
        head.world, head.shard, head.argmax_on_device,
        device.type == "spyre" and norm is not None and _env_on("SPYRE_COMPILE_FINAL_NORM", "1"),
    )
    return head


# ---------------------------------------------------------------------------
# graph_diff #4: vocab-parallel embedding on the card, all-reduce in its graph
# ---------------------------------------------------------------------------


def _embed_tp(ids, table, reindex, keep, coord):
    """spyre-inference ``SpyreVocabParallelEmbedding.forward`` at TP > 1: the per-rank reindex / keep lookups,
    the shard gather, the mask and the all-reduce, in one graph."""
    from sglang_spyre_backend.distributed import spyre_all_reduce

    kept = torch.nn.functional.embedding(ids, keep)[..., 0]
    masked = torch.index_select(reindex, 0, ids.flatten())[:, 0].view(ids.shape)
    out = torch.nn.functional.embedding(masked, table) * kept.unsqueeze(-1)
    return spyre_all_reduce(coord, out)


def _embed_tp1(ids, table):
    return torch.nn.functional.embedding(ids, table)


def embedding_tables(embed, dtype: torch.dtype = _DTYPE) -> tuple[torch.Tensor, torch.Tensor]:
    """vLLM-spyre's ``_build_reindex_and_keep_tables`` on SGLang's shard indices: ``[V, 2]`` int64 local row and
    ``[V, 2]`` fp16 keep flag (column 0; the second column fills the int / fp16 stick pair)."""
    from sglang.srt.layers.vocab_parallel_embedding import get_masked_input_and_mask

    s = embed.shard_indices
    vocab = int(embed.num_embeddings_padded)
    # Eagerly, once at placement: SGLang's helper is a torch.compile'd function.
    masked, mask = getattr(get_masked_input_and_mask, "_torchdynamo_orig_callable", get_masked_input_and_mask)(
        torch.arange(vocab, dtype=torch.int64),
        s.org_vocab_start_index,
        s.org_vocab_end_index,
        s.num_org_vocab_padding,
        s.added_vocab_start_index,
        s.added_vocab_end_index,
    )
    reindex = torch.zeros(vocab, 2, dtype=torch.int64)
    reindex[:, 0] = masked
    keep = torch.zeros(vocab, 2, dtype=dtype)
    keep[:, 0] = (~mask).to(dtype)
    return reindex, keep


class DeviceEmbedding:
    """``SPYRE_DEVICE_EMBED=1``: ``embed_tokens`` gathers on the card (spyre-inference
    ``custom_ops/vocab_parallel_embedding.py``), with its TP all-reduce in the same graph instead of a host gloo
    all-reduce plus an H2D of the rows.

    The host table stays where bodify left it (an EAGLE-4 draft indexes the shared table directly,
    ``place_eagle4_draft_embed``); the card copy is placed row-gathered (``place_row_gathered``) at the first
    call, after the bodify move. Only ``input_ids`` cross H2D (int64, never through fp16)."""

    def __init__(self, embed, device: torch.device = _SPYRE):
        self.embed = embed
        self.device = device
        self.world = int(getattr(embed, "tp_size", 1) or 1)
        self.coord = _tp_coordinator(self.world)
        self.host_forward = embed.forward
        self._tables = None
        on_card = device.type == "spyre"
        self._fn = _compile(_embed_tp if self.world > 1 else _embed_tp1) if on_card else (
            _embed_tp if self.world > 1 else _embed_tp1
        )
        embed.forward = self.forward

    def _place(self):
        from sglang_spyre_backend.custom_ops.utils import place_row_gathered

        weight = self.embed.weight.data
        # fp16 on the card, as the bodify hook hands the body its rows; a host run keeps the model dtype.
        dtype = _DTYPE if self.device.type == "spyre" else weight.dtype
        host = convert(weight, device="cpu", dtype=dtype)
        if self.device.type == "spyre":
            table = place_row_gathered(host, lambda t: t.to(self.device), "vocab table")
        else:
            table = host
        tables = [table]
        if self.world > 1:
            reindex, keep = embedding_tables(self.embed, dtype)
            tables += [convert(reindex, device=self.device), convert(keep, device=self.device)]
        self._tables = tables

    def forward(self, input_):
        if input_.dim() != 1 or input_.numel() == 0:
            return self.host_forward(input_)
        if self._tables is None:
            self._place()
        ids = convert(input_.to(torch.int64), device=self.device)
        if self.world > 1:
            return self._fn(ids, *self._tables, self.coord)
        return self._fn(ids, self._tables[0])


def install_device_embedding(model, device: torch.device = _SPYRE) -> DeviceEmbedding | None:
    from sglang.srt.layers.vocab_parallel_embedding import UnquantizedEmbeddingMethod, VocabParallelEmbedding

    body = _text_body(model)
    embed = getattr(body, "embed_tokens", None) if body is not None else None
    if not isinstance(embed, VocabParallelEmbedding) or getattr(model, "efficient_lm_head", None) is not None:
        return None
    method = getattr(embed, "quant_method", None)
    method = getattr(method, "original", method)  # a tied head wraps the embedding's method (SpyreLMHead)
    if not isinstance(method, UnquantizedEmbeddingMethod) or getattr(embed, "use_attn_tp_group", False):
        logger.info("Spyre device embedding: %s not supported, staying on the host", type(method).__name__)
        return None
    if getattr(embed, "_spyre_device_embed", None) is not None:
        return embed._spyre_device_embed
    dev = DeviceEmbedding(embed, device)
    embed._spyre_device_embed = dev
    logger.info("Spyre device embedding: vocab-parallel gather on the card (TP %d)", dev.world)
    return dev


__all__ = [
    "DeviceEmbedding",
    "vocab_parallel_tied_shard",
    "DeviceLMHead",
    "SpyreLMHead",
    "install_device_embedding",
    "install_device_lm_head",
    "move_model_to_spyre",
    "ungather_logits",
]
