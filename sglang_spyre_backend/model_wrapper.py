"""Model-body placement and per-block compile for Spyre.

Mirrors spyre-inference's ``_SpyreModelWrapper`` boundary and its per-block
compile (``SPYRE_COMPILE_GRANULARITY=block``, ``compile_granularity.py`` at
``0ccdbf6ac2da7faacf98db93464b274fb8f40126``, #1320/#1395). SGLang keeps
``device="cpu"``, so the KV page table, sampling indices and scheduling stay on
the host. The model body moves to Spyre and the CPU<->Spyre boundary is crossed
once per forward:

  input_ids (CPU) -> embed_tokens (CPU) --hook--> hidden on Spyre
                  -> [decoder blocks on Spyre, each its own compiled graph]
                  -> final norm (Spyre) --hook--> hidden on CPU
                  -> lm_head projection on Spyre (custom_ops.weight_placement)

Each decoder block is wrapped so that its dense part (norms, projections, RoPE,
MLP) compiles into one graph per block class and token bucket, while attention
and MoE stay opaque custom ops that run spyre-inference's own compiled kernels.
That is the graph split spyre-inference makes: its attention core is a vLLM
custom op outside the block graph, and its MoE dispatch takes the opaque op for
token counts that are not a whole stick (#1175).
"""

from __future__ import annotations

import logging
import os

import torch

logger = logging.getLogger(__name__)

SPYRE = torch.device("spyre")
CPU = torch.device("cpu")


def _move(obj, dev):
    if isinstance(obj, torch.Tensor):
        return obj.to(dev)
    if isinstance(obj, (tuple, list)):
        return type(obj)(_move(x, dev) for x in obj)
    return obj


def _find(model, *paths):
    for p in paths:
        cur, ok = model, True
        for part in p.split("."):
            if hasattr(cur, part):
                cur = getattr(cur, part)
            else:
                ok = False
                break
        if ok and cur is not model:
            return cur
    return None


def _text_body(model):
    # "language_model.model": a Llava-style multimodal model (Mistral3) nests a whole
    # ForCausalLM, whose body is one level down.
    return _find(model, "model", "language_model.model", "language_model", "transformer")


def default_token_buckets(max_num_batched_tokens: int, max_num_seqs: int) -> list[int]:
    """spyre-inference's default decoder ``compile_sizes`` (platform.py, #718).

    Decode packs one token per running sequence and a prefill lands on the
    largest bucket, so the buckets are the powers of two below ``max_num_seqs``,
    ``max_num_seqs`` itself, and the prefill bucket ``min(budget, 512)``.
    """
    prefill = 512
    max_capture = min(max_num_batched_tokens, prefill)
    num_seqs = min(max_num_seqs, max_capture)
    sizes = {max_capture, num_seqs}
    size = 1
    while size < num_seqs:
        sizes.add(size)
        size *= 2
    return sorted(sizes)


from sglang_spyre_backend.prefill_buckets import PREFILL_BUCKETS_ENV, prefill_buckets  # noqa: E402,F401


class _BodyBuckets:
    """Pad every body forward to a token bucket (spyre-inference's
    ``SpyreShapeBucketer.warmed_bucket``) and slice the output back.

    Integer inputs cross to Spyre here once per forward, as int64, as in
    ``_SpyreModelWrapper.__call__``, so no block graph starts with an H2D copy of
    ``positions``. ``input_ids`` stay on the host for the CPU embedding.
    """

    def __init__(self, buckets: list[int], device: torch.device = SPYRE):
        self.buckets = sorted(buckets)
        self.device = device
        self.real_tokens: int | None = None
        # (spec_info, its own hidden_states) while a forward runs on the padded copy.
        self._spec_hidden = None
        self.lean_steps = 0  # forwards whose output crossed to the host lean (SPYRE_LEAN_BODY_OUTPUT)

    def bucket(self, n: int) -> int:
        """The token bucket a forward of ``n`` tokens runs at."""
        return self._bucket(n)

    def _bucket(self, n: int) -> int:
        import bisect

        i = bisect.bisect_left(self.buckets, n)
        return self.buckets[i] if i < len(self.buckets) else n

    def pre(self, module, args, kwargs):
        args = list(args)

        def get(i, name):
            if name in kwargs:
                return kwargs[name], ("kw", name)
            if len(args) > i:
                return args[i], ("pos", i)
            return None, None

        def put(where, value):
            if where[0] == "kw":
                kwargs[where[1]] = value
            else:
                args[where[1]] = value

        kwargs = dict(kwargs)
        input_ids, ids_at = get(0, "input_ids")
        positions, pos_at = get(1, "positions")
        forward_batch, _ = get(2, "forward_batch")
        n = int(positions.shape[0]) if isinstance(positions, torch.Tensor) else None
        self.real_tokens = n
        if n is not None:
            pad = self._bucket(n) - n
            if pad > 0:
                positions = torch.nn.functional.pad(positions, (0, pad))
                if isinstance(input_ids, torch.Tensor):
                    put(ids_at, torch.nn.functional.pad(input_ids, (0, pad)))
            if os.environ.get("SPYRE_NONBLOCKING_POSITIONS") == "1":
                # Through convert: non-blocking like the other per-step uploads (spyre-inference #1682).
                from sglang_spyre_backend.custom_ops.utils import convert

                put(pos_at, convert(positions.to(dtype=torch.int64, copy=True), device=self.device))
            else:
                put(pos_at, positions.to(dtype=torch.int64).to(self.device))
            self._pad_spec_hidden(forward_batch, n, pad)
            embeds, emb_at = get(3, "input_embeds")
            if isinstance(embeds, torch.Tensor):
                # A multimodal model hands the body its merged host embedding (vision.gemma4_mm):
                # pad it with the tokens and cross the boundary here, once.
                if embeds.device.type != "cpu":
                    raise RuntimeError("Spyre body: input_embeds must arrive on the host to be bucketed")
                if pad > 0:
                    embeds = torch.nn.functional.pad(embeds, (0, 0, 0, pad))
                if self.device.type == "spyre":
                    embeds = embeds.to(torch.float16).to(self.device)
                put(emb_at, embeds)
        return tuple(args), kwargs

    def _pad_spec_hidden(self, forward_batch, n: int, pad: int) -> None:
        """A draft body (EAGLE-4: ``torch.cat`` of the token embeddings and ``spec_info.hidden_states``,
        llama_eagle4.py:225) reads one hidden row per token: pad them with the tokens and place them on the
        body's device; :meth:`post` restores the caller's tensor."""
        spec = getattr(forward_batch, "spec_info", None)
        hidden = getattr(spec, "hidden_states", None)
        if not isinstance(hidden, torch.Tensor) or hidden.dim() != 2 or hidden.shape[0] != n:
            return
        padded = torch.nn.functional.pad(hidden, (0, 0, 0, pad)) if pad > 0 else hidden
        if padded.device != self.device:
            padded = padded.to(self.device, dtype=torch.float16 if self.device.type == "spyre" else padded.dtype)
        if padded is hidden:
            return
        self._spec_hidden = (spec, hidden)
        spec.hidden_states = padded

    def _lean_host_output(self, head, out, forward_batch, n, allow_host: bool = False):
        """``SPYRE_LEAN_BODY_OUTPUT`` (default on): with the device LM head, copy only the rows the logits
        processor reads to the host instead of the whole ``[bucket, H]`` output (a 512-row mixed step moved 4 MB
        D2H, ~7 ms). spyre-inference keeps the final hidden on Spyre (``_SpyreHiddenStates``) and never brings it
        back. Rows below the first read row stay zero; decode reads none (the head uses the card copy).
        A sliced D2H costs ~1.5 ms flat on the card (probe: 4 of 512 rows 1.45 ms vs full 5.33 ms, but 4 of 37
        rows 1.76 ms vs full 0.57 ms), so buckets below ``SPYRE_LEAN_MIN_ROWS`` (192) keep the full copy."""
        if (
            head is None
            or n is None
            or os.environ.get("SPYRE_LEAN_BODY_OUTPUT", "1") != "1"
            or not isinstance(out, torch.Tensor)
            or out.dim() != 2
            or (out.device.type == CPU.type and not allow_host)
            or out.shape[0] < n
        ):
            return None
        r0 = _lean_rows_needed(forward_batch, n)
        if r0 is None or not 0 <= r0 <= n:
            return None
        if r0 < n and out.shape[0] < int(os.environ.get("SPYRE_LEAN_MIN_ROWS", "192")):
            return None  # a small bucket's full copy is cheaper than a slice
        host = torch.zeros(n, out.shape[1], dtype=out.dtype)
        if not head._eligible(host):
            return None
        if r0 < n:
            host[r0:n] = out[r0:n].to(CPU)
        self.lean_steps += 1
        if self.lean_steps == 1 or self.lean_steps % 1000 == 0:
            logger.info("lean body output: %d forwards copied only the rows the logits read", self.lean_steps)
        return host

    def post(self, module, args, kwargs, out):
        if self._spec_hidden is not None:
            spec, hidden = self._spec_hidden
            spec.hidden_states = hidden
            self._spec_hidden = None
        n = self.real_tokens
        forward_batch = kwargs.get("forward_batch", args[2] if len(args) > 2 else None)
        lean = self._lean_host_output(getattr(module, "_spyre_device_head", None), out, forward_batch, n)
        if lean is not None:
            return lean
        out = _move(out, CPU)
        if n is not None and isinstance(out, torch.Tensor) and out.shape[0] != n:
            out = out[:n]
        elif n is not None and isinstance(out, (tuple, list)):
            # (hidden, aux hidden states) under EAGLE aux capture: trim every row tensor.
            out = _trim_rows(out, n)
        return out


def _lean_rows_needed(forward_batch, n: int) -> int | None:
    """First host row the logits processor reads, for a forward whose logits come from the device LM head; None
    when the full host output may be read (logprobs, hidden capture, speculative / pooling batches)."""
    if forward_batch is None or getattr(forward_batch, "spec_info", None) is not None:
        return None
    if getattr(forward_batch, "return_logprob", False):
        return None
    capture = getattr(forward_batch, "capture_hidden_mode", None)
    if capture is not None and getattr(capture, "need_capture", lambda: True)():
        return None
    mode = getattr(forward_batch, "forward_mode", None)
    if mode is None:
        return None
    name = getattr(mode, "name", None)
    if name == "DECODE":
        return n  # decode logits read the whole output tensor; the device head serves it from the card copy
    if name not in ("EXTEND", "MIXED"):
        return None
    lens = getattr(forward_batch, "extend_seq_lens_cpu", None)
    if not lens or sum(int(x) for x in lens) != n:
        return None
    return int(lens[0]) - 1  # prefill / mixed logits read each sequence's last row; the first one is lowest


def _trim_rows(obj, n: int):
    if isinstance(obj, torch.Tensor):
        return obj[:n] if obj.dim() and obj.shape[0] > n else obj
    if isinstance(obj, (tuple, list)):
        trimmed = [_trim_rows(x, n) for x in obj]
        if isinstance(obj, tuple):
            return tuple(trimmed)
        obj[:] = trimmed  # keep the list subclass (AuxHiddenStateList)
        return obj
    return obj


def bodify_model_for_spyre(model, token_buckets: list[int] | None = None, *, device: torch.device = SPYRE):
    """Move the model body onto Spyre, keep boundaries on CPU, install hooks.

    ``device`` CPU (card-free tests) installs only the host half: the body's token buckets and the opaque
    attention / MoE ops, with the model, its fused-op dispatch and its blocks left as they are.
    """
    if device.type != "spyre":
        if (body := _text_body(model)) is not None:
            buckets = _BodyBuckets(token_buckets or [], device=device)
            body.register_forward_pre_hook(buckets.pre, with_kwargs=True)
            body.register_forward_hook(buckets.post, with_kwargs=True)
        _opaque_ops(model)
        return model
    from sglang_spyre_backend.device_ops import ROPE_CLASSES, rope_device_cache

    rope_types = tuple(
        getattr(__import__(m, fromlist=[c]), c) for m, c in ROPE_CLASSES
    )
    # 1. Everything to Spyre, then pull back what must stay on CPU. RoPE modules keep
    # their host cos_sin_cache: the device rotation cache is built from it below.
    rope_modules = [m for m in model.modules() if isinstance(m, rope_types)]
    for m in rope_modules:
        m._spyre_skip_move = True
    _orig_apply = torch.nn.Module._apply

    def _apply_skip_rope(self, fn, recurse=True):
        if getattr(self, "_spyre_skip_move", False):
            return self
        return _orig_apply(self, fn, recurse)

    torch.nn.Module._apply = _apply_skip_rope
    try:
        model.to(SPYRE)
    finally:
        torch.nn.Module._apply = _orig_apply

    body = _text_body(model)
    embed = _find(body, "embed_tokens") if body is not None else None
    if embed is not None:
        # The gather stays on the host; a tied head's row-padded Wᵀ stays on Spyre,
        # as spyre-inference's SpyreParallelLMHead._apply keeps it (#653).
        head_t = embed._parameters.pop("padded_weight_t", None)
        embed.to(CPU)
        if head_t is not None:
            embed._parameters["padded_weight_t"] = head_t
    for m in rope_modules:
        rope_device_cache(m, SPYRE, torch.float16)

    # 2. Re-dispatch fused ops: dispatch is resolved lazily on first call, but any
    # op already called (or pinned in __init__) cached a CPU path.
    import sglang_spyre_backend.register  # noqa: F401

    redispatched = 0
    for m in model.modules():
        if hasattr(m, "dispatch_forward") and hasattr(m, "_forward_method"):
            try:
                m._forward_method = m.dispatch_forward()
                redispatched += 1
            except Exception:
                logger.debug("re-dispatch failed for %s", type(m).__name__, exc_info=True)
    logger.info("bodify: re-dispatched %d fused ops", redispatched)

    # 3. Boundary hooks: embed output -> Spyre, body output -> CPU.
    if embed is not None and not getattr(embed, "_spyre_host_merge", False):
        # (A multimodal model's embedding stays on the host: its image rows merge there and
        # the body pre-hook uploads the merged rows, see _BodyBuckets.pre.)
        embed.register_forward_hook(
            lambda mod, inp, out: _move(out, SPYRE).to(torch.float16)
            if isinstance(out, torch.Tensor)
            else _move(out, SPYRE)
        )
    if body is not None:
        buckets = _BodyBuckets(token_buckets or [])
        body.register_forward_pre_hook(buckets.pre, with_kwargs=True)
        body.register_forward_hook(buckets.post, with_kwargs=True)
        # The attention backend pads its traced KV-write slots to the same token bucket.
        model._spyre_body_buckets = buckets

    # 4. Attention and MoE behind opaque ops, so a block graph holds neither.
    _opaque_ops(model)

    if os.environ.get("SGLANG_SPYRE_COMPILE_BLOCKS", "1") != "0":
        compile_blocks(body if body is not None else model)
    return model


def _opaque_ops(model) -> None:
    """Route every ``RadixAttention`` and Spyre MoE of ``model`` through the opaque ops."""
    import types

    from sglang.srt.layers.radix_attention import RadixAttention

    from sglang_spyre_backend import opaque

    opaque.register_attention_layers(model)
    for m in model.modules():
        if isinstance(m, RadixAttention):
            m.forward = types.MethodType(opaque.spyre_radix_attention_forward, m)
        moe = getattr(m, "moe", None)
        if moe is not None and getattr(moe, "_spyre_moe", False):
            opaque.register_moe_layer(moe._spyre_moe_key, moe.experts)


def _decoder_layers(body):
    layers = getattr(body, "layers", None)
    if isinstance(layers, torch.nn.ModuleList):
        return list(layers)
    return []


def unique_code(fn, tag: str):
    """Copy of function ``fn`` with its own code object (renamed), same globals / defaults / closure.

    Dynamo keeps its compiled entries on the code object: every block compiled from ``Module._call_impl``
    shares one cache, so each call scans the entries (and guards) of every block and token bucket
    ("TorchDynamo Cache Lookup", ~245 us per call on Gemma-4 TP4). A code object per block gives each block a
    cache holding only its own token buckets. Semantics are unchanged; guards still run.
    """
    import types

    code = fn.__code__.replace(co_name=f"{fn.__code__.co_name}__{tag}")
    clone = types.FunctionType(code, fn.__globals__, code.co_name, fn.__defaults__, fn.__closure__)
    clone.__kwdefaults__ = getattr(fn, "__kwdefaults__", None)
    clone.__qualname__ = f"{getattr(fn, '__qualname__', fn.__name__)}__{tag}"
    return clone


def _signature(*args, **kwargs):
    """Every shape that selects a compiled graph: tensor shape / stride / dtype / device, scalar values, and the
    type of any other object (a ForwardBatch's fields are not read inside a block graph)."""

    def sig(v):
        if isinstance(v, torch.Tensor):
            return ("T", tuple(v.shape), tuple(v.stride()), v.storage_offset(), v.dtype, v.device.type)
        if isinstance(v, (int, float, bool, str, type(None))):
            return (type(v).__name__, v)
        if isinstance(v, (list, tuple)):
            return tuple(sig(x) for x in v)
        return ("obj", type(v).__name__)

    return tuple(sig(a) for a in args), tuple((k, sig(v)) for k, v in sorted(kwargs.items()))


def guard_skip(fn, signature=_signature):
    """Run compiled ``fn`` under ``torch.compiler.set_stance(skip_guard_eval_unsafe=True)`` for input signatures
    already seen once with full guards (``SPYRE_GUARD_SKIP=1``).

    The first call of a signature runs fully guarded (and may compile); later calls with it skip the guards that
    do not tell this code object's cache entries apart, so dynamo picks the entry of that signature without
    evaluating every tensor guard. With a single cache entry there are no differentiating guards and skip mode
    would take it for any input, so calls stay fully guarded until a second signature has been seen.
    """
    seen: set = set()

    def wrapped(*args, **kwargs):
        key = signature(*args, **kwargs)
        if key in seen and len(seen) >= 2:
            with torch.compiler.set_stance(skip_guard_eval_unsafe=True):
                return fn(*args, **kwargs)
        out = fn(*args, **kwargs)
        seen.add(key)
        return out

    wrapped.__wrapped__ = fn
    wrapped._spyre_seen = seen
    return wrapped


def _env_on(name: str) -> bool:
    return os.environ.get(name, "0") == "1"


def full_guards(fn):
    """``fn`` (an opaque op body, run eagerly from inside a block graph) under full guard evaluation even when the
    calling block skips guards (``SPYRE_GUARD_SKIP=1``): torch_spyre's eager ops compile one dynamo frame per op
    whose cache holds an entry per shape, and a skipped guard there could take another shape's kernel. Graphs the
    body calls opt back in with their own :func:`guard_skip`."""
    import functools

    @functools.wraps(fn)
    def run(*args, **kwargs):
        if not _env_on("SPYRE_GUARD_SKIP"):
            return fn(*args, **kwargs)
        with torch.compiler.set_stance("default", skip_guard_eval_unsafe=False):
            return fn(*args, **kwargs)

    return run


def resolve_fused_op_dispatch(model) -> int:
    """Resolve every SGLang ``BaseFusedOp``'s forward dispatch eagerly, before any block is traced.

    SGLang 0.5.23 resolves a fused op's forward (and the process-wide forced backend) lazily on its first call. That
    first call happens inside the block's dynamo trace, so dynamo traces the resolution itself (environ lookups,
    the OOT registry dicts, the platform method table) and every block call then re-checks ~150 ID/TYPE guards
    on it. Resolved up front, the trace only reads the cached bound method, as vLLM's CustomOp binds its forward
    at init (spyre-inference's blocks carry no such guards). Same method is selected, so this is lossless.
    """
    try:
        from sglang.kernels import fused_op
    except ImportError:  # older SGLang: no fused-op dispatch layer
        return 0
    fused_op.get_fused_op_backend()
    count = 0
    for m in model.modules():
        if isinstance(m, fused_op.BaseFusedOp) and m._forward_method is None:
            m._forward_method = m._resolve_forward_method()
            count += 1
    logger.info("Resolved the forward dispatch of %d fused ops before compiling.", count)
    return count


def compile_blocks(body) -> int:
    """Compile every decoder block in place (upstream ``compile_blocks``).

    ``dynamic=False`` is mandatory: the Spyre backend rejects SymInt shapes.
    Blocks are compiled in place so parameter names, and with them weight reload,
    stay as loaded; aliased blocks are compiled once (#797).

    ``SPYRE_UNIQUE_BLOCKS=1``: each block compiles from its own copy of its class ``forward`` (:func:`unique_code`),
    so dynamo's cache lookup scans only that block's entries. ``SPYRE_GUARD_SKIP=1``: after a fully guarded call
    per input signature, block calls skip guard evaluation (:func:`guard_skip`).
    """
    import types

    resolved = resolve_fused_op_dispatch(body)
    unique, skip = _env_on("SPYRE_UNIQUE_BLOCKS"), _env_on("SPYRE_GUARD_SKIP")
    seen: set[int] = set()
    count = 0
    for i, block in enumerate(_decoder_layers(body)):
        if id(block) in seen:
            continue
        seen.add(id(block))
        if unique:
            # Dynamo skips Module._call_impl (torch.nn is a skipped file) and starts its frame at ``forward``,
            # so the per-block code object is the instance's own copy of the class forward.
            tag = f"{type(block).__name__}_{i}_{id(body):x}"
            block.forward = types.MethodType(unique_code(type(block).forward, tag), block)
        block.compile(backend="inductor", fullgraph=False, dynamic=False)
        if skip:
            block._compiled_call_impl = guard_skip(block._compiled_call_impl)
        count += 1
    logger.info("Wrapped %d transformer blocks for per-block compile on Spyre (unique code %s, guard skip %s).",
                count, unique, skip)
    return count


__all__ = ["bodify_model_for_spyre", "compile_blocks", "default_token_buckets", "prefill_buckets"]
