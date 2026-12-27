"""XPress block drafter on Spyre (DFlash backbone + XPress Jacobi refiner) for ``--speculative-algorithm DFLASH``.

Port of spyre-inference's DFlash/XPress path (torch-spyre/spyre-inference ``dd9d5d1``, unchanged in the math
since ``4a7d21d``):

- ``spyre_inference/v1/spec_decode/xpress_head.py``: :func:`select_feedback` and the :class:`XPressHead` step
  helpers (``prepare_for_spyre`` device layouts, ``project_hidden_cache``, ``prepare_feedback``,
  ``refine_feedback``, ``_mix_and_mlp``) are copied verbatim; the head's construction and the raw-mixer fold
  (``mix_L = raw * tril + I``) are vLLM's ``qwen3_xpress.XPressRefinerHead`` (``__init__``, ``fold_from_raw_``,
  ``HYBRID_KEY_MAP``), which spyre-inference subclasses.
- ``spyre_inference/models/qwen3_dflash.py`` ``SpyreDFlashQwen3ForCausalLM.propose_block``: :meth:`SpyreXPressDrafter
  .propose` follows it step by step: base logits of every block row from the TARGET's LM head on the card, one
  D2H widened to fp32, the vocabulary argmax and the top-``xpress_topc`` shortlist on the host, the shortlist padded
  to whole 64-candidate sticks (-inf base, id 0), ``previous = [anchor, anchor, draft[:-1]]``, then
  ``xpress_num_passes`` x (``refine_feedback`` -> ``select_feedback``) on the card, and only the final shortlist
  positions back to the host.
- ``spyre_inference/v1/spec_decode/config.py`` (``validate_dflash_config``) and ``checkpoint.py``
  (``validate_dflash_weights``): :func:`validate` and :func:`validate_weights`.

The DFlash backbone (``fc`` over the concatenated target taps, ``hidden_norm``, per-layer context K/V with
``k_norm`` + RoPE, non-causal block attention over the committed context, final ``norm``) is vLLM's
``DFlashQwen3Model`` math. Here it runs on sglang-spyre's card-proven DFlash backbone
(:class:`~sglang_spyre_backend.dflash_spyre.SpyreDFlash2Drafter` without convolutions or selector: one graph per
layer, a per-layer dense draft K/V cache written inside the layer graphs) instead of vLLM's paged draft KV cache,
because SGLang has no vLLM attention-layer plumbing for the draft. The draft only proposes; the target verifies, so
the served tokens do not depend on this choice.

Everything runs on the host too (``device="cpu"``, fp32), which is how the CPU tests use it.
"""

from __future__ import annotations

import functools
import json
import os
import time
from typing import Callable, Optional, Sequence

import torch
from torch import nn
from torch.nn import functional as F

from sglang_spyre_backend import dflash_spyre as ds

XPRESS_ARCHITECTURES = {"Qwen3XPressModel", "DFlashQwen3XPressModel"}
DEFAULT_TOPC = 128  # spyre-inference's default when neither the request nor the checkpoint sets xpress_topc
DEFAULT_PASSES = 6
TOPC_ENV = "SPYRE_XPRESS_TOPC"  # SGLang has no --speculative-config field for it; the recipe's 128 is the default


# --------------------------------------------------------------------------- config / weights


def register_draft_architectures() -> None:
    """SGLang 1.0.1 resolves the draft model's class at scheduler start (``resolve_role_shared_experts``), before
    any worker exists. The XPress drafter is built by the Spyre DFlash worker, never by SGLang's loader, so its
    architectures get placeholder classes that only answer that lookup (idempotent)."""
    from sglang.srt.models.registry import ModelRegistry

    for name in sorted(XPRESS_ARCHITECTURES):
        if name in ModelRegistry.models:
            continue

        def __init__(self, *args, _name=name, **kwargs):
            raise RuntimeError(f"{_name} is built by the Spyre DFlash worker (SPYRE_DFLASH=1), not SGLang's loader")

        ModelRegistry.models[name] = type(name, (torch.nn.Module,), {"__init__": __init__, "_spyre_placeholder": True})


def is_xpress(hf: dict) -> bool:
    return bool(set(hf.get("architectures") or []) & XPRESS_ARCHITECTURES)


def backbone_config(hf: dict) -> ds.DFlash2Config:
    """The DFlash backbone of an XPress checkpoint as a convolution- and selector-free ``DFlash2Config``."""
    d = hf.get("dflash_config") or {}
    ids = tuple(int(i) for i in d.get("target_layer_ids") or ())
    rope = hf.get("rope_parameters") or hf.get("rope_scaling") or {}
    hidden, heads = int(hf["hidden_size"]), int(hf["num_attention_heads"])
    window = None
    if d.get("use_swa", False) or "sliding_attention" in (hf.get("layer_types") or []):
        raise ValueError("Spyre XPress: sliding draft attention is not ported (the Qwen3-8B checkpoint is all full)")
    return ds.DFlash2Config(
        hidden=hidden, heads=heads, kv_heads=int(hf.get("num_key_value_heads", heads)),
        head_dim=int(hf["head_dim"]), inter=int(hf["intermediate_size"]), layers=int(hf["num_hidden_layers"]),
        eps=float(hf.get("rms_norm_eps", 1e-6)),
        rope_theta=float(rope.get("rope_theta", hf.get("rope_theta", 1_000_000.0))),
        window=window, block=int(hf.get("xpress_block_size", hf.get("block_size"))), taps=len(ids),
        target_layer_ids=ids, conv_taps=0, conv_group=0, selector_rank=0, selector_top_k=0,
        mask_token_id=int(d.get("mask_token_id", hf.get("mask_token_id"))), vocab=int(hf["vocab_size"]),
    )


def validate(hf: dict, *, target_hidden: int, target_vocab: int, target_layers: int, num_draft_tokens: int,
             topc: Optional[int] = None) -> dict:
    """spyre-inference ``validate_dflash_config`` (the draft-side checks): returns ``{"topc", "passes"}``."""
    arch = (hf.get("architectures") or [None])[0]
    if arch not in XPRESS_ARCHITECTURES | {"DFlashDraftModel"}:
        raise ValueError(f"Unsupported Spyre DFlash/XPress draft architecture: {arch}")
    d = hf.get("dflash_config") or {}
    if int(hf["hidden_size"]) != target_hidden or int(hf["vocab_size"]) != target_vocab:
        raise ValueError("The draft must share the target hidden size and full vocabulary")
    if hf.get("draft_vocab_size") not in (None, target_vocab):
        raise ValueError("Spyre DFlash/XPress requires the full target vocabulary")
    if hf.get("logit_scale", 1.0) != 1.0 or hf.get("attention_bias", False):
        raise ValueError("Spyre DFlash/XPress requires unscaled logits and no attention bias")
    if d.get("attention_sink_bias", False):
        raise ValueError("Spyre DFlash/XPress does not support attention sinks")
    layers = list(d.get("target_layer_ids") or [])
    if not layers or layers != sorted(set(layers)) or not all(0 <= i < target_layers for i in layers):
        raise ValueError("The draft checkpoint must identify ordered, distinct target layers")
    block = hf.get("xpress_block_size", hf.get("block_size"))
    if block != num_draft_tokens:
        raise ValueError(f"--speculative-num-draft-tokens {num_draft_tokens} must equal the checkpoint block {block} "
                         "(spyre-inference: num_speculative_tokens = block - 1)")
    if hf.get("sample_from_anchor", False) or d.get("sample_from_anchor", False):
        raise ValueError("Spyre XPress requires a fixed anchor in slot zero")
    if not is_xpress(hf):
        return {"topc": 0, "passes": 0}
    if "xpress_rank" not in hf:
        raise ValueError("The XPress checkpoint is missing its refiner configuration")
    if topc is None:
        topc = hf.get("xpress_topc")
    topc = DEFAULT_TOPC if topc is None else int(topc)
    topc = min(topc, int(hf["vocab_size"]))
    if not 1 <= topc <= 1024:
        raise ValueError("Spyre XPress requires 1 to 1024 candidates: min(xpress_topc, vocab_size) must be in this "
                         "range; full-vocabulary refinement (xpress_topc=0) is unsupported")
    passes = hf.get("xpress_num_passes")
    passes = DEFAULT_PASSES if passes is None else passes
    if type(passes) is not int or passes < 0:
        raise ValueError("xpress_num_passes must be a nonnegative integer")
    return {"topc": topc, "passes": passes}


def validate_weights(hf: dict, weights: dict) -> None:
    """spyre-inference ``validate_dflash_weights``: exactly the published Qwen3 DFlash/XPress backbone layout."""
    hidden, head = int(hf["hidden_size"]), hf.get("head_dim")
    scope = "Only published Qwen3 DFlash/XPress checkpoint layouts are supported"
    if head is None or (hf.get("target_hidden_size") or hidden) != hidden or hf.get("attention_bias", False):
        raise ValueError(f"{scope}: require an explicit head_dim, equal target/draft hidden sizes, attention_bias=False")
    query, kv = int(hf["num_attention_heads"]) * head, int(hf["num_key_value_heads"]) * head
    inter = int(hf["intermediate_size"])
    expected = {"fc.weight": (hidden, hidden * len(hf["dflash_config"]["target_layer_ids"])),
                "hidden_norm.weight": (hidden,), "norm.weight": (hidden,)}
    shapes = {"self_attn.q_proj.weight": (query, hidden), "self_attn.k_proj.weight": (kv, hidden),
              "self_attn.v_proj.weight": (kv, hidden), "self_attn.o_proj.weight": (hidden, query),
              "self_attn.q_norm.weight": (head,), "self_attn.k_norm.weight": (head,),
              "mlp.gate_proj.weight": (inter, hidden), "mlp.up_proj.weight": (inter, hidden),
              "mlp.down_proj.weight": (hidden, inter), "input_layernorm.weight": (hidden,),
              "post_attention_layernorm.weight": (hidden,)}
    for layer in range(int(hf["num_hidden_layers"])):
        expected.update({f"layers.{layer}.{k}": v for k, v in shapes.items()})
    optional = {"embed_tokens.weight", "lm_head.weight"}
    present = {k for k in weights if not k.startswith("xpress_head.")}
    missing, unexpected = expected.keys() - present, present - expected.keys() - optional
    if missing or unexpected:
        raise ValueError(f"{scope}. Invalid DFlash backbone weights: missing={sorted(missing)}, "
                         f"unexpected={sorted(unexpected)}")
    for name in present & optional:
        expected[name] = (int(hf["vocab_size"]), hidden)
    for name, shape in expected.items():
        if tuple(weights[name].shape) != shape:
            raise ValueError(f"{scope}. Invalid {name} shape: expected {shape}, got {tuple(weights[name].shape)}")


def load_checkpoint(path: str):
    """``(hf, backbone cfg, backbone weights, head state dict)`` from a local XPress snapshot directory."""
    from safetensors.torch import load_file

    with open(os.path.join(path, "config.json")) as f:
        hf = json.load(f)
    sd = {}
    for name in sorted(os.listdir(path)):
        if name.endswith(".safetensors"):
            sd.update(load_file(os.path.join(path, name)))
    sd = {k.removeprefix("model."): v for k, v in sd.items()}
    validate_weights(hf, sd)
    cfg = backbone_config(hf)
    head = {k.removeprefix("xpress_head."): v for k, v in sd.items() if k.startswith("xpress_head.")}
    if is_xpress(hf):
        expected = set(XPressHead.HYBRID_KEY_MAP)
        if set(head) != expected:
            raise ValueError(f"Invalid XPress head weights: missing={sorted(expected - set(head))}, "
                             f"unexpected={sorted(set(head) - expected)}")
    backbone = ds.weights_from_state_dict({k: v for k, v in sd.items() if not k.startswith("xpress_head.")}
                                          | _no_selector(), cfg)
    backbone.pop("selector", None)
    return hf, cfg, backbone, head


def _no_selector():
    z = torch.zeros(1, 1)
    return {"candidate_selector.predecessor_codebook": z, "candidate_selector.successor_codebook": z,
            "candidate_selector.hidden_projection.weight": z}


# --------------------------------------------------------------------------- XPress head (spyre-inference port)


def select_feedback(scores, embeddings, order, previous):
    """spyre-inference ``xpress_head.select_feedback`` (verbatim)."""
    batch, slots, count = scores.shape
    valid = order >= 0
    maxima = torch.where(valid, scores, -torch.inf).amax(dim=-1, keepdim=True)
    choices = torch.where(scores == maxima, order, count)
    # Spyre's notequal misses NaNs; negative priorities select the first NaN.
    choices = torch.where(scores == scores, choices, order - count)
    choices = torch.where(valid, choices, count)
    first = choices.amin(dim=-1, keepdim=True)
    first = torch.where(first < 0, first + count, first)
    selected = (order == first).to(scores.dtype)
    # TODO (upstream): replace BMM and the candidate cache once torch-spyre supports
    # embedding gathers with device-generated INT32 indices.
    winners = torch.bmm(
        selected.view(batch * slots, 1, count), embeddings.view(batch * slots, count, -1)
    ).view(batch, slots, -1)
    return first.squeeze(-1), torch.cat((previous[:, :2], winners[:, :-1]), dim=1)


class XPressHead(nn.Module):
    """vLLM ``XPressRefinerHead``'s parameters and fold, with spyre-inference's Spyre step helpers."""

    HYBRID_KEY_MAP = {
        "w1.weight": "w1.weight",
        "down_h.weight": "down_h.weight",
        "down_g.weight": "down_g.weight",
        "in_proj.weight": "in_proj.weight",
        "mix.L": "__raw_mix_L__",
        "mlp.gate_proj.weight": "mlp_gate.weight",
        "mlp.up_proj.weight": "mlp_up.weight",
        "mlp.down_proj.weight": "mlp_down.weight",
        "w2.weight": "w2.weight",
    }

    _mix_kjc: Optional[torch.Tensor] = None
    _hidden_proj_t: Optional[torch.Tensor] = None
    _token_proj_t: Optional[torch.Tensor] = None

    def __init__(self, vocab_size: int, hidden_size: int, block_size: int, rank: int = 256, mlp_hidden: int = 512,
                 topc: int = DEFAULT_TOPC):
        super().__init__()
        self.vocab_size, self.hidden_size, self.block_size, self.rank = vocab_size, hidden_size, block_size, rank
        self.topc = int(topc)
        r = rank
        self.w1 = nn.Embedding(vocab_size, r)
        self.down_h = nn.Linear(hidden_size, r, bias=False)
        self.down_g = nn.Linear(hidden_size, r, bias=False)
        self.in_proj = nn.Linear(3 * r, r, bias=False)
        self.mix_L = nn.Parameter(torch.eye(block_size).expand(r, -1, -1).contiguous())
        self.mlp_gate = nn.Linear(r, mlp_hidden, bias=False)
        self.mlp_up = nn.Linear(r, mlp_hidden, bias=False)
        self.mlp_down = nn.Linear(mlp_hidden, r, bias=False)
        self.w2 = nn.Linear(r, vocab_size, bias=False)

    @classmethod
    def from_checkpoint(cls, hf: dict, state: dict, *, topc: int, dtype=torch.float16) -> "XPressHead":
        block = int(hf.get("xpress_block_size") or hf.get("block_size"))
        head = cls(int(hf["vocab_size"]), int(hf["hidden_size"]), block, int(hf.get("xpress_rank", 256)),
                   int(hf.get("xpress_mlp_hidden", 512)), topc=topc)
        with torch.no_grad():
            for src, dst in cls.HYBRID_KEY_MAP.items():
                if dst.startswith("__"):
                    continue
                head.get_parameter(dst).copy_(state[src].to(torch.float32))
            raw = state["mix.L"].to(torch.float32)
            if raw.shape != head.mix_L.shape:
                raise ValueError(f"Invalid xpress_head.mix.L shape: expected {tuple(head.mix_L.shape)}, "
                                 f"got {tuple(raw.shape)}")
            head.fold_from_raw_(raw)
        return head.to(dtype)

    @torch.no_grad()
    def fold_from_raw_(self, raw_L: torch.Tensor) -> None:
        """vLLM: training stores the raw mixer and adds the sublayer residual ``x + (L * tril) x``."""
        B = self.block_size
        tril = torch.tril(torch.ones(B, B, dtype=raw_L.dtype, device=raw_L.device))
        eye = torch.eye(B, dtype=raw_L.dtype, device=raw_L.device)
        self.mix_L.copy_(raw_L * tril + eye)

    def prepare_for_spyre(self, device) -> None:
        """spyre-inference: device layouts after the checkpoint is loaded in its serving dtype."""
        from sglang_spyre_backend.custom_ops.utils import convert, row_outermost_layout

        device = torch.device(device)
        for name, p in list(self.named_parameters(recurse=True)):
            if name not in ("w1.weight", "w2.weight"):
                mod, _, attr = name.rpartition(".")
                owner = self.get_submodule(mod) if mod else self
                setattr(owner, attr, nn.Parameter(p.detach().to(device), requires_grad=False))
        for mod in (self.w1, self.w2):
            weight = mod.weight.detach().cpu()
            layout = row_outermost_layout(weight.shape, weight.dtype) if device.type == "spyre" else None
            mod.weight = nn.Parameter(convert(weight, device, device_layout=layout) if layout is not None
                                      else weight.to(device), requires_grad=False)
        self._mix_kjc = self.mix_L.detach().cpu().permute(1, 2, 0).contiguous().to(device)
        projection = self.in_proj.weight.detach().cpu()
        self._hidden_proj_t = projection[:, : 2 * self.rank].t().contiguous().to(device)
        self._token_proj_t = projection[:, 2 * self.rank :].t().contiguous().to(device)

    def _mix_and_mlp(self, x):
        # Keep rank as the contiguous dimension for Spyre's stick layout.
        mixer = self.mix_L.permute(1, 2, 0) if self._mix_kjc is None else self._mix_kjc
        x = (x[:, None, :, :] * mixer[None, :, :, :]).sum(dim=2)
        return x + self.mlp_down(F.silu(self.mlp_gate(x)) * self.mlp_up(x))

    def project_hidden_cache(self, hidden_states):
        batch, block, _ = hidden_states.shape
        if block != self.block_size:
            raise ValueError("XPress input block size must match the checkpoint's learned mixer")
        local = self.down_h(hidden_states.flatten(0, 1)).view(batch, block, self.rank)
        summary = self.down_g(hidden_states.mean(dim=1))[:, None, :].expand_as(local)
        cache = torch.cat((local, summary), dim=-1)
        if self._hidden_proj_t is not None:
            return cache @ self._hidden_proj_t
        return F.linear(cache, self.in_proj.weight[:, : 2 * self.rank])

    def prepare_feedback(self, candidates, previous_ids):
        return self.w1(candidates), self.w1(previous_ids), F.embedding(candidates, self.w2.weight)

    def refine_feedback(self, base, previous_embeddings, projected_cache, readout):
        token_projection = (
            previous_embeddings @ self._token_proj_t
            if self._token_proj_t is not None
            else F.linear(previous_embeddings, self.in_proj.weight[:, 2 * self.rank :])
        )
        latent = self._mix_and_mlp(projected_cache + token_projection)[:, 1:]
        batch, slots, candidates = base.shape
        bias = torch.bmm(
            readout.reshape(batch * slots, candidates, self.rank),
            latent.reshape(batch * slots, self.rank, 1),
        ).view_as(base)
        return base + bias

    # -- reference (vLLM's torch path; the CPU oracle of spyre-inference tests/spec_decode/xpress_reference.py)
    def hidden_cache_ref(self, h_full):
        g = h_full.mean(dim=1, keepdim=True).expand_as(h_full)
        return torch.cat([self.down_h(h_full), self.down_g(g)], dim=-1)

    def refine_bias_ref(self, prev_ids, hcache):
        x = self.in_proj(torch.cat([hcache, self.w1(prev_ids)], dim=-1))
        x = torch.bmm(self.mix_L.to(x.dtype), x.permute(2, 1, 0)).permute(2, 1, 0)
        x = x + self.mlp_down(F.silu(self.mlp_gate(x)) * self.mlp_up(x))
        return self.w2(x)


def merged_refine_reference(head: XPressHead, base, hidden, anchors, passes):
    """spyre-inference ``tests/spec_decode/xpress_reference.merged_refine``: the upstream torch oracle."""
    cache = head.hidden_cache_ref(hidden)
    draft = base[:, 1:].argmax(-1)
    candidates = None
    if head.topc:
        _, candidates = base[:, 1:].topk(min(head.topc, base.shape[-1]), dim=-1)
    for _ in range(passes):
        previous = torch.cat((anchors[:, None], anchors[:, None], draft[:, :-1]), dim=1)
        scores = base[:, 1:] + head.refine_bias_ref(previous, cache)[:, 1:]
        if candidates is None:
            draft = scores.argmax(-1)
        else:
            winners = scores.gather(-1, candidates).argmax(-1, keepdim=True)
            draft = candidates.gather(-1, winners).squeeze(-1)
    return draft


def xpress_hidden_cache(h, down_h, down_g, hidden_proj_t, block):
    """``XPressHead.project_hidden_cache`` on ``[W * B, H]`` rows (the block view in-graph), weights as arguments."""
    hidden_states = h.view(-1, block, h.shape[-1])
    batch, _, _ = hidden_states.shape
    rank = down_h.shape[0]
    local = F.linear(hidden_states.flatten(0, 1), down_h).view(batch, block, rank)
    summary = F.linear(hidden_states.mean(dim=1), down_g)[:, None, :].expand_as(local)
    cache = torch.cat((local, summary), dim=-1)
    return cache @ hidden_proj_t


def xpress_prepare_feedback(candidates, previous_ids, w1, w2):
    """``XPressHead.prepare_feedback``: ``w1(candidates), w1(previous_ids), F.embedding(candidates, w2.weight)``."""
    return F.embedding(candidates, w1), F.embedding(previous_ids, w1), F.embedding(candidates, w2)


def xpress_refine_feedback(base, previous_embeddings, projected_cache, readout, token_proj_t, mix_kjc, gate, up,
                           down):
    """``XPressHead.refine_feedback`` (with ``_mix_and_mlp``), weights as arguments."""
    rank = token_proj_t.shape[-1]
    x = projected_cache + previous_embeddings @ token_proj_t
    x = (x[:, None, :, :] * mix_kjc[None, :, :, :]).sum(dim=2)
    latent = (x + F.linear(F.silu(F.linear(x, gate)) * F.linear(x, up), down))[:, 1:]
    batch, slots, candidates = base.shape
    bias = torch.bmm(
        readout.reshape(batch * slots, candidates, rank),
        latent.reshape(batch * slots, rank, 1),
    ).view_as(base)
    return base + bias


# --------------------------------------------------------------------------- the drafter


class SpyreXPressDrafter(ds.SpyreDFlash2Drafter):
    """DFlash backbone (``dflash_spyre``) + the XPress refiner; ``propose`` = spyre-inference ``propose_block``.

    ``logits_fn(hidden [R, H] on the device) -> host [R, V]`` is the TARGET's LM head (shared, as upstream:
    ``compute_device_logits``; on the card ``DeviceLMHead``'s compiled head graph + TP gather, one D2H).
    ``xpress_passes = 0`` (or a plain DFlash checkpoint) drafts the base argmax, as upstream.
    """

    def __init__(self, cfg, backbone, *, head: Optional[XPressHead], passes: int, logits_fn: Callable, **kw):
        kw.setdefault("vocab_valid", cfg.vocab)
        super().__init__(cfg, backbone, embed=kw.pop("embed", None), lm_head=kw.pop("lm_head", None),
                         head_t=kw.pop("head_t", torch.empty(0)), **kw)
        self.logits_fn = logits_fn
        self.xpress_head = head
        self.xpress_num_passes = int(passes) if head is not None else 0
        dev = self.device
        if head is not None:
            head.prepare_for_spyre(dev)
            self.xpress_topc = head.topc
            def wrap(f, n):
                if not self._compile:
                    return f

                def make(seed=0, _f=f, _n=n):  # a fresh code object per CP-SAT seed (spyre_selftest)
                    return torch.compile(_own_code(_f, f"{_n}_s{seed}"), backend=self.compile_backend,
                                         fullgraph=True, dynamic=False)

                if dev.type != "spyre":
                    return make()
                from sglang_spyre_backend import spyre_selftest

                # self-tested against eager CPU on the first card call, re-seeded on a mismatch (the CP-SAT
                # nondeterministic-plan guard every sglang-spyre card graph takes)
                return spyre_selftest.compile_verified(f, "xpress:" + n, make)

            # The graph bodies take every weight as an argument (spyre_selftest re-runs them eagerly on host copies
            # of the arguments); each is the XPressHead method of the same name, line for line.
            self._hidden_cache = wrap(functools.partial(xpress_hidden_cache, block=self.block), "xpress_hidden_cache")
            self._prepare_feedback = wrap(xpress_prepare_feedback, "xpress_prepare_feedback")
            self._refine_feedback = wrap(xpress_refine_feedback, "xpress_refine_feedback")
            self._select_feedback = wrap(select_feedback, "xpress_select_feedback")
            self._w_cache = (head.down_h.weight, head.down_g.weight, head._hidden_proj_t)
            self._w_feedback = (head.w1.weight, head.w2.weight)
            self._w_refine = (head._token_proj_t, head._mix_kjc, head.mlp_gate.weight, head.mlp_up.weight,
                              head.mlp_down.weight)
            # DL16 represents shortlist positions and the sentinel exactly through 1024.
            order = torch.arange(self.xpress_topc, dtype=self.dtype)
            self._feedback_order = F.pad(order, (0, -self.xpress_topc % 64), value=-1).to(dev)

    def _convert(self, t, dtype=None):
        from sglang_spyre_backend.custom_ops.utils import convert

        if self.device.type == "spyre":
            return convert(t, device=self.device, dtype=dtype)
        return t.to(self.device, dtype=dtype) if dtype is not None else t.to(self.device)

    @torch.no_grad()
    def propose(self, anchors: Sequence[int], new_features, embeds=None):
        t0 = time.perf_counter()
        hidden = self.forward_block(anchors, new_features, embeds)  # [W * B, H], final-norm rows on the device
        t1 = time.perf_counter()
        W, B = self.batch, self.block
        host = self.logits_fn(hidden).to(torch.float32)  # [W * B, V]
        t2 = time.perf_counter()
        host_base = host.view(W, B, -1)[:, 1:, : self.cfg.vocab]
        draft = host_base.argmax(-1)
        self.last = dict(base_draft=draft)
        if self.xpress_head is None or not self.xpress_num_passes:
            tokens = draft
        else:
            cache = self._hidden_cache(hidden, *self._w_cache)
            base_c, candidates = host_base.topk(self.xpress_topc, dim=-1)
            t3 = time.perf_counter()
            # BMM padding cannot split flattened candidate embedding rows.
            padding = -self.xpress_topc % 64
            candidate_ids = F.pad(candidates, (0, padding))
            base_c = F.pad(base_c, (0, padding), value=-torch.inf)
            # Flat indices avoid gather page splits across request axes.
            candidate_ids = self._convert(candidate_ids.flatten())
            base = self._convert(base_c, dtype=self.dtype)
            anchor_ids = torch.tensor([int(a) for a in anchors], dtype=torch.int64)
            # The anchor is its own predecessor, as in upstream's XPressSpeculator.
            previous = torch.cat((anchor_ids[:, None], anchor_ids[:, None], draft[:, :-1]), dim=1)
            t4 = time.perf_counter()
            embeddings, feedback, readout = self._prepare_feedback(candidate_ids, self._convert(previous), *self._w_feedback)
            indices = None
            for _ in range(self.xpress_num_passes):
                logits = self._refine_feedback(base, feedback, cache, readout, *self._w_refine)
                indices, feedback = self._select_feedback(logits, embeddings, self._feedback_order, feedback)
            t5 = time.perf_counter()
            indices = indices.to("cpu").long() if self.device.type != "spyre" else _host(indices).long()
            det = getattr(self, "timing_detail", None)
            if det is not None or self.timing is not None:
                # per phase (ms): the block forward, base logits + D2H, host argmax/top-C, cache + uploads,
                # the refine passes (enqueue), the final D2H (waits for the passes)
                d = dict(xp_block=1e3 * (t1 - t0), xp_logits=1e3 * (t2 - t1), xp_topc=1e3 * (t3 - t2),
                         xp_prep=1e3 * (t4 - t3), xp_refine=1e3 * (t5 - t4), xp_readback=1e3 * (time.perf_counter() - t5))
                self.xp_detail = d
            tokens = candidates.gather(-1, indices.unsqueeze(-1)).squeeze(-1)
        if self.timing is not None:
            self.timing.append((1e3 * (t1 - t0), 1e3 * (time.perf_counter() - t1), 0.0))
        assert tokens.shape == (W, B - 1)
        return tokens


def _own_code(fn, name):
    """``dflash_spyre._own_code`` for functions and bound methods (dynamo caches per code object)."""
    import types

    if isinstance(fn, functools.partial):
        return functools.partial(_own_code(fn.func, name), *fn.args, **fn.keywords)
    if isinstance(fn, types.MethodType):
        return types.MethodType(ds._own_code(fn.__func__, name), fn.__self__)
    return ds._own_code(fn, name)


def _host(t):
    from sglang_spyre_backend.custom_ops.utils import convert

    return convert(t, device="cpu")
