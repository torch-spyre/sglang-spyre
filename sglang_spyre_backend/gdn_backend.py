"""Gated DeltaNet linear-attention backend for Spyre: torch on the host.

SGLang 0.5.23 builds ``GDNAttnBackend`` for every hybrid-GDN model
(``layers/attention/attention_registry.py`` ``attn_backend_wrapper``, ~L425-480,
which re-imports the class from ``layers/attention/linear/gdn_backend.py`` per
call and has no out-of-tree hook). That backend dispatches FLA / Triton kernels
(causal_conv1d, chunk_gated_delta_rule, fused_recurrent with intermediate
states), none of which run on the Spyre platform. :func:`install` swaps the
module attribute for :class:`SpyreGDNAttnBackend`, which keeps SGLang's
``MambaAttnBackendBase`` metadata (``mamba_cache_indices``, ``query_start_loc``)
and runs the pure-torch math of :mod:`sglang_spyre_backend.qwen3_5_gdn` on the
host, reading and writing SGLang's ``MambaPool`` tensors in place by slot.

Execution per forward mode (the backend reads the *logical* mode, as
``HybridLinearAttnBackend.forward`` dispatches linear layers on it):

* EXTEND / MIXED: one sequence at a time (ragged lengths), seeded from its slot
  when ``extend_prefix_len > 0`` (chunked-prefill continuation; a radix hit
  would also land here) and from zeros otherwise. Long sequences take the
  chunked (WY) recurrence.
* DECODE: all rows batched, one-token matmul conv plus one recurrence step.
* TARGET_VERIFY (speculative decoding, ``ForwardMode.TARGET_VERIFY``; SGLang
  hooks it in ``GDNAttnBackend.forward_extend`` ``is_target_verify``): every
  request has ``draft_token_num`` tokens, a chain (``topk <= 1``: one T-token
  pass) or an EAGLE tree (``topk > 1``: each node continues its parent's state,
  parents from ``retrieve_next_token`` / ``retrieve_next_sibling`` as SGLang's
  verify kernels derive them, nodes batched by depth); the conv window and the
  SSM state after each draft token go to the pool's ``intermediate_conv_window`` /
  ``intermediate_ssm`` scratch, row ``i`` for batch row ``i`` (SGLang's
  ``build_verify_intermediate_state_indices``). The committed ``conv`` /
  ``temporal`` states are left untouched; the accepted step is committed after
  verify by ``HybridLinearAttnBackend.update_mamba_state_after_mtp_verify``
  (``hybrid_linear_attn_backend.py`` ~L1514-1612), whose Triton scatter
  ``scatter_mamba_states_after_mtp_verify`` is replaced here by
  :func:`scatter_mamba_states_after_mtp_verify_torch` for host tensors.

Mamba radix cache (SGLang's ``extra_buffer`` strategy, the platform's
``support_mamba_cache_extra_buffer() -> True``): the forward's track plan
(:meth:`SpyreGDNAttnBackend._build_track`) leaves the state at the tracked
boundary in the request's ping-pong track slot -- the extend's chunk-boundary
state (host chunked recurrence, or the card prefill chunk ending there), the
decode step's state, or the verify node at ``mamba_steps_to_track`` in the
post-verify commit. On the card a snapshot or a copy-on-write is an alias of the
immutable ``(conv, hi, lo)`` entry, not a transfer.

Unsupported (fail loudly): ragged verify,
multi-item scoring, ReplaySSM rings, radix tracking with the deferred delta
commit (``SPYRE_GDN_TREE_DELTA_DEFER=1``).
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from typing import Optional

import torch
from sglang.srt.layers.attention.hybrid_linear_attn_backend import MambaAttnBackendBase

from sglang_spyre_backend import gdn_device
from sglang_spyre_backend import qwen3_5_gdn as gdn

logger = logging.getLogger(__name__)

_ACTIVE: list = [None]


# ---------------------------------------------------------------------------
# per-step host metadata
# ---------------------------------------------------------------------------


@dataclass
class SpyreGDNStep:
    """Host-side description of one forward for the GDN layers."""

    mode: str  # "idle" | "decode" | "extend" | "verify"
    slots: list  # physical mamba slot per request (< 0: padding row, skipped)
    starts: list  # first token row of each request
    lens: list  # tokens of each request
    has_state: list  # seed the request from its slot (else zeros)
    num_tokens: int  # real tokens (rows past this are bucket padding)
    draft_token_num: int = 0
    # tree verify: per request, the parent of each draft row (-1: the committed state)
    parents: Optional[list] = None
    # mamba radix tracking (--mamba-radix-cache-strategy extra_buffer): per tracked request ``(row, dst_slot,
    # n)``: after this forward, ``dst_slot`` holds the request's state after its first ``n`` tokens of this
    # extend (decode: n = 1, the step's state). Verify tracks in the post-verify commit instead.
    track: Optional[list] = None


def tree_parents(next_token, next_sibling) -> list:
    """Parent of each tree row from SGLang's first-child / next-sibling links.

    Same derivation as the Triton verify kernels' ``retrieve_parent_token``
    (``kernels/ops/mamba/causal_conv1d_triton.py`` ~L591-603): the children of
    row ``i`` are ``next_token[i]`` and its ``next_sibling`` chain.
    """
    t = len(next_token)
    parents = [-1] * t
    for i in range(t):
        c = int(next_token[i])
        seen = 0
        while 0 <= c < t and seen < t:
            parents[c] = i
            c = int(next_sibling[c])
            seen += 1
    return parents


@dataclass
class GDNLayerParams:
    """Per-rank host copies of one GDN layer's state-math parameters.

    Kept as plain attributes (not module parameters) so moving the model body
    to Spyre leaves them on the host, where the recurrence runs.
    """

    layer_id: int
    conv_consts: gdn.GDNConvConstants
    conv_bias: Optional[torch.Tensor]
    A_log: torch.Tensor
    dt_bias: torch.Tensor
    num_k_heads: int  # local
    num_v_heads: int  # local
    head_k_dim: int
    head_v_dim: int
    norm_weight: Optional[torch.Tensor] = None
    norm_eps: float = 1e-6

    @classmethod
    def from_radix_linear_attention(cls, layer, norm=None) -> "GDNLayerParams":
        def host(t):
            return None if t is None else t.detach().to("cpu", torch.float32).contiguous()

        return cls(
            layer_id=layer.layer_id,
            conv_consts=gdn.prepare_gdn_conv_constants(
                layer.conv_weights.detach().to("cpu"), dtype=torch.float32
            ),
            conv_bias=host(layer.bias),
            A_log=host(layer.A_log),
            dt_bias=host(layer.dt_bias),
            num_k_heads=layer.num_k_heads,
            num_v_heads=layer.num_v_heads,
            head_k_dim=layer.head_k_dim,
            head_v_dim=layer.head_v_dim,
            norm_weight=None if norm is None else host(norm.weight),
            norm_eps=float(getattr(norm, "eps", 1e-6)) if norm is not None else 1e-6,
        )


def gdn_core_from_mixed(
    mixed_qkv: torch.Tensor,
    b: torch.Tensor,
    a: torch.Tensor,
    conv_state: torch.Tensor,
    ssm_state: torch.Tensor,
    p: GDNLayerParams,
    *,
    return_intermediate_states: bool = False,
    recurrence: str = "auto",
    chunk_size: int = gdn.DEFAULT_CHUNK_SIZE,
    state_at: Optional[int] = None,
):
    """Conv + gates + delta rule on ``[B, T, C]`` mixed qkv (fp32, host).

    Same composition as :func:`qwen3_5_gdn.gdn_layer_forward` minus the
    projection split and the gated norm. Returns ``(core [B, T, HV, Dv],
    conv_state, ssm_state, inter_conv | None, inter_ssm | None)``.

    ``state_at = L`` (``0 < L <= T``, mamba radix tracking): also return
    ``(conv_L, ssm_L)``, the states after the first ``L`` tokens, as a 6th
    result. The chunked recurrence reads them at its chunk boundary (L a
    multiple of ``chunk_size``, as SGLang's track grid is), the token loop from
    its per-token states; the other results are those of the untracked call.
    """
    seq_len = mixed_qkv.shape[1]
    if state_at is not None and not 0 < int(state_at) <= seq_len:
        raise ValueError(f"state_at {state_at} outside the {seq_len}-token extend")
    inter_conv = None
    if seq_len == 1 and not return_intermediate_states:
        conv_out, new_conv = gdn.gdn_conv_decode(
            mixed_qkv[:, 0], conv_state, p.conv_consts, bias=p.conv_bias
        )
        conv_out = conv_out.unsqueeze(1)
    else:
        res = gdn.gdn_conv_prefill(
            mixed_qkv,
            conv_state,
            p.conv_consts,
            bias=p.conv_bias,
            return_intermediate_states=return_intermediate_states,
        )
        conv_out, new_conv = res[0], res[1]
        if return_intermediate_states:
            inter_conv = res[2]
    q, k, v = gdn.gdn_split_normalize(
        conv_out, p.num_k_heads, p.num_v_heads, p.head_k_dim, p.head_v_dim
    )
    g, beta = gdn.gdn_gates(a, b, p.A_log, p.dt_bias)
    if recurrence == "auto":
        recurrence = "chunked" if seq_len > max(chunk_size // 4, 1) else "loop"
    track = None
    if state_at is not None:
        n = int(state_at)
        # conv window after token n-1: the last K-1 inputs of [old state | x] up to row n (exact copies)
        history = torch.cat((conv_state.to(mixed_qkv.dtype), mixed_qkv.transpose(-1, -2)), dim=-1)
        conv_at = history[..., n : n + conv_state.shape[-1]].to(conv_state.dtype).clone()
        if recurrence == "chunked" and n % chunk_size and n != seq_len:
            recurrence = "loop"  # off the chunk grid: per-token states (not reached on SGLang's track grid)
    if recurrence == "chunked":
        res = gdn.gdn_chunked_prefill(
            q, k, v, g, beta, ssm_state,
            chunk_size=chunk_size,
            return_intermediate_states=return_intermediate_states,
            state_at=None if state_at is None else [int(state_at)],
        )
        if state_at is not None:
            track = (conv_at, res[-1][int(state_at)])
            res = res[:-1]
    else:
        loop_inter = return_intermediate_states or state_at is not None
        res = gdn.gdn_recurrence(q, k, v, g, beta, ssm_state, return_intermediate_states=loop_inter)
        if state_at is not None:
            track = (conv_at, res[2][:, int(state_at) - 1].clone())
    inter_ssm = res[2] if return_intermediate_states else None
    if state_at is not None:
        return res[0], new_conv, res[1], inter_conv, inter_ssm, track
    return res[0], new_conv, res[1], inter_conv, inter_ssm


# ---------------------------------------------------------------------------
# backend
# ---------------------------------------------------------------------------


class _GDNDump:
    """``SPYRE_GDN_DUMP=<dir>``: per device-verify GDN layer call, the delta runner's / node path's inputs and
    outputs, for replaying a serving round through the probe-proven graphs (card or host DL16 emulation).

    ``SPYRE_GDN_DUMP_ROUNDS`` (default 3) verify rounds, ``SPYRE_GDN_DUMP_LAYERS`` (comma list of layer ids,
    default all). One file ``r{round}_L{layer}.pt`` per call: layer_id, slots, parents, draft_token_num, ``qkvz`` /
    ``ba`` as passed (host copies, all rows), the root ``(conv, hi, lo)`` the verify starts from, ``y``, and at
    the round's commit ``qkvz_at_commit`` (the SAME tensor object re-read after the whole forward) plus the
    accepted ``steps``. ``qkvz_changed`` = the verify's input buffer was overwritten before the commit read it:
    the delta form keeps that reference (DeltaPending.qkvz) for its commit / next-round fold."""

    def __init__(self):
        self.dir = os.environ.get("SPYRE_GDN_DUMP") or None
        self.on = self.dir is not None
        self.rounds = int(os.environ.get("SPYRE_GDN_DUMP_ROUNDS", "3"))
        lay = os.environ.get("SPYRE_GDN_DUMP_LAYERS", "")
        self.layers = None if not lay or lay == "all" else {int(x) for x in lay.split(",")}
        self.round, self.seen, self.calls = 0, set(), {}
        if self.on:
            os.makedirs(self.dir, exist_ok=True)

    @staticmethod
    def _host(t):
        if t is None:
            return None
        from sglang_spyre_backend.custom_ops.utils import convert

        return (convert(t, device="cpu") if t.device.type != "cpu" else t).detach().clone()

    def verify(self, backend, p, dev_params, qkvz, ba):
        lid = int(p.layer_id)
        if lid in self.seen:  # a layer seen twice: the next verify round
            if self.calls:
                self.commit(None, None)  # a round without a commit call (should not happen)
            self.round += 1
            self.seen = set()
        self.seen.add(lid)
        step = backend.step
        keep = self.round < self.rounds and (self.layers is None or lid in self.layers)
        rec = None
        if keep:
            root = None
            from sglang_spyre_backend import gdn_tree_delta

            # (fold2: the root is the folded previous commit, not a store entry; loading one would change state)
            if (backend.dev_states is not None and len(step.slots) == 1 and step.slots[0] >= 0
                    and not gdn_tree_delta.runner().has_deferred(lid)):
                conv_pool, ssm_pool = backend._pool_tensors(lid)
                root = tuple(self._host(t) for t in backend.dev_states.load(lid, step.slots[0], conv_pool, ssm_pool))
            rec = dict(round=self.round, layer_id=lid, slots=list(step.slots), parents=step.parents,
                       draft_token_num=step.draft_token_num, qkvz=self._host(qkvz), ba=self._host(ba), root=root,
                       qkvz_dtype=str(qkvz.dtype), qkvz_shape=tuple(qkvz.shape), qkvz_stride=tuple(qkvz.stride()))
        y = backend._verify_device_impl(p, dev_params, qkvz, ba)
        if rec is not None:
            rec["y"] = self._host(y)
            self.calls[lid] = (rec, qkvz)
        return y

    def commit(self, state_indices, steps):
        for lid, (rec, qkvz) in self.calls.items():
            rec["qkvz_at_commit"] = self._host(qkvz)
            rec["qkvz_changed"] = not torch.equal(rec["qkvz_at_commit"], rec["qkvz"])
            rec["steps"] = None if steps is None else [int(x) for x in steps.reshape(-1).tolist()]
            torch.save(rec, os.path.join(self.dir, f"r{rec['round']}_L{lid}.pt"))
        if self.calls:
            changed = sum(1 for r, _ in self.calls.values() if r["qkvz_changed"])
            logger.warning("SPYRE_GDN_DUMP round %d: %d layers dumped, qkvz overwritten before commit in %d",
                           self.round, len(self.calls), changed)
        self.calls = {}


_GDN_DUMP = _GDNDump()


class SpyreGDNAttnBackend(MambaAttnBackendBase):
    """Host-torch GDN linear attention over SGLang's MambaPool."""

    needs_cpu_seq_lens: bool = False
    supports_mis: bool = False
    requires_contiguous_prefill_state: bool = False

    def __init__(self, model_runner):
        super().__init__(model_runner)
        mamba_pool = self.req_to_token_pool.mamba_pool
        if getattr(mamba_pool, "enable_linear_replayssm", False) or getattr(
            mamba_pool, "enable_linear_replayssm_spec", False
        ):
            raise NotImplementedError("Spyre GDN backend does not implement ReplaySSM.")
        self.conv_states_shape = mamba_pool.mamba_cache.conv[0].shape
        self.step: Optional[SpyreGDNStep] = None
        self._params: dict[int, GDNLayerParams] = {}
        # SPYRE_GDN_DEVICE=1: hot states on the card (gdn_device.DeviceGDNStates),
        # created on the first device-resident decode (it learns the device there).
        self.dev_states = None
        self._device_mode = gdn_device.device_mode_enabled()
        if self._device_mode:
            self._hook_pool(mamba_pool)
            allocator = getattr(self.req_to_token_pool, "mamba_allocator", None)
            if allocator is not None:
                self._hook_allocator(allocator)
        _ACTIVE[0] = self

    # -- device-resident states ---------------------------------------------

    def _pool_tensors(self, layer_id: int):
        cache = self.state_layer_cache(layer_id)
        return cache.conv[0], cache.temporal

    def _to_host(self, layer_id: int, slots) -> None:
        """Make the pool slots of ``layer_id`` current before a host read/write."""
        if self.dev_states is not None and self.dev_states.entries:
            self.dev_states.to_host(layer_id, [s for s in slots if s >= 0],
                                    *self._pool_tensors(layer_id))

    def _materialize_deferred(self) -> None:
        """A pending deferred delta commit (SPYRE_GDN_TREE_DELTA_DEFER=1) lands before any slot copy reads a state."""
        if self.dev_states is not None and gdn_delta_deferred():
            from sglang_spyre_backend import gdn_tree_delta

            if gdn_tree_delta.runner().has_deferred():
                gdn_tree_delta.runner().materialize(self.dev_states)

    def _drop_dev(self, layer_id: int, slots) -> None:
        """The host is about to overwrite these pool slots of ``layer_id``: a device entry would shadow it."""
        if self.dev_states is not None and self.dev_states.entries:
            self.dev_states.drop(slots, layer_ids={layer_id})

    def _flush_slots(self, slots) -> None:
        if self.dev_states is None or not self.dev_states.entries:
            return
        slots = {int(s) for s in slots}
        for layer_id in {k[0] for k in self.dev_states.entries if k[1] in slots}:
            self._to_host(layer_id, slots)

    def _hook_pool(self, mamba_pool) -> None:
        """SGLang's own slot ops (radix COW copy, clear on alloc, offload) act on
        the pool: write device entries back first, drop overwritten ones."""

        def as_list(idx):
            return [int(i) for i in (idx.tolist() if torch.is_tensor(idx) else idx)]

        def wrap(name, before):
            orig = getattr(mamba_pool, name, None)
            if orig is None or getattr(orig, "_spyre_gdn_hooked", False):
                return

            def hooked(*args, **kwargs):
                before(*args, **kwargs)
                return orig(*args, **kwargs)

            hooked._spyre_gdn_hooked = True
            setattr(mamba_pool, name, hooked)

        def before_copy(src, dst, *a, **k):
            # radix copy-on-write (a prefix hit seeds the request's slot from the tree node's): where the card
            # holds src's state, dst shares it (entries are immutable, see DeviceGDNStates.alias) and the host
            # copy that follows only touches stale pool rows; elsewhere the pool is current and dst's entry goes
            src, dst = as_list(src), as_list(dst)
            ds = self.dev_states
            if ds is None:
                return
            self._materialize_deferred()
            ds.drop(dst)
            if not cow_on_card():
                self._flush_slots(src)
                return
            for layer_id in sorted({key[0] for key in ds.entries}):
                for s_, d_ in zip(src, dst):
                    ds.alias(layer_id, s_, d_)

        def before_clear(idx, *a, **k):
            if self.dev_states is not None:
                self.dev_states.drop(as_list(idx))

        def before_read(idx, *a, **k):
            self._flush_slots(as_list(idx))

        wrap("copy_from", before_copy)
        wrap("clear_slots", before_clear)
        wrap("get_cpu_copy", before_read)
        wrap("load_cpu_copy", lambda cpu, idx, *a, **k: before_clear(idx))

    def _hook_allocator(self, allocator) -> None:
        """A freed slot's card entries go with it: with the radix cache every finished request, track slot and
        evicted tree node frees slots, and their (conv, hi, lo) entries (~0.8 MB per layer per card) otherwise
        stay resident until the slot is reallocated and cleared. (A pending deferred delta commit is not
        materialized here: its slot is stale, SPYRE_GDN_DROP_STALE_DEFERRED's case.)"""
        if getattr(allocator.free, "_spyre_gdn_hooked", False):
            return
        free, clear = allocator.free, allocator.clear

        def forget(slots):
            ds = self.dev_states
            if ds is None:
                return
            forest = getattr(type(ds), "_spyre_forget_slots", None)
            if forest is not None:  # DFLASH forest: a free must not launch a held commit shadow (dflash_forest)
                forest(ds, slots)
            elif ds.entries:
                ds.drop({key[1] for key in ds.entries} if slots is None else slots)

        def hooked_free(free_index, *args, **kwargs):
            forget([int(i) for i in torch.as_tensor(free_index).reshape(-1).tolist()])
            return free(free_index, *args, **kwargs)

        def hooked_clear(*args, **kwargs):
            forget(None)
            return clear(*args, **kwargs)

        hooked_free._spyre_gdn_hooked = True
        allocator.free, allocator.clear = hooked_free, hooked_clear

    def run_gdn_device(
        self,
        p: GDNLayerParams,
        dev_params: "gdn_device.GDNDeviceParams",
        qkvz: torch.Tensor,
        ba: torch.Tensor,
    ) -> Optional[torch.Tensor]:
        """Card-resident decode / verify of one request, else ``None``.

        Decode: one token in row 0 (further rows: padding). Verify (chain or
        EAGLE tree, batch 1): every draft row is a decode step from its parent's
        card state, kept on the card until :meth:`commit_device_verify`. Other
        batches and extend take the host path, which writes device entries back.
        """
        step = self.step
        if step is None:
            return None
        if step.mode == "extend":
            return self._extend_device(p, dev_params, qkvz, ba) if gdn_device.prefill_device_enabled() else None
        if step.mode == "verify":
            return self._verify_device(p, dev_params, qkvz, ba)
        if step.mode != "decode":
            return None
        # One request, one real token in row 0; any further rows are padding
        # (spyre_gdn_forward's 8-row block or engine buckets): the card graph
        # takes the whole tensors and selects row 0 in-graph (no eager views).
        nreq = len(step.slots)
        if (nreq > 1 and step.num_tokens == nreq and min(step.slots) >= 0 and qkvz.shape[0] >= nreq
                and list(step.starts) == list(range(nreq))):
            # Batch > 1 (iter 03): request i's token in row i, one node-graph step per request on the card.
            if self.dev_states is None:
                self.dev_states = gdn_device.DeviceGDNStates(qkvz.device)
            conv_pool, ssm_pool = self._pool_tensors(p.layer_id)
            y = self.dev_states.decode_batch(
                p.layer_id, dev_params, step.slots, qkvz, ba, conv_pool, ssm_pool
            )
            self._track_decode_device(p.layer_id)
            return y
        if step.num_tokens != 1 or len(step.slots) != 1 or step.slots[0] < 0:
            if not getattr(self, "_logged_dev_fallback", False):
                self._logged_dev_fallback = True
                logger.warning(
                    "Spyre GDN device mode: decode with %d rows / %d requests runs on the host "
                    "(the card path is batch 1 without padding rows)",
                    qkvz.shape[0], len(step.slots),
                )
            return None
        if self.dev_states is None:
            self.dev_states = gdn_device.DeviceGDNStates(qkvz.device)
        conv_pool, ssm_pool = self._pool_tensors(p.layer_id)
        y = self.dev_states.decode(
            p.layer_id, dev_params, step.slots[0], qkvz, ba, conv_pool, ssm_pool
        )
        self._track_decode_device(p.layer_id)
        return y

    def _track_decode_device(self, layer_id: int) -> None:
        """Mamba radix track after a card decode step: the track slot shares the new card state (no copy)."""
        for i, dst, _ in self.step.track or ():
            if not self.dev_states.alias(layer_id, self.step.slots[i], dst):
                raise RuntimeError(f"Spyre GDN radix track: slot {self.step.slots[i]} has no card state after decode")

    def _extend_device(self, p, dev_params, qkvz, ba):
        """SPYRE_GDN_PREFILL_DEVICE=1 (agent-dyn port): a one-request prefill (or chunk) on the card
        (``SPYRE_GDN_PREFILL_FORM`` chunk: DeviceGDNStates.prefill_chunks, node: prefill_chain); any other extend
        batch stays on the host (logged once)."""
        step = self.step
        if (len(step.slots) != 1 or step.slots[0] < 0 or step.lens[0] < 1 or step.starts[0] != 0
                or qkvz.shape[0] < step.lens[0]):
            if not getattr(self, "_logged_dev_extend_fallback", False):
                self._logged_dev_extend_fallback = True
                logger.warning("Spyre GDN device prefill: extend of %d requests / %d rows runs on the host",
                               len(step.slots), qkvz.shape[0])
            return None
        if self.dev_states is None:
            self.dev_states = gdn_device.DeviceGDNStates(qkvz.device)
        conv_pool, ssm_pool = self._pool_tensors(p.layer_id)
        fn = (self.dev_states.prefill_chain if gdn_device.prefill_form() == "node"
              else self.dev_states.prefill_chunks)
        snap = None
        if step.track:  # mamba radix track: (tokens, track slot) of the one request
            (_, dst, n), = step.track
            snap = (n, dst)
        return fn(p.layer_id, dev_params, step.slots[0], qkvz, ba, 0, step.lens[0], step.has_state[0], conv_pool,
                  ssm_pool, snap=snap)

    def _verify_device(self, p, dev_params, qkvz, ba):
        if _GDN_DUMP.on:
            return _GDN_DUMP.verify(self, p, dev_params, qkvz, ba)
        return self._verify_device_impl(p, dev_params, qkvz, ba)

    def _verify_device_impl(self, p, dev_params, qkvz, ba):
        step = self.step
        t = step.draft_token_num
        nreq = len(step.slots)
        if nreq > 1 and min(step.slots) >= 0 and qkvz.shape[0] >= nreq * t:
            # Batch > 1 (iter 03): the B trees as one forest of node graphs (DeviceGDNStates.tree_verify_batch).
            parents = step.parents if step.parents is not None else [list(range(-1, t - 1))] * nreq
            if self.dev_states is None:
                self.dev_states = gdn_device.DeviceGDNStates(qkvz.device)
            conv_pool, ssm_pool = self._pool_tensors(p.layer_id)
            return self.dev_states.tree_verify_batch(
                p.layer_id, dev_params, step.slots, step.starts, qkvz, ba, parents, conv_pool, ssm_pool
            )
        if len(step.slots) != 1 or step.slots[0] < 0 or qkvz.shape[0] < t:
            if not getattr(self, "_logged_dev_verify_fallback", False):
                self._logged_dev_verify_fallback = True
                logger.warning("Spyre GDN device mode: verify of %d requests runs on the host",
                               len(step.slots))
            return None
        parents = step.parents[0] if step.parents is not None else list(range(-1, t - 1))
        if self.dev_states is None:
            self.dev_states = gdn_device.DeviceGDNStates(qkvz.device)
        conv_pool, ssm_pool = self._pool_tensors(p.layer_id)
        # SPYRE_GDN_TREE_LEVELS=1 (gdn_tree_levels): one graph per BFS level (P distinct parent states x c
        # children, the parents passed as whole tensors; no in-graph pick). Same pending/commit contract, so
        # commit_device_verify and DeviceGDNStates.commit are unchanged. Wins over SPYRE_GDN_TREE_FUSED.
        from sglang_spyre_backend import gdn_tree_delta, gdn_tree_levels

        # SPYRE_GDN_TREE_DELTA=1 (gdn_tree_delta): one graph per layer for the whole tree (parent-first rows);
        # SPYRE_GDN_TREE_DELTA_DEFER=1: the zero-launch deferred commit (fold2 by default): the previous round's
        # accepted commit runs inside this verify graph, commit_device_verify only records the accepted row.
        if gdn_tree_delta.delta_enabled() and len(parents) > 1:
            if any(int(par) >= i for i, par in enumerate(parents)):
                raise ValueError("SPYRE_GDN_TREE_DELTA needs parent-first verify rows")
            runner = gdn_tree_delta.runner()
            if gdn_delta_deferred():
                return runner.tree_verify_deferred(
                    self.dev_states, p.layer_id, dev_params, [step.slots[0]], qkvz, ba, [parents],
                    conv_pool, ssm_pool
                )
            return runner.tree_verify(
                self.dev_states, p.layer_id, dev_params, step.slots[0], qkvz, ba, parents, conv_pool, ssm_pool
            )
        if gdn_tree_levels.levels_enabled() and len(parents) > 1:
            return gdn_tree_levels.runner().tree_verify(
                self.dev_states, p.layer_id, dev_params, step.slots[0], qkvz, ba, parents,
                conv_pool, ssm_pool
            )
        # SPYRE_GDN_TREE_FUSED=1 (gdn_tree_fused): the whole tree in one graph per layer (or ceil(T/8) chunk
        # launches with SPYRE_GDN_TREE_FUSED_MODE=chunk). Same pending/commit contract, so
        # commit_device_verify and DeviceGDNStates.commit are unchanged. T == 1 stays a single node graph.
        from sglang_spyre_backend import gdn_tree_fused

        mode = gdn_tree_fused.fused_mode()
        if mode is not None and len(parents) > 1:
            return gdn_tree_fused.runner(mode).tree_verify(
                self.dev_states, p.layer_id, dev_params, step.slots[0], qkvz, ba, parents,
                conv_pool, ssm_pool
            )
        return self.dev_states.tree_verify(
            p.layer_id, dev_params, step.slots[0], qkvz, ba, parents, conv_pool, ssm_pool
        )

    def commit_device_verify(self, state_indices, steps, src_indices=None, track_indices=None,
                             track_steps=None) -> bool:
        """SGLang's post-verify commit when the verify ran on the card: the accepted
        node's card state becomes the slot's committed state. False: nothing pending.

        ``track_indices`` / ``track_steps`` (SGLang's ``mamba_track_indices`` / ``mamba_steps_to_track``, mamba
        radix tracking): request ``i``'s node ``track_steps[i]`` (``>= 0``: the verify crossed a track boundary)
        also becomes ``track_indices[i]``'s card state -- an alias for the node path, one more commit-graph
        launch for the delta form (the same graph and depth bucket as the accepted row's commit)."""
        ds = self.dev_states
        if _GDN_DUMP.on:
            _GDN_DUMP.commit(state_indices, steps)
        if ds is None or not ds.pending:
            return False
        slots = [int(x) for x in state_indices.reshape(-1).tolist()]
        steps = [int(x) for x in steps.reshape(-1).tolist()]
        tslots = tsteps = None
        if track_indices is not None and track_steps is not None:
            tslots = [int(x) for x in track_indices.reshape(-1).tolist()][: len(steps)]
            tsteps = [int(x) for x in track_steps.reshape(-1).tolist()][: len(steps)]
            if not any(t >= 0 and d >= 0 for t, d in zip(tsteps, tslots)):
                tslots = tsteps = None
        if tslots is not None and gdn_delta_deferred():
            raise NotImplementedError(
                "Spyre GDN radix track with the deferred delta commit (SPYRE_GDN_TREE_DELTA_DEFER=1): use FOLD=0"
            )
        if tslots is not None and os.environ.get("SPYRE_STF_RESIDENT", "0") == "1":
            # STF-R commits read the accepted path's selectors from the card and ignore the host step
            raise NotImplementedError("Spyre GDN radix track with SPYRE_STF_RESIDENT=1")
        if gdn_delta_deferred():
            from sglang_spyre_backend import gdn_tree_delta

            pend = next(iter(ds.pending.values()))
            dp = pend.states if isinstance(pend, gdn_device.BatchPending) else pend[1]
            if isinstance(dp, gdn_tree_delta.DeltaPending) and isinstance(pend, gdn_device.BatchPending):
                # B > 1 forest (dflash_forest): map slots to forest requests; a live request without an accepted
                # row cannot defer (the fold commits every request): commit now through commit_batch instead
                src = None if src_indices is None else [int(x) for x in src_indices.reshape(-1).tolist()]
                if gdn_tree_delta.runner().accept_batch(ds, slots, steps, src):
                    return True
            elif isinstance(dp, gdn_tree_delta.DeltaPending):
                # no launch: the accepted row's commit folds into the next verify graph of each layer
                gdn_tree_delta.runner().accept(ds, slots[: dp.plan.nreq], steps[: dp.plan.nreq])
                return True
        if any(isinstance(v, gdn_device.BatchPending) for v in ds.pending.values()):
            src = None if src_indices is None else [int(x) for x in src_indices.reshape(-1).tolist()]
            ds.commit_batch(slots, steps, src, tslots, tsteps)
            return True
        if src_indices is not None and [int(x) for x in src_indices.reshape(-1).tolist()][:1] != [0]:
            raise NotImplementedError("Spyre GDN device verify: commit from batch row != 0")
        if len(slots) < 1 or len(steps) < 1:
            ds.pending.clear()
            return True
        from sglang_spyre_backend import gdn_tree_delta

        if tslots is not None:
            # the multi-layer commit has no radix track: the per-layer commit writes the track slot
            ds.commit(slots[0], steps[0], tslots[0], tsteps[0])
        elif not gdn_tree_delta.commit_bs1_layers(ds, slots[0], steps[0]):  # SPYRE_GDN_DELTA_COMMIT_LAYERS > 1
            ds.commit(slots[0], steps[0])
        return True

    # -- metadata ----------------------------------------------------------

    def init_forward_metadata(self, forward_batch):
        super().init_forward_metadata(forward_batch)
        if getattr(forward_batch, "multi_item_delimiter_indices", None) is not None:
            raise NotImplementedError("Spyre GDN backend: multi-item scoring is not supported.")
        self.step = self._build_step(forward_batch)
        if self.forward_metadata.has_mamba_track_mask:
            self.step.track = self._build_track(forward_batch, self.step)
        if self.dev_states is not None and self.step.mode != "verify" and gdn_delta_deferred():
            from sglang_spyre_backend import gdn_tree_delta

            if gdn_tree_delta.runner().has_deferred():  # a deferred commit must land before any other read
                from sglang_spyre_backend import oor_timers as _oor

                _t = _oor.now() if _oor.ON else 0.0
                if not self._drop_stale_deferred(gdn_tree_delta.runner()):
                    gdn_tree_delta.runner().materialize(self.dev_states)
                if _oor.ON:
                    _oor.add("mat", 1e3 * (_oor.now() - _t), "mat_n")
        if self.dev_states is not None and self.step.mode == "verify":
            self.dev_states.pending.clear()  # a new verify supersedes an uncommitted one
        _ACTIVE[0] = self

    def _drop_stale_deferred(self, runner) -> bool:
        """``SPYRE_GDN_DROP_STALE_DEFERRED=1`` (speed_pusher, default off): at an UNSEEDED prefill of the very slots
        whose deferred fold commits are pending (bs1: the previous request's last round, same slot), those commits
        can never be read (the prefill overwrites the state from zeros), so drop them instead of running one commit
        graph per layer. Anything else (a seeded continuation, another live slot) materializes as before."""
        import os

        step = self.step
        if os.environ.get("SPYRE_GDN_DROP_STALE_DEFERRED", "0") != "1" or step is None or step.mode != "extend":
            return False
        fresh = {int(s) for s, seeded in zip(step.slots, step.has_state) if s >= 0 and not seeded}
        pend = {int(s) for dp, _ in runner._deferred.values() for s in dp.slots}
        if not pend or not pend <= fresh:
            return False
        runner._deferred.clear()
        self.dev_states.drop(sorted(pend))
        return True

    def _build_track(self, forward_batch, step: SpyreGDNStep) -> Optional[list]:
        """The radix track plan of this forward (SGLang's extra_buffer strategy).

        Same contract as SGLang's GDN backend (``_init_track_conv_indices`` / ``_init_track_ssm_indices``,
        ``_track_mamba_state_decode``): an extend request whose row is in the prefill track mask leaves its state
        after ``forward_batch.mamba_track_aligned_lens()`` tokens of this extend (SGLang's sole home of that
        offset, on the ``mamba_cache_chunk_size`` grid) in ``mamba_track_indices[row]``; a decode row in
        ``mamba_track_mask`` leaves its post-step state there. Verify: the track runs in the post-verify commit
        (``mamba_steps_to_track``), not in the forward. Idle: nothing.
        """
        if step.mode not in ("extend", "decode"):
            return None
        dst = getattr(self.forward_metadata, "mamba_track_indices", None)
        if dst is None:
            dst = forward_batch.mamba_track_indices
        if dst is None:
            return None
        bs = len(step.slots)
        dst = [int(x) for x in dst.to("cpu").tolist()[:bs]]
        out = []
        if step.mode == "decode":
            mask = [bool(x) for x in forward_batch.mamba_track_mask.to("cpu").tolist()[:bs]]
            for i in range(bs):
                if mask[i] and step.slots[i] >= 0 and dst[i] >= 0:
                    out.append((i, dst[i], 1))
            return out or None
        mask = getattr(forward_batch, "mamba_prefill_track_mask_cpu", None)
        if mask is None:
            mask = forward_batch.mamba_track_mask.to("cpu").tolist()
        mask = [bool(x) for x in list(mask)[:bs]]
        if not any(mask):
            return None
        aligned = [int(x) for x in forward_batch.mamba_track_aligned_lens().to("cpu").tolist()[:bs]]
        for i in range(bs):
            if not mask[i] or step.slots[i] < 0 or dst[i] < 0:
                continue
            if not 0 < aligned[i] <= step.lens[i]:
                raise ValueError(
                    f"Spyre GDN radix track: request {i} tracks {aligned[i]} tokens of a {step.lens[i]}-token extend"
                )
            out.append((i, dst[i], aligned[i]))
        return out or None

    def init_forward_metadata_out_graph(self, forward_batch, in_capture: bool = False):
        # No graph capture on Spyre: same as the eager path.
        self.init_forward_metadata(forward_batch)

    def _build_step(self, forward_batch) -> SpyreGDNStep:
        mode = getattr(forward_batch, "logical_forward_mode", None) or forward_batch.forward_mode
        bs = int(forward_batch.batch_size)
        if mode.is_idle():
            return SpyreGDNStep("idle", [], [], [], [], 0)
        slots = [int(s) for s in self.forward_metadata.mamba_cache_indices.to("cpu").tolist()[:bs]]
        if forward_batch.forward_mode.is_target_verify():
            spec = forward_batch.spec_info
            if getattr(spec, "ragged_verify_layout", None) is not None:
                raise NotImplementedError("Spyre GDN backend: ragged verify is not supported.")
            t = int(spec.draft_token_num)
            parents = None
            next_token = self.forward_metadata.retrieve_next_token
            explicit = getattr(spec, "spyre_tree_parents", None)  # DFLASH tree verify (dflash_worker): per request
            if explicit is not None:
                parents = [list(map(int, p))[:t] for p in explicit[:bs]]
            elif self.topk > 1 and next_token is not None:
                nt = next_token.to("cpu").tolist()
                ns = self.forward_metadata.retrieve_next_sibling.to("cpu").tolist()
                parents = [tree_parents(nt[i][:t], ns[i][:t]) for i in range(bs)]
            return SpyreGDNStep(
                "verify", slots, [i * t for i in range(bs)], [t] * bs, [True] * bs, bs * t, t,
                parents,
            )
        if mode.is_decode():
            return SpyreGDNStep("decode", slots, list(range(bs)), [1] * bs, [True] * bs, bs)
        if not mode.is_extend(include_draft_extend_v2=True):
            raise ValueError(f"Spyre GDN backend: unsupported forward mode {mode}")
        lens = forward_batch.extend_seq_lens_cpu
        if lens is None:
            lens = forward_batch.extend_seq_lens.to("cpu").tolist()
        prefix = forward_batch.extend_prefix_lens_cpu
        if prefix is None:
            prefix = forward_batch.extend_prefix_lens.to("cpu").tolist()
        lens = [int(x) for x in list(lens)[:bs]]
        starts, acc = [], 0
        for n in lens:
            starts.append(acc)
            acc += n
        return SpyreGDNStep(
            "extend", slots, starts, lens, [int(p) > 0 for p in list(prefix)[:bs]], acc
        )

    # -- core --------------------------------------------------------------

    def params_for(self, layer) -> GDNLayerParams:
        """Host params of a ``RadixLinearAttention`` (generic SGLang path)."""
        p = self._params.get(layer.layer_id)
        if p is None:
            p = GDNLayerParams.from_radix_linear_attention(layer)
            self._params[layer.layer_id] = p
        return p

    def run_gdn(
        self,
        p: GDNLayerParams,
        mixed_qkv: torch.Tensor,
        b: torch.Tensor,
        a: torch.Tensor,
    ) -> torch.Tensor:
        """Core output ``[N, HV, Dv]`` fp32 for ``N`` (possibly padded) token rows.

        ``mixed_qkv`` ``[N, C]``, ``b``/``a`` ``[N, HV]`` on the host. Updates the
        layer's pool states in place (extend/decode) or its verify scratch.
        """
        step = self.step
        assert step is not None, "init_forward_metadata must run before the GDN layers"
        n_rows = mixed_qkv.shape[0]
        hv, dv = p.num_v_heads, p.head_v_dim
        core = torch.zeros(n_rows, hv, dv, dtype=torch.float32)
        if step.mode == "idle" or n_rows == 0:
            return core
        if n_rows < step.num_tokens:
            raise ValueError(f"GDN got {n_rows} token rows for a {step.num_tokens}-token batch")
        x = mixed_qkv.float()
        b = b.float()
        a = a.float()
        cache = self.state_layer_cache(p.layer_id)
        conv_pool = cache.conv[0]  # [S+1, C, K-1]
        ssm_pool = cache.temporal  # [S+1, HV, Dv, Dk]
        self._to_host(p.layer_id, step.slots)

        if step.mode in ("decode", "verify"):
            rows = [i for i, s in enumerate(step.slots) if s >= 0]
            if not rows:
                return core
            t = step.lens[0]
            slot_idx = torch.tensor([step.slots[i] for i in rows], dtype=torch.long)
            tok = torch.tensor(
                [step.starts[i] + j for i in rows for j in range(t)], dtype=torch.long
            )
            bsz = len(rows)
            xs = x.index_select(0, tok).view(bsz, t, -1)
            bs_ = b.index_select(0, tok).view(bsz, t, -1)
            as_ = a.index_select(0, tok).view(bsz, t, -1)
            conv_state = conv_pool.index_select(0, slot_idx).float()
            ssm_state = ssm_pool.index_select(0, slot_idx).float()
            verify = step.mode == "verify"
            if verify and step.parents is not None:
                out, inter_conv, inter_ssm = self._tree_verify(
                    p, xs, bs_, as_, conv_state, ssm_state, [step.parents[i] for i in rows]
                )
            else:
                out, new_conv, new_ssm, inter_conv, inter_ssm = gdn_core_from_mixed(
                    xs, bs_, as_, conv_state, ssm_state, p,
                    return_intermediate_states=verify, recurrence="loop",
                )
            core.index_copy_(0, tok, out.reshape(bsz * t, hv, dv))
            if verify:
                inter_ssm_pool = cache.intermediate_ssm  # [S+1, D, HV, Dv, Dk]
                inter_conv_pool = cache.intermediate_conv_window[0]  # [S+1, D, C, K-1]
                if inter_ssm_pool is None:
                    raise RuntimeError("target verify needs the pool's intermediate_ssm scratch")
                if t > inter_ssm_pool.shape[1]:
                    raise ValueError(
                        f"{t} draft tokens exceed the pool's {inter_ssm_pool.shape[1]} verify steps"
                    )
                if step.parents is not None and inter_conv_pool.stride(1) < inter_conv_pool[0, 0].numel():
                    # MambaPool dedups the conv scratch into overlapping chain
                    # windows unless it was built for a tree (topk > 1).
                    raise RuntimeError("tree verify needs the dense intermediate_conv_window layout")
                row_idx = torch.tensor(rows, dtype=torch.long)
                # Rows of the scratch are batch rows (SGLang's verify indices).
                inter_ssm_pool[row_idx, :t] = inter_ssm.to(inter_ssm_pool.dtype)
                inter_conv_pool[row_idx, :t] = inter_conv.to(inter_conv_pool.dtype)
            else:
                conv_pool.index_copy_(0, slot_idx, new_conv.to(conv_pool.dtype))
                ssm_pool.index_copy_(0, slot_idx, new_ssm.to(ssm_pool.dtype))
                if step.track:
                    # radix track (SGLang's track_mamba_states_if_needed): the step's state, also in the track slot
                    self._drop_dev(p.layer_id, [d for _, d, _ in step.track])
                    for i, dst, _ in step.track:
                        conv_pool[dst] = conv_pool[step.slots[i]]
                        ssm_pool[dst] = ssm_pool[step.slots[i]]
            return core

        # extend: ragged, one request at a time
        track = {i: (dst, n) for i, dst, n in (step.track or [])}
        if track:
            self._drop_dev(p.layer_id, [d for d, _ in track.values()])
        for i, (slot, start, length, seeded) in enumerate(zip(step.slots, step.starts, step.lens, step.has_state)):
            if slot < 0 or length == 0:
                continue
            sl = slice(start, start + length)
            if seeded:
                conv_state = conv_pool[slot : slot + 1].float()
                ssm_state = ssm_pool[slot : slot + 1].float()
            else:
                conv_state = torch.zeros((1, *conv_pool.shape[1:]), dtype=torch.float32)
                ssm_state = torch.zeros((1, *ssm_pool.shape[1:]), dtype=torch.float32)
            res = gdn_core_from_mixed(
                x[sl].unsqueeze(0), b[sl].unsqueeze(0), a[sl].unsqueeze(0),
                conv_state, ssm_state, p, state_at=track[i][1] if i in track else None,
            )
            out, new_conv, new_ssm = res[:3]
            core[sl] = out[0]
            conv_pool[slot] = new_conv[0].to(conv_pool.dtype)
            ssm_pool[slot] = new_ssm[0].to(ssm_pool.dtype)
            if i in track:  # radix track: the state at the tracked boundary
                dst = track[i][0]
                conv_pool[dst] = res[5][0][0].to(conv_pool.dtype)
                ssm_pool[dst] = res[5][1][0].to(ssm_pool.dtype)
        return core

    @staticmethod
    def _tree_verify(p, xs, bs_, as_, conv_state, ssm_state, parents):
        """Tree verify: row ``i`` continues from its parent's state (or the
        committed one). Rows of equal depth across the batch run as one
        one-token step. Returns ``(core [B, T, HV, Dv], inter_conv [B, T, C, K-1],
        inter_ssm [B, T, HV, Dv, Dk])``."""
        bsz, t = xs.shape[:2]
        # state table per request: index 0 = committed, 1 + i = after row i
        conv_tab = conv_state.new_zeros((bsz, t + 1, *conv_state.shape[1:]))
        ssm_tab = ssm_state.new_zeros((bsz, t + 1, *ssm_state.shape[1:]))
        conv_tab[:, 0] = conv_state
        ssm_tab[:, 0] = ssm_state
        core = xs.new_zeros((bsz, t, p.num_v_heads, p.head_v_dim))
        depth = []
        for par in parents:
            d = []
            for i in range(t):
                n, j = 0, par[i]
                while j >= 0 and n <= t:
                    n, j = n + 1, par[j]
                if n > t:
                    raise ValueError(f"cyclic verify tree: parents {par}")
                d.append(n)
            depth.append(d)
        for level in range(max(max(d) for d in depth) + 1):
            pairs = [(r, i) for r in range(bsz) for i in range(t) if depth[r][i] == level]
            if not pairs:
                continue
            r_idx = torch.tensor([r for r, _ in pairs], dtype=torch.long)
            i_idx = torch.tensor([i for _, i in pairs], dtype=torch.long)
            src = torch.tensor([parents[r][i] + 1 for r, i in pairs], dtype=torch.long)
            out, nc, ns, _, _ = gdn_core_from_mixed(
                xs[r_idx, i_idx].unsqueeze(1), bs_[r_idx, i_idx].unsqueeze(1),
                as_[r_idx, i_idx].unsqueeze(1), conv_tab[r_idx, src], ssm_tab[r_idx, src], p,
                recurrence="loop",
            )
            core[r_idx, i_idx] = out[:, 0]
            conv_tab[r_idx, i_idx + 1] = nc
            ssm_tab[r_idx, i_idx + 1] = ns
        return core, conv_tab[:, 1:], ssm_tab[:, 1:]

    # -- SGLang backend API (RadixLinearAttention path) ---------------------

    def _forward(self, layer, mixed_qkv, a, b):
        if isinstance(mixed_qkv, tuple):
            raise NotImplementedError("Spyre GDN backend takes unpacked mixed_qkv")
        device, dtype = mixed_qkv.device, mixed_qkv.dtype
        core = self.run_gdn(
            self.params_for(layer), mixed_qkv.to("cpu"), b.to("cpu"), a.to("cpu")
        )
        return core.to(device=device, dtype=dtype)

    def forward_decode(self, layer, forward_batch, mixed_qkv, a, b, **kwargs):
        return self._forward(layer, mixed_qkv, a, b)

    def forward_extend(self, layer, forward_batch, mixed_qkv, a, b, **kwargs):
        return self._forward(layer, mixed_qkv, a, b)


def _install_unpinned_track_mask() -> None:
    """``ScheduleBatch.prepare_for_decode`` stages the radix track mask with ``pin_memory()``: under torch_spyre
    that starts the runtime on card 0 whatever the process's own card (a card-free test tried /dev/vfio/123 held
    by another job, 2026-12-15). The platform has no pinned memory (``is_pin_memory_available() -> False``), so
    the call runs with ``Tensor.pin_memory`` as the identity on host tensors."""
    from sglang.srt.managers.schedule_batch import ScheduleBatch

    original = ScheduleBatch.prepare_for_decode
    if getattr(original, "_spyre_unpinned", False):
        return

    def _no_pin(t, *a, **k):
        return t

    def prepare_for_decode(self, *args, **kwargs):
        pin = torch.Tensor.pin_memory
        torch.Tensor.pin_memory = _no_pin
        try:
            return original(self, *args, **kwargs)
        finally:
            torch.Tensor.pin_memory = pin

    prepare_for_decode._spyre_unpinned = True
    prepare_for_decode._spyre_original = original
    ScheduleBatch.prepare_for_decode = prepare_for_decode


def cow_on_card() -> bool:
    """``SPYRE_GDN_COW_ON_CARD`` (default 1): a radix copy-on-write of a slot whose state is on the card shares the
    card entry (no transfer); ``0``: write it back to the pool first and copy on the host (the pre-radix hook)."""
    return os.environ.get("SPYRE_GDN_COW_ON_CARD", "1") != "0"


def gdn_delta_deferred() -> bool:
    """``SPYRE_GDN_TREE_DELTA=1`` + ``SPYRE_GDN_TREE_DELTA_DEFER=1``: the delta form's zero-launch deferred commit."""
    import os

    from sglang_spyre_backend import gdn_tree_delta

    return gdn_tree_delta.delta_enabled() and os.environ.get("SPYRE_GDN_TREE_DELTA_DEFER", "0") == "1"


def active_backend() -> SpyreGDNAttnBackend:
    """The Spyre GDN backend of the running forward."""
    try:
        from sglang.srt.model_executor.forward_context import (
            get_attn_backend,
            has_forward_context,
        )

        if has_forward_context():
            backend = get_attn_backend()
            backend = getattr(backend, "linear_attn_backend", backend)
            if isinstance(backend, SpyreGDNAttnBackend):
                return backend
    except ImportError:
        pass
    backend = _ACTIVE[0]
    if backend is None:
        raise RuntimeError("no Spyre GDN backend is active")
    return backend


# ---------------------------------------------------------------------------
# post-verify commit
# ---------------------------------------------------------------------------


def _scatter_steps(dst, src, dst_indices, steps, src_indices) -> None:
    """``dst[:, dst_i] = src[:, src_i, step_i]`` for valid rows (all layers).

    SGLang's own host fallback for the PLE side states,
    ``HybridLinearAttnBackend._scatter_speculative_state_with_mask``
    (``hybrid_linear_attn_backend.py`` ~L1619-1658), applied to the mamba states.
    """
    if dst is None or src is None or steps is None or steps.numel() == 0:
        return
    dev = dst.device
    dst_i = dst_indices.to(dev, torch.long)
    steps = steps.to(dev, torch.long)
    src_i = (
        torch.arange(steps.shape[0], device=dev, dtype=torch.long)
        if src_indices is None
        else src_indices.to(dev, torch.long)
    )
    n = min(dst_i.shape[0], steps.shape[0], src_i.shape[0])
    dst_i, steps, src_i = dst_i[:n], steps[:n], src_i[:n]
    valid = (steps >= 0) & (steps < src.shape[2]) & (dst_i >= 0) & (dst_i < dst.shape[1])
    valid &= (src_i >= 0) & (src_i < src.shape[1])
    keep = valid.nonzero(as_tuple=True)[0]
    if keep.numel() == 0:
        return
    dst[:, dst_i[keep]] = src[:, src_i[keep], steps[keep]].to(dst.dtype)


def scatter_mamba_states_after_mtp_verify_torch(
    mamba_caches,
    state_indices_tensor: torch.Tensor,
    last_correct_step_indices: torch.Tensor,
    mamba_track_indices: Optional[torch.Tensor],
    mamba_steps_to_track: Optional[torch.Tensor],
    src_indices_raw: Optional[torch.Tensor] = None,
    skip_ssm: bool = False,
) -> None:
    """Torch-index form of SGLang's Triton ``scatter_mamba_states_after_mtp_verify``.

    For every request ``i``: ``temporal[:, slot_i] = intermediate_ssm[:, i, step_i]``
    and each ``conv[:, slot_i] = intermediate_conv_window[:, i, step_i]`` (all
    mamba layers at once), plus the same for the radix track slots when given.
    ``skip_ssm`` (SGLang 1.0.1) leaves the SSM state to the caller, as upstream does
    for the lossless GDN tuple verify; only the conv windows are scattered then.
    """
    pairs = [] if skip_ssm else [(mamba_caches.temporal, mamba_caches.intermediate_ssm)]
    pairs += list(zip(mamba_caches.conv, mamba_caches.intermediate_conv_window))
    for dst, src in pairs:
        if dst.numel() == 0:
            continue
        _scatter_steps(dst, src, state_indices_tensor, last_correct_step_indices, src_indices_raw)
        if mamba_track_indices is not None:
            assert mamba_steps_to_track is not None
            _scatter_steps(dst, src, mamba_track_indices, mamba_steps_to_track, src_indices_raw)


# ---------------------------------------------------------------------------
# install
# ---------------------------------------------------------------------------

_INSTALLED = False


def install() -> None:
    """Swap SGLang's GDN backend class and its Triton verify-commit scatter."""
    global _INSTALLED
    if _INSTALLED:
        return
    from sglang.srt.layers.attention import hybrid_linear_attn_backend as hybrid_mod
    from sglang.srt.layers.attention.linear import gdn_backend as gdn_mod

    # attention_registry.attn_backend_wrapper does
    # `from ...linear.gdn_backend import GDNAttnBackend` inside the function, so
    # the module attribute is what it builds.
    if gdn_mod.GDNAttnBackend is not SpyreGDNAttnBackend:
        gdn_mod._sglang_GDNAttnBackend = gdn_mod.GDNAttnBackend
        gdn_mod.GDNAttnBackend = SpyreGDNAttnBackend

    original = hybrid_mod.scatter_mamba_states_after_mtp_verify

    def scatter(mamba_caches, state_indices_tensor, *args, **kwargs):
        # Verify ran on the card (SPYRE_GDN_DEVICE=1): commit there, no host scratch.
        backend = _ACTIVE[0]
        if backend is not None and getattr(backend, "dev_states", None) is not None:
            steps = args[0] if args else kwargs["last_correct_step_indices"]
            track = args[1] if len(args) > 1 else kwargs.get("mamba_track_indices")
            src = kwargs.get("src_indices_raw", args[3] if len(args) > 3 else None)
            track_steps = args[2] if len(args) > 2 else kwargs.get("mamba_steps_to_track")
            if backend.dev_states.pending:
                backend.commit_device_verify(state_indices_tensor, steps, src, track, track_steps)
                return None
            if track is not None:  # host verify: the scatter below writes the track slots on the host
                backend.dev_states.drop([int(x) for x in track.reshape(-1).tolist() if int(x) >= 0])
        if mamba_caches.temporal.is_cuda:
            return original(mamba_caches, state_indices_tensor, *args, **kwargs)
        return scatter_mamba_states_after_mtp_verify_torch(
            mamba_caches, state_indices_tensor, *args, **kwargs
        )

    scatter._spyre_original = original
    hybrid_mod.scatter_mamba_states_after_mtp_verify = scatter
    _install_unpinned_track_mask()
    _INSTALLED = True
    logger.info("Spyre: GDN linear attention runs on the host (SpyreGDNAttnBackend).")


__all__ = [
    "GDNLayerParams",
    "SpyreGDNAttnBackend",
    "SpyreGDNStep",
    "active_backend",
    "gdn_core_from_mixed",
    "install",
    "scatter_mamba_states_after_mtp_verify_torch",
]
