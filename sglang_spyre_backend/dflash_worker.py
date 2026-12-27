"""``--speculative-algorithm DFLASH`` on Spyre: sglang's ``DFlashWorkerV2`` with the Spyre DFlash2 drafter.

Opt-in: ``SPYRE_DFLASH=1`` (``platform.supports_speculative_algorithm("DFLASH")`` and ``install()``). First path:
batch size 1, greedy, non-overlap scheduler, block 8 (the checkpoint's), the drafter replicated on every TP rank.

Port, don't reinvent: the worker IS sglang eagle.9's ``DFlashWorkerV2`` (``speculative/dflash_worker_v2.py``), its
``forward_batch_generation`` unchanged. That keeps sglang's own target side: prefill with the DFlash tap capture
(``Qwen3_5ForCausalLM.set_dflash_layers_to_capture``: residual stream entering layers 6/20/34/48/62 = after target
layers 5/19/33/47/61, which ``qwen3_5.spyre_text_model_forward`` already captures), the block-8 chain verify
(``DFlashVerifyInput.prepare_for_verify`` -> TARGET_VERIFY with ``topk = 1``: the Spyre attention backend's causal
verify and ``gdn_backend``'s card GDN node path with single-child parents), greedy accept
(``compute_dflash_correct_drafts_and_bonus`` torch branch, ``_commit_accept``) and the GDN commit
(``_update_target_mamba_state_after_verify`` -> ``update_mamba_state_after_mtp_verify`` ->
``gdn_backend.commit_device_verify``). Only the draft side is replaced:

* no sglang draft model runner / draft KV pool: ``draft_model_runner`` is :class:`_DraftRunner`, whose ``forward``
  runs :class:`~sglang_spyre_backend.dflash_spyre.SpyreDFlash2Drafter` on the block embeddings the worker already
  looked up (target embedding of [bonus, mask * 7]) and leaves the 7 tokens in ``_draft_sampler.out`` (the
  worker's captured-graph path: ``draft_out.can_run_graph``);
* ``_append_target_hidden_to_draft_kv_by_loc`` (prefill: the prompt's taps; verify: the committed rows' taps)
  feeds the drafter's own per-layer caches instead of sglang's draft KV pool: prompt rows through the append
  graphs at once, verify rows kept on the host and written inside the next draft's layer graphs (no extra launch).

Head memory: the selector's exact rescore reads the target's own ``lm_head.weight`` rows. On the card that weight
(the fp16 source DeviceLMHead no longer reads; its logits use ``padded_weight_t``) is re-placed ONCE rows outermost
in place of the old copy (``place_eagle4_draft_head``'s pattern): no second resident copy. An fp8 head (empty
source weight) is refused.
"""

from __future__ import annotations

import json
import logging
import os
import time
from types import SimpleNamespace
from typing import Optional

import torch

logger = logging.getLogger(__name__)

ENV = "SPYRE_DFLASH"



def _tree_steps_to_track(batch, prefix_lens, path, device):
    """SGLang's ``mamba_steps_to_track`` for a bs-1 tree verify (``DFlashWorkerV2._update_target_mamba_state_after_verify``
    on the chain, here along the accepted tree ``path``): when the committed tokens cross a ``mamba_track_grid``
    boundary, the tree row whose state covers exactly the tokens up to that boundary, else -1. None: radix off."""
    if batch.mamba_track_indices is None:
        return None
    from sglang.srt.runtime_context import mamba_track_grid

    interval = mamba_track_grid(batch.tree_cache.page_size)
    pre = int(prefix_lens.reshape(-1)[0])
    post = pre + len(path)
    step = -1
    if pre // interval != post // interval:
        ith = post // interval * interval - pre - 1
        if 0 <= ith < len(path):
            step = int(path[ith])
    return torch.tensor([step], dtype=torch.int64, device=device)

def enabled() -> bool:
    # On by default: sglang's own DFlash draft runner has no Spyre form, so DFLASH on Spyre is this worker.
    return os.environ.get(ENV, "1") == "1"


def install() -> None:
    """Route ``SpeculativeAlgorithm.DFLASH`` to :class:`SpyreDFlashWorker` (idempotent; only with SPYRE_DFLASH=1)."""
    if not enabled():
        return
    from sglang.srt.speculative.spec_info import SpeculativeAlgorithm


    if getattr(SpeculativeAlgorithm.create_worker, "_spyre_dflash", False):
        return
    original = SpeculativeAlgorithm.create_worker

    def create_worker(self, server_args):
        if self.is_dflash():
            return spyre_dflash_worker_cls()
        return original(self, server_args)

    create_worker._spyre_dflash = True
    SpeculativeAlgorithm.create_worker = create_worker
    logger.info("Spyre DFLASH: SpeculativeAlgorithm.DFLASH -> SpyreDFlashWorker")


def _resolve_snapshot(path: str) -> str:
    if os.path.isdir(path):
        return path
    from huggingface_hub import snapshot_download

    return snapshot_download(path, local_files_only=True)


class _Sampler:
    """The worker's in-graph draft sampler slot: ``out`` holds the drafted tokens; greedy only."""

    def __init__(self, device):
        self.out = torch.empty(0, dtype=torch.int64, device=device)

    def prepare_step(self, *, bs: int, sampling_info) -> None:  # SGLang 1.0.1 (0.5.x: stage_sampling_params)
        pass


class _DraftRunner:
    """``draft_model_runner`` stand-in: the target's KV ids (``RunnerIds``), and ``forward`` = one DFlash2 proposal."""

    def __init__(self, worker):
        self.worker = worker
        self.attn_backend = None

    @property
    def runner_ids(self):  # SGLang 1.0.1 (0.5.x: kv_index_translator); built after the memory pools
        return self.worker.target_worker.model_runner.runner_ids

    def forward(self, forward_batch):
        w = self.worker
        bs, B = int(forward_batch.batch_size), int(w.block_size)
        if bs != 1:
            raise NotImplementedError("Spyre DFLASH (first path): batch size 1 only")
        ids = forward_batch.input_ids.reshape(bs, B).to("cpu")
        prefix = int(forward_batch.positions.reshape(bs, B)[0, 0].to("cpu"))
        tokens = w._propose(int(ids[0, 0]), prefix, forward_batch.input_embeds)
        w._last_block = [int(ids[0, 0])] + [int(t) for t in tokens.reshape(-1).tolist()]  # SPYRE_DFLASH_ID_LOG
        w._draft_sampler.out = tokens.reshape(-1).to(torch.int64).to(w.device)
        return SimpleNamespace(logits_output=None, can_run_graph=True)


class TapStore:
    """Host store of the DFlash target taps (the drafter's context-row input, ``[taps * H]`` per token), keyed by
    the target's KV slot (``req_to_token`` ids): what a radix prefix hit needs to rebuild the drafter's context.

    The Spyre drafter keeps a dense per-request context cache (``SpyreDFlash2Drafter``), not a paged draft KV pool
    in the target's slot space as upstream's ``DFlashWorkerV2`` (whose aliased pool makes radix hits reuse the
    draft KV directly). A context row is a function of the token's taps and position only (fc, hidden_norm, K/V
    projections, k_norm, RoPE at that position), so the taps of the slots a hit reuses reproduce the rows the
    inserting request wrote. Each slot carries the position it was written at; a read of a slot written at a
    different position (or never) raises instead of drafting from a wrong context."""

    def __init__(self):
        self.rows: Optional[torch.Tensor] = None  # [slots, taps * H], the taps' own dtype
        self.pos: Optional[torch.Tensor] = None  # [slots] int64, -1 = not written

    def _grow(self, need: int, width: int, dtype) -> None:
        have = 0 if self.rows is None else int(self.rows.shape[0])
        if self.rows is not None and (int(self.rows.shape[1]) != width or self.rows.dtype != dtype):
            raise RuntimeError(f"Spyre DFLASH tap store: rows of width {width} {dtype}, store holds "
                               f"{tuple(self.rows.shape)} {self.rows.dtype}")
        if need <= have:
            return
        size = max(need, 2 * have, 1024)
        rows = torch.zeros(size, width, dtype=dtype)
        pos = torch.full((size,), -1, dtype=torch.int64)
        if have:
            rows[:have] = self.rows
            pos[:have] = self.pos
        self.rows, self.pos = rows, pos

    def put(self, slots: torch.Tensor, rows: torch.Tensor, start: int) -> None:
        if rows.shape[0] != slots.shape[0]:
            raise RuntimeError(f"Spyre DFLASH tap store: {rows.shape[0]} rows for {slots.shape[0]} slots")
        if not slots.numel():
            return
        self._grow(int(slots.max()) + 1, int(rows.shape[-1]), rows.dtype)
        self.rows[slots] = rows.reshape(slots.shape[0], -1)
        self.pos[slots] = torch.arange(start, start + int(slots.shape[0]), dtype=torch.int64)

    def get(self, slots: torch.Tensor, start: int) -> torch.Tensor:
        want = torch.arange(start, start + int(slots.shape[0]), dtype=torch.int64)
        if self.rows is None or int(slots.max()) >= int(self.rows.shape[0]) or not bool((self.pos[slots] == want).all()):
            bad = -1 if self.rows is None else int(((self.pos[slots.clamp(max=self.pos.shape[0] - 1)] != want)).sum())
            raise RuntimeError(f"Spyre DFLASH tap store: a radix hit of {slots.shape[0]} tokens reads {bad} slots "
                               "without this request's taps (written at another position or never)")
        return self.rows[slots]


def _tree_verify_rows(tokens, parents, positions, custom_mask):
    """SGLang 1.0.1 ``VerifyRows`` of a bs-1 tree verify: ``tokens [1, N]``, ``parents[i]`` the parent row of row
    ``i`` (parent-first rows, -1 for the root); the first-child / next-sibling links in row order."""
    from sglang.srt.sampling.verify_rows import VerifyRows

    n = len(parents)
    child = torch.full((1, n), -1, dtype=torch.int64)
    sibling = torch.full((1, n), -1, dtype=torch.int64)
    last = {}
    for i in range(1, n):
        p = int(parents[i])
        if p in last:
            sibling[0, last[p]] = i
        else:
            child[0, p] = i
        last[p] = i
    dev = tokens.device
    return VerifyRows(draft_tokens=tokens.reshape(1, n), positions=positions, next_child=child.to(dev),
                      next_sibling=sibling.to(dev), custom_mask=custom_mask, full_mask=False)


def spyre_dflash_worker_cls():
    from sglang.srt.speculative import dflash_worker_v2 as up
    from sglang.srt.speculative.base_spec_worker import BaseSpecWorker
    from sglang.srt.runtime_context import get_parallel, get_schedule, get_spec

    class SpyreDFlashWorker(up.DFlashWorkerV2):
        """``DFlashWorkerV2`` with the Spyre drafter in place of sglang's draft model runner (module docstring)."""

        def weight_update_runners(self):
            return []

        def __init__(self, server_args, gpu_id, nccl_port, target_worker):
            BaseSpecWorker.__init__(self)
            from sglang_spyre_backend import dflash_spyre as ds
            from sglang_spyre_backend.eagle_harness_port import install_host_spec_ops

            install_host_spec_ops()  # torch forms of the spec-v2 decode prep's Triton helpers (no Triton driver)
            if os.environ.get("SPYRE_EAGLE_ROUND_LOG"):  # the round log's target-verify time
                fwd = target_worker.forward_batch_generation

                def timed(*a, _fwd=fwd, **k):
                    t = time.perf_counter()
                    out = _fwd(*a, **k)
                    if k.get("is_verify"):
                        self._verify_ms = 1e3 * (time.perf_counter() - t)
                    return out

                target_worker.forward_batch_generation = timed

            self.server_args = server_args
            self.gpu_id = gpu_id
            self.nccl_port = nccl_port
            self._target_worker = target_worker
            self.model_runner = target_worker.model_runner
            self._need_mamba_verify_commit = False
            self.page_size = get_schedule().page_size
            self.draft_window_size = get_spec().speculative_draft_window_size
            if self.draft_window_size is not None:
                raise NotImplementedError("Spyre DFLASH: the compact draft window is not supported")
            self.use_compact_draft_cache = False
            self.device = target_worker.device
            self._warned_sampling_fallback = False
            self._warned_lilicorr_eager = False
            self._draft_probs_buf = None
            self._full_embed_gpu = None
            self._tp_sync = up.SpecTpSync(up.get_dp_tp_group())
            up.check_simulate_acc_token_mode()
            self._simulated_acc_len_rng = (
                up.simulated_acc_len_generator(target_worker.random_seed) if up.SIMULATE_ACC_LEN > 0 else None
            )
            # SGLang 1.0.1 features the Spyre worker does not run (upstream's "off" values): no PP split (the
            # draft is hosted here), no draft KV ring, no corrector, no aux graph / side stream, no fused select,
            # no sparse verify, no commit metadata kernels, no megakernel runtime.
            self._hosts_draft = True
            self.draft_kv_ring = None
            self.corrector_context = None
            self.has_corrector = False
            self.corrector = None
            self._corrector_sampler = None
            self._corrector_sampling_enabled = False
            self._aux_graph_runner = None
            self._logged_aux_graph_mismatch = False
            self._use_aux_graph = False
            self._aux_overlap = False
            self._aux_stream = None
            self._aux_done = None
            self._use_commit_metadata = False
            self._mamba_commit_buffers = None
            self._sharded_greedy_logits = False
            self._sparse_verify = None
            self._fused_select = None
            self._megakernel_dflash_runtime = None
            self._batched_small_copy = False
            self._draft_compact_page_size = None
            if get_parallel().attn_dp_enabled:
                raise NotImplementedError("Spyre DFLASH: dp attention is not supported")
            self.draft_owns_attention = False  # sglang eagle.9
            # SGLang 0.5.23: the draft placement; tp_group None = no draft group override (draft_tp_context no-op)
            try:
                from sglang.srt.configs.draft_parallel import DraftParallelLayout

                self.draft_parallel_layout = DraftParallelLayout(tp_group=None,
                                                                 attn_tp_size=get_parallel().attn_tp_size)
            except ImportError:  # eagle.9
                self.draft_parallel_layout = None
            self._target_tp_rank = get_parallel().tp_rank

            path = _resolve_snapshot(get_spec().speculative_draft_model_path)
            with open(os.path.join(path, "config.json")) as fh:
                draft_hf = json.load(fh)
            from sglang_spyre_backend import xpress_spyre as xs

            # XPress (UIUC-SSAIL/*-XPress-b16): the DFlash backbone + XPress refiner (xpress_spyre, the
            # spyre-inference port); a DFlash2 checkpoint keeps dflash_spyre's selector drafter.
            self.xpress = xs.is_xpress(draft_hf)
            self._xpress_head_sd = None
            if self.xpress:
                tm = target_worker.model_runner.model_config
                topc = os.environ.get(xs.TOPC_ENV)
                self._xpress_info = xs.validate(
                    draft_hf, target_hidden=int(tm.hidden_size), target_vocab=int(tm.vocab_size),
                    target_layers=int(tm.num_hidden_layers),
                    num_draft_tokens=int(get_spec().speculative_num_draft_tokens or draft_hf.get("block_size")),
                    topc=None if topc in (None, "") else int(topc))
                self._xpress_hf, self.dflash_cfg, weights, self._xpress_head_sd = xs.load_checkpoint(path)
            else:
                self.dflash_cfg, weights = ds.load_checkpoint(path)
            self.block_size = int(get_spec().speculative_num_draft_tokens or self.dflash_cfg.block)
            # SPYRE_DFLASH_TREE=N (E2): verify an N-node device-adaptive tree (stf_dflash_tree) instead of the
            # block chain; --speculative-num-draft-tokens must be N (the verify width the scheduler allocates).
            self.tree_n = int(os.environ.get("SPYRE_DFLASH_TREE", "0") or 0)
            self.tree_k = int(os.environ.get("SPYRE_DFLASH_TREE_K", "4"))
            if self.tree_n:
                if self.block_size != self.tree_n:
                    raise ValueError(f"Spyre DFLASH tree: --speculative-num-draft-tokens {self.block_size} != "
                                     f"SPYRE_DFLASH_TREE {self.tree_n}")
            elif self.block_size != self.dflash_cfg.block:
                raise ValueError(f"Spyre DFLASH: block {self.block_size} != the checkpoint's {self.dflash_cfg.block}")
            # SPYRE_DFLASH_ADAPTIVE=1: the verify shape of every round (chain / tree, node budget <= tree_n) from live
            # costs and the lattice's path probabilities (dflash_adaptive, the H100 hybrid's width policy).
            from sglang_spyre_backend import dflash_adaptive

            self.adaptive = None
            self._round_shape = None
            if dflash_adaptive.enabled():
                if not self.tree_n:
                    raise ValueError("SPYRE_DFLASH_ADAPTIVE=1 needs SPYRE_DFLASH_TREE=N (the widest tree)")
                self.adaptive = dflash_adaptive.ShapePolicy(n_max=self.tree_n, block=self.dflash_cfg.block)
                if self.adaptive.predictor is not None and self.adaptive.pred_lse == "full":
                    os.environ["SPYRE_DFLASH_LSE"] = "1"  # the drafter's logits head reports the partition
                self._commit_warm = set()  # widths whose delta commit graph ran (every rank)
                if self.adaptive.form.startswith("delta"):
                    # one fixed commit depth bucket (the block's): the delta commit / fold2 graphs then depend on the
                    # widths only, so the warm rounds compile all of them (no per-accept depth variants mid-run)
                    from sglang_spyre_backend import gdn_tree_delta

                    b = 1
                    while b < self.dflash_cfg.block:
                        b *= 2
                    gdn_tree_delta.runner().fold_depth = int(os.environ.get("SPYRE_DFLASH_ADAPTIVE_FOLD_DEPTH", b))
                if get_parallel().tp_rank == 0:
                    logger.info("Spyre DFLASH adaptive: ladder %s, GDN form %s, seed %d%s",
                                [s.name for s in self.adaptive.shapes], self.adaptive.form, self.adaptive.seed,
                                f", forced {self.adaptive.force.name}" if self.adaptive.force else "")
            self.speculative_num_draft_tokens = self.block_size
            self._weights = weights
            self._reserve_card_memory(weights)
            self._drafter: Optional[ds.SpyreDFlash2Drafter] = None
            self._pending: Optional[torch.Tensor] = None  # committed taps not yet in the drafter (host)
            self._req = None  # the request the drafter holds (bs 1)
            self._draft_ms = None
            # Radix (prefix cache) ON: the drafter's context rows of a cached prefix come from the tap store
            # (:class:`TapStore`, the target taps keyed by KV slot), as upstream's draft KV pool aliases the
            # target's slot space (DFlashWorkerV2.alloc_memory_pool) so a prefix hit reuses its draft KV.
            self.radix = not getattr(server_args, "disable_radix_cache", True)
            self.tap_store = TapStore() if self.radix else None
            self._batch = None  # the ScheduleBatch of the running step (the request's req_to_token row)
            if self.radix and (os.environ.get("SPYRE_STF_RESIDENT", "0") == "1"
                               or os.environ.get("SPYRE_DFLASH_FOREST", "0") == "1"):
                raise NotImplementedError("Spyre DFLASH with the radix cache: bs-1 chain / tree worker only "
                                          "(SPYRE_STF_RESIDENT / SPYRE_DFLASH_FOREST need --disable-radix-cache)")

            self._draft_worker = None
            self.draft_model_runner = _DraftRunner(self)
            # The target's head: the Spyre drafter has no head of its own (upstream _resolve_dflash_sampling_head
            # with has_own_lm_head=False); 1.0.1's decode step requires one.
            from sglang.srt.lora.layers import unwrap_lora_layer

            self._sampling_lm_head = unwrap_lora_layer(target_worker.model_runner.model.lm_head)
            self._draft_sampler = _Sampler(self.device)
            self.draft_model = SimpleNamespace(is_nemotron_35_draft=False, lilicorr=None, block_size=self.block_size,
                                               shift_label=False)
            self.selector = True  # a selector draft: the worker reads _draft_sampler.out
            self._selector_sampling_enabled = False  # greedy: sampled requests fall back with sglang's warning
            self.lilicorr = None
            self._lilicorr_sampling_enabled = False
            self._lilicorr_anchor = None
            self._is_domino = False
            self.domino_candidate_pool_size = 0
            self._block_verification = False
            self._mask_token = "<|MASK|>"
            self._mask_token_id_override = self.dflash_cfg.mask_token_id
            self._mask_token_id = self.dflash_cfg.mask_token_id
            self._noise_embed_scale = 1.0

            self._block_pos_offsets = up.build_block_pos_offsets(length=self.block_size, device=self.device)
            for name in ("_draft_block_ids_buf", "_draft_block_positions_buf", "_draft_block_tokens_buf",
                         "_draft_verify_out_cache_loc_buf", "_draft_block_end_buf", "_draft_seq_lens_cpu_buf",
                         "_draft_greedy_gathered_max_buf", "_draft_greedy_gathered_ids_buf",
                         "_draft_greedy_local_max_buf", "_draft_greedy_local_arg_buf",
                         "_draft_greedy_best_rank_buf", "_draft_greedy_rank_index_buf",
                         "_draft_greedy_selected_ids_buf", "_selector_sample", "_fused_kv_helper",
                         "_num_correct_drafts_buf"):
                setattr(self, name, None)
            self._draft_greedy_gather_cap = self._draft_greedy_local_cap = self._draft_greedy_index_cap = 0
            self._draft_block_spec_info = up.make_draft_block_spec_info(
                draft_token_num=self.block_size, device=self.device
            )
            self._use_fused_kv_materialize = False
            self._use_triton_prepare_block = False
            self._use_triton_accept_bonus = False
            self._use_triton_compact_rebuild = False
            self._accept_bonus_buffer_cap = 0
            self._accept_bonus_buffer_slot = 0
            self._accept_lens_bufs, self._bonus_tokens_bufs, self._accept_tokens_bufs = [], [], []
            self._new_seq_lens_bufs = []
            self._target_logits_processor = None  # full verify logits; argmax on the host
            # Upstream's verify planner setup: the info dumper, and SGLANG_RAGGED_VERIFY_MODE (static only: the
            # confidence-scheduled modes need upstream's selector sampler, so they raise here as upstream does).
            self._init_verify_planner()
            if get_parallel().tp_rank == 0:
                logger.info("Spyre DFLASH: %s, block %d, taps %s, drafter replicated on every rank%s",
                            os.path.basename(path.rstrip("/")), self.block_size, self.dflash_cfg.target_layer_ids,
                            f", XPress topc {self._xpress_info['topc']} passes {self._xpress_info['passes']}"
                            if self.xpress else "")

        # -- sglang worker plumbing without a draft runner --------------------------------------------------

        @property
        def draft_worker(self):
            return None

        @property
        def spec_v2_attn_backends(self):
            return (self._target_worker.model_runner.attn_backend,)

        def alloc_memory_pool(self, memory_pool_config=None, req_to_token_pool=None, token_to_kv_pool_allocator=None,
                              sampling_params_pool=None):
            pass

        def init_attention_backends(self):
            from sglang.srt.configs.hybrid_arch import mambaish_config

            self._need_mamba_verify_commit = mambaish_config(self.model_runner.model_config) is not None and hasattr(
                self.model_runner.attn_backend, "update_mamba_state_after_mtp_verify"
            )

        def init_cuda_graphs(self):
            pass

        def prewarm_sampling(self):
            return None

        def forward_batch_generation(self, batch, on_publish=None, pp_proxy_tensors=None):
            # sglang's step verbatim; its CUDA-stream bookkeeping (Tensor.record_stream on the carried seq_lens)
            # has no meaning on the host / Spyre, where it raises: a no-op for this call only.
            original = torch.Tensor.record_stream
            torch.Tensor.record_stream = lambda self, stream: None
            extend = batch.forward_mode.is_extend() or batch.is_extend_in_batch
            self._batch = batch
            t0 = time.perf_counter()
            self._draft_ms = None
            self._round_shape = None
            try:
                if self.tree_n and not extend and not batch.forward_mode.is_idle():
                    from sglang_spyre_backend import profiling as _prof
                    result = _prof.dflash_round(self, lambda: self._forward_tree(batch, on_publish))
                else:
                    result = super().forward_batch_generation(batch, on_publish=on_publish,
                                                              pp_proxy_tensors=pp_proxy_tensors)
            finally:
                torch.Tensor.record_stream = original
            if not extend and self._round_shape is not None and self.adaptive.form == "delta-fold2" \
                    and self._round_shape.n not in self._commit_warm:
                # every rank, inside this (untimed, first-of-its-width) round: materialize's commit graph at this width
                from sglang_spyre_backend import gdn_tree_delta

                gdn_tree_delta.runner().prewarm_commits()
                self._commit_warm.add(self._round_shape.n)
            if not extend:
                ms = 1e3 * (time.perf_counter() - t0)
                shape = self._round_shape
                if shape is not None and get_parallel().tp_rank == 0 and self._draft_ms is not None:
                    prev = getattr(self, "_prev_round", None)  # (start, ms) of the previous decode round
                    wall = None
                    if prev is not None and prev[2] == self._rid:
                        # the previous round's wall: its start to this round's start (holds the scheduler's work)
                        self.adaptive.amend_wall(1e3 * (t0 - prev[0]))
                    self._prev_round = (t0, ms, self._rid)
                    self.adaptive.finish(shape, self._draft_ms, ms, int(self._tree_log["accept"]),
                                         hits=self._tree_log["path"][1:], rid=self._rid, wall_ms=wall)
                self._log_round(result, ms)
            return result

        def _residency(self):
            """``SPYRE_RESIDENCY_REPORT=1``: once, after 3 decode rounds, the card-resident storages of this rank
            grouped by owner (target module, the drafter's weights / caches), as the harness port's report."""
            import collections
            import gc

            names = {}
            for mod_name, mod in self.target_worker.model_runner.model.named_modules():
                for attr, val in list(vars(mod).items()) + list(mod._parameters.items()) + list(mod._buffers.items()):
                    if isinstance(val, torch.Tensor) and val.device.type == "spyre":
                        names.setdefault(val.untyped_storage().data_ptr(), f"target:{mod_name}.{attr}")
            d = self._drafter
            if d is not None:
                for i, L in enumerate(d.layers):
                    for k, v in (L or {}).items():
                        for t in (v if isinstance(v, list) else [v]):
                            for u in (t if isinstance(t, list) else [t]):
                                if isinstance(u, torch.Tensor):
                                    names.setdefault(u.untyped_storage().data_ptr(), f"drafter:layers.{k}")
                for k in ("fc", "keys", "values"):
                    for t in getattr(d, k, None) or []:
                        if isinstance(t, torch.Tensor):
                            names.setdefault(t.untyped_storage().data_ptr(), f"drafter:{k}")
            storages = {}
            for obj in gc.get_objects():
                try:
                    if isinstance(obj, torch.Tensor) and obj.device.type == "spyre":
                        st = obj.untyped_storage()
                        storages.setdefault(st.data_ptr(), (st.nbytes(), tuple(obj.shape), str(obj.dtype)))
                except Exception:
                    continue
            groups = collections.defaultdict(lambda: [0, 0, None])
            for ptr, (nbytes, shape, dtype) in storages.items():
                name = names.get(ptr, "?")
                key = (".".join(p for p in name.split(".") if not p.isdigit()), shape, dtype)
                g = groups[key]
                g[0] += nbytes
                g[1] += 1
                g[2] = g[2] or name
            total = sum(v[0] for v in storages.values())
            lines = [f"spyre residency (DFLASH): {len(storages)} storages, {total / 2**30:.2f} GiB"]
            for (key, shape, dtype), (nbytes, count, ex) in sorted(groups.items(), key=lambda kv: -kv[1][0])[:60]:
                lines.append(f"  {nbytes / 2**20:9.1f} MiB  x{count:<4d} {shape} {dtype}  {key}  (e.g. {ex})")
            logger.warning("\n".join(lines))

        def _log_round(self, result, ms):
            """SPYRE_EAGLE_ROUND_LOG (the MMLU bench's round log): width, committed tokens, round / draft ms."""
            self._rounds = getattr(self, "_rounds", 0) + 1
            if self._rounds == 3 and os.environ.get("SPYRE_RESIDENCY_REPORT") == "1" and get_parallel().tp_rank == 0:
                self._residency()
            path = os.environ.get("SPYRE_EAGLE_ROUND_LOG")
            if not path or get_parallel().tp_rank != 0 or result.accept_lens is None:
                return
            shape = self._round_shape
            rec = {"width": shape.n if shape is not None else self.block_size, "accept": [int(x) for x in result.accept_lens.to("cpu").tolist()],
                   "ms": round(ms, 3), "algorithm": "DFLASH"}
            if shape is not None:
                info = self.adaptive.last or {}
                rec.update(shape=shape.name, shape_reason=info.get("reason"), shape_gain=round(info.get("gain", 0.0), 3))
            if self._draft_ms is not None:
                rec["draft_ms"] = round(self._draft_ms, 3)
                rec["verify_commit_ms"] = round(ms - self._draft_ms, 3)
            if self._drafter is not None and self._drafter.timing:
                f, c, l = self._drafter.timing[-1]
                rec.update(draft_forward_ms=round(f, 3), draft_candidates_ms=round(c, 3), draft_lattice_ms=round(l, 3))
                last = getattr(self._drafter, "last", None)
                if last is not None and "ids" in last and os.environ.get("SPYRE_DFLASH_CAND_MD5", "1") == "1":  # DFlash2 lattice
                    import hashlib

                    rec["draft_ids_md5"] = hashlib.md5(last["ids"].to(torch.int64).numpy().tobytes()).hexdigest()[:12]
                    rec["draft_scores_md5"] = hashlib.md5(last["scores"].float().numpy().tobytes()).hexdigest()[:12]
                xp = getattr(self._drafter, "xp_detail", None)
                if xp:
                    rec.update({k: round(v, 3) for k, v in xp.items()})
                vt = getattr(self, "_verify_ms", None)
                if vt is not None:
                    rec["target_verify_ms"] = round(vt, 3)
                if self._drafter.timing_detail:
                    rec.update({f"draft_{k}": round(v, 3) for k, v in self._drafter.timing_detail.items()})
                self._drafter.timing.clear()
            ids_log = int(os.environ.get("SPYRE_DFLASH_ID_LOG", "0") or 0)  # N: ids of the first N rounds
            self._id_rounds = getattr(self, "_id_rounds", 0)
            tree_ids = getattr(self, "_tree_ids", None)
            if ids_log and self._id_rounds < ids_log and tree_ids is not None:
                self._id_rounds += 1
                rec.update(tree_ids)
                rec["out_tokens"] = [int(x) for x in result.next_token_ids.to("cpu").reshape(-1).tolist()]
                self._tree_ids = None
            elif ids_log and self._id_rounds < ids_log and getattr(self, "_last_block", None) is not None:
                self._id_rounds += 1
                rec["block_ids"] = self._last_block  # [anchor, 7 drafts] as verified
                logits = getattr(result.logits_output, "next_token_logits", None)
                if logits is not None:
                    rec["target_argmax"] = [int(x) for x in logits.to("cpu").float().argmax(-1).reshape(-1).tolist()]
                rec["out_tokens"] = [int(x) for x in result.next_token_ids.to("cpu").reshape(-1).tolist()]
                self._last_block = None
            with open(path, "a") as fh:
                fh.write(json.dumps(rec) + "\n")

        # -- E2: tree verify --------------------------------------------------------------------------------

        def _forward_tree(self, batch, on_publish):
            """One bs-1 greedy round with an ``N``-node tree: DFlash2 block draft -> lattice -> device-adaptive
            tree (stf_dflash_tree.build_tree, best-first over quantized edge log-probs, parent-first rows) ->
            TARGET_VERIFY of the N rows with the tree mask and tree positions (Spyre attention's verify masks;
            GDN parents through ``spec_info.spyre_tree_parents``: the node path, or the delta form with
            SPYRE_GDN_TREE_DELTA=1 and its fold2 deferred commit with SPYRE_GDN_TREE_DELTA_DEFER=1) -> greedy
            tree accept on the host -> accepted-path KV moved to positions prefix + depth
            (``token_to_kv_pool.move_kv_cache``), GDN commit of the last accepted row
            (``update_mamba_state_after_mtp_verify``) -> the accepted rows' taps to the drafter.
            The result has DFLASH's layout: ``out_tokens [1, N]`` (accepted drafts, the bonus), commit lens."""
            from sglang.srt.managers.scheduler import GenerationBatchResult
            from sglang.srt.speculative import dflash_worker_v2 as up
            from sglang.srt.speculative.dflash_info import DFlashVerifyInput

            from sglang_spyre_backend import stf_dflash_tree

            bs, n, device = len(batch.seq_lens), self.tree_n, self.device
            self._rid = batch.reqs[0].rid if getattr(batch, "reqs", None) else None  # the predictor's history key
            if bs != 1:
                raise NotImplementedError("Spyre DFLASH tree (E2): batch size 1 only")
            draft_input = batch.spec_info
            prefix_lens = batch.seq_lens
            prefix = int(prefix_lens.to("cpu")[0])
            bonus = int(draft_input.bonus_tokens.reshape(-1).to("cpu")[0])
            target_model = self.target_worker.model_runner.model
            embed_module = target_model.get_input_embeddings()
            Bd = self.dflash_cfg.block

            # 1) draft: one block forward, the lattice, the tree
            t0 = time.perf_counter()
            if self._drafter is None:
                self._build_drafter()
            if self._drafter.embed is None:
                self._load_host_embed()
            self._propose(bonus, prefix, None)  # the block embeds from the host table (no eager TP embedding)
            last = self._drafter.last
            if self.adaptive is not None:
                tree = self._adaptive_tree(last, bonus)
                n = tree.n
            else:
                tree = stf_dflash_tree.build_tree(last["ids"], last["scores"], [bonus], n=n, k_use=self.tree_k)
            if self.adaptive is None and get_parallel().tp_size > 1:  # one tree for every rank: rank 0's
                group = get_parallel().tp_group
                packed = torch.cat([tree.tokens.reshape(-1), torch.tensor(tree.parents[0]), tree.depth.reshape(-1)])
                torch.distributed.broadcast(packed, src=group.ranks[0], group=group.cpu_group)
                tree.tokens = packed[:n].reshape(1, n)
                tree.parents = [[int(x) for x in packed[n : 2 * n]]]
                tree.depth = packed[2 * n :].reshape(1, n)
                mask = torch.zeros(1, n, n, dtype=torch.bool)
                for i in range(n):
                    j = i
                    while j >= 0:
                        mask[0, i, j] = True
                        j = tree.parents[0][j]
                tree.tree_mask = mask
            self._draft_ms = 1e3 * (time.perf_counter() - t0)
            parents = tree.parents[0]
            depth = tree.depth[0]

            # 2) verify: N tree rows, positions prefix + depth, KV slots prefix .. prefix + N - 1
            positions = (prefix + depth).to(torch.int64).to(device)
            verify_out_cache_loc = up.assign_extend_cache_locs_func(
                req_pool_indices=batch.req_pool_indices,
                req_to_token=self.model_runner.req_to_token_pool.req_to_token,
                start_offset=prefix_lens,
                end_offset=prefix_lens + n,
                batch_size=bs,
                draft_token_num=n,
                device=device,
            )
            iteration_ids = self.target_worker.model_runner.runner_ids.plan(
                req_pool_indices=batch.req_pool_indices,
                seq_lens=prefix_lens,
                seq_lens_cpu=batch.seq_lens_cpu if batch.seq_lens_cpu is not None else draft_input.nxt_kv_lens_cpu,
                write_virtual=verify_out_cache_loc,
                read_extent=n,
            )
            # SGLang 1.0.1: the verify's sampling-time logit edits go through the sampling pipeline, bound to the
            # verify rows before the forward (0.5.x: apply_dflash_verify_logits_adjustments after it).
            verify = self.target_worker.model_runner.sampling_pipeline.bind_verify(
                batch, _tree_verify_rows(tree.tokens, parents, positions, tree.tree_mask.reshape(-1).to(device))
            )
            if verify.needs_host_tree:
                raise NotImplementedError("Spyre DFLASH tree: grammar / custom logit processors are not supported")
            verify_input = DFlashVerifyInput(
                draft_token=tree.tokens.reshape(-1).to(device),
                positions=positions,
                draft_token_num=n,
                custom_mask=tree.tree_mask.reshape(-1).to(device),
                capture_hidden_mode=up.CaptureHiddenMode.FULL,
                iteration_ids=iteration_ids,
            )
            verify_input.spyre_tree_parents = [parents]
            batch.out_cache_loc = verify_out_cache_loc
            seq_lens_cpu_backup, seq_lens_sum_backup = batch.seq_lens_cpu, batch.seq_lens_sum
            if seq_lens_cpu_backup is not None:
                batch.seq_lens_cpu = seq_lens_cpu_backup + n
                batch.seq_lens_sum = int(batch.seq_lens_cpu.sum())
            verify_forward_batch, _ = verify_input.prepare_for_verify(batch, self.target_worker)
            batch.seq_lens_cpu, batch.seq_lens_sum = seq_lens_cpu_backup, seq_lens_sum_backup
            verify_forward_batch.mark_forward_metadata_ready()  # 1.0.1 form of skip_attn_backend_init=True
            target_out = self.target_worker.forward_batch_generation(
                batch=None, forward_batch=verify_forward_batch, is_verify=True
            )
            logits_output = target_out.logits_output
            logits, _ = verify.adjust(logits_output, host_tree=None, barrier=self.target_worker.sampling_barrier)

            # 3) greedy tree accept (host): follow the child whose token is the target's argmax
            predict = logits.to("cpu").float().argmax(-1).reshape(n)
            toks = tree.tokens[0]
            path, cur = [0], 0
            while True:
                want = int(predict[cur])
                nxt = [i for i in range(1, n) if parents[i] == cur and int(toks[i]) == want]
                if not nxt:
                    break
                cur = nxt[0]
                path.append(cur)
            accept = len(path) - 1
            bonus_next = int(predict[cur])
            out_tokens = torch.zeros(1, n, dtype=torch.int64)
            for j, r in enumerate(path[1:]):
                out_tokens[0, j] = int(toks[r])
            out_tokens[0, accept] = bonus_next
            commit = accept + 1
            commit_lens = torch.tensor([commit], dtype=torch.int32, device=device)
            new_seq_lens = prefix_lens + commit

            # 4) KV of the accepted path to positions prefix + depth (row r -> slot of position prefix + d)
            locs = verify_out_cache_loc.reshape(-1)
            src = [int(locs[r]) for d, r in enumerate(path) if r != d]
            dst = [int(locs[d]) for d, r in enumerate(path) if r != d]
            if src:
                self.model_runner.token_to_kv_pool.move_kv_cache(
                    torch.tensor(dst, dtype=torch.int64, device=locs.device),
                    torch.tensor(src, dtype=torch.int64, device=locs.device),
                )
            # GDN: the accepted path's last row is the committed state
            backend = self.model_runner.attn_backend
            if self._need_mamba_verify_commit:
                backend.update_mamba_state_after_mtp_verify(
                    last_correct_step_indices=torch.tensor([cur], dtype=torch.int64, device=device),
                    mamba_track_indices=batch.mamba_track_indices,
                    mamba_steps_to_track=_tree_steps_to_track(batch, prefix_lens, path, device),
                    model=self.model_runner.model,
                    req_pool_indices=batch.req_pool_indices[:1],
                )
            if on_publish is not None:
                on_publish(new_seq_lens)

            # 5) the committed rows' taps (path order = positions prefix .. prefix + accept) to the drafter
            hidden = logits_output.hidden_states
            if hidden is None:
                raise RuntimeError("Spyre DFLASH tree: the verify returned no target taps")
            self._pending = hidden.to("cpu").reshape(n, -1)[torch.tensor(path)].float().clone()
            if self.tap_store is not None:  # rows in path order = positions prefix .. prefix + accept
                self._store_taps(hidden.to("cpu").reshape(n, -1)[torch.tensor(path)], prefix)
            logits_output.hidden_states = None
            self._tree_log = dict(accept=accept, nodes=n, depth=int(depth.max()), path=list(path))
            # SPYRE_DFLASH_ID_LOG: the round's tree, the target argmax per node and the accepted path
            self._last_block = None
            self._tree_ids = dict(tree_tokens=[int(x) for x in toks.tolist()], tree_parents=[int(x) for x in parents],
                                  tree_depth=[int(x) for x in depth.tolist()],
                                  target_argmax=[int(x) for x in predict.tolist()], path=[int(x) for x in path])
            next_draft_input = self._make_next_draft_input_decode(
                bonus_tokens=torch.tensor([bonus_next], dtype=torch.int64, device=device), new_seq_lens=new_seq_lens
            )
            return GenerationBatchResult(
                logits_output=logits_output,
                next_token_ids=out_tokens.reshape(-1).to(device),
                accept_lens=commit_lens,
                can_run_cuda_graph=False,
                next_draft_input=next_draft_input,
                speculative_num_draft_tokens=n,
                new_seq_lens=new_seq_lens,
            )

        def _adaptive_tree(self, last, bonus):
            """SPYRE_DFLASH_ADAPTIVE: rank 0 prices every ladder shape from this round's lattice (the host
            best-first path scores of the widest tree, which every smaller budget is a prefix of, and the greedy
            chain's) and the live costs, then builds only the chosen shape (the chain, or the device-adaptive tree of
            that budget); at TP > 1 the shape and the tree go to every rank in one fixed-size broadcast."""
            from sglang_spyre_backend import dflash_adaptive as da
            from sglang_spyre_backend import stf_dflash_tree as sdt

            pol, N = self.adaptive, self.tree_n
            if get_parallel().tp_rank == 0:
                lse = last.get("lse")
                est = pol.estimate(last["scores"][0], self.tree_k, unary=last["unary"][0], rid=self._rid,
                                   cand_ids=last["ids"][0], anchor=bonus, lse=None if lse is None else lse[0])
                boundary = False
                if pol.pairs:  # fold2: no deferred commit = the first verify after a prefill / materialize
                    from sglang_spyre_backend import gdn_tree_delta

                    boundary = not gdn_tree_delta.runner().has_deferred()
                shape = pol.choose(est.gains, est.nodes, boundary=boundary)
                if shape.kind == "chain":
                    tree = da.chain_tree(last["ids"], est.path, est.cum, bonus, shape.n)
                elif est.tree_nodes is not None:  # SPYRE_DFLASH_ADAPTIVE_NGRAM: the PMI tree, first n nodes
                    from sglang_spyre_backend import dflash_ngram

                    tree = dflash_ngram.tree_from_nodes(last["ids"][0], bonus, est.tree_nodes[: shape.n])
                elif est.edges is not None:  # SPYRE_DFLASH_ADAPTIVE_PRED_TREE: best-first on the predictor's table
                    tree = da.build_tree_edges(last["ids"][0], est.edges, bonus, shape.n, self.tree_k)
                else:
                    tree = sdt.build_tree(last["ids"], last["scores"], [bonus], n=shape.n, k_use=self.tree_k)
            if get_parallel().tp_size > 1:
                group = get_parallel().tp_group
                rank0 = get_parallel().tp_rank == 0
                packed = da.pack_tree(shape, tree, N) if rank0 else torch.zeros(da.packed_size(N), dtype=torch.int64)
                torch.distributed.broadcast(packed, src=group.ranks[0], group=group.cpu_group)
                shape, tree = da.unpack_tree(packed, N)
            self._round_shape = shape
            return tree

        # -- the drafter ------------------------------------------------------------------------------------

        def _build_drafter(self):
            from sglang_spyre_backend import dflash_spyre as ds

            cfg = self.dflash_cfg
            target = self.target_worker.model_runner.model
            lm = target.lm_head
            weight = lm.weight
            if weight.numel() == 0:
                raise NotImplementedError("Spyre DFLASH: the rescore needs the fp16 lm_head (SPYRE_FP8 head refused)")
            rank, world = get_parallel().tp_rank, get_parallel().tp_size
            shard = getattr(lm, "shard_indices", None)
            start = int(shard.org_vocab_start_index) if shard is not None else 0
            valid = int(shard.num_org_elements) if shard is not None else int(getattr(lm, "org_vocab_size", weight.shape[0]))
            # Card or host follows where the TARGET'S HEAD lives, not ``self.device``: the Spyre engine runs with
            # ``device="cpu"`` (scheduler tensors on the host) while its weights sit on the card. Keying on
            # ``self.device`` put the drafter on the host with ``lm_head = <card weight>.to(fp32)`` (an extra 1.2 GiB
            # card copy, whose transposed D2H in ``reset`` gave a wrong host head): E1's zero acceptance.
            head_t = getattr(lm, "padded_weight_t", None)
            on_card = head_t is not None and head_t.device.type == "spyre"
            card = head_t.device if on_card else None
            if on_card:
                # The head graph reads DeviceLMHead's own [H, Vs_pad] padded shard: no second head copy.
                weight = None
            else:
                head_t = None
                weight = weight.detach().to("cpu")  # a host run: the host copy of the head shard
            all_gather = None
            if world > 1:
                group = get_parallel().tp_group.cpu_group

                def all_gather(t):
                    parts = [torch.empty_like(t) for _ in range(world)]
                    torch.distributed.all_gather(parts, t.contiguous(), group=group)
                    return torch.cat(parts, dim=-1)

            # SPYRE_DFLASH_TP_MLP=1 (TP > 1): the drafter's MLP split across the TP ranks as mm_split's K-slices
            # (attention, fc and the head as before); one in-graph all-gather of the fp16 partial down products
            # per layer, summed in fp32 in slice order: the replicated drafter's arithmetic with 1/world of the
            # MLP bytes per card (the draft step streams ~3.5 GB of drafter weights per card per round).
            mlp_shard = mlp_gather = mlp_agree = mlp_reduce = None
            comm = "ar"
            if world > 1 and os.environ.get("SPYRE_DFLASH_TP_MLP", "0") == "1":
                mlp_shard = (rank, world)
                cgroup = get_parallel().tp_group.cpu_group
                gname = None
                if on_card:
                    from torch.distributed._functional_collectives import _resolve_group_name

                    gname = _resolve_group_name(get_parallel().tp_group.device_group)

                def mlp_agree(ok):  # spyre_selftest: every rank keeps or retries a TP_MLP graph together
                    flag = torch.tensor([0 if ok else 1], dtype=torch.int64)
                    torch.distributed.all_reduce(flag, group=cgroup)
                    return int(flag.item()) == 0

                comm = os.environ.get("SPYRE_DFLASH_TP_MLP_COMM", "ar")  # "ar" (all-reduce, default) | "ag"

                def mlp_reduce(t):
                    if t.device.type == "cpu":  # host runs and the card graphs' self-test reference (gloo)
                        t = t.clone()
                        torch.distributed.all_reduce(t, group=cgroup)
                        return t
                    # in the layer graph: the target's own in-graph all-reduce form (distributed.spyre_all_reduce)
                    out = torch.ops._c10d_functional.all_reduce(t, "sum", gname)
                    return torch.ops._c10d_functional.wait_tensor(out)

                def mlp_gather(t):
                    if t.device.type == "cpu":  # host runs and the card graphs' self-test reference (gloo)
                        parts = [torch.empty_like(t) for _ in range(world)]
                        torch.distributed.all_gather(parts, t.contiguous(), group=cgroup)
                        return torch.cat(parts, dim=0)
                    # in the card layer graph (an eager spyreccl collective costs ~190 ms)
                    out = torch.ops._c10d_functional.all_gather_into_tensor(t, world, gname)
                    return torch.ops._c10d_functional.wait_tensor(out)
            dtype = torch.float16 if on_card else torch.float32
            if os.environ.get("SPYRE_DFLASH_DTYPE"):
                dtype = getattr(torch, os.environ["SPYRE_DFLASH_DTYPE"])
            if self.xpress:
                self._drafter = self._build_xpress_drafter(lm, weight, on_card, card, dtype, rank, world)
                self._weights = None
                return
            self._drafter = ds.SpyreDFlash2Drafter(
                cfg, self._weights, embed=None, lm_head=None if on_card else weight.detach().to(dtype),
                head_t=head_t, device=card if on_card else "cpu", dtype=dtype, compile=on_card,
                block=self.dflash_cfg.block, vocab_start=start, vocab_valid=valid, all_gather=all_gather,
                timing=bool(os.environ.get("SPYRE_EAGLE_ROUND_LOG")), mlp_shard=mlp_shard,
                mlp_gather=mlp_gather if mlp_shard is not None and comm == "ag" else None,
                mlp_reduce=mlp_reduce if mlp_shard is not None and comm != "ag" else None,
                mlp_agree=mlp_agree,
            )
            self._weights = None
            logger.info("Spyre DFLASH drafter: %s %s, vocab shard [%d, +%d), rank %d/%d, res_scale %g, tp_mlp %s",
                        self._drafter.device, dtype, start, valid, rank, world, self._drafter.res_scale,
                        mlp_shard is not None)

        def _build_xpress_drafter(self, lm, host_weight, on_card, card, dtype, rank, world):
            """The XPress drafter: base logits from the TARGET's head (spyre-inference ``compute_device_logits``):
            on the card ``DeviceLMHead``'s compiled head graph (its TP all-gather inside) and one D2H; on the
            host the host head shard (gathered over the TP group)."""
            from sglang_spyre_backend import xpress_spyre as xs

            vocab = int(self.dflash_cfg.vocab)
            if on_card:
                from sglang_spyre_backend.custom_ops.utils import convert
                from sglang_spyre_backend.custom_ops.weight_placement import ungather_logits

                lp = self.target_worker.model_runner.model.logits_processor
                dev_head = getattr(lp, "_spyre_device_head", None)
                if dev_head is None:
                    raise NotImplementedError("Spyre XPress on the card needs the device LM head (DeviceLMHead)")

                def logits_fn(x):
                    out = dev_head._logits_fn(x, lm.padded_weight_t, dev_head.coord, dev_head.world, *dev_head._fp8_scale())
                    return ungather_logits(convert(out, device="cpu"), dev_head.world, int(x.shape[0]),
                                           dev_head.shard)[:, :vocab].float()
            else:
                if world > 1:
                    raise NotImplementedError("Spyre XPress host head: TP 1 only (the card path gathers the shards)")
                w = host_weight.float()

                def logits_fn(x):
                    return (x.float() @ w.t())[:, :vocab]

            info = self._xpress_info
            head = xs.XPressHead.from_checkpoint(self._xpress_hf, self._xpress_head_sd, topc=info["topc"],
                                                 dtype=dtype)
            self._xpress_head_sd = None
            drafter = xs.SpyreXPressDrafter(
                self.dflash_cfg, self._weights, head=head, passes=info["passes"], logits_fn=logits_fn,
                device=card if on_card else "cpu", dtype=dtype, compile=on_card, block=self.dflash_cfg.block,
                timing=bool(os.environ.get("SPYRE_EAGLE_ROUND_LOG")),
            )
            logger.info("Spyre XPress drafter: %s %s, topc %d, passes %d, rank %d/%d", drafter.device, dtype,
                        info["topc"], info["passes"], rank, world)
            return drafter

        def _load_host_embed(self):
            """The target's full token table on the host (fp32), read from its checkpoint once: the drafter's block
            rows ([bonus, mask, ...]) without the target's vocabulary-parallel embedding (an eager collective)."""
            import json as _json

            from safetensors import safe_open

            path = _resolve_snapshot(self.server_args.model_path)
            index = os.path.join(path, "model.safetensors.index.json")
            if os.path.exists(index):
                with open(index) as fh:
                    wmap = _json.load(fh)["weight_map"]
            else:
                files = [f for f in os.listdir(path) if f.endswith(".safetensors")]
                wmap = {}
                for f in files:
                    with safe_open(os.path.join(path, f), "pt") as sf:
                        wmap.update({k: f for k in sf.keys()})
            key = next(k for k in sorted(wmap) if k.endswith("embed_tokens.weight") and "mtp" not in k)
            with safe_open(os.path.join(path, wmap[key]), "pt") as sf:
                table = sf.get_tensor(key).float()
            d = self._drafter
            d.embed = table
            d.mask_row = table[self.dflash_cfg.mask_token_id].clone()
            logger.info("Spyre DFLASH: host token table %s from %s", tuple(table.shape), key)

        def _reserve_card_memory(self, weights) -> None:
            """The drafter moves its weights to the card and allocates its K/V caches at its first round, after
            SGLang built the target's KV pool: reserve both in the card KV plan (kv_on_card). An upper bound: fp16
            weights, every MLP whole (SPYRE_DFLASH_TP_MLP shards them), a batch-1 cache of _max_rows() context rows.
            Nothing is reserved when the body runs on the host (the drafter follows the target's head there)."""
            from sglang_spyre_backend import card_kv, device_select, kv_on_card

            if not device_select.body_on_card():
                return
            weight_bytes = sum(2 * t.numel() for t in weights.values() if isinstance(t, torch.Tensor))
            cfg = self.dflash_cfg
            cap = -(-(self._max_rows() + self.block_size) // 64) * 64
            kv_heads = max(int(cfg.kv_heads) // max(get_parallel().tp_size, 1), 1)
            row = card_kv.stick_row_bytes(int(cfg.head_dim), 2)
            cache_bytes = 2 * int(cfg.layers) * kv_heads * (cap + 64) * row
            kv_on_card.reserve("DFLASH drafter", weight_bytes + cache_bytes)

        def _max_rows(self):
            # Context slots of the drafter's caches: every draft attends over all of them (masked), so not the
            # model's whole context_len. SPYRE_DFLASH_MAX_ROWS (default 4096) bounds prompt + output.
            cap = int(os.environ.get("SPYRE_DFLASH_MAX_ROWS", "4096"))
            return min(int(self.model_runner.model_config.context_len), cap)

        def _propose(self, anchor: int, prefix: int, embeds) -> torch.Tensor:
            d = self._drafter
            pending = self._pending
            have = d.n[0] + (0 if pending is None else int(pending.shape[0]))
            if have != prefix:
                raise RuntimeError(f"Spyre DFLASH: drafter holds {have} context rows, the block starts at {prefix}")
            t0 = time.perf_counter()
            tokens = d.propose([anchor], [pending], embeds=embeds)
            self._pending = None
            if get_parallel().tp_size > 1:  # every rank drafted the same block; rank 0's is the one verified
                group = get_parallel().tp_group
                tokens = tokens.contiguous()
                torch.distributed.broadcast(tokens, src=group.ranks[0], group=group.cpu_group)
            self._draft_ms = 1e3 * (time.perf_counter() - t0)
            return tokens

        def _append_target_hidden_to_draft_kv_by_loc(self, *, target_hidden, cache_loc, positions,
                                                     cache_loc_2d=None, commit_lens=None, extend_lens=None,
                                                     swa_cache_loc=None, projected=False, corrector_locs=None):
            # SGLang 1.0.1 adds swa_cache_loc (draft sliding-window ids; the drafter keeps its own rows), projected
            # (only from the aux graph runner, which never runs here) and corrector_locs (no corrector).
            if projected:
                raise NotImplementedError("Spyre DFLASH: pre-projected target taps (aux graph) are not supported")
            if target_hidden is None or target_hidden.numel() == 0:
                return
            if self._drafter is None:
                self._build_drafter()
            d = self._drafter
            from sglang_spyre_backend import oor_timers as _oor

            _t = _oor.now() if _oor.ON else 0.0
            raw = target_hidden.to("cpu")
            hidden = raw.float()
            if extend_lens is not None and _oor.ON:
                _oor.add("app_d2h", 1e3 * (_oor.now() - _t))
            if extend_lens is not None:  # prefill: the prompt (or a chunk of it)
                lens = [int(x) for x in extend_lens.to("cpu").tolist()]
                if len(lens) != 1:
                    raise NotImplementedError("Spyre DFLASH (first path): batch size 1 only")
                pos = positions.to("cpu")
                first = int(pos[0])
                rows = hidden[: lens[0]]
                if self.tap_store is not None:
                    self._store_taps(raw[: lens[0]], first)
                    req = self._batch.reqs[0]  # the Req object itself: a chunk continuation is the same object
                    if first > 0 and not (self._req is req and d.n[0] == first):
                        # a radix prefix hit: the cached prefix's rows from the tap store, then this extend's,
                        # appended from row 0 as one prompt (the radix-OFF prefill's append, same 64-row chunks)
                        rows = torch.cat([self._cached_taps(first).float(), rows])
                        first = 0
                        self.radix_hit_rows = getattr(self, "radix_hit_rows", 0) + int(pos[0])
                    self._req = req
                if first == 0:
                    d.reset(1, self._max_rows())
                    self._pending = None
                elif d.n[0] != first:
                    raise RuntimeError(f"Spyre DFLASH: chunk at {first}, drafter holds {d.n[0]} rows")
                d.append([rows])
                if _oor.ON:
                    _oor.add("app", 1e3 * (_oor.now() - _t), "app_n")
                return
            commit = [int(x) for x in commit_lens.to("cpu").tolist()]
            if len(commit) != 1:
                raise NotImplementedError("Spyre DFLASH (first path): batch size 1 only")
            rows = hidden.view(len(commit), self.block_size, -1)[0, : commit[0]]
            self._pending = rows.clone()
            if self.tap_store is not None:  # the committed rows = the block's first commit rows, at prefix ..
                start = int(positions.to("cpu").reshape(-1)[0])
                self._store_taps(raw.view(len(commit), self.block_size, -1)[0, : commit[0]], start)

        # -- radix: the target taps of every KV slot this request wrote -------------------------------------

        def _req_slots(self, start: int, end: int) -> torch.Tensor:
            b = self._batch
            row = int(b.req_pool_indices.reshape(-1)[0])
            return self.model_runner.req_to_token_pool.req_to_token[row, start:end].to("cpu").to(torch.int64)

        def _store_taps(self, rows: torch.Tensor, start: int) -> None:
            self.tap_store.put(self._req_slots(start, start + int(rows.shape[0])), rows, start)

        def _cached_taps(self, n: int) -> torch.Tensor:
            return self.tap_store.get(self._req_slots(0, n), 0)

    if os.environ.get("SPYRE_STF_RESIDENT", "0") == "1":  # STF-R E3: N-round resident segments (stf_e3_worker.py)
        from sglang_spyre_backend import stf_e3_worker

        return stf_e3_worker.resident_worker_cls(SpyreDFlashWorker)
    if os.environ.get("SPYRE_DFLASH_FOREST", "0") == "1":  # B > 1 (batch16_integrator's dflash_forest.py)
        from sglang_spyre_backend import dflash_forest

        return dflash_forest.forest_worker_cls(SpyreDFlashWorker)
    return SpyreDFlashWorker
