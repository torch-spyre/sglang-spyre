"""STF-R E3: the resident speculative segment inside the Spyre DFlash worker (``SPYRE_STF_RESIDENT=1``).

One scheduler decode step = one SEGMENT of ``N`` rounds (``SPYRE_STF_ROUNDS``, default 8) of
draft -> device-adaptive 16-node tree -> TARGET_VERIFY -> device accept -> GDN commit, with NO host read between
rounds; the host reads the segment once at the end (tokens, EOS cut), then compacts the accepted KV to contiguous
positions (one ``move_kv_cache``), updates the drafter's slot positions, and returns all committed tokens.

Run as: ``--speculative-algorithm DFLASH --speculative-num-draft-tokens 16*N`` with ``SPYRE_DFLASH_TREE=16`` and
``SPYRE_STF_RESIDENT=1`` (the scheduler reserves 16*N KV slots per step: round ``k`` writes slots ``16k .. 16k+15``
past the segment's prefix, no-move). The per-round target inputs are device tensors handed over through
``stf_hooks`` (embeddings, RoPE rows, attention mask stacks, the delta-form GDN plan); every host-side per-round
input of the verify (out_cache_loc, seq_lens, the KV index plan, parents, mask shapes) is static within the segment.

bs 1 (B > 1: batch16_integrator's forest).
"""

from __future__ import annotations

import os
import time
from typing import Optional

import torch

from sglang_spyre_backend import stf_hooks as H
from sglang_spyre_backend import stf_resident as S


def enabled() -> bool:
    return os.environ.get("SPYRE_STF_RESIDENT", "0") == "1"


def rounds() -> int:
    return int(os.environ.get("SPYRE_STF_ROUNDS", "8"))


TREE_N = 16
DEPTH_BUCKET = 8


def split_taps(hidden, taps: int, n: int):
    """``[n, taps*H]`` verify taps -> per-tap ``[1, n, H]`` (one graph on the card: no eager view of a card tensor)."""
    h = hidden.shape[-1] // taps
    return [hidden[:, j * h : (j + 1) * h].reshape(1, n, h).contiguous() for j in range(taps)]


def pad_vocab(logits, vp: int):
    """``[R, V]`` -> ``[R, Vp]`` (zero columns; ``argmax_local`` masks columns >= valid)."""
    if logits.shape[-1] == vp:
        return logits
    return torch.cat([logits, logits.new_zeros(logits.shape[0], vp - logits.shape[-1])], dim=-1)


def resident_worker_cls(base):
    """``base`` = the Spyre DFlash worker class; returns its resident-segment subclass."""
    from sglang_spyre_backend import stf_e3 as E

    class SpyreDFlashResidentWorker(base):
        def __init__(self, server_args, gpu_id, nccl_port, target_worker):
            self.stf_rounds = rounds()
            super().__init__(server_args, gpu_id, nccl_port, target_worker)
            if self.tree_n != TREE_N:
                raise ValueError(f"STF-R E3 needs SPYRE_DFLASH_TREE={TREE_N} and --speculative-num-draft-tokens {TREE_N}")
            self._stf = None  # per-request resident state
            self.stf_stats = dict(segments=0, rounds=0, committed=0, host_reads=0)

        def _max_rows(self):
            # no-move drafter context: 16 slots per round (holes masked); compaction is a later step
            return int(os.environ.get("SPYRE_STF_DRAFT_ROWS", str(16 * 512)))

        def forward_batch_generation(self, batch, on_publish=None, pp_proxy_tensors=None):
            extend = batch.forward_mode.is_extend() or batch.is_extend_in_batch
            if extend or batch.forward_mode.is_idle():
                self._stf = None  # a new prefill (bs 1): the resident state restarts with the next segment
                n_save = self.tree_n
                self.tree_n = 0
                try:
                    return super().forward_batch_generation(batch, on_publish=on_publish,
                                                            pp_proxy_tensors=pp_proxy_tensors)
                finally:
                    self.tree_n = n_save
            original = torch.Tensor.record_stream
            torch.Tensor.record_stream = lambda self, stream: None
            try:
                return self._forward_resident(batch, on_publish)
            finally:
                torch.Tensor.record_stream = original
                H.clear_round()

        # -- one segment ------------------------------------------------------------------------------------
        def _reserve_kv(self, batch, need: int):
            """Extend the request's KV reservation to ``need`` slots through sglang's own spec-decode allocator
            (``alloc_for_spec_decode``: writes req_to_token, bumps ``kv_allocated_len``, so the scheduler's
            accounting and the final free stay right)."""
            from sglang.srt.mem_cache.allocation import alloc_for_spec_decode

            req = batch.reqs[0]
            cur = int(req.kv.kv_allocated_len)
            if cur >= need:
                return
            cur_cpu = torch.tensor([cur], dtype=torch.int64)
            nxt_cpu = torch.tensor([need], dtype=torch.int64)
            dev = batch.req_pool_indices.device
            alloc_for_spec_decode(batch.tree_cache, batch.req_to_token_pool, reqs=batch.reqs,
                                  req_pool_indices=batch.req_pool_indices, cur_kv_lens=cur_cpu.to(dev),
                                  cur_kv_lens_cpu=cur_cpu, nxt_kv_lens=nxt_cpu.to(dev), nxt_kv_lens_cpu=nxt_cpu,
                                  num_needed_tokens=need - cur, batch=batch)

        def _setup(self, batch):
            from sglang.srt.runtime_context import get_parallel

            target = self.target_worker.model_runner.model
            d = self._drafter
            embed = target.get_input_embeddings()
            vocab = int(getattr(embed, "org_vocab_size", embed.weight.shape[0]))
            world, rank = int(get_parallel().tp_size), int(get_parallel().tp_rank)
            # card or host follows where the target's head lives (drafter_debugger's rule; the Spyre engine runs with
            # device="cpu" while its weights sit on the card)
            lm = target.lm_head
            head_t = getattr(lm, "padded_weight_t", None)
            on_card = head_t is not None and head_t.device.type == "spyre"
            dev = head_t.device if on_card else torch.device("cpu")
            if not on_card:
                head_t = None
            tp = None
            if world > 1:
                from torch.distributed._functional_collectives import _resolve_group_name

                tp = (_resolve_group_name(get_parallel().tp_group.device_group), world)
            shard = vocab // world if world > 1 else vocab
            vp = int(head_t.shape[1]) if head_t is not None else None
            vc = [S.vocab_consts(world, rank, shard, vocab, self.tree_k, vp=vp)]
            # the target's own embedding shard (rows = this rank's ids; no padded copy)
            table = embed.weight.detach() if on_card else embed.weight.detach().to("cpu")
            if head_t is None:
                host_lm = lm.weight.detach().to("cpu")
                full_lm = host_lm if world == 1 else None
                if full_lm is None:  # host run at TP > 1: this rank's rows sit at [0, shard)
                    full_lm = torch.zeros(vocab, host_lm.shape[1], dtype=host_lm.dtype)
                    full_lm[rank * shard : rank * shard + host_lm.shape[0]] = host_lm[: min(shard, host_lm.shape[0])]
                shards = E.shard_tables(full_lm, d.pred_table, d.succ_table, vc)
            else:
                sh0 = E.shard_tables(torch.zeros(vocab, 1), d.pred_table, d.succ_table, vc)[0]
                shards = [E.ShardTables(head_t, sh0.pred, sh0.succ)]
            rd = E.ResidentDrafter(d, vc, shards, n=TREE_N, k=self.tree_k, device=dev, tp=tp)
            ac = S.adaptive_consts(TREE_N, d.block - 1, self.tree_k, e8=d.block, row_offset=1)
            # Qwen3.5's full-attention decoder layer owns its rotary_emb / head_dim (spyre_self_attention's self)
            att = None
            for layer in target.model.layers:
                for obj in (layer, getattr(layer, "self_attn", None)):
                    if obj is not None and hasattr(obj, "rotary_emb") and hasattr(obj, "head_dim"):
                        att = obj
                        break
                if att is not None:
                    break
            if att is None:
                raise RuntimeError("STF-R E3: no attention layer with a rotary_emb in the target")
            rope, hd = att.rotary_emb, int(att.head_dim)
            comp = (lambda f: torch.compile(f, backend="inductor", fullgraph=True, dynamic=False)) if on_card else None
            prog = S.StaticRoundProgram(S.DEFAULT_TREE16, 1, self.stf_rounds, vc, [table], rope_dim=2 * hd,
                                        k=self.tree_k, adaptive=ac, draft_cands=True, tp=tp, compile_fn=comp,
                                        device=dev)
            self._stf = dict(rd=rd, prog=prog, vc=vc, rope=rope, hd=hd, prev=None, carry=None, last_taps=None,
                             slot_pos=d.slot_pos.clone(), p0_prev=None, layouts={})

        def _forward_resident(self, batch, on_publish):
            from sglang.srt.managers.scheduler import GenerationBatchResult
            from sglang.srt.speculative import dflash_worker_v2 as up
            from sglang.srt.speculative.dflash_info import DFlashVerifyInput

            from sglang_spyre_backend import gdn_tree_delta as dl

            if len(batch.seq_lens) != 1:
                raise NotImplementedError("STF-R E3: batch size 1 only")
            t0 = time.perf_counter()
            if self._drafter is None:
                self._build_drafter()
            if self._drafter.embed is None:
                self._load_host_embed()
            if self._stf is None:
                self._setup(batch)
            stf, n, device = self._stf, TREE_N, self.device
            rd, prog, d = stf["rd"], stf["prog"], self._drafter
            R = self.stf_rounds
            prefix_lens = batch.seq_lens
            p0 = int(prefix_lens.to("cpu")[0])
            bonus = int(batch.spec_info.bonus_tokens.reshape(-1).to("cpu")[0])
            if stf["prev"] is not None and stf["p0_prev"] is not None:  # rebase the carried offset (host-known)
                pv = stf["prev"]
                stf["prev"] = (pv[0], pv[1], pv[2] - float(p0 - stf["p0_prev"]))
            # per-segment host setup: drafter window thresholds + RoPE tables, target RoPE table, mask layouts
            rd.start_segment(R, stf["slot_pos"], [p0])
            rot_tab = H.target_rot_table(stf["rope"].cos_sin_cache, stf["hd"], [p0], prog.jrows, margin=0,
                                         dtype=torch.float16 if prog.device.type == "spyre" else torch.float32)
            rec0 = torch.zeros(1, 64, dtype=torch.float16)
            rec0[0, :3] = torch.tensor(S.encode_token(bonus, prog.v[0].shard), dtype=torch.float16)
            st = prog.start_segment(rec0, rot_tab)
            stf["st"], stf["p0"] = st, p0  # (tests read the live segment state; the round itself never does)
            self._reserve_kv(batch, p0 + n * R)  # the segment's 16*N no-move slots (the scheduler reserves 2*16)
            locs_all = up.assign_extend_cache_locs_func(
                req_pool_indices=batch.req_pool_indices, req_to_token=self.model_runner.req_to_token_pool.req_to_token,
                start_offset=prefix_lens, end_offset=prefix_lens + n * R, batch_size=1, draft_token_num=n * R,
                device=device)
            chain = list(range(-1, n - 1))
            chain_mask = torch.zeros(n, n, dtype=torch.bool)
            for i in range(n):
                chain_mask[i, : i + 1] = True
            draws = []
            backend = self.model_runner.attn_backend
            mdtype = next(self.target_worker.model_runner.model.parameters()).dtype

            def draft_fn(st_, anchor, kk):
                if stf["prev"] is None:
                    z = torch.zeros(1, 64, dtype=torch.float16)
                    pv, feats = (z, z, torch.zeros(1, 1, dtype=torch.float16)), d.last_row[0].expand(n, -1)
                else:
                    pv, feats = stf["prev"], stf["last_taps"]
                draws.append((d.cursor, pv))
                split = split_taps(feats.to(d.dtype), self.dflash_cfg.taps, n)
                return rd.draft(anchor, st_.rec, st_.delta, pv, split)

            def mask_fn(seg_mask):
                def build(host_stacks):
                    nb, q, bs_ = host_stacks[0].shape
                    key = (nb, q, bs_, p0)
                    lay = stf["layouts"].get(key)
                    if lay is None:
                        lay = stf["layouts"][key] = H.mask_layout([p0], prog.slots, n, q, nb, bs_, dtype=mdtype)
                    m = H.target_mask_stacks(seg_mask.to(mdtype), lay.prefix, lay.place, lay.rowmap, lay.neg, nb, bs_)
                    return [m[0]]
                return build

            def verify_fn(emb, mask, rope, slot_base, kk):
                ctx = prog.round_ctx
                prev_sels = st.records[-1][4] if st.records else None
                fold = None
                plan = dl.DevicePlan(1, n, ctx["lagsel"], ctx["anc5"], ctx["strict5"],
                                     *(prev_sels if prev_sels is not None else (None, None, None)),
                                     depth=DEPTH_BUCKET, fold_lagsel=fold)
                if prev_sels is not None:
                    ec, fc, gx = S.fold_lagsel_consts(1, n, n)
                    plan.fold_lagsel = S.fold_lagsel(ctx["lagsel"], prev_sels[2], ec, fc, gx)
                dbg = set(os.environ.get("STF_E3_HOSTDBG", "").split(","))  # host-run bisection only
                ids_h = par_h = dep_h = None
                if dbg - {""}:
                    dt_ = ctx["dtok"].to("cpu").float()
                    sh_ = prog.v[0].shard
                    ids_h = [int(dt_[0, 0, i]) * sh_ + 64 * int(dt_[0, 1, i]) + int(dt_[0, 2, i]) for i in range(n)]
                    par_h = [int(x) for x in ctx["par"][0, :n].to("cpu")]
                    dep_h = [int(x) for x in ctx["dep"][0, :n].to("cpu")]
                H.set_round(rot=None if "pos" in dbg else rope.reshape(n, 2, 2, -1),
                            mask_stacks=None if "mask" in dbg else mask_fn(mask),
                            gdn_plan=None if "gdn" in dbg else plan, embeds=None if "ids" in dbg else emb)
                self._stf_dbg = (ids_h, par_h, dep_h)
                base = prefix_lens + slot_base
                locs = locs_all[slot_base : slot_base + n]
                kv_plan = self.target_worker.model_runner.runner_ids.plan(
                    req_pool_indices=batch.req_pool_indices, seq_lens=base,
                    seq_lens_cpu=torch.tensor([p0 + slot_base], dtype=torch.int64), write_virtual=locs, read_extent=n)
                tmask = chain_mask
                if "mask" in dbg:  # host tree mask over this round's rows only (round 0 has no earlier slots)
                    tmask = torch.zeros(n, n, dtype=torch.bool)
                    for i in range(n):
                        j = i
                        while j >= 0:
                            tmask[i, j] = True
                            j = par_h[j]
                vin = DFlashVerifyInput(
                    draft_token=(torch.tensor(ids_h) if "ids" in dbg else torch.zeros(n, dtype=torch.int64)).to(device),
                    positions=((base + torch.tensor(dep_h)) if "pos" in dbg else (base + torch.arange(n))).to(
                        torch.int64).to(device),
                    draft_token_num=n, custom_mask=tmask.reshape(-1).to(device),
                    capture_hidden_mode=up.CaptureHiddenMode.FULL, iteration_ids=kv_plan)
                vin.spyre_tree_parents = [par_h if "gdn" in dbg else chain]  # else shapes only (DevicePlan)
                batch.out_cache_loc = locs
                sl_cpu, sl_sum, sl = batch.seq_lens_cpu, batch.seq_lens_sum, batch.seq_lens
                batch.seq_lens = base
                batch.seq_lens_cpu = torch.tensor([p0 + slot_base + n], dtype=torch.int64)
                batch.seq_lens_sum = p0 + slot_base + n
                fb, _ = vin.prepare_for_verify(batch, self.target_worker)
                if os.environ.get("STF_E3_SHAPES"):
                    print("STF_SHAPES", tuple(fb.input_ids.shape), tuple(getattr(fb, "positions", torch.empty(0)).shape),
                          tuple(fb.seq_lens.shape), fb.seq_lens.tolist(), getattr(fb.spec_info, "draft_token_num", None),
                          tuple(fb.out_cache_loc.shape), flush=True)
                batch.seq_lens, batch.seq_lens_cpu, batch.seq_lens_sum = sl, sl_cpu, sl_sum
                fb.mark_forward_metadata_ready()  # SGLang 1.0.1 form of skip_attn_backend_init=True
                out = self.target_worker.forward_batch_generation(batch=None, forward_batch=fb, is_verify=True)
                lo = out.logits_output
                stf["last_taps"] = lo.hidden_states.reshape(n, -1)
                stf["last_lo"] = lo
                lg = lo.next_token_logits.reshape(n, -1)
                # TP: the gathered full-vocab logits (target_argmax slices this rank's columns in-graph)
                return [lg if prog.tp is not None else pad_vocab(lg, prog.v[0].vp)]

            committed_before = st.delta
            for kk in range(R):
                st = prog.run_round(st, kk, draft_fn, verify_fn)
                dtok, path, rec, sel, sels, ex = st.records[-1]
                # GDN commit of this round's accepted row from the device selectors (no host step read)
                H.set_round(gdn_plan=dl.DevicePlan(1, n, prog.round_ctx["lagsel"], prog.round_ctx["anc5"],
                                                   prog.round_ctx["strict5"], *sels, depth=DEPTH_BUCKET))
                if self._need_mamba_verify_commit:
                    backend.update_mamba_state_after_mtp_verify(
                        last_correct_step_indices=torch.zeros(1, dtype=torch.int64, device=device),
                        mamba_track_indices=batch.mamba_track_indices, mamba_steps_to_track=None,
                        model=self.model_runner.model, req_pool_indices=batch.req_pool_indices[:1])
                stf["prev"] = (path, ex["dep"], st.delta - S._col(rec, prog.c.e4[3:4]) - 1)
            H.clear_round()
            del committed_before
            # ---- the one host read of the segment ----
            eos = getattr(self, "_stf_eos", None)
            toks = prog.readout(st, eos=None)[0]
            self.stf_stats["host_reads"] += 1
            offs = [0]
            for r_ in st.records:
                offs.append(offs[-1] + int(r_[2][0, 3]) + 1)
            total = offs[-1]
            # KV compaction: path node i of round k (slot 16k + i) -> position p0 + offs[k] + depth(i)
            locs = locs_all.reshape(-1)
            src, dst = [], []
            for k_, r_ in enumerate(st.records):
                pa, dp = r_[1][0], r_[5]["dep"][0]
                for i in range(n):
                    if pa[i] > 0:
                        s_i, d_i = k_ * n + i, offs[k_] + int(dp[i])
                        if s_i != d_i:
                            src.append(int(locs[s_i]))
                            dst.append(int(locs[d_i]))
            if src:
                self.model_runner.token_to_kv_pool.move_kv_cache(
                    torch.tensor(dst, dtype=torch.int64, device=locs.device),
                    torch.tensor(src, dtype=torch.int64, device=locs.device))
            # drafter slot positions validated this segment (draft j wrote round j-1's rows; draft 0 the carry)
            for j, (cur, _pv) in enumerate(draws):
                if j == 0:
                    if stf["carry"] is None:
                        continue
                    root, pa, dp = stf["carry"]
                else:
                    root, pa, dp = p0 + offs[j - 1], st.records[j - 1][1], st.records[j - 1][5]["dep"]
                for i in range(n):
                    if pa[0, i] > 0:
                        stf["slot_pos"][0, cur + i] = root + int(dp[0, i])
            stf["carry"] = (p0 + offs[len(st.records) - 1], st.records[-1][1], st.records[-1][5]["dep"])
            stf["p0_prev"] = p0
            bonus_next = toks[-1]
            self.stf_stats["segments"] += 1
            self.stf_stats["rounds"] += R
            self.stf_stats["committed"] += total
            width = n * R
            out_tokens = torch.zeros(1, width, dtype=torch.int64)
            # the segment's overshoot is discarded at the readout (lossless): stop at the request's first stop token
            # and at its max_new_tokens (the scheduler appends what a step returns)
            req = batch.reqs[0]
            sp = req.sampling_params
            keep = len(toks)
            left = int(sp.max_new_tokens) - len(req.output_ids) if sp.max_new_tokens is not None else keep
            keep = max(1, min(keep, left))
            if not getattr(sp, "ignore_eos", False):
                stops = set(int(x) for x in (getattr(req, "eos_token_ids", None) or ()))
                stops |= set(int(x) for x in (getattr(sp, "stop_token_ids", None) or ()))
                for j, t in enumerate(toks[:keep]):
                    if t in stops:
                        keep = j + 1
                        break
            self.stf_stats["overshoot"] = self.stf_stats.get("overshoot", 0) + (len(toks) - keep)
            toks = toks[:keep]
            total = keep
            out_tokens[0, :total] = torch.tensor(toks)
            commit_lens = torch.tensor([total], dtype=torch.int32, device=device)
            new_seq_lens = prefix_lens + total
            if on_publish is not None:
                on_publish(new_seq_lens)
            self._tree_log = dict(accept=total - 1, nodes=n, depth=R)
            next_draft_input = self._make_next_draft_input_decode(
                bonus_tokens=torch.tensor([bonus_next], dtype=torch.int64, device=device), new_seq_lens=new_seq_lens)
            self._draft_ms = 1e3 * (time.perf_counter() - t0)
            lo = stf["last_lo"]
            lo.hidden_states = None
            return GenerationBatchResult(
                logits_output=lo,
                next_token_ids=out_tokens.reshape(-1).to(device), accept_lens=commit_lens, can_run_cuda_graph=False,
                next_draft_input=next_draft_input, speculative_num_draft_tokens=width, new_seq_lens=new_seq_lens)

    return SpyreDFlashResidentWorker


__all__ = ["enabled", "pad_vocab", "resident_worker_cls", "rounds", "split_taps"]
