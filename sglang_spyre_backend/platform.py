"""SpyreSRTPlatform — SGLang SRT backend for IBM Spyre AIU."""

from sglang.srt.platforms.interface import PlatformCapabilities, SRTPlatform

from sglang_spyre_backend.device import SpyreDeviceMixin


def _numa_core_split(ranks: int, sysfs: str = "/sys/devices/system") -> str | None:
    """``SGLANG_CPU_OMP_THREADS_BIND`` value giving each rank an equal slice of one
    NUMA node's physical cores (first hyperthread of each core), e.g. TP4 on two
    24-core nodes -> ``0-11|12-23|24-35|36-47``. None if the layout does not split
    evenly (ranks not a multiple of the node count) or sysfs is unreadable."""
    import glob
    import os

    def parse(s):
        out = []
        for part in s.strip().split(","):
            if "-" in part:
                a, b = part.split("-")
                out.extend(range(int(a), int(b) + 1))
            elif part:
                out.append(int(part))
        return out

    try:
        nodes = []
        for path in sorted(glob.glob(f"{sysfs}/node/node[0-9]*/cpulist"),
                           key=lambda p: int(p.split("node")[-1].split("/")[0])):
            cpus = []
            for c in parse(open(path).read()):
                sib = f"{sysfs}/cpu/cpu{c}/topology/thread_siblings_list"
                if not os.path.exists(sib) or min(parse(open(sib).read())) == c:
                    cpus.append(c)
            if cpus:
                nodes.append(cpus)
    except OSError:
        return None
    if not nodes or ranks % len(nodes):
        return None
    per_node = ranks // len(nodes)
    slices = []
    for cpus in nodes:
        n = len(cpus) // per_node
        if n == 0:
            return None
        for i in range(per_node):
            chunk = cpus[i * n:(i + 1) * n]
            slices.append(f"{chunk[0]}-{chunk[-1]}" if chunk == list(range(chunk[0], chunk[-1] + 1))
                          else ",".join(map(str, chunk)))
    return "|".join(slices)


def _install_exact_chunk_fill() -> None:
    """Charge the chunked-prefill budget in exact tokens, as vLLM's scheduler does (SGLANG_SPYRE_EXACT_CHUNK_FILL,
    default on).

    vLLM's --max-num-batched-tokens is one budget for the whole step: a chunk takes 512 minus the running decode
    tokens, at any token boundary (spyre-inference 3e880fc serves the parity recipe this way). SGLang's PrefillAdder
    instead floors a chunk to a whole page: with --enable-mixed-chunk and 3 running decodes the 509-token budget
    becomes a 384-token chunk at page 128 (71 of the cics_like trace's mixed steps), so a long prompt takes more,
    smaller steps. SGLang's own exact-fill mode (SGLANG_EXACT_CHUNK_FILL, PrefillAdder.exact_chunk_fill) is that
    accounting; upstream gates it to gfx95 only, so enable it here. Radix still matches page-aligned prefixes.
    """
    import os

    if os.environ.get("SGLANG_SPYRE_EXACT_CHUNK_FILL", "1") != "1":
        return
    try:
        from sglang.srt.environ import envs
        from sglang.srt.managers import schedule_policy
    except ImportError:
        return
    if getattr(schedule_policy._use_exact_chunk_fill, "_spyre", False):
        return

    def _use_exact_chunk_fill() -> bool:
        return bool(envs.SGLANG_EXACT_CHUNK_FILL.get())

    _use_exact_chunk_fill._spyre = True
    schedule_policy._use_exact_chunk_fill = _use_exact_chunk_fill


class SpyreSRTPlatform(SRTPlatform, SpyreDeviceMixin):
    """SGLang SRT platform for IBM Spyre AIU accelerator.

    Execution model:
    - No CUDA graph capture/replay
    - FP16 compute, matching the current spyre-inference compatibility contract
    - KV cache lives on Spyre in a dense slot-major layout and uses indirect access
    - TP>=1 (fp16; TP is the whole comms world, no DP/PP), ported from
      spyre-inference: one scheduler process per card, spyreccl collectives
    - Static shapes only (Spyre Inductor cannot handle SymInt)
    """

    # SGLang 0.5.23 reads these instead of support_cuda_graph() & co.: no Triton,
    # no graph capture, no piecewise graphs, no HiCache kernels, no PyNccl.
    capabilities = PlatformCapabilities()

    # ------------------------------------------------------------------
    # Configuration lifecycle
    # ------------------------------------------------------------------

    def apply_server_args_defaults(self, server_args) -> None:
        """Apply Spyre-specific defaults after ServerArgs parsing."""
        # device="spyre": the body and the KV cache on the card, SGLang's index tensors on the host (device_mode).
        from sglang_spyre_backend import device_mode

        device_mode.apply_device_default(server_args)

        # Disable CUDA graph — Spyre uses eager execution
        if not server_args.disable_cuda_graph:
            server_args.disable_cuda_graph = True

        # Match spyre-inference: float16 is the supported model/cache dtype.
        if getattr(server_args, "dtype", "auto") == "auto":
            server_args.dtype = "float16"

        # BERT-family pooling models (encoder.py): whole prompts, no KV cache.
        if getattr(server_args, "is_embedding", False):
            from sglang_spyre_backend.encoder import apply_encoder_server_defaults

            apply_encoder_server_defaults(server_args)
        elif getattr(server_args, "json_model_override_args", None):
            from sglang_spyre_backend.hf_adapters import uses_hf_adapters

            if uses_hf_adapters(server_args):
                if server_args.enable_multimodal is True:
                    raise ValueError("hf_adapters generation supports text inputs only")
                if server_args.enable_multimodal is None:
                    server_args.enable_multimodal = False

        # The synchronized paged backend is the production-comparable path.
        if getattr(server_args, "attention_backend", None) is None:
            server_args.attention_backend = "spyre_paged"

        # spyre-inference's default KV block size (platform._DEFAULT_BLOCK_SIZE, #746):
        # a power of two and a multiple of the 64-element stick.
        if getattr(server_args, "page_size", None) is None:
            server_args.page_size = 128

        # spyre-inference's default prefill bucket (platform._DEFAULT_PREFILL_BUCKET): prompts prefill in chunks of
        # 512 tokens. SGLang's own default comes from device memory, here the host's (4,096 to 16,384), which the
        # card compiles far more slowly and whose attention staging buffers the KV budget would have to reserve.
        if not getattr(server_args, "is_embedding", False) and (
            getattr(server_args, "chunked_prefill_size", None) is None
        ):
            server_args.chunked_prefill_size = 512

        # spyre-inference keeps every layer's KV in one paged cache and applies a
        # layer's sliding window in its attention mask (#1317, #752); this backend
        # owns the pages the same way, so SGLang's separate SWA pool is not used.
        if hasattr(server_args, "disable_hybrid_swa_memory"):
            server_args.disable_hybrid_swa_memory = True

        # Spyre runs each step synchronously, so SGLang's overlap scheduler has no
        # device time to hide host work behind; it only launches one speculative
        # decode step past a request's last token. vLLM's spyre-inference engine
        # steps synchronously too.
        if hasattr(server_args, "disable_overlap_schedule"):
            # Exception: the BERT-family encoder can defer its pooled-row copy one step
            # (encoder.py, SGLANG_SPYRE_ENCODER_OVERLAP=1), so the overlap scheduler's host
            # work runs while the card computes the next step.
            import os

            encoder_overlap = getattr(server_args, "is_embedding", False) and (
                os.environ.get("SGLANG_SPYRE_ENCODER_OVERLAP") == "1"
            )
            server_args.disable_overlap_schedule = not encoder_overlap

        # spyre-inference's TorchSpyreScheduler (SPYRE_MAX_NUM_PARTIAL_PREFILLS, default 1) lets
        # one sequence prefill per step: prefill attention runs one kernel per sequence padded to
        # its own query bucket, so topping a batch up with a short chunk of the next prompt costs
        # a full-width prefill, and that prompt then misses the prefix its predecessor is still
        # writing. SGLang's equivalent cap is prefill_max_requests (the continuing chunk counts).
        # Speculative serving keeps SGLang's admission: its batched verify paths fill the decode batch at once.
        if not getattr(server_args, "is_embedding", False) and getattr(
            server_args, "speculative_algorithm", None
        ) is None and getattr(server_args, "prefill_max_requests", 0) is None:
            import os

            cap = int(os.environ.get("SPYRE_MAX_NUM_PARTIAL_PREFILLS", "1"))
            if cap > 0:
                server_args.prefill_max_requests = cap

        # The first request traces and compiles every decoder block; raise the
        # watchdog so that warmup does not count as a hung forward.
        if getattr(server_args, "watchdog_timeout", 300) < 3600:
            server_args.watchdog_timeout = 3600

        # Deterministic CP-SAT plans (spyre_compile_guard) only where they are needed: the GDN delta verify of
        # Qwen3.5-style hybrids lowers wrongly under some multi-worker plans. Every other model compiles with
        # torch-spyre's default planner, as vLLM does. Set before the ranks spawn; they inherit it.
        import os

        if "SPYRE_COMPILE_DETERMINISTIC" not in os.environ and _gdn_model(server_args):
            os.environ["SPYRE_COMPILE_DETERMINISTIC"] = "1"

        self._configure_tensor_parallel(server_args)

    @staticmethod
    def _configure_tensor_parallel(server_args) -> None:
        """Validate a TP layout Spyre can serve and prepare the per-rank spawn.

        Same rules as spyre-inference (platform.py check_and_update_config): the
        lowered collectives reduce over the whole comms world, so TP must be the
        world (no DP/PP/multi-node), and torch-spyre's all_reduce is fp16 only.
        """
        import os

        from sglang_spyre_backend.device import TP_SIZE_ENV

        tp = int(getattr(server_args, "tp_size", 1) or 1)
        os.environ[TP_SIZE_ENV] = str(tp)
        _pin_cards_for_job(tp)
        # TP4 host defaults (Granite-3.3-8B TP4 bs4: NUMA bind 1.04-1.06x, all-reduce ranges a further 1.02-1.04x
        # tok/s); both before the thread split and the rank spawn.
        bound = _bind_to_card_numa_node(tp)
        ranges = _apply_allreduce_ranges(tp, model=_model_key(server_args) if tp == 4 else None)
        if bound is not None or ranges:
            import sys

            # stderr, as the device-selection line: server logging is not configured yet here.
            print(
                f"Spyre TP4 host defaults: numa_node={bound and bound[0]} cores={bound and bound[1]} "
                f"allreduce_ranges={ranges} rsag_from={os.environ.get('COLL_ALLREDUCE_REDUCESCATTERALLGATHER_RANGE')} "
                "(opt out: SPYRE_NUMA_BIND=0, SPYRE_TP4_AR_RANGES=0)",
                file=sys.stderr, flush=True,
            )
        # Spawn threads: split the host cores (the bound node's, unless SPYRE_NUM_CPUS is set) across the ranks.
        try:
            from sglang_spyre_backend.threading_config import configure_threading

            configure_threading(worker_count=tp, cpu_count=bound and bound[1])
        except Exception as exc:
            import logging

            logging.getLogger(__name__).warning("Spyre threading config skipped: %s", exc)
        if tp == 1:
            return

        def _get(name, default=None):
            return getattr(server_args, name, default)

        problems = []
        for name in ("dp_size", "pp_size", "nnodes", "attn_cp_size", "ep_size", "moe_dp_size"):
            if int(_get(name, 1) or 1) != 1:
                problems.append(f"{name}={_get(name)} (must be 1)")
        if int(_get("base_gpu_id", 0) or 0) != 0 or int(_get("gpu_id_step", 1) or 1) != 1:
            problems.append("base_gpu_id/gpu_id_step must be 0/1 so the card index equals the TP rank")
        for name in ("enable_dp_attention", "enable_dp_lm_head", "enable_symm_mem"):
            if _get(name, False):
                problems.append(f"{name} is not supported")
        if _get("dtype", "float16") not in ("float16", "half"):
            problems.append(f"dtype={_get('dtype')} (Spyre all_reduce is float16 only at TP>1)")
        if problems:
            raise ValueError(
                f"SpyreSRTPlatform: unsupported --tp-size {tp} configuration: "
                + "; ".join(problems)
            )
        # Route every scheduler Process.start() through reindex_device_id so each
        # rank inherits its own RANK/LOCAL_RANK/WORLD_SIZE (device.py).
        os.environ["SGLANG_ONE_VISIBLE_DEVICE_PER_PROCESS"] = "1"
        # SGLang's CPU path (device="cpu") binds each rank's OMP threads and refuses
        # more ranks than NUMA nodes unless the binding is explicit
        # (utils/numa_utils.py). Give each rank an equal share of one node's
        # physical cores.
        if not os.environ.get("SGLANG_CPU_OMP_THREADS_BIND"):
            bind = _numa_core_split(tp)
            if bind:
                os.environ["SGLANG_CPU_OMP_THREADS_BIND"] = bind

    # ------------------------------------------------------------------
    # Subsystem factory methods
    # ------------------------------------------------------------------

    def get_default_attention_backend(self) -> str:
        return "spyre_paged"

    def get_graph_runner_cls(self):
        # Spyre runs eager (capabilities.graph_capture is False); None keeps the
        # in-tree selection, which is graph_runner=None.
        return None

    def get_kv_pool_cls(self, *, kind):
        # SGLang 0.5.23 replaced get_{mha,mla,dsa}_kv_pool_cls with this and
        # requires a subclass of the in-tree pool for that kind. Only MHA has a
        # Spyre pool; MLA/DSA models are not served (None = in-tree class).
        if kind == "mha":
            from sglang_spyre_backend.memory_pool import SpyreMHATokenToKVPool

            return SpyreMHATokenToKVPool
        return None

    def get_paged_allocator_cls(self) -> type:
        # SGLang's PagedTokenToKVPoolAllocator.alloc_extend/alloc_decode dispatch
        # Triton kernels, which crash on Spyre ("0 active drivers" — no Triton
        # backend). SpyrePagedAllocator overrides just those two with torch-native
        # equivalents that keep the exact page-aligned slot layout. Only used at
        # page_size>1 (the "spyre_paged" path); page_size=1 uses the non-paged
        # torch allocator, so the dense "spyre" backend is unaffected.
        from sglang_spyre_backend.paged_allocator import SpyrePagedAllocator

        return SpyrePagedAllocator

    def get_piecewise_backend_cls(self):
        # Piecewise torch.compile is not used on Spyre (capabilities.piecewise_graph
        # is False); None keeps the in-tree default, as the 0.5.23 base does.
        return None

    # ------------------------------------------------------------------
    # Speculative decoding (EAGLE-4 through the eagle-harness plugin,
    # eagle_harness_port.py)
    # ------------------------------------------------------------------

    def supports_speculative_algorithm(self, algorithm: str) -> bool:
        from sglang_spyre_backend import dflash_worker
        from sglang_spyre_backend.eagle_harness_port import is_harness

        if str(algorithm).upper() == "DFLASH" and dflash_worker.enabled():
            dflash_worker.install()
            return True
        return is_harness(algorithm)

    def supports_speculative_draft_attention_backend(self, algorithm: str, backend: str) -> bool:
        # DFLASH (SPYRE_DFLASH=1): the Spyre drafter keeps its own caches, so no draft runner ever uses this
        # backend; sglang's argument resolution still asks for one.
        return str(algorithm).upper() == "DFLASH" and backend in ("spyre_paged", "spyre")

    def get_default_speculative_draft_attention_backend(self, algorithm: str) -> str:
        if str(algorithm).upper() == "DFLASH":
            return "spyre_paged"
        raise NotImplementedError(algorithm)

    def get_speculative_worker_cls(self, algorithm: str):
        # The harness registers its own worker (EagleHarnessWorker) with sglang's
        # speculative registry; the Spyre forms of its kernels are module rebinds.
        return None

    def get_speculative_graph_runner_cls(self, algorithm: str, phase: str):
        return None  # eager draft (capabilities.graph_capture is False anyway)

    def get_speculative_cache_locs_fn(self):
        from sglang_spyre_backend.eagle_harness_port import assign_extend_cache_locs_torch

        return assign_extend_cache_locs_torch

    # ------------------------------------------------------------------
    # Capability flags
    # ------------------------------------------------------------------

    def support_cuda_graph(self) -> bool:
        return False

    def support_piecewise_cuda_graph(self) -> bool:
        return False

    def support_mamba_cache_extra_buffer(self) -> bool:
        # SGLang's mamba radix cache (extra_buffer): SpyreGDNAttnBackend writes the track snapshots (host extend /
        # decode, card decode / prefill / verify commit) and keeps card states coherent across its slot ops.
        return True

    def supports_fp8(self) -> bool:
        # Spyre 1.5 supports FP8 at the hardware level, but the current
        # spyre-inference stack does not yet expose FP8 quantization.
        return False

    def is_pin_memory_available(self, device=None) -> bool:
        # Spyre uses its own allocator; pin_memory is a no-op.
        return False

    # ------------------------------------------------------------------
    # Initialization
    # ------------------------------------------------------------------

    def init_backend(self) -> None:
        """Initialize the Spyre device backend in this worker.

        Mirrors spyre-inference's TorchSpyreWorker.init_device() sequence:

          1. Set RANK/WORLD_SIZE/LOCAL_RANK/LOCAL_WORLD_SIZE env vars BEFORE
             importing torch_spyre — libspyre_comms.so reads them at dlopen
             time. Skipping this step makes torch.bmm / F.linear crash with
             a meta_tensor no_dispatch AssertionError on the first call.

          2. Call torch_spyre._autoload() which registers the "spyre"
             PrivateUse1 device, exposes torch.spyre.* APIs, registers
             eager kernels for aten.bmm / aten.mm / etc. (each wrapped
             with torch.compile internally), and registers the spyreccl
             distributed backend.

          3. Pin this worker's device.

          4. Register the attention backends + on-device ops (safe here;
             sglang.srt is fully imported by now).

          5. Install the max-on-Spyre custom ops + weight-placement hook
             (no-op unless device="spyre").

          6. Patch torch._inductor.decomposition with the Spyre addmm
             decomposition. Workaround for torch-spyre issue #1420 —
             without it, the first FX graph trace crashes. Runs last: the
             table only needs to exist before the first forward.

        SINGLE-TENANT GUARD: the Spyre AIU is a single-tenant VFIO device — only
        one OS process may open it. SGLang calls init_backend() at *module import*
        of model_executor.model_runner (model_runner.py:244), which runs in BOTH
        the parent Engine process and the spawned scheduler subprocess. If both
        open the card, the second dies with "Device or resource busy". So we open
        the device ONLY in the worker (scheduler) process and make this a no-op in
        the main/parent process — exactly the discipline spyre-inference uses
        (platform.py: `if multiprocessing.current_process().name != "MainProcess"`).
        """
        import multiprocessing
        import os

        # SINGLE-TENANT GUARD: do not open the card in the parent ("MainProcess").
        # The scheduler runs as an mp.Process named "Process-N"; only it should
        # hold the device. (Idempotent across re-imports within the worker.)
        if multiprocessing.current_process().name == "MainProcess":
            return
        if getattr(self, "_spyre_backend_inited", False):
            return

        # 1. spyreccl env vars (must be set before torch_spyre import). At TP>1
        #    reindex_device_id gave this process its rank at spawn; the
        #    setdefaults are the TP=1 fallback.
        from sglang_spyre_backend.device import spyre_tp_size

        os.environ.setdefault("TORCH_DEVICE_BACKEND_AUTOLOAD", "0")
        os.environ.setdefault("RANK", "0")
        os.environ.setdefault("WORLD_SIZE", "1")
        os.environ.setdefault("LOCAL_RANK", "0")
        os.environ.setdefault("LOCAL_WORLD_SIZE", "1")
        tp = spyre_tp_size()
        local_rank = int(os.environ["LOCAL_RANK"])
        # A wrong comms env SEGVs inside libsenlib on the first device op, so
        # fail here, before the card is opened, with a readable error.
        if int(os.environ["WORLD_SIZE"]) != tp or not 0 <= local_rank < tp:
            raise RuntimeError(
                f"Spyre comms env mismatch: WORLD_SIZE={os.environ['WORLD_SIZE']} "
                f"LOCAL_RANK={local_rank} but tp_size={tp}"
            )

        # 2. torch_spyre autoload
        import torch
        import torch_spyre

        torch_spyre._autoload()

        # 3. pin device + ensure the device-module stubs are present
        if hasattr(torch, "spyre"):
            # Which physical card this rank opens: flex maps the rank through SPYRE_DEVICES to
            # AIU_WORLD_RANK_<index> (flex getPCIeAddressForRank); without SPYRE_DEVICES rank r
            # opens card r. Logged as spyre-inference's worker does (worker.py init_device).
            devices = os.environ.get("SPYRE_DEVICES")
            if os.environ.get("SPYRE_REQUIRE_PINNED_CARDS") == "1" and not devices:
                # Multi-tenant hosts: an unpinned TP rank 0 lands on card 0, whoever holds it.
                raise RuntimeError("SPYRE_REQUIRE_PINNED_CARDS=1 but SPYRE_DEVICES is not set")
            picked = devices.split(",")[local_rank].strip() if devices else str(local_rank)
            import sys as _sys

            print(
                f"Spyre device selection: local_rank={local_rank} SPYRE_DEVICES={devices!r} "
                f"AIU_WORLD_SIZE={os.environ.get('AIU_WORLD_SIZE')} "
                f"SPYRE_COMMS_SESSION_DIR={os.environ.get('SPYRE_COMMS_SESSION_DIR')} "
                f"pcie_address={os.environ.get(f'AIU_WORLD_RANK_{picked}', 'unknown')}",
                file=_sys.stderr, flush=True,
            )
            if os.environ.get("SPYRE_DEVICE_SELECTION_ONLY") == "1":
                # Dry run of a launch form: report every rank's card and stop before opening it.
                raise SystemExit("SPYRE_DEVICE_SELECTION_ONLY=1: stopping before the card opens")
            # spyre-inference pins the card before building spyreccl
            # (spyre_worker.py init_device); each rank owns card LOCAL_RANK.
            torch.spyre.set_device(local_rank)
            # persistent per-rank inductor cache (SPYRE_INDUCTOR_CACHE_ROOT; delta_lander 2026-11-26)
            from sglang_spyre_backend import spyre_compile_guard as _scg

            _scg.per_rank_cache(local_rank)
            from sglang_spyre_backend import _install_device_module_stubs

            _install_device_module_stubs(torch.spyre)
            # Eagerly CLAIM the single-tenant card in THIS worker process. set_device
            # only records the index; the VFIO open is lazy (first tensor op). Pinning
            # it here makes the worker the deterministic owner before any forward runs.
            # NOTE: the real cure for the parent-vs-worker "Device or resource busy"
            # race is keeping torch_spyre's autoload OFF in the parent — set
            # TORCH_DEVICE_BACKEND_AUTOLOAD=0 in the environment before the parent
            # imports anything (activate() sets it, but only if it runs before any
            # other import of torch_spyre / torch.spyre).
            try:
                _ = torch.zeros(1, device="spyre")
            except Exception:
                pass

        # 4. Register the attention backends + on-device ops NOW (safe here:
        #    init_backend runs after sglang.srt is fully imported, unlike
        #    activate() which runs mid-import). Side-effect imports.
        try:
            import sglang_spyre_backend.register  # noqa: F401
        except Exception:
            import logging

            logging.getLogger(__name__).exception(
                "Spyre op/backend registration failed"
            )

        # 5. Max-on-Spyre wiring: register MultiPlatformOp Spyre forwards
        #    (RMSNorm/SiluAndMul/RoPE) and install a post-load hook that moves
        #    Linear weights onto Spyre and modifies the model body
        #    (see bodify_model_for_spyre). The hook is a no-op unless the user
        #    selected device="spyre" — modes 2/3 are unaffected. Idempotent.
        try:
            from sglang_spyre_backend.custom_ops import install as _install_max_on_spyre

            _install_max_on_spyre()
        except Exception:
            import logging

            logging.getLogger(__name__).exception(
                "Spyre custom-op installation failed (max-on-Spyre disabled)"
            )

        # TP collectives on Spyre tensors + spyreccl process groups. Before the
        # scheduler builds its groups (scheduler.py -> init_parallel_runtime).
        from sglang_spyre_backend.distributed import install as _install_distributed

        _install_distributed()

        _install_exact_chunk_fill()

        # Plain-temperature sampling without torch.multinomial (spyre-inference samples on host kernels too).
        from sglang_spyre_backend import host_sampling as _host_sampling

        _host_sampling.install()

        self._spyre_backend_inited = True

        # 6. addmm decomposition workaround (torch-spyre issue #1420).
        #    Runs last, after registration — the decomposition table only
        #    needs to be in place before the first FX graph trace, which
        #    happens on the first forward, not during init.
        try:
            import torch._inductor.decomposition
            from torch_spyre._inductor.decompositions import spyre_decompositions

            for op, impl in spyre_decompositions.items():
                if "addm" in op.name():
                    torch._inductor.decomposition.decompositions[op] = impl
        except ImportError:
            pass

    # ------------------------------------------------------------------
    # MultiPlatformOp dispatch
    # ------------------------------------------------------------------

    def get_dispatch_key_name(self) -> str:
        return "spyre"


def _pin_cards_for_job(tp: int) -> None:
    """A job on a subset of a host's cards, as spyre-inference's parallel runner launches one
    (tests/plugin/spyre_testing_plugin/parallel.py ``job_env``): ``SPYRE_DEVICES`` names the cards,
    ``AIU_WORLD_SIZE`` is their count (the pod login script sets it to every card on the host),
    and spyre-comms gets a session dir of its own (outside torchrun every job would share
    ``ibm.spyrecomms.<euid>.-1`` and delete the other's collective bundles). Set in the launching
    process, before the rank processes are spawned, so every rank inherits it."""
    import os

    devices = [d.strip() for d in os.environ.get("SPYRE_DEVICES", "").split(",") if d.strip()]
    if not devices:
        return
    if len(devices) != tp:
        raise ValueError(
            f"SPYRE_DEVICES={os.environ['SPYRE_DEVICES']!r} names {len(devices)} card(s) for --tp-size {tp}: "
            "the lowered collectives span the whole comms world, so it must name exactly tp cards"
        )
    os.environ["AIU_WORLD_SIZE"] = str(len(devices))
    os.environ.setdefault(
        "SPYRE_COMMS_SESSION_DIR",
        f"ibm.spyrecomms.{os.geteuid()}.sglang-{os.getpid()}-cards-{'-'.join(devices)}",
    )



# spyre-comms all-reduce selection for TP4. The library takes the first algorithm in its pool whose
# COLL_ALLREDUCE_<ALGO>_RANGE ("lo,hi" bytes, inclusive, of the largest input) holds the message; at 4 MiB
# (a 512-row fp16 [512, 4096] step) it picks PairwisePow2. ReduceScatterAllGather takes that size in 1061 us
# against 1497 us (4-card microbench, 3 rounds), and is slower at 1 MiB (722 vs 586 us), so the threshold is
# 4 MiB: every algorithm the pool tries before RSAG is ranged to [0, 4 MiB), RSAG to [4 MiB, inf). Decode-size
# messages (32 KiB) keep Offload_AllGatherSum, whose built-in range ends at 512 KiB.
_AR_SPLIT_BYTES = 4 * 1024 * 1024
# Per model type, where the 4-card microbench at the model's own hidden size put the split. Gemma-4 26B A4B
# (hidden 2816, fp16): RSAG beats the default in every round from 384 rows (2162688 B: 738 vs 776 us; the
# 512-row mixed step 822 vs 1051 us; the stacked FFN pair 1347 vs 1986 us) and loses at 192 rows (755 vs 511 us).
_AR_SPLIT_BYTES_BY_MODEL = {("gemma4", 2816): 384 * 2816 * 2}
_AR_PRE_RSAG_ALGOS = (
    "PAIRWISEPOW2",
    "SELFLESS_ALLGATHERSUM",
    "BITREEBCAST",
    "LINEARBCAST",
    "GATHERSUMBCAST",
    "ALLGATHERSUM",
)


def _allreduce_ranges(split: int) -> dict:
    """RSAG from ``split`` bytes up; every algorithm the pool tries before it below ``split``."""
    return {
        "COLL_ALLREDUCE_REDUCESCATTERALLGATHER_RANGE": f"{split},inf",
        **{f"COLL_ALLREDUCE_{algo}_RANGE": f"0,{split - 1}" for algo in _AR_PRE_RSAG_ALGOS},
    }


_TP4_ALLREDUCE_RANGES = _allreduce_ranges(_AR_SPLIT_BYTES)


def _model_key(server_args) -> tuple | None:
    """``(model_type, hidden_size)`` of the served model's config, the text config's hidden size for a
    multimodal wrapper (None when the config cannot be read)."""
    try:
        from transformers import AutoConfig

        cfg = AutoConfig.from_pretrained(
            server_args.model_path,
            revision=getattr(server_args, "revision", None),
            trust_remote_code=bool(getattr(server_args, "trust_remote_code", False)),
        )
        text = getattr(cfg, "text_config", None) or cfg
        return getattr(cfg, "model_type", None), getattr(text, "hidden_size", None)
    except Exception:
        return None


def _apply_allreduce_ranges(tp: int, environ=None, model: tuple | None = None) -> bool:
    """Default the TP4 all-reduce ranges (``SPYRE_TP4_AR_RANGES=0`` opts out). Left alone when the user set
    ``COLL_ALLREDUCE_ALGO`` or any ``COLL_ALLREDUCE_*_RANGE``. Set before the ranks spawn, which inherit it.
    ``model`` is ``(model_type, hidden_size)``: a model measured at its own sizes takes its split from
    ``_AR_SPLIT_BYTES_BY_MODEL``, every other model the 4 MiB one."""
    import os

    env = os.environ if environ is None else environ
    if tp != 4 or env.get("SPYRE_TP4_AR_RANGES", "1") == "0":
        return False
    if any(k == "COLL_ALLREDUCE_ALGO" or (k.startswith("COLL_ALLREDUCE_") and k.endswith("_RANGE")) for k in env):
        return False
    env.update(_allreduce_ranges(_AR_SPLIT_BYTES_BY_MODEL.get(model, _AR_SPLIT_BYTES)))
    return True


def _parse_cpulist(s: str) -> list[int]:
    out = []
    for part in s.strip().split(","):
        if "-" in part:
            a, b = part.split("-")
            out.extend(range(int(a), int(b) + 1))
        elif part:
            out.append(int(part))
    return out


def _bind_to_card_numa_node(
    tp: int, environ=None, sysfs: str = "/sys", affinity=None, setaffinity=None
) -> tuple[int, int] | None:
    """At TP4, when every card of the job sits on one NUMA node, run the server (and every process it spawns)
    on that node's CPUs, as ``taskset -c <node cpus>`` would (``SPYRE_NUMA_BIND=0`` opts out). Card r is
    ``AIU_WORLD_RANK_<id>`` with id the r-th ``SPYRE_DEVICES`` entry, or r. Returns (node, physical cores in
    the bound set) for the thread split, or None when nothing was bound."""
    import os

    env = os.environ if environ is None else environ
    if tp != 4 or env.get("SPYRE_NUMA_BIND", "1") == "0" or not hasattr(os, "sched_getaffinity"):
        return None
    ids = [d.strip() for d in env.get("SPYRE_DEVICES", "").split(",") if d.strip()] or [str(r) for r in range(tp)]
    nodes = set()
    for i in ids:
        addr = env.get(f"AIU_WORLD_RANK_{i}")
        if not addr:
            return None
        try:
            with open(f"{sysfs}/bus/pci/devices/{addr}/numa_node") as f:
                nodes.add(int(f.read()))
        except (OSError, ValueError):
            return None
    if len(nodes) != 1 or min(nodes) < 0:
        return None
    node = nodes.pop()
    current = set(affinity if affinity is not None else os.sched_getaffinity(0))
    try:
        with open(f"{sysfs}/devices/system/node/node{node}/cpulist") as f:
            cpus = set(_parse_cpulist(f.read())) & current
    except (OSError, ValueError):
        return None
    if not cpus:
        return None
    if cpus != current:
        (setaffinity or os.sched_setaffinity)(0, cpus)
    physical = 0
    for c in cpus:
        try:
            with open(f"{sysfs}/devices/system/cpu/cpu{c}/topology/thread_siblings_list") as f:
                physical += min(s for s in _parse_cpulist(f.read()) if s in cpus) == c
        except (OSError, ValueError):
            physical += 1
    return node, physical


_GDN_MODEL_TYPES = ("qwen3_5", "qwen3_5_moe", "qwen3_5_text", "qwen3_5_moe_text", "qwen3_next")


def _gdn_model(server_args) -> bool:
    """True when the served model (or its text config) has Gated DeltaNet layers: a Qwen3.5 / Qwen3-Next model
    type or ``linear_attention`` in ``layer_types``. Reads only ``config.json``; False if it cannot be read."""
    import json
    import os

    path = getattr(server_args, "model_path", None)
    if not path:
        return False
    try:
        if os.path.isdir(path):
            cfg_path = os.path.join(path, "config.json")
        else:
            from transformers.utils import cached_file

            cfg_path = cached_file(path, "config.json", revision=getattr(server_args, "revision", None))
        with open(cfg_path) as f:
            cfg = json.load(f)
    except Exception:
        return False
    for c in (cfg, cfg.get("text_config") or {}):
        if c.get("model_type") in _GDN_MODEL_TYPES or "linear_attention" in (c.get("layer_types") or []):
            return True
    return False
