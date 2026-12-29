"""SGLang backend plugin for IBM Spyre AIU accelerator."""

import contextlib
import os
import sys

# CRITICAL: spyreccl env vars must be set at MODULE IMPORT TIME, not in
# init_backend(). libspyre_comms.so reads RANK/WORLD_SIZE/LOCAL_RANK/
# LOCAL_WORLD_SIZE at dlopen — and the scheduler subprocess (where the
# Spyre work actually runs) inherits env from the parent at fork/spawn,
# *before* any of our Python code runs. Setting these in init_backend
# is too late: libspyre_comms is already mapped, and SEGVs deep inside
# libsenlib-dd2.so on the first device op (offset +0x42accf, deterministic).
# os.environ.setdefault is a no-op if the user already set them in the shell,
# so this is also idempotent with the documented `export RANK=0 ...` recipe.
os.environ.setdefault("TORCH_DEVICE_BACKEND_AUTOLOAD", "0")
os.environ.setdefault("RANK", "0")
os.environ.setdefault("WORLD_SIZE", "1")
os.environ.setdefault("LOCAL_RANK", "0")
os.environ.setdefault("LOCAL_WORLD_SIZE", "1")

# Attention implementation gate (attn_select.py): the 3e880fc port, or the 0ccdbf6 legacy path on torch-spyre
# builds without dynamic for_each_tile. Installed before any attention module can be imported; the choice itself
# is made lazily at the first gated import.
from sglang_spyre_backend import attn_select as _attn_select  # noqa: E402

_attn_select.install()


def _flash_attn_probe_compat() -> None:
    """SGLang 0.5.23 x transformers 5.23: SGLang's ``_patch_flash_attn_availability`` (hf_transformers_patches,
    written against transformers 5.19) replaces ``is_flash_attn_2_available`` with a no-argument lambda when a
    bare ``flash_attn`` namespace is importable; transformers 5.23 calls it as
    ``is_flash_attn_2_available(kernels_fallback_ok=...)`` (e.g. at GPT-Neo's import) and gets a TypeError.
    Keep SGLang's answer (False) but accept any arguments, whether SGLang's patch ran already or runs later."""

    def _false(*args, **kwargs):
        return False

    def _fix():
        for name in ("transformers.utils", "transformers.utils.import_utils",
                     "transformers.modeling_flash_attention_utils"):
            mod = sys.modules.get(name)
            fn = getattr(mod, "is_flash_attn_2_available", None) if mod is not None else None
            code = getattr(fn, "__code__", None)
            if code is not None and fn.__name__ == "<lambda>" and code.co_argcount == 0 and not code.co_flags & 0x0C:
                setattr(mod, "is_flash_attn_2_available", _false)

    try:
        import sglang.srt.utils.hf_transformers_patches as hfp
    except Exception:
        return
    orig = getattr(hfp, "_patch_flash_attn_availability", None)
    if orig is not None and not getattr(orig, "_spyre_compat", False):
        def patched():
            orig()
            _fix()

        patched._spyre_compat = True
        hfp._patch_flash_attn_availability = patched
    _fix()


def _install_device_module_stubs(spyre_mod) -> None:
    """Give torch.spyre the CUDA-style Stream/Event/stream API SGLang expects.

    CRITICAL: torch_spyre's module ``__getattr__`` lazily opens the (single-tenant)
    Spyre VFIO device on access to *any unknown* attribute. So we must NOT use
    ``getattr``/``hasattr`` here — that would open the card inside activate(), in
    every process (parent Engine + scheduler subprocess), and the second one to
    open it dies with "Device or resource busy". We touch only ``vars(spyre_mod)``
    (the module __dict__), which never triggers __getattr__, so this stays
    completely card-free.

    Self-contained (no sglang import); safe from activate() mid-import. Spyre is
    eager/synchronous, so a stream is a no-op context and an event is always
    'done'. Idempotent.
    """
    d = vars(spyre_mod)
    if d.get("_sglang_stubs_installed"):
        return

    class _NoOpStream:
        def __init__(self, *a, **k): pass
        def synchronize(self): pass
        def wait_stream(self, *a, **k): pass
        def __enter__(self): return self
        def __exit__(self, *a): return False

    class _NoOpEvent:
        def __init__(self, *a, **k): pass
        def record(self, *a, **k): pass
        def wait(self, *a, **k): pass
        def synchronize(self): pass
        def query(self): return True
        def elapsed_time(self, other): return 0.0

    # Direct __dict__ writes only (no getattr/hasattr -> no card open).
    d.setdefault("Stream", _NoOpStream)
    d.setdefault("Event", _NoOpEvent)
    d.setdefault("stream", lambda *a, **k: contextlib.nullcontext())
    d.setdefault("current_stream", lambda *a, **k: _NoOpStream())
    d.setdefault("synchronize", lambda *a, **k: None)
    d["_sglang_stubs_installed"] = True


def _install_when_imported(
    target: str, module: str, func: str, ready_attr: str = "HfModelConfigParser"
) -> None:
    """Call ``module.func()`` once ``target`` has finished importing.

    activate() runs while ``sglang.srt.*`` is mid-import, so it must not import
    SGLang itself; a meta-path finder wraps the target's loader instead.
    ``ready_attr`` marks an already-imported target as fully initialised.
    """
    import importlib
    import importlib.abc
    import sys

    def run():
        getattr(importlib.import_module(module), func)()

    if target in sys.modules and getattr(sys.modules[target], "__spec__", None) is not None:
        mod = sys.modules[target]
        if getattr(mod, "_spyre_hooked", False):
            return
        if hasattr(mod, ready_attr):
            mod._spyre_hooked = True
            run()
            return

    class _Finder(importlib.abc.MetaPathFinder):
        def find_spec(self, fullname, path=None, target_=None):
            if fullname != target:
                return None
            sys.meta_path.remove(self)
            spec = importlib.util.find_spec(fullname)
            if spec is None or spec.loader is None:
                return spec
            original = spec.loader.exec_module

            def exec_module(m):
                original(m)
                m._spyre_hooked = True
                run()

            spec.loader.exec_module = exec_module
            return spec

    import importlib.util  # noqa: F401

    sys.meta_path.insert(0, _Finder())


def activate():
    """Return platform class name if Spyre hardware is available.

    Called by SGLang's platform discovery mechanism at startup.
    Registers the Spyre attention backend as a side-effect.
    """
    try:
        import os
        # spyreccl env vars MUST be set before torch_spyre is imported.
        # libspyre_comms.so reads them at dlopen — late-setting causes
        # silent failure modes (e.g., bmm crash with meta_tensor errors).
        os.environ.setdefault("TORCH_DEVICE_BACKEND_AUTOLOAD", "0")
        os.environ.setdefault("RANK", "0")
        os.environ.setdefault("WORLD_SIZE", "1")
        os.environ.setdefault("LOCAL_RANK", "0")
        os.environ.setdefault("LOCAL_WORLD_SIZE", "1")

        # spyre-inference 3e880fc __init__.register (#1636): on a PF device the hazard tracker with
        # completed-read tracking is preferred; flex/torch-spyre read these when the runtime starts.
        if os.environ.get("FLEX_DEVICE") == "PF":
            for name in ("SPYRE_HAZARD_TRACKER", "SPYRE_HAZARD_COMPLETED_READS"):
                os.environ.setdefault(name, "1")

        _flash_attn_probe_compat()

        # spyre-inference's configure_threading (#678, #1254): clamp the CPU thread
        # pools and default OMP_WAIT_POLICY=PASSIVE before the scheduler process
        # is spawned, which reads them at its torch import.
        try:
            from sglang_spyre_backend.threading_config import configure_threading

            configure_threading(worker_count=1)
        except Exception as exc:  # never block platform discovery on this
            import logging

            logging.getLogger(__name__).warning("Spyre threading config skipped: %s", exc)

        # Probe: does torch_spyre import? That's enough to claim the platform —
        # device availability will be checked at init_backend() time.
        # deterministic Spyre compiles (single-worker CP-SAT with a deterministic budget): env before torch_spyre
        # is imported / workers are spawned, solver patch after (spyre_compile_guard; the STF P0 miscompile)
        from sglang_spyre_backend import spyre_compile_guard

        spyre_compile_guard.set_env_defaults()
        import torch
        import torch_spyre  # noqa: F401

        try:
            spyre_compile_guard.install()
        except Exception as exc:
            import logging

            logging.getLogger(__name__).warning("Spyre compile guard skipped: %s", exc)

        # Install the CUDA-style Stream/Event/stream stubs on torch.spyre BEFORE
        # SGLang is imported. SGLang reads get_device_module(device).Event/.Stream
        # at *import* time (class-body annotations in cache_controller /
        # hisparse_coordinator / hybrid_cache_controller), so under device="spyre"
        # these must exist or `import sglang.srt` raises AttributeError. torch_spyre
        # is compile-oriented and ships none of them; Spyre runs eagerly so they are
        # safe no-ops.
        #
        # IMPORTANT: activate() runs *inside* SGLang's platform-resolution, which is
        # itself triggered while `sglang.srt.*` is mid-import. So we must NOT import
        # any `sglang.srt.*`-dependent module here (e.g. register.py / the attention
        # backends / the op layers) — that re-enters a partially-initialised sglang
        # and makes activate() throw -> return None -> "plugin returned None". The
        # attention-backend and op registration is therefore done lazily in
        # SpyreSRTPlatform.init_backend(), not here. Keep activate() minimal.
        try:
            torch_spyre._autoload()
        except Exception:
            pass
        if hasattr(torch, "spyre"):
            _install_device_module_stubs(torch.spyre)

        # Config normalization runs in the Engine (parent) process, before any
        # worker calls init_backend(), so the model-config repairs are installed
        # here, deferred until SGLang's config module finishes importing.
        _install_when_imported(
            "sglang.srt.hf_transformers.config",
            "sglang_spyre_backend.models",
            "install_config_hooks",
        )

        # --speculative-algorithm EAGLE_HARNESS (the eagle-harness plugin): its
        # CUDA / Triton pieces get their Spyre forms as soon as the plugin has
        # registered, in every process that loads sglang plugins.
        _install_when_imported(
            "eagle_harness.sglang.plugin",
            "sglang_spyre_backend.eagle_harness_port",
            "wrap_plugin_register",
            ready_attr="register",
        )

        # Image serving with the prefix cache (vision.mistral3_mm): SGLang's LlavaMultimodalProcessor wrapper
        # (Ministral-3) skips the base __init__, so /flush_cache raised on its missing mm_preprocess_cache.
        # The tokenizer process builds the processor, so the fix is installed here, in every process.
        _install_when_imported(
            "sglang.srt.multimodal.processors.llava",
            "sglang_spyre_backend.vision.mistral3_mm",
            "patch_llava_processor_cache",
            ready_attr="LlavaMultimodalProcessor",
        )

        # --speculative-algorithm DFLASH with SPYRE_DFLASH=1 (dflash_worker): sglang's DFlashWorkerV2 with the
        # Spyre DFlash2 drafter in place of its draft model runner.
        _install_when_imported(
            "sglang.srt.speculative.spec_info",
            "sglang_spyre_backend.dflash_worker",
            "install",
            ready_attr="SpeculativeAlgorithm",
        )

        # SGLang 1.0.1 looks up the draft model's class at scheduler start; the Spyre-only XPress drafter
        # architectures get placeholder classes once the registry has loaded its own models.
        _install_when_imported(
            "sglang.srt.models.registry",
            "sglang_spyre_backend.xpress_spyre",
            "register_draft_architectures",
            ready_attr="ModelRegistry",
        )

        # TP collectives + spyreccl process groups. The scheduler builds its groups
        # (scheduler.py -> bootstrap.init_parallel_runtime) before it imports
        # model_runner, whose import is what runs init_backend(), so this must be
        # installed as soon as bootstrap is imported.
        _install_when_imported(
            "sglang.srt.distributed.bootstrap",
            "sglang_spyre_backend.distributed",
            "install",
            ready_attr="init_parallel_runtime",
        )

        return "sglang_spyre_backend.platform.SpyreSRTPlatform"

    except Exception as e:
        import logging
        logging.getLogger(__name__).debug(
            "SpyreBackend: not activating — %s", e
        )
        return None
