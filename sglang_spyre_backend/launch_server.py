"""``python -m sglang_spyre_backend.launch_server <sglang serve args>``: SGLang's HTTP server on Spyre.

``sglang serve`` / ``python -m sglang.launch_server`` parse ``--attention-backend`` against SGLang's
built-in choice list before the Spyre platform activates, so ``spyre_paged`` is rejected, and without
it the CPU device's default (intel_amx -> torch_native) wins over the platform default. Registering the
Spyre backends first makes the stock launcher serve with them; ``spyre_paged`` is the default here.
"""

import runpy
import sys

from sglang.srt.arg_groups.choices import ATTENTION_BACKEND_CHOICES, add_attention_backend_choices

SPYRE_ATTENTION_BACKENDS = ("spyre_paged", "spyre_embedding")


def allow_spyre_backends_in_model_hook() -> None:
    """SGLang 0.5.23's ``model_hook.handle_model_specific_adjustments`` asserts that Gemma-4 (and GPT-OSS) run
    one of its sliding-window / sink-capable GPU or CPU attention backends, and rejects ``spyre_paged`` before the
    model loads. The Spyre backend implements both (spyre-inference's attention port: sliding-window page bounds,
    per-group metadata). ``attention_backends_of`` is read there only by those two checks, so model_hook's
    reference to it reports ``spyre_paged`` as ``triton``, an accepted backend with the same capabilities; the
    server args keep ``spyre_paged`` (the vision launcher's source rewrite did the same, see
    benchmarks/vision/launch_sglang_spyre.py)."""
    from sglang.srt.arg_groups import model_hook

    original = model_hook.attention_backends_of
    if getattr(original, "_spyre_alias", False):
        return

    def attention_backends_of(view):
        return tuple("triton" if b in SPYRE_ATTENTION_BACKENDS else b for b in original(view))

    attention_backends_of._spyre_alias = True
    model_hook.attention_backends_of = attention_backends_of


def main() -> None:
    add_attention_backend_choices([b for b in SPYRE_ATTENTION_BACKENDS if b not in ATTENTION_BACKEND_CHOICES])
    allow_spyre_backends_in_model_hook()
    if not any(a == "--attention-backend" or a.startswith("--attention-backend=") for a in sys.argv[1:]):
        sys.argv[1:1] = ["--attention-backend", "spyre_paged"]
    runpy.run_module("sglang.launch_server", run_name="__main__", alter_sys=True)


if __name__ == "__main__":
    main()
