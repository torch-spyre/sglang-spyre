"""``python -m sglang_spyre_backend.launch_server <sglang serve args>``: SGLang's HTTP server on Spyre.

SGLang parses ``--attention-backend`` against its built-in choice list before the Spyre platform activates.
:func:`register_cli` adds the Spyre backends to that list; it is this package's ``sglang.srt.plugins`` entry
point, which ``python -m sglang.launch_server`` loads (``load_plugins``) before it parses the arguments, so the
stock launcher accepts ``--attention-backend spyre_paged`` too. With ``--device spyre`` the platform defaults the
backend to ``spyre_paged``; with ``--device cpu`` SGLang's CPU default (intel_amx / torch_native) is chosen before
the platform's, so this launcher passes ``spyre_paged`` unless one is given.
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


def register_cli() -> None:
    """The ``sglang.srt.plugins`` entry point: the Spyre attention backends as CLI choices, and the model hook's
    alias. Cheap and card-free (it runs in every SGLang process that loads plugins)."""
    add_attention_backend_choices([b for b in SPYRE_ATTENTION_BACKENDS if b not in ATTENTION_BACKEND_CHOICES])
    allow_spyre_backends_in_model_hook()


def main() -> None:
    register_cli()
    if not any(a == "--attention-backend" or a.startswith("--attention-backend=") for a in sys.argv[1:]):
        sys.argv[1:1] = ["--attention-backend", "spyre_paged"]
    runpy.run_module("sglang.launch_server", run_name="__main__", alter_sys=True)


if __name__ == "__main__":
    main()
