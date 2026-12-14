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


def main() -> None:
    add_attention_backend_choices([b for b in SPYRE_ATTENTION_BACKENDS if b not in ATTENTION_BACKEND_CHOICES])
    if not any(a == "--attention-backend" or a.startswith("--attention-backend=") for a in sys.argv[1:]):
        sys.argv[1:1] = ["--attention-backend", "spyre_paged"]
    runpy.run_module("sglang.launch_server", run_name="__main__", alter_sys=True)


if __name__ == "__main__":
    main()
