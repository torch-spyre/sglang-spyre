"""``python -m sglang.launch_server`` with the in-process model_hook shim (see tests/sglang_vision_e2e.py)."""
import os
import sys

for k, v in dict(TORCH_DEVICE_BACKEND_AUTOLOAD="0", RANK="0", WORLD_SIZE="1", LOCAL_RANK="0",
                 LOCAL_WORLD_SIZE="1", SGLANG_FORCE_DEVICE_SPYRE="1").items():
    os.environ.setdefault(k, v)


def _allow_spyre_gemma4_backends():
    import inspect
    import re

    from sglang.srt.arg_groups import model_hook

    src = inspect.getsource(model_hook.handle_model_specific_adjustments)
    if '"spyre_paged"' in src:
        return
    src2 = re.sub(r'("aiter",\n)(\s*)\)', r'\1            "spyre",\n            "spyre_paged",\n\2)', src, count=1)
    assert src2 != src, "model_hook anchor moved"
    exec(compile(src2, model_hook.__file__, "exec"), model_hook.__dict__)


if __name__ == "__main__":
    _allow_spyre_gemma4_backends()
    from sglang.launch_server import run_server
    from sglang.srt.plugins import load_plugins
    from sglang.srt.server_args import prepare_server_args

    load_plugins()

    args = prepare_server_args(sys.argv[1:])
    try:
        run_server(args)
    finally:
        from sglang.srt.utils import kill_process_tree

        kill_process_tree(os.getpid(), include_parent=False)
