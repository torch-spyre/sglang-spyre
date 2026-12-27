"""pytest under ``taskset`` to hyperthread-only cores (pf2's 142,143): sglang's CPU memory / NUMA probes count only
PHYSICAL cores per NUMA node and find none (ZeroDivisionError / numa assert). Report the pinned cores as one node
before running pytest. Test-harness only."""

import os
import sys

import sglang.srt.utils as sgl_utils  # noqa: E402

# SGLang 1.0.1 moved these helpers to utils.device and renamed the probe get_physical_cpus_by_numa_or_block
# (0.5.23: utils.common.get_physical_cpus_by_numa).
common = sys.modules[sgl_utils.get_cpu_ids_by_node.__module__]
probe = next(n for n in ("get_physical_cpus_by_numa_or_block", "get_physical_cpus_by_numa") if hasattr(common, n))
cpus = sorted(os.sched_getaffinity(0))
setattr(common, probe, lambda: {0: cpus})
try:
    import sglang.srt.utils.numa_utils as nu

    if hasattr(nu, probe):
        setattr(nu, probe, getattr(common, probe))
    if hasattr(nu, "get_cpu_ids_by_node"):
        nu.get_cpu_ids_by_node = common.get_cpu_ids_by_node
except ImportError:
    pass
os.environ.setdefault("SGLANG_CPU_OMP_THREADS_BIND", f"{cpus[0]}-{cpus[-1]}")

# Guarded: multiprocessing's spawn start method re-imports this script as __mp_main__ in every child (test_tp,
# the forest split workers); unguarded, pytest.main re-ran the suite inside each child. The patches above still
# apply in the children.
if __name__ == "__main__":
    import pytest  # noqa: E402

    sys.exit(pytest.main(sys.argv[1:]))
