"""Deterministic Spyre compiles (delta_lander, 2026-11-25; installed from ``activate()`` in every sglang process).

Root cause of the delta-GDN serving bug (STF P0): torch-spyre's LX layout / core-division planner
(``LAYOUT_SOLVER=cpsat``, ``_inductor/scratchpad/ilp_solver_ortools.py``) runs OR-Tools CP-SAT with
``num_search_workers = get_cpu_count()`` (144 on the pod) and a 60 s WALL-CLOCK limit. Multi-worker search with a
wall-clock budget (and many equal-cost plans) is not reproducible: the same graph got a different plan (core-division
offsets, HBM pool 4513280 / 4518912 / 4519424 / 4525568 B) in every process, and some plans are lowered wrongly
(delta verify y rel 7.568 vs the node path, 2 of 21 parallel replays; more often under the CPU contention of 4 TP
ranks compiling at once). PYTHONHASHSEED does not change it.

``SPYRE_COMPILE_DETERMINISTIC=1`` (default for models with GDN layers, set by the platform; any model can opt in,
``=0`` opts out; unset otherwise, i.e. torch-spyre's default planner as vLLM uses it): one CP-SAT worker, random_seed 0 (torch-spyre's), and a DETERMINISTIC
budget (``max_deterministic_time = SPYRE_CPSAT_DET_TIME``, work units, default 20: the det-60 plan of the
delta verify v1x16c4 is a wrong one (rel 0.185), the det-20 plan is right) instead of the wall-clock one
(kept only as a far backstop, ``SPYRE_CPSAT_WALL_BACKSTOP`` s, default 1800): same graph -> same plan in every process.
Deterministic is not proven correct: ``spyre_selftest`` stays on.

``SPYRE_COMPILE_GUARD=1`` (opt-in): additionally serialize backend (dbo-opt) compiles across processes with a file
lock and give each its own TMPDIR / cwd (ruled out as the cause, kept for isolation)."""
import fcntl
import os

_LOCK = os.environ.get("SPYRE_COMPILE_GUARD_LOCK", "/tmp/spyre-backend-compile.lock")
state: dict = {}


def deterministic() -> bool:
    """On only when ``SPYRE_COMPILE_DETERMINISTIC=1``. Unset is torch-spyre's own planner, as vLLM runs it; the
    platform sets it for models with GDN layers (``platform._gdn_model``), whose delta verify needs the fixed plan."""
    return os.environ.get("SPYRE_COMPILE_DETERMINISTIC", "0") == "1"


def det_time() -> float:
    return float(os.environ.get("SPYRE_CPSAT_DET_TIME", "20"))


class cpsat_seed:
    """``with cpsat_seed(s):`` CP-SAT solves inside use ``random_seed = s`` (spyre_selftest's retry loop)."""

    def __init__(self, seed):
        self.seed = seed

    def __enter__(self):
        self.prev = state.get("seed", 0)
        state["seed"] = int(self.seed or 0)
        return self

    def __exit__(self, *exc):
        state["seed"] = self.prev
        return False


def set_env_defaults() -> None:
    """Before torch_spyre is imported (and inherited by spawned workers)."""
    if deterministic():
        # SPYRE_NUM_CPUS=1 sizes torch-spyre's CP-SAT pool to one worker. The host thread split reads the same
        # variable (threading_config), so mark a value set here as the planner's alone: the ranks keep their cores.
        if "SPYRE_NUM_CPUS" not in os.environ:
            os.environ["SPYRE_NUM_CPUS"] = "1"
            os.environ["SPYRE_NUM_CPUS_PLANNER_ONLY"] = "1"
        os.environ.setdefault("CPSAT_TIME_LIMIT_SECONDS", os.environ.get("SPYRE_CPSAT_WALL_BACKSTOP", "1800"))


def _install_deterministic() -> bool:
    from torch_spyre._inductor import config as sc

    sc.num_cpus = 1
    sc.cpsat_time_limit_seconds = float(os.environ.get("SPYRE_CPSAT_WALL_BACKSTOP", "1800"))
    try:
        from ortools.sat.python import cp_model
    except ImportError:
        return False
    if getattr(cp_model.CpSolver, "_spyre_det", False):
        return True
    det = det_time()
    base = cp_model.CpSolver

    class DeterministicCpSolver(base):
        _spyre_det = True

        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            self.parameters.num_search_workers = 1
            self.parameters.random_seed = 0
            if det > 0:
                self.parameters.max_deterministic_time = det

        def _pin(self):
            # torch-spyre sets num_search_workers from config.get_cpu_count() after construction: re-pin
            # and random_seed = 0: re-pin both (the seed from cpsat_seed)
            self.parameters.num_search_workers = 1
            self.parameters.random_seed = int(state.get("seed", 0))
            state["solves"] = state.get("solves", 0) + 1

        def Solve(self, *a, **k):  # noqa: N802 (OR-Tools API; torch-spyre calls this one)
            self._pin()
            return base.Solve(self, *a, **k)

        def solve(self, *a, **k):
            self._pin()
            return base.solve(self, *a, **k)

    cp_model.CpSolver = DeterministicCpSolver
    try:
        from torch_spyre._inductor.scratchpad import ilp_solver_ortools as ilp

        if getattr(ilp, "cp_model", None) is not None:
            ilp.cp_model.CpSolver = DeterministicCpSolver
    except Exception:
        pass
    return True


def _install_lock() -> bool:
    from torch_spyre.execution import async_compile as ac

    if getattr(ac._run_backend_compiler, "_guarded", False):
        return True
    orig = ac._run_backend_compiler

    def locked(kernel_name, compile_dir, env, *a, **k):
        tmp = "/tmp/spyre-tmp-%d" % os.getpid()
        os.makedirs(tmp, exist_ok=True)
        env = dict(env)
        env["TMPDIR"] = tmp
        with open(_LOCK, "w") as f:
            fcntl.flock(f, fcntl.LOCK_EX)
            cwd = os.getcwd()
            try:
                os.chdir(tmp)
                return orig(kernel_name, compile_dir, env, *a, **k)
            finally:
                os.chdir(cwd)
                fcntl.flock(f, fcntl.LOCK_UN)

    locked._guarded = True
    ac._run_backend_compiler = locked
    return True


def install():
    """Returns a dict of what was installed (also kept in ``state``)."""
    set_env_defaults()
    if deterministic():
        state["deterministic"] = _install_deterministic()
    if os.environ.get("SPYRE_COMPILE_GUARD", "0") == "1":
        state["lock"] = _install_lock()
    return dict(state)


def per_rank_cache(rank):
    """``SPYRE_INDUCTOR_CACHE_ROOT=<dir>``: a persistent inductor cache per TP rank, keyed by the torch-spyre solver
    md5 + install stamp and the deterministic budget (2026-11-26: with the deterministic solver, per-rank seeds and the
    first-call self-test a cached artifact is safe; a bad one still fails its self-test). Called from
    ``init_backend`` once the rank is known (before the first compile)."""
    root = os.environ.get("SPYRE_INDUCTOR_CACHE_ROOT")
    if not root:
        return None
    from sglang_spyre_backend.spyre_selftest import _compiler_id

    d = os.path.join(root, f"{_compiler_id()}-det{det_time():g}", f"r{int(rank)}")
    os.makedirs(d, exist_ok=True)
    os.environ["TORCHINDUCTOR_CACHE_DIR"] = d
    state["cache_dir"] = d
    return d

