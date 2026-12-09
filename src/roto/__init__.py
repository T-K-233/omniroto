import os
from typing import TYPE_CHECKING

os.environ.setdefault("GOMP_SPINCOUNT", "30000")

if TYPE_CHECKING:
    from .retarget.clip import Clip, build_problem, solve_clip
    from .retarget.config import SqpConfig
    from .retarget.problem import ROBOTS, Problem, Robot, Source, load_robot, problem_from_source
    from .retarget.solver import Solver, solve
del TYPE_CHECKING

__version__ = "0.2.0"

__all__ = ["ROBOTS", "Clip", "Problem", "Robot", "Solver", "Source", "SqpConfig", "build_problem", "load_robot",
           "problem_from_source", "solve", "solve_clip"]


def threads() -> int:
    path = os.environ.get("ROTO_THREADS_FILE")
    if path:
        try:
            with open(path) as f:
                n = f.read().strip()
            if n.isdigit():
                return max(1, int(n))
        except OSError:
            pass
    for name in ("ROTO_THREADS", "OMP_NUM_THREADS"):
        if os.environ.get(name, "").strip().isdigit():
            return max(1, int(os.environ[name]))
    return max(1, min(16, len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count() or 1))


def __getattr__(name: str):
    if name not in __all__:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    from . import retarget
    return getattr(retarget, name)


def __dir__() -> list[str]:
    return sorted({*globals(), *__all__})
