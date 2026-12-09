"""Whole-trajectory motion retargeting of human motion onto MuJoCo humanoid robots.

The quickstart, ``examples/quickstart.py``:

    import sys

    import roto
    from roto.datasets import soma

    robot = roto.load_robot("a3_ultra_t3d0")                 # AgiBot A3 Ultra T3.0, closed fists
    clip = soma.load_clip(sys.argv[1], robot)                # one SOMA BVH clip
    record = roto.solve_clip(clip, robot, sys.argv[2])       # one SQP over the whole clip, QA, the npz of `roto one`
    print(record["frames"], record["iterations"], record["reason"])
    print(record["qa"])

``q, info = roto.solve(roto.build_problem(clip, robot))`` runs the same solve and returns the (T, nq) joint trajectory
and the solver info, without the QA record and the npz. ``roto.load_robot`` takes a name of ``roto.ROBOTS`` or an
asset directory. Every reader of ``roto.datasets`` has ``load_clip(input, robot, ...)``.

``__all__`` re-exports ``roto.retarget`` on first use (PEP 562), so ``import roto.kin`` loads the core only.
docs/development.md lists the package layers and their import rules.
"""
import os
from typing import TYPE_CHECKING

# The C++ loops run on OpenMP threads that sleep between loops instead of spinning (read when libgomp loads).
os.environ.setdefault("OMP_WAIT_POLICY", "passive")

if TYPE_CHECKING:
    from .retarget.clip import Clip, build_problem, solve_clip
    from .retarget.config import SqpConfig
    from .retarget.problem import ROBOTS, Problem, Robot, Source, load_robot, problem_from_source
    from .retarget.solver import Solver, solve
del TYPE_CHECKING   # keeps the name out of dir(roto)

__version__ = "0.1.0"

__all__ = ["ROBOTS", "Clip", "Problem", "Robot", "Solver", "Source", "SqpConfig", "build_problem", "load_robot",
           "problem_from_source", "solve", "solve_clip"]


def threads() -> int:
    """The threads of the C++ loops: ROTO_THREADS, else OMP_NUM_THREADS, else the cores this process may use, at most
    16. The result of a solve does not depend on it."""
    for name in ("ROTO_THREADS", "OMP_NUM_THREADS"):
        if os.environ.get(name, "").strip().isdigit():
            return max(1, int(os.environ[name]))
    return max(1, min(16, len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count() or 1))


def __getattr__(name: str):
    """``roto.retarget.<name>`` for a name of ``__all__``; AttributeError otherwise."""
    if name not in __all__:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    from . import retarget
    return getattr(retarget, name)


def __dir__() -> list[str]:
    return sorted({*globals(), *__all__})
