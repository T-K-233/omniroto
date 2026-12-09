"""A dataset clip ready to solve (``Clip``): its ``Problem`` (``build_problem``) and its solve to the output npz of
``roto one`` and ``roto parc`` (``solve_clip``).

Every reader in ``roto.datasets`` has ``load_clip(input, robot, ...)``, which returns a ``Clip``.
``examples/quickstart.py`` runs ``solve_clip`` on one SOMA BVH clip.
"""
import hashlib
import json
import os
import subprocess
import time
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np

from .. import kin
from ..ground import FLOOR
from .problem import REPO_ROOT, SLOTS_FILE, SOMA_FILE, Problem, Robot, Source, problem_from_source
from .qa import clip_qa
from .solver import solve


@dataclass(frozen=True)
class Clip:
    """One dataset clip on one robot, as the reader's ``load_clip`` returns it.

    Attributes:
        source: Source side of the clip.
        name: Default output stem: the input file name without its suffix.
        info: Reader fields added to the output info.
        ground: ``Problem.ground``: the boxes of the static ground, the floor plane by default (a PARC clip: its
            terrain).
        files: Input files whose md5 the output ``versions`` record by their key, after the three robot asset files
            (the SOMA rig: key ``soma_rig``).
        arrays: Reader npz fields as a function of the solver info, or None.
        slots: Robot slot fields of the source's own binding (a PARC clip: ``Robot.parc``); they replace those of
            retarget_slots.npz in the problem and the QA. None for the SOMA binding of retarget_slots.npz.
        objects: ``Problem.objects``: the scene objects of the clip, none by default.
    """

    source: Source
    name: str
    info: dict
    ground: np.ndarray = field(default_factory=lambda: FLOOR)
    files: dict[str, Path] = field(default_factory=dict)
    arrays: Callable[[dict], dict] | None = None
    slots: dict | None = None
    objects: tuple = ()


def clip_robot(clip: Clip, robot: Robot) -> Robot:
    """``robot`` with the slot fields of ``clip.slots``, when the clip has its own binding."""
    return robot if clip.slots is None else replace(robot, slots={**robot.slots, **clip.slots})


def build_problem(clip: Clip, robot: Robot) -> Problem:
    """The Problem of ``clip`` on ``robot`` (``clip_robot``)."""
    return problem_from_source(clip.source, clip_robot(clip, robot), clip.ground, clip.objects)


GIT = None   # (git_commit, git_dirty) fixed by a driver's fork server (cli.preload): its children run its code


def git_state() -> tuple[str | None, bool | None]:
    """git_commit and git_dirty of REPO_ROOT: None without git, outside a checkout, or when REPO_ROOT lies inside
    another repository's checkout."""

    def git(*a):
        try:
            r = subprocess.run(["git", "-C", str(REPO_ROOT), *a], capture_output=True, text=True)
        except OSError:
            return None
        return r.stdout.strip() if r.returncode == 0 else None

    top = git("rev-parse", "--show-toplevel")
    commit = status = None
    if top is not None and Path(top).resolve() == REPO_ROOT:
        commit, status = git("rev-parse", "HEAD"), git("status", "--porcelain", "--untracked-files=no")
    return commit, None if status is None else bool(status)


def versions(robot: Robot, files: dict[str, Path] | None = None) -> dict:
    """git_commit and git_dirty of REPO_ROOT (``git_state``, or ``GIT`` where a driver's server fixed them), and the
    md5 of the three asset files by file name and of ``files`` by key."""
    commit, dirty = GIT if GIT is not None else git_state()
    paths = {p.name: p for p in (Path(robot.model_path), robot.asset_dir / SLOTS_FILE, robot.asset_dir / SOMA_FILE)}
    paths.update(files or {})
    return dict(git_commit=commit, git_dirty=dirty,
                assets={k: hashlib.md5(Path(p).read_bytes()).hexdigest() for k, p in paths.items()})


def write_npz(out: str | Path, **arrays) -> None:
    """Write the compressed npz ``out`` atomically (a temporary file ``out``.tmp<pid>, then a rename); ``out`` is the
    path as given, with no suffix added. A failed write removes the temporary file."""
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    tmp = f"{out}.tmp{os.getpid()}"
    try:
        with open(tmp, "wb") as f:
            np.savez_compressed(f, **arrays)
        os.replace(tmp, out)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def solve_clip(clip: Clip, robot: Robot, out: str | Path, stem: str | None = None, t0: float | None = None,
               cfg=None) -> dict:
    """Solve ``clip`` on ``robot`` and write the npz ``out`` atomically -> the summary record of the clip.

    The npz holds qpos, fps, stem, joint_names, info and the fields of ``clip.arrays(info)``. ``info`` is the solver
    info plus the QA record ``qa`` (``qa.clip_qa``), the ``versions`` of the code, asset and input files, and
    ``clip.info``. ``stem`` defaults to ``clip.name``; ``t0`` is the clip start time (``time.perf_counter``; default:
    the call time). A missing input file raises before the solve.
    """
    t0 = time.perf_counter() if t0 is None else t0
    stem = clip.name if stem is None else stem
    extra = {"versions": versions(robot, clip.files), **clip.info}
    q, info = solve(build_problem(clip, robot), cfg)
    info.update(extra)
    model = kin.load_model(robot.model_path)
    rec = dict(stem=stem, status="ok", frames=info["frames"], seconds=round(time.perf_counter() - t0, 2),
               solve_seconds=info["time_s"], iterations=info["iterations"], reason=info["reason"],
               max_violations=info["max_violations"],
               qa=clip_qa(q, info, clip.source, model, clip_robot(clip, robot).slots, clip.ground))
    info["qa"] = rec["qa"]
    write_npz(out, qpos=q.astype(np.float32), fps=np.float64(info["fps"]), stem=np.asarray(stem),
              joint_names=np.asarray([model.joint(j).name for j in range(model.njnt)]),
              info=np.asarray(json.dumps(info)), **(clip.arrays(info) if clip.arrays else {}))
    return rec
