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
    source: Source
    name: str
    info: dict
    ground: np.ndarray = field(default_factory=lambda: FLOOR)
    files: dict[str, Path] = field(default_factory=dict)
    arrays: Callable[[dict], dict] | None = None
    slots: dict | None = None

    def problem(self, robot: Robot) -> Problem:
        return problem_from_source(self.source, clip_robot(self, robot), self.ground)


def clip_robot(clip: Clip, robot: Robot) -> Robot:
    return robot if clip.slots is None else replace(robot, slots={**robot.slots, **clip.slots})


def build_problem(clip: Clip, robot: Robot) -> Problem:
    return clip.problem(robot)


GIT = None


def git_state() -> tuple[str | None, bool | None]:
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
    commit, dirty = GIT if GIT is not None else git_state()
    paths = {p.name: p for p in (Path(robot.model_path), robot.asset_dir / SLOTS_FILE, robot.asset_dir / SOMA_FILE)}
    paths.update(files or {})
    return dict(git_commit=commit, git_dirty=dirty,
                assets={k: hashlib.md5(Path(p).read_bytes()).hexdigest() for k, p in paths.items()})


def write_npz(out: str | Path, **arrays) -> None:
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
               cfg=None, solver: Callable = solve) -> dict:
    t0 = time.perf_counter() if t0 is None else t0
    stem = clip.name if stem is None else stem
    extra = {"versions": versions(robot, clip.files), **clip.info}
    q, info = solver(build_problem(clip, robot), cfg)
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
