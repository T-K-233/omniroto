"""Shared paths, fixtures and helpers. Tests on real data read their data from environment variables
(docs/development.md, Tests); with the variable unset or the data absent they skip with a reason ending in
"(set ROTO_<VAR>)"."""
import functools
import importlib.util
import json
import os
import types
from pathlib import Path

import mujoco
import numpy as np
import pytest

from roto import kin
from roto.datasets.soma import bound_rig, problem_from_bvh
from roto.retarget import Problem, Robot, load_robot
from roto.retarget.problem import REPO_ROOT


def data_path(var: str) -> Path:
    """The path in the environment variable ``var``; unset or empty, a path under os.devnull, which never exists."""
    return Path(os.environ.get(var) or Path(os.devnull, var))


BVH_ROOT = data_path("ROTO_BVH")                 # the BONES-SEED SOMA BVH tree, <date>/<key>.bvh
PARC = data_path("ROTO_PARC")                    # PARC's dec_release directory
# the BONES-SEED clip of each role of the tests on BVH_ROOT: ROTO_CLIPS="<role>=<date>__<key>,..."
CLIPS = dict(pair.strip().split("=", 1) for pair in os.environ.get("ROTO_CLIPS", "").split(",") if pair.strip())
FIXTURE_NPZ = Path(__file__).parent / "data" / "soma_ref.npz"   # the synthetic clip (tools/build_fixture_clip.py)
RIG = Path(__file__).parent / "data" / "soma_rig.npz"            # its SOMA rig: the MHR mean identity


@functools.cache
def load_tool(name: str) -> types.ModuleType:
    """The module of tools/<name>.py."""
    spec = importlib.util.spec_from_file_location(name, REPO_ROOT / "tools" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def write_fixture_bvh(path: Path) -> Path:
    """Writes the 160-frame fixture BVH of tests/data/soma_ref.npz (tools/build_fixture_clip.py) to ``path``."""
    path.write_text(str(np.load(FIXTURE_NPZ)["bvh"]))
    return path


def fixture_problem(tmp_path: Path, robot: Robot) -> Problem:
    """Problem of the fixture clip on ``robot`` with its rig RIG; its BVH is written into ``tmp_path``."""
    return problem_from_bvh(write_fixture_bvh(tmp_path / "fixture.bvh"), robot, RIG)


def fixture_frames(robot: Robot) -> int:
    """Output frame count of the fixture clip on ``robot``: 160 BVH frames at 120 fps, 159 / 4 frame steps at 30 fps
    at the scale 1."""
    return int(np.floor(159 / 4 * np.sqrt(bound_rig(robot, RIG)["smpl_scale"]))) + 1


def check_fixture_output(path, robot: Robot) -> None:
    """Checks the CLI npz of the fixture clip: qpos, hard violations, QA flags and asset versions."""
    z = np.load(path)
    nq = kin.load_model(robot.model_path).nq
    assert z["qpos"].dtype == np.float32 and z["qpos"].shape == (fixture_frames(robot), nq)
    info = json.loads(str(z["info"]))
    mv = info["max_violations"]
    assert mv["ground"] <= 1e-6 and mv["limit"] <= 1e-6 and mv["velocity"] <= 1e-6 and mv["collision"] <= 5e-3
    assert mv["tendon"] == 0.0
    assert info["qa"]["flags"] == []
    assert set(info["versions"]["assets"]) == {Path(robot.model_path).name, "retarget_slots.npz", "soma_targets.npz",
                                               "soma_rig"}


def central_difference(model: mujoco.MjModel, q: np.ndarray, fn, eps: float = 1e-6) -> np.ndarray:
    """Central differences (..., nv) of ``fn(q)`` along every tangent direction of ``q`` (mj_integratePos)."""
    cols = []
    for j in range(model.nv):
        dq = np.zeros(model.nv)
        dq[j] = eps
        qp, qm = q.copy(), q.copy()
        mujoco.mj_integratePos(model, qp, dq, 1.0)
        mujoco.mj_integratePos(model, qm, -dq, 1.0)
        cols.append((fn(qp) - fn(qm)) / (2 * eps))
    return np.stack(cols, axis=-1)


def box_mesh(lo, hi) -> tuple[np.ndarray, np.ndarray]:
    """Vertices (8, 3) and outward-wound triangles (12, 3) of the axis-aligned box [lo, hi]; triangles 2 k and 2 k + 1
    form face k."""
    V = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])], dtype=float)
    F = np.array([[0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5], [0, 4, 5], [0, 5, 1],
                  [2, 3, 7], [2, 7, 6], [0, 2, 6], [0, 6, 4], [1, 5, 7], [1, 7, 3]])
    return V, F


def box_distance(x: np.ndarray, lo, hi) -> tuple[np.ndarray, np.ndarray]:
    """Exact signed distance (n,) and outward normal (n, 3) of the points x (n, 3) to the axis-aligned box [lo, hi]."""
    c, h = (np.asarray(lo) + hi) / 2, (np.asarray(hi) - lo) / 2
    y = x - c
    a = np.abs(y) - h
    out = np.linalg.norm(np.maximum(a, 0.0), axis=1)
    inside = a.max(axis=1)
    n_out = (y - np.clip(y, -h, h)) / np.maximum(out, 1e-300)[:, None]
    k = a.argmax(axis=1)
    n_in = np.zeros_like(y)
    n_in[np.arange(len(y)), k] = np.sign(y[np.arange(len(y)), k])
    return np.where(inside > 0, out, inside), np.where(inside[:, None] > 0, n_out, n_in)


def dense_gradient(prob) -> np.ndarray:
    """Gradient at the zero step over z = [dq_0; ...; dq_N] of the step QP cost of ``prob`` (stage costs, second
    differences and contact model): the linear term of the dense reference of tests/test_ocp.py."""
    T, nv = len(prob.stages), prob.nv
    g = np.array([st.g for st in prob.stages], dtype=float)
    for k in range(1, T - 1):
        w = prob.lam * prob.c[k]
        g[k + 1] += w
        g[k] -= 2 * w
        g[k - 1] += w
    for t, st in enumerate(prob.stages[:-1]):
        if st.con_C is not None:
            g[t] -= st.con_C.T @ st.con_grad
            g[t + 1] -= st.con_D.T @ st.con_grad
    return g.reshape(T * nv)


def random_pose(model: mujoco.MjModel, rng: np.random.Generator, spread: float, turn: bool = False) -> np.ndarray:
    """qpos0 with every hinge uniform in [-spread, spread] rad; with ``turn`` also a uniform root orientation."""
    q = np.array(model.qpos0)
    if turn:
        q[3:7] = rng.normal(size=4)
        q[3:7] /= np.linalg.norm(q[3:7])
    q[7:] = rng.uniform(-spread, spread, model.nq - 7)
    return q


@functools.cache
def robot() -> Robot:
    return load_robot()


def clip_problem(role: str) -> Problem:
    """Problem of the BVH clip of ``role`` in CLIPS under BVH_ROOT with the SOMA rig of ``roto prepare``; skips the
    test when the role has no clip or its file is absent."""
    if role not in CLIPS:
        pytest.skip(f"no clip for the role {role} (set ROTO_CLIPS)")
    date, key = CLIPS[role].split("__", 1)
    path = os.path.join(BVH_ROOT, date, f"{key}.bvh")
    if not os.path.exists(path):
        pytest.skip(f"BVH of the role {role} absent (set ROTO_BVH)")
    return problem_from_bvh(path, robot())


@pytest.fixture(scope="module")
def model() -> mujoco.MjModel:
    """The model of the default robot."""
    return kin.load_model(robot().model_path)
