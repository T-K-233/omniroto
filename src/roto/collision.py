import itertools
from typing import NamedTuple

import mujoco
import numpy as np

from . import _core
from .kin import is_collision_geom, per_model

MIN_JOINT_DISTANCE = 3
NEAR_GRID = 5
NEAR_TOL = 0.001
NEAR_FRACTION = 0.5
DISTMAX = 0.15


def collision_geoms(model: mujoco.MjModel, body_id: int) -> list[int]:
    return [g for g in range(model.ngeom) if model.geom_bodyid[g] == body_id and is_collision_geom(model, g)]


@per_model
def tree_pairs(model: mujoco.MjModel) -> np.ndarray:
    weld, parent = np.asarray(model.body_weldid).astype(int), np.asarray(model.body_parentid).astype(int)
    anc: list[list[int]] = [[] for _ in range(model.nbody)]
    for b in range(1, model.nbody):
        x = int(weld[b])
        while x != 0:
            anc[b].append(x)
            x = int(weld[parent[x]])
    geoms = {b: collision_geoms(model, b) for b in range(1, model.nbody)}
    bodies = [b for b in range(1, model.nbody) if geoms[b]]
    skip: set[tuple[int, int]] = set()
    for i in range(model.nexclude):
        sig = int(model.exclude_signature[i])
        skip |= {(sig >> 16, sig & 0xFFFF), (sig & 0xFFFF, sig >> 16)}
    data = mujoco.MjData(model)
    mujoco.mj_kinematics(model, data)
    mujoco.mj_collision(model, data)
    for i in range(data.ncon):
        c = data.contact[i]
        if float(c.dist) < 0.0:
            b1, b2 = int(model.geom_bodyid[c.geom1]), int(model.geom_bodyid[c.geom2])
            skip |= {(b1, b2), (b2, b1)}
    pairs: list[tuple[int, int]] = []
    for i, a in enumerate(bodies):
        for b in bodies[i + 1:]:
            if (a, b) in skip:
                continue
            common = next((len(anc[b]) - j for j, x in enumerate(anc[b]) if x in anc[a]), 0)
            if len(anc[a]) + len(anc[b]) - 2 * common < MIN_JOINT_DISTANCE:
                continue
            if any((model.geom_contype[g1] & model.geom_conaffinity[g2])
                   or (model.geom_contype[g2] & model.geom_conaffinity[g1])
                   for g1 in geoms[a] for g2 in geoms[b]):
                pairs.append((a, b))
    out = np.array(pairs, dtype=int).reshape(-1, 2)
    return out[[not _near(model, data, out, i) for i in range(len(out))]]


def _near(model: mujoco.MjModel, data: mujoco.MjData, pairs: np.ndarray, i: int) -> bool:
    def joints(b: int) -> set[int]:
        out: set[int] = set()
        while b != 0:
            out.update(j for j in range(model.body_jntadr[b], model.body_jntadr[b] + model.body_jntnum[b])
                       if int(model.jnt_type[j]) in (mujoco.mjtJoint.mjJNT_HINGE, mujoco.mjtJoint.mjJNT_SLIDE))
            b = int(model.body_parentid[b])
        return out

    path = sorted(joints(int(pairs[i, 0])) ^ joints(int(pairs[i, 1])))
    if len(path) > MIN_JOINT_DISTANCE:
        return False
    vals = [np.linspace(*(model.jnt_range[j] if model.jnt_limited[j] else (-np.pi, np.pi)), NEAR_GRID) for j in path]
    adr = model.jnt_qposadr[path]
    one = CollisionPairs(model, pairs[i:i + 1])
    near = 0
    grid = list(itertools.product(*vals))
    for x in grid:
        data.qpos[:] = model.qpos0
        data.qpos[adr] = x
        mujoco.mj_kinematics(model, data)
        near += one.query(model, data, NEAR_TOL).dist[0] < NEAR_TOL
    return near > NEAR_FRACTION * len(grid)


class PoseDistances(NamedTuple):
    cutoff: float
    dist: np.ndarray
    p1: np.ndarray
    p2: np.ndarray
    lower: np.ndarray
    grad: np.ndarray


def rest_clearance(model: mujoco.MjModel, pairs: "CollisionPairs", rest_qpos: np.ndarray, margin: float) -> np.ndarray:
    data = mujoco.MjData(model)
    out = np.full(len(pairs), float(margin))
    for q in np.atleast_2d(rest_qpos):
        data.qpos[:] = q
        mujoco.mj_kinematics(model, data)
        out = np.minimum(out, pairs.distances(model, data, margin))
    return out


class CollisionPairs:
    def __init__(self, model: mujoco.MjModel, body_pairs: np.ndarray | None = None, geom_pairs: list | None = None):
        self.body_pairs = tree_pairs(model) if body_pairs is None else np.asarray(body_pairs, dtype=int)
        self.geom_pairs = ([(collision_geoms(model, b1), collision_geoms(model, b2)) for b1, b2 in self.body_pairs]
                           if geom_pairs is None else [(list(ga), list(gb)) for ga, gb in geom_pairs])
        bare = [p for p, (ga, gb) in zip(self.body_pairs.tolist(), self.geom_pairs) if not (ga and gb)]
        if bare:
            raise ValueError(f"body pairs without collision geoms: {bare}")
        gp = [(g1, g2, i) for i, (ga, gb) in enumerate(self.geom_pairs) for g1 in ga for g2 in gb]
        gp_a, gp_b, gp_pair = np.array(gp, dtype=int).reshape(-1, 3).T.copy()
        count = np.bincount(gp_pair, minlength=len(self.body_pairs))
        swap = model.geom_type[gp_a] > model.geom_type[gp_b]
        self.flat = {k: np.ascontiguousarray(v, dtype=bool if k == "gp_swap" else np.int64) for k, v in dict(
            gp_a=gp_a, gp_b=gp_b, gp_pair=gp_pair, gp_swap=swap, gp_start=np.cumsum(count) - count, gp_count=count,
            body_pairs=self.body_pairs.reshape(-1, 2)).items()}

    def __len__(self) -> int:
        return len(self.body_pairs)

    def query(self, model: mujoco.MjModel, data: mujoco.MjData, cutoff: float) -> PoseDistances:
        cutoff = float(cutoff)
        return PoseDistances(cutoff, *_core.pair_distances(model._address, data._address, self.flat, cutoff))

    def distances(self, model: mujoco.MjModel, data: mujoco.MjData, cutoff: float = DISTMAX) -> np.ndarray:
        return self.query(model, data, cutoff).dist
