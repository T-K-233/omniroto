"""Signed distances between body pairs (``CollisionPairs``: the smallest ``mj_geomDistance`` over their geoms, capped
at a query cutoff), their configuration gradients and per-pair clearances (``rest_clearance``)."""
import itertools
from typing import NamedTuple

import mujoco
import numpy as np

from . import _core
from .kin import is_collision_geom, per_model

MIN_JOINT_DISTANCE = 3   # body pairs closer than this on the weld-collapsed tree are never scored (``tree_pairs``)
NEAR_GRID = 5            # values per joint of the joint grid of a short pair (``tree_pairs``)
NEAR_TOL = 0.001         # m, a short pair within this on more than NEAR_FRACTION of its grid is not scored
NEAR_FRACTION = 0.5
DISTMAX = 0.15           # m, default query cutoff: pairs farther apart are not evaluated


def collision_geoms(model: mujoco.MjModel, body_id: int) -> list[int]:
    """The collision geoms of body ``body_id``."""
    return [g for g in range(model.ngeom) if model.geom_bodyid[g] == body_id and is_collision_geom(model, g)]


@per_model
def tree_pairs(model: mujoco.MjModel) -> np.ndarray:
    """(P, 2) ids of the body pairs scored for self-collision, ascending; selfcol_frac and selfcol_max_mm
    (retarget/qa.py) report on these pairs.

    Both bodies carry collision geoms, lie at least MIN_JOINT_DISTANCE joints apart on the weld-collapsed tree, have a
    contype/conaffinity-compatible geom pair, are not in the model's exclude list and do not penetrate at qpos0.

    A short pair (at most MIN_JOINT_DISTANCE joints on its tree path) is scored only when it is within NEAR_TOL on at
    most NEAR_FRACTION of its joint grid: NEAR_GRID values across each path joint's range ((-pi, pi) if unlimited),
    the other joints at qpos0. A pair that close over most of the range is a joint's own housing (a waist link against
    the pelvis), not two bodies that can collide.
    """
    weld, parent = np.asarray(model.body_weldid).astype(int), np.asarray(model.body_parentid).astype(int)
    anc: list[list[int]] = [[] for _ in range(model.nbody)]   # weld-collapsed ancestors of every body, itself first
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
            # depth of the common ancestor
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
    """Whether the short pair ``pairs[i]`` is within NEAR_TOL on more than NEAR_FRACTION of its joint grid
    (``tree_pairs``); False for a pair with more than MIN_JOINT_DISTANCE joints on its path."""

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
    """The pair distances of one pose at one query cutoff (``CollisionPairs.query``)."""

    cutoff: float        # m
    dist: np.ndarray     # (P,) signed distances, capped at the cutoff
    p1: np.ndarray       # (P, 3) witness point on body 1 of every pair under the cutoff (zero at the cap)
    p2: np.ndarray       # (P, 3) witness point on body 2
    lower: np.ndarray    # (P,) lower bound of every distance: dist under the cutoff; at the cap the larger of the
                         # cutoff and the smallest bounding sphere and box gap of its geom pairs
    grad: np.ndarray     # (P, nv) d dist / dq = u^T (J_p2 - J_p1), J_p the Jacobian of a witness point fixed in its
                         # body and u the unit vector from witness point 1 to 2, sign flipped when the pair penetrates
                         # so that dist = u . (p2 - p1); zero at the cap or for coincident witness points


def rest_clearance(model: mujoco.MjModel, pairs: "CollisionPairs", rest_qpos: np.ndarray, margin: float) -> np.ndarray:
    """(P,) clearance of each pair: the smaller of ``margin`` and the pair's smallest distance over the built poses
    ``rest_qpos`` (R, nq). Links that the design places side by side thus count as clear in every built pose."""
    data = mujoco.MjData(model)
    out = np.full(len(pairs), float(margin))
    for q in np.atleast_2d(rest_qpos):
        data.qpos[:] = q
        mujoco.mj_kinematics(model, data)
        out = np.minimum(out, pairs.distances(model, data, margin))
    return out


class CollisionPairs:
    """Distances of body pairs: ``tree_pairs`` of the model, or ``body_pairs`` (P, 2). A pair uses the
    collision geoms of its bodies, or its ``geom_pairs`` entry (geoms of body 1, geoms of body 2).

    A pair distance is the smallest distance of its geom pairs, capped at the query cutoff. A cutoff at the largest
    pair margin gives the exact violation max(margin - dist, 0) of every pair and skips most geom queries.

    Broad phase (C++, ``PairSet``, cpp/engine.cpp): the bounding-sphere gap and the oriented-box gap (the largest
    gap along the face normals of either box) bound a geom distance from below. A body pair queries its geom pairs in
    the order of these bounds and skips one whose bound is at least the smallest distance so far; the others use that
    distance, while positive, as the ``mj_geomDistance`` cutoff. A result under a cutoff is the same at any higher
    cutoff, and a cutoff within about 10 nm above the distance can return the cutoff, so the pair distance matches a
    full-cutoff query to that precision. ``mj_geomDistance`` puts the from-point on its first geom only when that geom
    has the lower (or same) type, so each geom pair is queried lower type first and its witness points are mapped
    back. The lower bound of a pair is the smallest bound of its geom pairs, at least the cutoff."""

    def __init__(self, model: mujoco.MjModel, body_pairs: np.ndarray | None = None, geom_pairs: list | None = None):
        self.body_pairs = tree_pairs(model) if body_pairs is None else np.asarray(body_pairs, dtype=int)
        self.geom_pairs = ([(collision_geoms(model, b1), collision_geoms(model, b2)) for b1, b2 in self.body_pairs]
                           if geom_pairs is None else [(list(ga), list(gb)) for ga, gb in geom_pairs])
        bare = [p for p, (ga, gb) in zip(self.body_pairs.tolist(), self.geom_pairs) if not (ga and gb)]
        if bare:
            raise ValueError(f"body pairs without collision geoms: {bare}")
        # flat geom-pair arrays, pair-major, for the broad phase
        gp = [(g1, g2, i) for i, (ga, gb) in enumerate(self.geom_pairs) for g1 in ga for g2 in gb]
        gp_a, gp_b, gp_pair = np.array(gp, dtype=int).reshape(-1, 3).T.copy()
        count = np.bincount(gp_pair, minlength=len(self.body_pairs))
        swap = model.geom_type[gp_a] > model.geom_type[gp_b]   # call order: lower geom type first
        self.flat = {k: np.ascontiguousarray(v, dtype=bool if k == "gp_swap" else np.int64) for k, v in dict(
            gp_a=gp_a, gp_b=gp_b, gp_pair=gp_pair, gp_swap=swap, gp_start=np.cumsum(count) - count, gp_count=count,
            body_pairs=self.body_pairs.reshape(-1, 2)).items()}

    def __len__(self) -> int:
        return len(self.body_pairs)

    def query(self, model: mujoco.MjModel, data: mujoco.MjData, cutoff: float) -> PoseDistances:
        """Pair distances and gradients of the current pose of ``data`` (after ``mj_kinematics``) at ``cutoff``
        (``PoseDistances``); in C++ (cpp/engine.cpp, ``PairSet``)."""
        cutoff = float(cutoff)
        return PoseDistances(cutoff, *_core.pair_distances(model._address, data._address, self.flat, cutoff))

    def distances(self, model: mujoco.MjModel, data: mujoco.MjData, cutoff: float = DISTMAX) -> np.ndarray:
        """(P,) signed distances of the pairs in the current pose, capped at ``cutoff``."""
        return self.query(model, data, cutoff).dist
