#!/usr/bin/env python3
"""Rebuild the collision geoms of a robot MJCF from its visual meshes: one convex hull per body, and the bodies that
the drop rule leaves out of the self-collision pairs.

    build_colliders.py MJCF [--out FILE] [--jobs N]

The MJCF is rewritten in place unless --out names another file. Lengths are in metres.

1. Hulls. Each body with visual mesh geoms (``roto.kin.visual_meshes``) gets one collider: the convex hull of all its
   visual mesh vertices in the body frame. An end link is a body with visual meshes whose rigid group (the bodies
   welded to it) has no body with visual meshes below it across a joint: a foot, a hand, the head.
2. Drop. A body that is not an end link is dropped when its visual surface lies within DROP_TOL of the colliders of
   its neighbours (the bodies with kept colliders one joint or less away on the tree of rigid groups) over a grid of
   GRID values across the range of every joint between it and its neighbours (RANDOM_CONFIGS random grid points
   beyond GRID_JOINTS such joints), the other joints at qpos0. Bodies go in increasing order of that distance. A body
   is kept when a dropped body would be uncovered without it, or when it has a self-collision partner
   (``roto.collision.tree_pairs`` without its qpos0 and joint-grid rules) that no neighbour has. The collider of a
   dropped body takes a contype bit that no conaffinity of the model holds and conaffinity 0: it collides with no
   geom, so it is in no self-collision pair, and it keeps the body out of the ground.

The new geoms replace every collision geom. A geom ``<body>_collision_0`` with an inline mesh of the same name (hull
vertices in the body frame) takes the contact attributes and class of the body's first collision geom, or of the
model's first collision geom where the body has none. The XML keeps its comments and layout; mesh assets that only
the old collision geoms used are removed. The script checks that body masses, inertias and visual geoms are
unchanged, and prints one line per body.
"""
import argparse
import itertools
import os
import sys
import xml.etree.ElementTree as ET
from multiprocessing import get_context
from pathlib import Path

import mujoco
import numpy as np
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_retarget_slots import read_mjcf  # noqa: E402

from roto.collision import MIN_JOINT_DISTANCE  # noqa: E402
from roto.hull import Hull  # noqa: E402
from roto.kin import is_collision_geom, visual_meshes  # noqa: E402

DROP_TOL = 0.003       # a body whose visual surface lies within this of its neighbours' colliders is dropped
GRID, GRID_JOINTS, RANDOM_CONFIGS = 5, 3, 300   # drop test: joint grid
COVER_SPACING = 0.001  # spacing of the visual-surface samples of the drop test
FAR = 0.02             # distances of the drop test are capped here


def face_samples(V: np.ndarray, F: np.ndarray, spacing: float) -> tuple[np.ndarray, np.ndarray]:
    """Points (n, 3) of every triangle on a barycentric lattice whose steps are at most ``spacing`` along each edge,
    and the triangle of each (n,)."""
    tri = V[F]
    edge = np.linalg.norm(tri - np.roll(tri, 1, axis=1), axis=2).max(axis=1)
    k = np.maximum(np.ceil(edge / spacing).astype(int), 1)
    smp, sid = [], []
    for kk in np.unique(k):
        i, j = np.array([(i, j) for i in range(kk + 1) for j in range(kk + 1 - i)], dtype=np.float64).T / kk
        f = np.flatnonzero(k == kk)
        t = tri[f]
        smp.append((t[:, None, 0] + i[None, :, None] * (t[:, None, 1] - t[:, None, 0])
                    + j[None, :, None] * (t[:, None, 2] - t[:, None, 0])).reshape(-1, 3))
        sid.append(np.repeat(f, len(i)))
    return np.concatenate(smp), np.concatenate(sid)


def plane_bound(h, X):
    """Largest plane value of the points X (body frame of the hull h), clipped to [0, FAR]: 0 inside, a lower bound
    of the distance outside."""
    d = np.zeros(len(X))
    for i in range(0, len(X), 8192):
        d[i:i + 8192] = (X[i:i + 8192] @ h.nrm.T + h.off).max(axis=1)
    return np.clip(d, 0.0, FAR)


def outside(h, X):
    """Distance of the points X (body frame of the hull h) outside it, 0 inside, capped at FAR; above DROP_TOL a
    lower bound (the largest plane value)."""
    d = plane_bound(h, X)
    near = np.flatnonzero((d > 0.0) & (d <= DROP_TOL))
    if len(near):
        d[near] = np.minimum(h.signed_distance(X[near], FAR)[0], FAR)
    return d


# ---------------------------------------------------------------- the robot
class Robot:
    def __init__(self, model):
        m = self.m = model
        self.weld, self.parent = np.asarray(m.body_weldid).astype(int), np.asarray(m.body_parentid).astype(int)
        self.anc = [[] for _ in range(m.nbody)]   # rigid-group roots above every body, its own first
        for b in range(1, m.nbody):
            x = int(self.weld[b])
            while x != 0:
                self.anc[b].append(x)
                x = int(self.weld[self.parent[x]])
        self.skip = set()
        for i in range(m.nexclude):
            sig = int(m.exclude_signature[i])
            self.skip |= {(sig >> 16, sig & 0xFFFF), (sig & 0xFFFF, sig >> 16)}
        vis = {}
        for g, v in visual_meshes(m):
            b = int(m.geom_bodyid[g])
            if b:
                k = m.geom_dataid[g]
                F = m.mesh_face[m.mesh_faceadr[k]:m.mesh_faceadr[k] + m.mesh_facenum[k]].astype(int)
                R = Rotation.from_quat(m.geom_quat[g], scalar_first=True).as_matrix()
                vis.setdefault(b, []).append((v @ R.T + m.geom_pos[g], F))
        self.bodies = sorted(vis)
        self.hulls = {}   # {body: hull vertices in the body frame}
        self.surface = {}
        for b in self.bodies:
            P = np.concatenate([V for V, _ in vis[b]])
            self.hulls[b] = np.round(P[np.sort(ConvexHull(P).vertices)], 9)
            self.surface[b] = np.concatenate([np.concatenate([V, face_samples(V, F, COVER_SPACING)[0]])
                                              for V, F in vis[b]])
        below = set()
        for b in self.bodies:
            below.update(self.anc[b][1:])
        self.ends = {b for b in self.bodies if self.weld[b] not in below}

    def dist(self, a, b):
        """Joints between bodies a and b on the tree of rigid groups."""
        common = next((len(self.anc[b]) - j for j, x in enumerate(self.anc[b]) if x in self.anc[a]), 0)
        return len(self.anc[a]) + len(self.anc[b]) - 2 * common

    def eligible(self, a, b):
        return (a, b) not in self.skip and self.dist(a, b) >= MIN_JOINT_DISTANCE

    def configs(self, b, nbr):
        """(qpos addresses, values) of the drop-test grid of body b and its neighbours."""
        m, groups = self.m, {self.weld[b]} | {self.weld[n] for n in nbr if self.weld[self.parent[self.weld[n]]]
                                                == self.weld[b]}
        J = [j for j in range(m.njnt) if m.jnt_bodyid[j] in groups and m.jnt_type[j] in (2, 3)]
        vals = [np.linspace(*(m.jnt_range[j] if m.jnt_limited[j] else (-np.pi, np.pi)), GRID) for j in J]
        if len(J) <= GRID_JOINTS:
            cf = list(itertools.product(*vals))
        else:
            r = np.random.default_rng(1)
            cf = [tuple(r.choice(v) for v in vals) for _ in range(RANDOM_CONFIGS)]
        return m.jnt_qposadr[J], cf

    def cover(self, b, cols):
        """(largest distance of the visual surface of body b outside the colliders ``cols`` {body: Hull} of its
        neighbours over the drop-test grid, stopped once above DROP_TOL; neighbours; orphan partners)."""
        nbr = sorted((n for n in cols if n != b and self.dist(b, n) <= 1), key=lambda n: self.dist(b, n))
        adr, cf = self.configs(b, nbr)
        d = mujoco.MjData(self.m)
        worst = 0.0
        for c in cf:
            d.qpos[:] = self.m.qpos0
            d.qpos[adr] = c
            mujoco.mj_kinematics(self.m, d)
            W = self.surface[b] @ d.xmat[b].reshape(3, 3).T + d.xpos[b]
            o = np.full(len(W), FAR)
            for n in nbr:   # the plane bounds first: a point above DROP_TOL on all of them ends the test
                X = (W - d.xpos[n]) @ d.xmat[n].reshape(3, 3)
                o = np.minimum(o, plane_bound(cols[n], X))
            if o.max() > DROP_TOL:
                worst = max(worst, float(o.max()))
                break
            o = np.full(len(W), FAR)
            for n in nbr:
                live = np.flatnonzero(o > 0.0)   # the points that no collider so far holds
                X = (W[live] - d.xpos[n]) @ d.xmat[n].reshape(3, 3)
                o[live] = np.minimum(o[live], outside(cols[n], X))
            worst = max(worst, float(o.max()))
            if worst > DROP_TOL:
                break
        orphan = [x for x in cols if self.eligible(b, x) and not any(self.eligible(n, x) for n in nbr)]
        return worst, nbr, orphan


_R = {}   # the state that the forked workers of drop read


def _cover(b):
    return b, _R["robot"].cover(b, _R["cols"])


def drop(robot, cols, jobs):
    """Step 2 -> (dropped bodies, {body: (cover, note)})."""
    _R.update(robot=robot, cols=cols)
    with get_context("fork").Pool(jobs) as pool:
        first = dict(pool.map(_cover, [b for b in cols if b not in robot.ends], chunksize=1))
    dropped, log = [], {}
    for b in sorted(first, key=lambda b: first[b][0]):
        if first[b][0] > DROP_TOL:
            break
        alive = {k: v for k, v in cols.items() if k not in dropped}
        cov, nbr, orphan = robot.cover(b, alive) if set(first[b][1]) & set(dropped) else first[b]
        if cov > DROP_TOL or orphan:
            names = [robot.m.body(x).name for x in orphan]
            log[b] = (cov, f"kept: {'uncovered' if cov > DROP_TOL else f'orphan partners {names}'}")
            continue
        rest = {k: v for k, v in alive.items() if k != b}
        lean = [a for a in dropped if robot.dist(a, b) <= 1 and robot.cover(a, rest)[0] > DROP_TOL]
        if lean:
            log[b] = (cov, f"kept: covers dropped {[robot.m.body(a).name for a in lean]}")
            continue
        dropped.append(b)
        log[b] = (cov, "dropped")
    return dropped, log


# ---------------------------------------------------------------- the MJCF
def fmt(x) -> str:
    return " ".join(np.format_float_positional(round(float(v), 9) + 0.0, precision=9, trim="-") for v in np.ravel(x))


GEOMETRY = {"name", "type", "mesh", "pos", "quat", "size", "fromto", "euler", "axisangle", "xyaxes", "zaxis",
            "hfield"}


def insert(parent, pos, new):
    """Insert the elements ``new`` into ``parent`` at child position ``pos``, indented as their siblings."""
    kids = list(parent)
    sib = kids[pos - 1].tail if pos else parent.text
    close = None
    if pos == len(kids):   # after the last child, whose tail closes the parent
        sib, close = (kids[-2].tail if len(kids) > 1 else parent.text), kids[-1].tail
        kids[-1].tail = sib
    for i, el in enumerate(new):
        el.tail = sib
        parent.insert(pos + i, el)
    if close is not None:
        new[-1].tail = close


def remove(parent, el):
    """Remove ``el`` from ``parent``; a last child leaves its closing tail to the child before it."""
    kids = list(parent)
    if kids[-1] is el and len(kids) > 1:
        kids[-2].tail = el.tail
    parent.remove(el)


def write(path, out, model, hulls, dropped):
    """Replace the collision geoms of the MJCF ``path`` by the hulls {body: vertices} -> ``out``; the hulls of the
    ``dropped`` bodies collide with no geom."""
    free = next(1 << k for k in range(32) if not (np.bitwise_or.reduce(model.geom_conaffinity) >> k) & 1)
    head, root = read_mjcf(path)
    els = {el.get("name"): el for el in root.find("worldbody").iter("body")}
    asset = root.find("asset")
    template, removed_meshes, where, attrs = None, set(), {}, {}
    for b in range(1, model.nbody):
        el = els[model.body(b).name]
        geoms = [g for g in range(model.ngeom) if model.geom_bodyid[g] == b]
        gels = el.findall("geom")
        assert len(gels) == len(geoms), model.body(b).name
        for g, gel in zip(geoms, gels):
            if is_collision_geom(model, g):
                a = {k: v for k, v in gel.attrib.items() if k not in GEOMETRY}
                if model.geom_conaffinity[g]:   # not the collider of a dropped body
                    attrs.setdefault(b, a)
                    template = template or a
                where.setdefault(b, list(el).index(gel))
                if gel.get("mesh"):
                    removed_meshes.add(gel.get("mesh"))
                remove(el, gel)
    names = {b: f"{model.body(b).name}_collision_0" for b in hulls}
    used = {g.get("mesh") for g in root.iter("geom")}
    for mel in list(asset.findall("mesh")):   # meshes of the old collision geoms, and unused ones of a new name
        if mel.get("name") in removed_meshes | set(names.values()) and mel.get("name") not in used:
            remove(asset, mel)
    for b, n in names.items():
        el = els[model.body(b).name]
        kids = list(el)
        bits = {"contype": str(free), "conaffinity": "0"} if b in dropped else {}
        insert(el, where.get(b, next((i for i, k in enumerate(kids) if k.tag == "body"), len(kids))),
               [ET.Element("geom", {"name": n, **attrs.get(b, template), **bits, "type": "mesh", "mesh": n})])
    insert(asset, len(asset), [ET.Element("mesh", {"name": names[b], "vertex": fmt(V)}) for b, V in hulls.items()])
    Path(out).write_text(head + ET.tostring(root, encoding="unicode") + "\n")


def check(m0, path):
    m = mujoco.MjModel.from_xml_path(str(path))
    assert (m.nq, m.nv, m.nbody, m.njnt, m.nexclude) == (m0.nq, m0.nv, m0.nbody, m0.njnt, m0.nexclude), "structure"
    assert np.array_equal(m.body_mass, m0.body_mass) and np.array_equal(m.body_inertia, m0.body_inertia), "inertia"
    v0, v1 = visual_meshes(m0), visual_meshes(m)
    assert len(v0) == len(v1) and all(np.array_equal(a, b) for (_, a), (_, b) in zip(v0, v1)), "visual meshes"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mjcf", type=Path)
    ap.add_argument("--out", type=Path, help="output MJCF, in the directory of MJCF (default: rewrite MJCF)")
    ap.add_argument("--jobs", type=int, default=len(os.sched_getaffinity(0)), help="worker processes")
    args = ap.parse_args()
    model = mujoco.MjModel.from_xml_path(str(args.mjcf))
    robot = Robot(model)
    name = lambda b: model.body(b).name   # noqa: E731
    print(f"{len(robot.bodies)} bodies with visual meshes, end links {[name(b) for b in robot.ends]}", flush=True)
    cols = {b: Hull(V) for b, V in robot.hulls.items()}
    dropped, log = drop(robot, cols, args.jobs)
    out = args.out or args.mjcf
    write(args.mjcf, out, model, robot.hulls, dropped)
    check(model, out)
    for b in robot.bodies:
        note = f"; cover {1e3 * log[b][0]:.2f} mm, {log[b][1]}" if b in log else ""
        end = " [end]" if b in robot.ends else ""
        print(f"{name(b)}{end}: hull of {len(robot.hulls[b])} vertices{', no pair' if b in dropped else ''}{note}")
    n = [len(V) for V in robot.hulls.values()]
    print(f"{out}: {len(n)} hulls of {min(n)} to {max(n)} vertices; dropped {[name(b) for b in dropped]}")


if __name__ == "__main__":
    main()
