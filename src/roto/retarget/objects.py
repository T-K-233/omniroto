"""Scene objects of a clip: rigid convex bodies with a given pose at every frame, which the robot touches, carries and
keeps out of.

A ``SceneObject`` is the convex hull of its points in the object frame, with its pose (``pos``, ``quat``) in the world
at every frame of the clip. The solver reads it in three ways:

- Non-penetration: every robot collider keeps ``SqpConfig.obj_margin`` to it, the L1 term of the self-collision pairs
  (``model_with_scene`` puts the hull into the solver model on a mocap body).
- Object contact rule (``contact_rows``, ``gap_rows``), the ground contact rule of contacts.py in the frame of the
  object: a slot whose source lies within ``obj_contact_zero`` of the object at two consecutive frames copies the
  displacement of its source slot relative to the object along the two tangents of the object surface, and a robot
  body whose source slots touch the object keeps its collider at the distance of the source from it.
- Interaction mesh (mesh.py): surface samples of the object (``SceneObject.samples``) are vertices of the mesh.

The object is an input: its trajectory is the one of the source, in the world of the robot (a reader scales the scene
with the human, ``roto.datasets.body19``).
"""
import copy
from dataclasses import dataclass, field

import mujoco
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation

from .. import ground, kin
from ..ground import BODY_NAME
from .config import SqpConfig
from .contacts import ContactRows, fade, huber, tangents

HULL_DIRS = 128       # lattice directions of the support hull of an object with more points than this
BODY_PREFIX = "object_"   # the mocap body and the mesh of object i in the solver model
SNAP_CLEAR = 0.003    # m, least target of a gap row over obj_margin
MESH_FAR = 0.30       # m, source distance to an object from which ``SqpConfig.point_fade`` leaves the point weight
CHUNK = 4096          # points of one exact distance query


def sphere_directions(n: int) -> np.ndarray:
    """(n, 3) unit vectors of a Fibonacci lattice on the sphere."""
    i = np.arange(n) + 0.5
    z, phi = 1.0 - 2.0 * i / n, np.pi * (1.0 + 5.0 ** 0.5) * i
    r = np.sqrt(1.0 - z * z)
    return np.stack([r * np.cos(phi), r * np.sin(phi), z], axis=1)


def closest_on_triangles(p: np.ndarray, tri: np.ndarray) -> np.ndarray:
    """(P, 3) closest point of the triangles ``tri`` (F, 3 corners, 3) to each point of ``p`` (P, 3): the nearest of
    the closest points on the three edges of every triangle and of the projections that fall inside a triangle."""
    a, b, c = tri[:, 0], tri[:, 1], tri[:, 2]
    rows = np.arange(len(p))
    best_d, best = np.full(len(p), np.inf), np.zeros((len(p), 3))

    def take(q: np.ndarray) -> None:
        d2 = ((p[:, None] - q) ** 2).sum(-1)
        j = d2.argmin(axis=1)
        dj = d2[rows, j]
        m = dj < best_d
        best_d[m], best[m] = dj[m], q[rows, j][m]

    for u, v in ((a, b), (b, c), (c, a)):
        e = v - u
        s = np.clip(((p[:, None] - u) * e).sum(-1) / np.maximum((e * e).sum(-1), 1e-30), 0.0, 1.0)
        take(u + s[..., None] * e)
    n = np.cross(b - a, c - a)
    area = np.linalg.norm(n, axis=1)
    n = n / np.maximum(area, 1e-30)[:, None]
    q = p[:, None] - ((p[:, None] - a) * n).sum(-1)[..., None] * n
    inside = np.broadcast_to(area > 1e-12, q.shape[:2]).copy()
    for u, v in ((a, b), (b, c), (c, a)):
        inside &= (np.cross(v - u, q - u) * n).sum(-1) >= 0.0
    with np.errstate(invalid="ignore"):
        take(np.where(inside[..., None], q, np.inf))
    return best


@dataclass
class SceneObject:
    """One rigid convex object of a clip of T frames; metres, world frame z up.

    Attributes:
        name: Name of the object.
        points: (P, 3) points of the object in its own frame. The object is their convex hull; with more than
            HULL_DIRS points, the hull of their support points along HULL_DIRS directions.
        pos: (T, 3) position of the object frame in the world at every frame.
        quat: (T, 4) orientation of the object frame, w, x, y, z.
        vertices: (V, 3) hull vertices, object frame (derived).
        faces: (F, 3) hull triangles into ``vertices``, outward (derived).
        planes: (F, 4) outward unit normal n and offset d of every face: n x + d <= 0 inside (derived).
    """

    name: str
    points: np.ndarray
    pos: np.ndarray
    quat: np.ndarray
    vertices: np.ndarray = field(init=False)
    faces: np.ndarray = field(init=False)
    planes: np.ndarray = field(init=False)

    def __post_init__(self):
        pts = np.asarray(self.points, dtype=np.float64)
        self.pos, self.quat = np.asarray(self.pos, dtype=np.float64), np.asarray(self.quat, dtype=np.float64)
        self.quat = self.quat / np.linalg.norm(self.quat, axis=1, keepdims=True)
        if not (np.isfinite(pts).all() and np.isfinite(self.pos).all() and np.isfinite(self.quat).all()):
            raise ValueError(f"object {self.name} holds non-finite values")
        if len(pts) > HULL_DIRS:
            cube = np.array([[x, y, z] for x in (-1, 0, 1) for y in (-1, 0, 1) for z in (-1, 0, 1) if x or y or z])
            dirs = np.vstack([sphere_directions(HULL_DIRS), cube])   # the lattice and the 26 directions of a box
            pts = pts[np.unique((pts @ dirs.T).argmax(axis=0))]
        hull = ConvexHull(pts)
        used = np.unique(hull.simplices)
        self.vertices = pts[used]
        faces = np.searchsorted(used, hull.simplices)
        tri = self.vertices[faces]
        flip = (np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]) * hull.equations[:, :3]).sum(axis=1) < 0.0
        faces[flip] = faces[flip][:, ::-1]
        self.faces, self.planes = faces, hull.equations.copy()
        self.center = 0.5 * (self.vertices.min(axis=0) + self.vertices.max(axis=0))
        self.radius = float(np.linalg.norm(self.vertices - self.center, axis=1).max())

    @property
    def rot(self) -> np.ndarray:
        """(T, 3, 3) rotation of the object frame at every frame."""
        return Rotation.from_quat(self.quat[:, [1, 2, 3, 0]]).as_matrix()

    def local(self, x: np.ndarray) -> np.ndarray:
        """World points ``x`` (T, K, 3) in the object frame of their frame."""
        return np.einsum("tji,tkj->tki", self.rot, x - self.pos[:, None])

    def signed_distance(self, x: np.ndarray, reach: float = np.inf) -> tuple[np.ndarray, np.ndarray]:
        """Signed distance (P,) of the points ``x`` (P, 3) of the object frame to the hull, negative inside, and its
        unit gradient (P, 3): the normal of the nearest face inside the hull, the direction from the nearest point of
        the hull outside it. A point whose largest face distance is ``reach`` or more reads that lower bound of its
        distance and the normal of that face."""
        x = np.asarray(x, dtype=np.float64).reshape(-1, 3)
        d, n = np.empty(len(x)), np.empty((len(x), 3))
        tri = self.vertices[self.faces]
        for c in range(0, len(x), CHUNK):
            xc = x[c:c + CHUNK]
            s = xc @ self.planes[:, :3].T + self.planes[:, 3]
            j = s.argmax(axis=1)
            dc, nc = s[np.arange(len(xc)), j], self.planes[j, :3].copy()
            out = np.flatnonzero((dc > 0.0) & (dc < reach))
            if len(out):   # the nearest point of the hull lies on a face that the point sees
                v = xc[out] - closest_on_triangles(xc[out], tri[(s[out] > 0.0).any(axis=0)])
                r = np.linalg.norm(v, axis=1)
                ok = r > 1e-9
                dc[out[ok]], nc[out[ok]] = r[ok], v[ok] / r[ok, None]
            d[c:c + CHUNK], n[c:c + CHUNK] = dc, nc
        return d, n

    def samples(self, n: int, seed: int = 0) -> np.ndarray:
        """(n, 3) points on the hull surface in the object frame, drawn by face area with the fixed ``seed``."""
        rng = np.random.default_rng(seed)
        tri = self.vertices[self.faces]
        area = 0.5 * np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
        f = rng.choice(len(tri), size=n, p=area / area.sum())
        u, v = rng.random(n), rng.random(n)
        flip = u + v > 1.0
        u[flip], v[flip] = 1.0 - u[flip], 1.0 - v[flip]
        return tri[f, 0] + u[:, None] * (tri[f, 1] - tri[f, 0]) + v[:, None] * (tri[f, 2] - tri[f, 0])


def model_with_scene(model_path: str, ground: np.ndarray,
                     objects: tuple) -> tuple[mujoco.MjModel, np.ndarray, np.ndarray, np.ndarray]:
    """The robot model with the finite boxes of ``ground`` on one static body (``roto.ground.model_with_boxes``) and
    every object of ``objects`` as a mesh geom on its own mocap body, after the robot in the tree -> (model, (P,) geom
    id of each ground box, -1 for a half-space, (N,) body id and (N,) geom id of each object). The object geoms take
    contype 2 and conaffinity 0: MuJoCo builds their hulls and collides them with nothing, the robot bodies and geoms
    keep the ids of the robot model. Without a finite box and an object, the robot model itself."""
    finite = np.flatnonzero(np.isfinite(ground).all(axis=1))
    geom = np.full(len(ground), -1)
    none = np.zeros(0, dtype=int)
    if not len(finite) and not len(objects):
        return kin.load_model(str(model_path)), geom, none, none
    spec = mujoco.MjSpec.from_file(str(model_path))
    if len(finite):
        body = spec.worldbody.add_body(name=BODY_NAME)
        for i in finite:
            lo, hi = ground[i, :3], ground[i, 3:]
            body.add_geom(name=f"{BODY_NAME}_{i}", type=mujoco.mjtGeom.mjGEOM_BOX, size=(hi - lo) / 2,
                          pos=(hi + lo) / 2, contype=0, conaffinity=0, group=3)
    for i, o in enumerate(objects):
        name = f"{BODY_PREFIX}{i}"
        spec.add_mesh(name=name, uservert=o.vertices.ravel().tolist(), userface=o.faces.ravel().tolist())
        body = spec.worldbody.add_body(name=name, mocap=True)
        body.add_geom(name=name, type=mujoco.mjtGeom.mjGEOM_MESH, meshname=name, contype=2, conaffinity=0, group=3)
    model = spec.compile()
    geom[finite] = [model.geom(f"{BODY_NAME}_{i}").id for i in finite]
    names = [f"{BODY_PREFIX}{i}" for i in range(len(objects))]
    return (model, geom, np.array([model.body(n).id for n in names], dtype=int),
            np.array([model.geom(n).id for n in names], dtype=int))


class SourceDistances:
    """The source slots against every object: per object the slot points in its frame ``x`` (T, K, 3), their signed
    distance ``h`` (T, K) to it (a lower bound from ``reach`` on) and the unit gradient ``n`` (T, K, 3) in its frame."""

    def __init__(self, targets: np.ndarray, objects: tuple, reach: float):
        self.x, self.h, self.n = [], [], []
        for o in objects:
            x = o.local(targets)
            h, n = o.signed_distance(x, reach)
            self.x.append(x)
            self.h.append(h.reshape(x.shape[:2]))
            self.n.append(n.reshape(x.shape))

    def nearest(self) -> np.ndarray:
        """(T, K) distance of every source slot to its nearest object."""
        return np.min(self.h, axis=0)


def smoothed(o: SceneObject, sigma: float) -> SceneObject:
    """``o`` with its poses under a Gaussian filter of standard deviation ``sigma`` frames over time (the quaternions
    in one hemisphere, filtered by component and normalised); ``o`` itself for sigma 0."""
    if sigma <= 0 or len(o.pos) < 3:
        return o
    out = copy.copy(o)
    q = o.quat.copy()
    flip = np.cumprod(np.where(np.einsum("ti,ti->t", q[1:], q[:-1]) < 0.0, -1.0, 1.0))
    q[1:] *= flip[:, None]
    q = gaussian_filter1d(q, sigma, axis=0, mode="nearest")
    out.pos = gaussian_filter1d(o.pos, sigma, axis=0, mode="nearest")
    out.quat = q / np.linalg.norm(q, axis=1, keepdims=True)
    return out


def steadiness(src: SourceDistances, objects: tuple, fps: float, cfg: SqpConfig) -> list[np.ndarray]:
    """Per object the weight factor (T, K) in (0, 1] of the contact rows of every slot: 1 / (1 + (j / obj_jerk)^2).
    j is the jerk of the point of the object under the slot, the third difference times fps^3 of the world positions
    that the point x_t of the object frame takes under the object poses of t-1 to t+2, the larger of the two
    differences that hold frame t and of the one before. A tracked object pose that jumps (a rotation of a ball of
    800 deg/s over one frame) has a jerk far over that of a carried object; the rows hold the robot slot in the frame
    of the object, so they would pass the jump on to the arm. All 1 with ``cfg.obj_jerk`` 0."""
    out = []
    for o, x in zip(objects, src.x):
        T = len(x)
        g = np.ones(x.shape[:2])
        if cfg.obj_jerk > 0 and T >= 4:
            R = o.rot
            c = [np.einsum("tij,tkj->tki", R[1 + a:T - 2 + a], x[1:T - 2]) + o.pos[1 + a:T - 2 + a, None]
                 for a in (-1, 0, 1, 2)]   # the point of frame t under the poses t-1, t, t+1, t+2; t = 1 .. T-3
            j = np.linalg.norm(c[3] - 3.0 * c[2] + 3.0 * c[1] - c[0], axis=2) * fps ** 3
            j = np.concatenate([j[:1], j, j[-1:], j[-1:]])                       # (T, K): the difference of t-1 .. t+2
            j = np.maximum(j, np.concatenate([j[:1], j[:-1]]))                   # and the one before
            j = np.maximum(j, np.concatenate([j[1:], j[-1:]]))                   # and the one after
            g = 1.0 / (1.0 + (j / cfg.obj_jerk) ** 2)
        out.append(g)
    return out


def contact_rows(src: SourceDistances, objects: tuple, slot_body: np.ndarray, fps: float,
                 cfg: SqpConfig, sigma: float = 0.0) -> ContactRows:
    """The tangential contact rows of the source slots on the objects: the rule of ``contacts.contact_rows`` in the
    frame of each object. A slot within ``cfg.obj_contact_zero`` of an object at t and t+1 gives two rows over
    t -> t+1: along the two tangents of the object surface at the midpoint of its two positions in the object frame,
    the robot slot moves relative to the object as its source slot does. The rows are linear in the two robot slot
    positions (``ContactRows.tangent`` at t, ``tangent_next`` at t+1, the tangents turned into the world by the object
    orientation of each frame). A body whose contact slots move at most ``cfg.contact_speed`` relative to the object
    (their fade-weighted mean speed) gets zero targets: it holds the object without sliding on it. With ``sigma`` the
    source displacements come from the slot positions in the object frame under a Gaussian filter of that many
    frames over time: the rows are stiff, and would pass the frame-to-frame noise of the source on to the arm."""
    T = len(src.x[0]) if objects else 0
    rows = ContactRows(np.zeros((T, 0)), *([[] for _ in range(max(T - 1, 0))] for _ in range(7)))
    for o, x, h, g in zip(objects, src.x, src.h, steadiness(src, objects, fps, cfg)):
        f = fade(h, cfg.obj_contact_full, cfg.obj_contact_zero)
        if sigma > 0 and T >= 3:
            x = gaussian_filter1d(x, sigma, axis=0, mode="nearest")
        both = (f[:-1] > 0.0) & (f[1:] > 0.0)
        tt, kk = np.nonzero(both)
        n_mid = o.signed_distance(0.5 * (x[tt, kk] + x[tt + 1, kk]))[1]
        R, start = o.rot, np.searchsorted(tt, np.arange(T))
        for t in range(T - 1):
            ks, nm = kk[start[t]:start[t + 1]], n_mid[start[t]:start[t + 1]]
            d = x[t + 1, ks] - x[t, ks]
            wk = np.minimum(f[t, ks], f[t + 1, ks])
            bk = slot_body[ks]
            planted = np.zeros(len(ks), dtype=bool)
            for b in np.unique(bk):
                sel = bk == b
                ws = wk[sel]
                if ws @ np.linalg.norm(d[sel], axis=1) / ws.sum() * fps <= cfg.contact_speed:
                    d[sel], planted[sel] = 0.0, True
            tk = tangents(nm)
            a0, a1 = tk @ R[t].T, tk @ R[t + 1].T
            rows.slots[t].append(ks)
            rows.tangent[t].append(a0)
            rows.tangent_next[t].append(a1)
            rows.disp[t].append(np.einsum("kij,kj->ki", tk, d) + a1 @ o.pos[t + 1] - a0 @ o.pos[t])
            rows.fade[t].append(wk)
            rows.planted[t].append(planted)
            rows.weight[t].append(cfg.w_obj_contact * wk * np.minimum(g[t, ks], g[t + 1, ks]))
    empty = dict(slots=np.zeros(0, dtype=int), tangent=np.zeros((0, 2, 3)), tangent_next=np.zeros((0, 2, 3)),
                 disp=np.zeros((0, 2)), fade=np.zeros(0), planted=np.zeros(0, dtype=bool), weight=np.zeros(0))
    return ContactRows(rows.height, **{k: [np.concatenate(v) if v else empty[k] for v in getattr(rows, k)]
                                       for k in empty})


def merge_rows(a: ContactRows, b: ContactRows) -> ContactRows:
    """The rows of ``a`` (whose ``height`` is kept) followed, in every interval, by those of ``b``."""
    return ContactRows(a.height, *([np.concatenate([x, y]) for x, y in zip(getattr(a, k), getattr(b, k))]
                                   for k in ContactRows._fields[1:]))


def gap_rows(src: SourceDistances, slot_body: np.ndarray, end_bodies: np.ndarray, cfg: SqpConfig,
             steady: list[np.ndarray] | None = None, sigma: float = 0.0) -> list[list[tuple]]:
    """The gap rows of the object contact rule, the rows along the contact normal -> per frame a list of (object
    index, slots (n,), weights (n,), targets (n,) in m). A slot whose source lies within ``cfg.obj_contact_zero`` of an
    object keeps a target distance to that object. Its weight is its fade (``cfg.obj_contact_full`` to
    ``cfg.obj_contact_zero``) over the sum of the fades of its body at that frame where that sum exceeds 1, so a body
    weighs at most ``cfg.w_obj_gap`` whatever its slot count (the torso holds a third of the slots). The target is the
    distance h of its source slot less the snap of its body, and at least ``cfg.obj_margin`` + SNAP_CLEAR: a slot lies
    on or inside its collider, so the collider then rests clear of the L1 rows of the object pairs, whose gradient
    jumps between two flat faces in contact.

    With ``cfg.obj_snap`` a body of ``end_bodies`` (the hands and feet: the bodies without a child body) has the snap
    fade(h_min) (h_min - obj_margin - SNAP_CLEAR), h_min the least source distance of its slots: a hand within
    ``obj_contact_full``
    of the object in the source touches it on the robot, its slots keeping their offsets from each other, and the snap
    fades out to ``obj_contact_zero``. The source skin is a generic body without finger motion, so its hands hold an
    object from up to a few cm away. The distance of a point to a convex object is smooth outside it, unlike that of
    two polytopes with parallel faces. ``sigma`` filters the source distances of the targets over time
    (``cfg.obj_smooth`` in frames of the clip). ``steady`` (``steadiness``) scales the weights; they are slopes per
    metre,
    ``cfg.w_obj_gap`` at most per body."""
    T = len(src.h[0]) if src.h else 0
    out, floor = [[] for _ in range(T)], cfg.obj_margin + SNAP_CLEAR
    for i, h in enumerate(src.h):
        if sigma > 0 and T >= 3:   # the weights and targets follow the source distances filtered over time
            h = gaussian_filter1d(h, sigma, axis=0, mode="nearest")
        f = fade(h, cfg.obj_contact_full, cfg.obj_contact_zero)
        snap, share = np.zeros_like(h), np.ones_like(h)
        for b in np.unique(slot_body):
            sel = slot_body == b
            share[:, sel] = np.maximum(f[:, sel].sum(axis=1), 1.0)[:, None]
            if cfg.obj_snap and b in end_bodies:
                h_min = h[:, sel].min(axis=1)
                snap[:, sel] = (fade(h_min, cfg.obj_contact_full, cfg.obj_contact_zero)
                                * (h_min - floor))[:, None]
        for t in range(T):
            ks = np.flatnonzero(f[t] > 0.0)
            if len(ks):
                w = cfg.w_obj_gap * f[t, ks] / share[t, ks] * (1.0 if steady is None else steady[i][t, ks])
                out[t].append((i, ks, w, np.maximum(h[t, ks] - snap[t, ks], floor)))
    return out


def scene_rows(targets: np.ndarray, objects: tuple, slot_body: np.ndarray, end_bodies: np.ndarray, fps: float,
               cfg: SqpConfig) -> tuple[ContactRows | None, list | None, tuple, np.ndarray | None]:
    """The rows of a clip against its scene objects -> (tangential rows or None, gap rows or None, the objects at the
    poses that these rows take, the (T, K) reach of ``cfg.point_fade`` or None). The rows take the object poses and
    the source distances under the filter of ``cfg.obj_smooth`` (in frames at 30 fps)."""
    if not objects:
        return None, None, objects, None
    sigma = cfg.obj_smooth * fps / 30.0
    src = SourceDistances(targets, objects, MESH_FAR)
    calm = tuple(smoothed(o, sigma) for o in objects)
    src_calm = SourceDistances(targets, calm, MESH_FAR) if sigma > 0 else src
    rows = contact_rows(src_calm, calm, slot_body, fps, cfg, sigma) if cfg.w_obj_contact > 0 else None
    gap = (gap_rows(src_calm, slot_body, end_bodies, cfg, steadiness(src, objects, fps, cfg), sigma)
           if cfg.w_obj_gap > 0 else None)
    near = fade(src.nearest(), cfg.obj_contact_zero, MESH_FAR) if cfg.point_fade > 0 else None
    return rows, gap, calm, near


def ground_gap_rows(gap: list | None, height: np.ndarray, slot_body: np.ndarray, fps: float,
                    cfg: SqpConfig) -> list | None:
    """``gap`` with the ground gap rows of ``cfg.w_ground_gap``: per frame and body in ground contact one row
    (-1, slots (n,), weight, target, coefficients (n,)): the mean distance of its contact slots to the ground, by
    their fades of the contact rule, keeps that of their source slots (``height`` (T, K)), filtered over the frames
    in contact by ``cfg.obj_smooth``."""
    if cfg.w_ground_gap <= 0:
        return gap
    gap = gap or [[] for _ in range(len(height))]
    gf = fade(height, cfg.contact_full, cfg.contact_zero)
    for b in np.unique(slot_body):
        sel = np.flatnonzero(slot_body == b)
        tot = gf[:, sel].sum(axis=1)
        mean = (gf[:, sel] * height[:, sel]).sum(axis=1) / np.maximum(tot, 1e-12)
        if cfg.obj_smooth > 0 and len(mean) >= 3:   # the frames out of contact hold the last value
            mean = mean[np.maximum.accumulate(np.where(tot > 0.0, np.arange(len(mean)), 0))]
            mean = gaussian_filter1d(mean, cfg.obj_smooth * fps / 30.0, mode="nearest")
        for t in np.flatnonzero(tot > 0.0):
            on = gf[t, sel] > 0.0
            gap[t].append((-1, sel[on], cfg.w_ground_gap * gf[t, sel].max(), mean[t], gf[t, sel[on]] / tot[t]))
    return gap


def gap_cost(rows: list, t: int, p_s: np.ndarray, calm: tuple, boxes: np.ndarray, delta: float) -> tuple[float, list]:
    """Huber cost of the gap rows ``rows`` of frame ``t`` at the robot slots ``p_s`` (K, 3) and, per entry, (slots,
    world directions (n, 3), Huber gradient, Huber curvature, one row for the entry or one per slot)."""
    cost, out = 0.0, []
    for i, ks, w, target, *coef in rows:
        if i < 0:   # one row: the weighted mean distance of the slots to the ground
            dist = np.array([coef[0] @ ground.distance(boxes, p_s[ks])])
            n = coef[0][:, None] * ground.normal(boxes, p_s[ks])
        else:       # the distance to the object at its filtered pose
            R = calm[i].rot[t]
            dist, n = calm[i].signed_distance((p_s[ks] - calm[i].pos[t]) @ R)
            n = n @ R.T
        hv, hg, hc = huber(dist - target, np.broadcast_to(w, dist.shape).astype(float), delta)
        cost += float(hv.sum())
        out.append((ks, n, hg, hc, i < 0))
    return cost, out
