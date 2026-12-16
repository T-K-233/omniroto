import copy
from dataclasses import dataclass, field

import mujoco
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation

from .. import ground
from ..ground import model_with_boxes
from ..hull import Hull
from ..retarget.contacts import ContactRows, fade, huber, tangents
from .config import OmniConfig

BODY_PREFIX = "object_"
SNAP_CLEAR = 0.003
HOLD_FULL = 0.15
HOLD_ZERO = 0.25
MESH_FAR = 0.30


@dataclass
class SceneObject:
    name: str
    points: np.ndarray
    pos: np.ndarray
    quat: np.ndarray
    vertices: np.ndarray = field(init=False)
    faces: np.ndarray = field(init=False)
    holds: dict[int, np.ndarray] | None = None

    def __post_init__(self):
        pts = np.asarray(self.points, dtype=np.float64)
        self.pos, self.quat = np.asarray(self.pos, dtype=np.float64), np.asarray(self.quat, dtype=np.float64)
        self.quat = self.quat / np.linalg.norm(self.quat, axis=1, keepdims=True)
        if not (np.isfinite(pts).all() and np.isfinite(self.pos).all() and np.isfinite(self.quat).all()):
            raise ValueError(f"object {self.name} holds non-finite values")
        hull = ConvexHull(pts)
        used = np.unique(hull.simplices)
        self.vertices = pts[used]
        faces = np.searchsorted(used, hull.simplices)
        tri = self.vertices[faces]
        flip = (np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]) * hull.equations[:, :3]).sum(axis=1) < 0.0
        faces[flip] = faces[flip][:, ::-1]
        self.faces, self.hull = faces, Hull(self.vertices)

    @property
    def rot(self) -> np.ndarray:
        return Rotation.from_quat(self.quat[:, [1, 2, 3, 0]]).as_matrix()

    def local(self, x: np.ndarray) -> np.ndarray:
        return np.einsum("tji,tkj->tki", self.rot, x - self.pos[:, None])

    def signed_distance(self, x: np.ndarray, reach: float = np.inf) -> tuple[np.ndarray, np.ndarray]:
        return self.hull.signed_distance(np.asarray(x, dtype=np.float64).reshape(-1, 3), reach)

    def samples(self, n: int, seed: int = 0) -> np.ndarray:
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
    def add(spec: mujoco.MjSpec) -> None:
        for i, o in enumerate(objects):
            name = f"{BODY_PREFIX}{i}"
            spec.add_mesh(name=name, uservert=o.vertices.ravel().tolist(), userface=o.faces.ravel().tolist())
            body = spec.worldbody.add_body(name=name, mocap=True)
            body.add_geom(name=name, type=mujoco.mjtGeom.mjGEOM_MESH, meshname=name, contype=2, conaffinity=0, group=3)

    model, geom = model_with_boxes(model_path, ground, add if objects else None)
    names = [f"{BODY_PREFIX}{i}" for i in range(len(objects))]
    return (model, geom, np.array([model.body(n).id for n in names], dtype=int),
            np.array([model.geom(n).id for n in names], dtype=int))


def end_bodies(model: mujoco.MjModel) -> np.ndarray:
    links = np.flatnonzero(model.body_weldid == np.arange(model.nbody))[1:]
    return np.setdiff1d(links, model.body_weldid[model.body_parentid[links]])


class SourceDistances:
    def __init__(self, targets: np.ndarray, objects: tuple, reach: float):
        self.x, self.h, self.n = [], [], []
        for o in objects:
            x = o.local(targets)
            h, n = o.signed_distance(x, reach)
            self.x.append(x)
            self.h.append(h.reshape(x.shape[:2]))
            self.n.append(n.reshape(x.shape))

    def nearest(self) -> np.ndarray:
        return np.min(self.h, axis=0)


def smoothed(o: SceneObject, sigma: float) -> SceneObject:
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


def steadiness(src: SourceDistances, objects: tuple, fps: float, cfg: OmniConfig) -> list[np.ndarray]:
    out = []
    for o, x in zip(objects, src.x):
        T = len(x)
        g = np.ones(x.shape[:2])
        if cfg.obj_jerk > 0 and T >= 4:
            R = o.rot
            c = [np.einsum("tij,tkj->tki", R[1 + a:T - 2 + a], x[1:T - 2]) + o.pos[1 + a:T - 2 + a, None]
                 for a in (-1, 0, 1, 2)]
            j = np.linalg.norm(c[3] - 3.0 * c[2] + 3.0 * c[1] - c[0], axis=2) * fps ** 3
            j = np.concatenate([j[:1], j, j[-1:], j[-1:]])
            j = np.maximum(j, np.concatenate([j[:1], j[:-1]]))
            j = np.maximum(j, np.concatenate([j[1:], j[-1:]]))
            g = 1.0 / (1.0 + (j / cfg.obj_jerk) ** 2)
        out.append(g)
    return out


def contact_rows(src: SourceDistances, objects: tuple, slot_body: np.ndarray, fps: float,
                 cfg: OmniConfig, sigma: float = 0.0) -> ContactRows:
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
    return ContactRows(a.height, *([np.concatenate([x, y]) for x, y in zip(getattr(a, k), getattr(b, k))]
                                   for k in ContactRows._fields[1:]))


def gap_rows(src: SourceDistances, slot_body: np.ndarray, end_bodies: np.ndarray, cfg: OmniConfig,
             steady: list[np.ndarray] | None = None, sigma: float = 0.0) -> list[list[tuple]]:
    T = len(src.h[0]) if src.h else 0
    out, floor = [[] for _ in range(T)], cfg.obj_margin + SNAP_CLEAR
    for i, h in enumerate(src.h):
        if sigma > 0 and T >= 3:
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


def hold(src: SourceDistances, objects: tuple, slot_body: np.ndarray, cfg: OmniConfig, sigma: float) -> None:
    floor = cfg.obj_margin + SNAP_CLEAR
    for b in {b for o in objects for b in o.holds or ()}:
        sel = slot_body == b
        near = np.stack([h[:, sel].min(axis=1) for h in src.h])
        held = np.stack([(o.holds or {}).get(b, np.zeros(near.shape[1])) for o in objects])
        nearest = np.where(held > 0, near, np.inf).argmin(axis=0)
        for i, h in enumerate(src.h):
            w = held[i] * (nearest == i) * fade(near[i], HOLD_FULL, HOLD_ZERO)
            if sigma > 0:
                w = gaussian_filter1d(w, 2.0 * sigma, mode="nearest")
            h[:, sel] -= (w * np.maximum(near[i] - floor, 0.0))[:, None]


def scene_rows(targets: np.ndarray, objects: tuple, slot_body: np.ndarray, end_bodies: np.ndarray, fps: float,
               cfg: OmniConfig) -> tuple[ContactRows | None, list | None, tuple, np.ndarray | None]:
    if not objects:
        return None, None, objects, None
    sigma = cfg.obj_smooth * fps / 30.0
    src = SourceDistances(targets, objects, MESH_FAR)
    calm = tuple(smoothed(o, sigma) for o in objects)
    src_calm = SourceDistances(targets, calm, MESH_FAR) if sigma > 0 else src
    hold(src_calm, objects, slot_body, cfg, sigma)
    rows = contact_rows(src_calm, calm, slot_body, fps, cfg, sigma) if cfg.w_obj_contact > 0 else None
    gap = (gap_rows(src_calm, slot_body, end_bodies, cfg, steadiness(src, objects, fps, cfg), sigma)
           if cfg.w_obj_gap > 0 else None)
    near = fade(src.nearest(), cfg.obj_contact_zero, MESH_FAR) if cfg.point_fade > 0 else None
    return rows, gap, calm, near


def ground_gap_rows(gap: list | None, height: np.ndarray, slot_body: np.ndarray, fps: float,
                    cfg: OmniConfig) -> list | None:
    if cfg.w_ground_gap <= 0:
        return gap
    gap = gap or [[] for _ in range(len(height))]
    gf = fade(height, cfg.contact_full, cfg.contact_zero)
    for b in np.unique(slot_body):
        sel = np.flatnonzero(slot_body == b)
        tot = gf[:, sel].sum(axis=1)
        mean = (gf[:, sel] * height[:, sel]).sum(axis=1) / np.maximum(tot, 1e-12)
        if cfg.obj_smooth > 0 and len(mean) >= 3 and tot.any():
            idx = np.maximum.accumulate(np.where(tot > 0.0, np.arange(len(mean)), 0))
            idx[:np.argmax(tot > 0.0)] = np.argmax(tot > 0.0)
            mean = mean[idx]
            mean = gaussian_filter1d(mean, cfg.obj_smooth * fps / 30.0, mode="nearest")
        for t in np.flatnonzero(tot > 0.0):
            on = gf[t, sel] > 0.0
            gap[t].append((-1, sel[on], cfg.w_ground_gap * gf[t, sel].max(), mean[t], gf[t, sel[on]] / tot[t]))
    return gap


def gap_cost(rows: list, t: int, p_s: np.ndarray, calm: tuple, boxes: np.ndarray, delta: float) -> tuple[float, list]:
    cost, out = 0.0, []
    for i, ks, w, target, *coef in rows:
        if i < 0:
            dist = np.array([coef[0] @ ground.distance(boxes, p_s[ks])])
            n = coef[0][:, None] * ground.normal(boxes, p_s[ks])
        else:
            R = calm[i].rot[t]
            dist, n = calm[i].signed_distance((p_s[ks] - calm[i].pos[t]) @ R)
            n = n @ R.T
        hv, hg, hc = huber(dist - target, np.broadcast_to(w, dist.shape).astype(float), delta)
        cost += float(hv.sum())
        out.append((ks, n, hg, hc, i < 0))
    return cost, out
