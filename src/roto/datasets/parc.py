import pickle
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
from scipy import ndimage
from scipy.spatial.transform import Rotation

from .. import ground
from ..retarget.clip import Clip
from ..retarget.problem import BINDING_SLOT_FIELDS, PARC_FILE, Robot, Source
from . import timing

TERRAIN_DEPTH = 1.0

CHAR_BODIES = (
    ("pelvis", -1, (0.0, 0.0, 0.0)),
    ("torso", 0, (0.0, 0.0, 0.236151)),
    ("head", 1, (0.0, 0.0, 0.223894)),
    ("right_upper_arm", 1, (-0.02405, -0.18311, 0.2435)),
    ("right_lower_arm", 3, (0.0, -0.274788, 0.0)),
    ("right_hand", 4, (0.0, -0.258947, 0.0)),
    ("left_upper_arm", 1, (-0.02405, 0.18311, 0.2435)),
    ("left_lower_arm", 6, (0.0, 0.274788, 0.0)),
    ("left_hand", 7, (0.0, 0.258947, 0.0)),
    ("right_thigh", 0, (0.0, -0.084887, 0.0)),
    ("right_shin", 9, (0.0, 0.0, -0.421546)),
    ("right_foot", 10, (0.0, 0.0, -0.40987)),
    ("left_thigh", 0, (0.0, 0.084887, 0.0)),
    ("left_shin", 12, (0.0, 0.0, -0.421546)),
    ("left_foot", 13, (0.0, 0.0, -0.40987)),
)
_BODY_NAMES = [n for n, _, _ in CHAR_BODIES]

CHAR_DOFS = (3, 3, 3, 1, 0, 3, 1, 0, 3, 1, 3, 3, 1, 3)
CHAR_HINGE_AXIS = {"right_lower_arm": (0.0, 0.0, 1.0), "left_lower_arm": (0.0, 0.0, 1.0),
                   "right_shin": (0.0, 1.0, 0.0), "left_shin": (0.0, 1.0, 0.0)}
CHAR_GEOMS = (
    ("pelvis", "sphere", (0.0, 0.0, 0.07, 0.09)),
    ("pelvis", "sphere", (0.0, 0.0, 0.205, 0.07)),
    ("torso", "sphere", (0.0, 0.0, 0.12, 0.11)),
    ("torso", "capsule", (-0.0060125, -0.0457775, 0.2287955, -0.016835, -0.128177, 0.2376182, 0.045)),
    ("torso", "capsule", (-0.0060125, 0.0457775, 0.2287955, -0.016835, 0.128177, 0.2376182, 0.045)),
    ("head", "sphere", (0.0, 0.0, 0.175, 0.095)),
    ("right_upper_arm", "capsule", (0.0, -0.03, 0.0, 0.0, -0.23, 0.0, 0.045)),
    ("right_lower_arm", "capsule", (0.0, -0.035, 0.0, 0.0, -0.1875, 0.0, 0.04)),
    ("right_hand", "sphere", (0.0, 0.0, 0.0, 0.04)),
    ("left_upper_arm", "capsule", (0.0, 0.03, 0.0, 0.0, 0.23, 0.0, 0.045)),
    ("left_lower_arm", "capsule", (0.0, 0.035, 0.0, 0.0, 0.1875, 0.0, 0.04)),
    ("left_hand", "sphere", (0.0, 0.0, 0.0, 0.04)),
    ("right_thigh", "capsule", (0.0, 0.0, -0.04, 0.0, 0.0, -0.36, 0.055)),
    ("right_shin", "capsule", (0.0, 0.0, -0.03, 0.0, 0.0, -0.355, 0.05)),
    ("right_foot", "box", (0.045, 0.0, -0.0225, 0.0885, 0.045, 0.0275)),
    ("left_thigh", "capsule", (0.0, 0.0, -0.04, 0.0, 0.0, -0.36, 0.055)),
    ("left_shin", "capsule", (0.0, 0.0, -0.03, 0.0, 0.0, -0.355, 0.05)),
    ("left_foot", "box", (0.045, 0.0, -0.0225, 0.0885, 0.045, 0.0275)),
)
FEET, HANDS = ("left_foot", "right_foot"), ("left_hand", "right_hand")
LIMBS = FEET + HANDS

DX = 0.4
FOOT_SPEED = 0.25
HAND_RISE = 0.1
HAND_SPEED = 1.0
HAND_FRAMES = 2
PLANT_SPEED = 0.7
FLIGHT_FRAMES = 10
SINK = 0.01
LEVEL_TOL = 0.05
RAISE = 0.05
INPAINT_PAD = 2
INPAINT_OFFSETS = 20

ORIGINAL_DIR, COPY_DIR = "initial", "initial_aug"
EXCLUDED_CATEGORIES = ("misc_mdm",)
COPY_TOL = 1e-4


@dataclass
class ParcMotion:
    root_pos: np.ndarray
    root_rot: np.ndarray
    joint_rot: np.ndarray
    fps: float
    hf: np.ndarray | None = None
    min_point: np.ndarray | None = None
    dx: float | None = None


def read_parc(path: str | Path) -> ParcMotion:
    with open(path, "rb") as f:
        container = pickle.load(f)
    if not isinstance(container, dict) or not container.get("motion_data") or not container.get("terrain_data"):
        raise ValueError(f"{path}: not a PARC clip with motion_data and terrain_data")
    m, t = pickle.loads(container["motion_data"]), pickle.loads(container["terrain_data"])
    a = lambda d, k: np.asarray(d[k], dtype=np.float64)  # noqa: E731
    out = ParcMotion(a(m, "root_pos"), a(m, "root_rot"), a(m, "joint_rot"), float(m["fps"]), a(t, "hf"),
                     a(t, "min_point"), float(t["dx"]))
    T = len(out.root_pos)
    if (out.root_pos.shape != (T, 3) or out.root_rot.shape != (T, 4)
            or out.joint_rot.shape != (T, len(CHAR_BODIES) - 1, 4) or out.hf.ndim != 2 or out.min_point.shape != (2,)):
        raise ValueError(f"{path}: root_pos {out.root_pos.shape}, root_rot {out.root_rot.shape}, joint_rot "
                         f"{out.joint_rot.shape}, hf {out.hf.shape}, min_point {out.min_point.shape}")
    return out


def read_original(path: str | Path) -> ParcMotion:
    with open(path, "rb") as f:
        d = pickle.load(f)
    if not isinstance(d, dict) or "frames" not in d or "fps" not in d:
        raise ValueError(f"{path}: not an original PARC clip with frames and fps")
    fr = np.asarray(d["frames"], dtype=np.float64)
    if fr.ndim != 2 or fr.shape[1] != 6 + sum(CHAR_DOFS):
        raise ValueError(f"{path}: frames {fr.shape}, expected (T, {6 + sum(CHAR_DOFS)})")
    T, rot, i = len(fr), [], 6
    for (name, _, _), k in zip(CHAR_BODIES[1:], CHAR_DOFS):
        if k == 3:
            rot.append(Rotation.from_rotvec(fr[:, i:i + 3]).as_quat())
        elif k == 1:
            rot.append(Rotation.from_rotvec(fr[:, i:i + 1] * np.array(CHAR_HINGE_AXIS[name])).as_quat())
        else:
            rot.append(np.tile([0.0, 0.0, 0.0, 1.0], (T, 1)))
        i += k
    return ParcMotion(root_pos=fr[:, :3].copy(), root_rot=Rotation.from_rotvec(fr[:, 3:6]).as_quat(),
                      joint_rot=np.stack(rot, axis=1), fps=float(d["fps"]))


def body_poses(motion: ParcMotion) -> tuple[np.ndarray, np.ndarray]:
    T, B = len(motion.root_pos), len(CHAR_BODIES)
    local = Rotation.from_quat(motion.joint_rot.reshape(-1, 4)).as_matrix().reshape(T, B - 1, 3, 3)
    R, p = np.empty((T, B, 3, 3)), np.empty((T, B, 3))
    R[:, 0], p[:, 0] = Rotation.from_quat(motion.root_rot).as_matrix(), motion.root_pos
    for j, (_, parent, offset) in enumerate(CHAR_BODIES[1:], start=1):
        R[:, j] = R[:, parent] @ local[:, j - 1]
        p[:, j] = p[:, parent] + R[:, parent] @ np.asarray(offset)
    return R, p


def _geom_samples() -> tuple[np.ndarray, np.ndarray]:
    dirs = np.array([(x, y, z) for x in (-1, 0, 1) for y in (-1, 0, 1) for z in (-1, 0, 1) if (x, y, z) != (0, 0, 0)],
                    dtype=np.float64)
    dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
    pts, body = [], []
    for name, kind, par in CHAR_GEOMS:
        par = np.asarray(par, dtype=np.float64)
        if kind == "sphere":
            p = par[:3] + par[3] * dirs
        elif kind == "capsule":
            a, e, r = par[:3], par[3:6], par[6]
            p = (a + np.linspace(0.0, 1.0, 5)[:, None, None] * (e - a) + r * dirs).reshape(-1, 3)
        else:
            p = par[:3] + np.array([(x, y, z) for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]) * par[3:]
        pts.append(p)
        body.append(np.full(len(p), _BODY_NAMES.index(name)))
    return np.concatenate(pts), np.concatenate(body)


_SAMPLES, _SAMPLE_BODY = _geom_samples()


def character_points(motion: ParcMotion) -> tuple[np.ndarray, np.ndarray]:
    R, p = body_poses(motion)
    return np.einsum("tnab,nb->tna", R[:, _SAMPLE_BODY], _SAMPLES) + p[:, _SAMPLE_BODY], _SAMPLE_BODY


def lowest_points(motion: ParcMotion, pts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    T = len(pts)
    low, speed = np.empty((T, len(LIMBS), 3)), np.full((T, len(LIMBS)), np.inf)
    t = np.arange(1, T - 1)
    for i, b in enumerate(LIMBS):
        q = pts[:, _SAMPLE_BODY == _BODY_NAMES.index(b)]
        k = q[..., 2].argmin(axis=1)
        low[:, i] = q[np.arange(T), k]
        speed[t, i] = np.linalg.norm(q[t + 1, k[t]] - q[t - 1, k[t]], axis=-1) * motion.fps / 2
    return low, speed


_ZERO_POINTS = character_points(ParcMotion(np.zeros((1, 3)), np.array([[0.0, 0.0, 0.0, 1.0]]),
                                           np.tile([0.0, 0.0, 0.0, 1.0], (1, len(CHAR_BODIES) - 1, 1)),
                                           timing.OUTPUT_FPS))[0][0]


def character_source(motion: ParcMotion, parc: dict, scale: float, out_fps: float = timing.OUTPUT_FPS) -> Source:
    R, p = timing.resample(*body_poses(motion), timing.source_frames(len(motion.root_pos), motion.fps, scale, out_fps))
    b = np.array([_BODY_NAMES.index(str(n)) for n in parc["character_body_names"]])
    f = np.array([_BODY_NAMES.index(n) for n in FEET])
    box = np.array([par for n, k, par in CHAR_GEOMS if n in FEET and k == "box"])
    toe = box[:, :3] + box[:, 3:] * [1.0, 0.0, 0.0]

    def ride(body, pts):
        return np.einsum("tkab,kb->tka", R[:, body], pts) + p[:, body]

    return Source(fps=out_fps, targets=ride(b, parc["character_local_pos"]) * scale,
                  normal_targets=np.einsum("tkab,kb->tka", R[:, b], parc["bind_world_normals"]),
                  toe=ride(f, toe) * scale, heel=p[:, f] * scale)


def terrain_boxes(hf: np.ndarray, min_point: np.ndarray, dx: float, depth: float) -> list[np.ndarray]:
    free = np.ones(hf.shape, dtype=bool)
    bottom = float(hf.min()) - depth
    boxes = []
    for i, j in zip(*np.nonzero(free)):
        if not free[i, j]:
            continue
        h = hf[i, j]
        j1 = j
        while j1 + 1 < hf.shape[1] and free[i, j1 + 1] and hf[i, j1 + 1] == h:
            j1 += 1
        i1 = i
        while i1 + 1 < hf.shape[0] and (free[i1 + 1, j:j1 + 1] & (hf[i1 + 1, j:j1 + 1] == h)).all():
            i1 += 1
        free[i:i1 + 1, j:j1 + 1] = False
        x0, y0 = min_point + (np.array([i, j]) - 0.5) * dx
        x1, y1 = min_point + (np.array([i1, j1]) + 0.5) * dx
        boxes.append(np.array([[x, y, z] for x in (x0, x1) for y in (y0, y1) for z in (bottom, h)]))
    return boxes


def _runs(x: np.ndarray) -> list[tuple[int, int]]:
    d = np.diff(np.concatenate([[0], x.astype(np.int8), [0]]))
    return list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)))


def supports(motion: ParcMotion, pts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    low, speed = lowest_points(motion, pts)
    nf = len(FEET)
    sup = np.zeros(speed.shape, dtype=bool)
    sup[:, :nf] = speed[:, :nf] < FOOT_SPEED
    no_foot = ~ndimage.binary_dilation(sup[:, :nf].any(axis=1))
    flight = np.zeros(len(low), dtype=bool)
    for a, b in _runs(no_foot):
        flight[a:b] = b - a >= FLIGHT_FRAMES
    rise = np.full(len(low), np.inf)
    for i in range(nf, len(LIMBS)):
        z = low[:, i, 2]
        rise[1:-1] = np.abs(z[2:] - z[:-2]) * motion.fps / 2
        for a, b in _runs(no_foot & (rise < HAND_RISE) & (speed[:, i] < HAND_SPEED)):
            sup[a:b, i] = b - a >= HAND_FRAMES
        for a, b in _runs(flight & (speed[:, i] < PLANT_SPEED)):
            k = a + int(np.argmin(z[a:b]))
            if 0 < k < len(z) - 1 and z[k] <= min(z[k - 1], z[k + 1]):
                sup[a + np.flatnonzero(z[a:b] <= z[k] + SINK), i] = True
    return low, sup


def _heightfield(sup: np.ndarray, limb: np.ndarray, pts: np.ndarray, foot: np.ndarray, box: np.ndarray,
                 offset: np.ndarray, step: float) -> tuple[np.ndarray, np.ndarray, int]:
    mp = np.floor((box[0] - offset) / DX) * DX + offset - INPAINT_PAD * DX
    shape = tuple(int(n) for n in np.ceil((box[1] - mp) / DX).astype(int) + INPAINT_PAD + 1)

    def node(p):
        return np.rint((p[..., :2] - mp) / DX).astype(int)

    ij = node(pts)
    low, foot_low = np.full(shape, np.inf), np.full(shape, np.inf)
    np.minimum.at(low, (ij[:, 0], ij[:, 1]), pts[:, 2])
    np.minimum.at(foot_low, (ij[foot, 0], ij[foot, 1]), pts[foot, 2])
    level = np.full(shape, np.nan)
    keys, inv = np.unique(node(sup), axis=0, return_inverse=True)
    for k, (i, j) in enumerate(keys):
        z = sup[inv.ravel() == k, 2]
        held = z[z <= low[i, j] + SINK]
        if len(held):
            level[i, j] = np.median(held)
    level[level <= RAISE] = 0.0
    group, g = -np.ones(shape, dtype=int), -1
    for i, j in zip(*np.nonzero(level > 0.0)):
        if group[i, j] >= 0:
            continue
        g += 1
        group[i, j], stack = g, [(i, j)]
        while stack:
            a, b = stack.pop()
            for c in range(max(a - 1, 0), min(a + 2, shape[0])):
                for d in range(max(b - 1, 0), min(b + 2, shape[1])):
                    if level[c, d] > 0.0 and group[c, d] < 0 and abs(level[c, d] - level[a, b]) < LEVEL_TOL:
                        group[c, d] = g
                        stack.append((c, d))
    for k in range(g + 1):
        level[group == k] = np.median(level[group == k])
    hf = np.where(np.isfinite(level), level, 0.0)
    if np.isfinite(level).any():
        idx = ndimage.distance_transform_edt(np.isnan(level), return_distances=False, return_indices=True)
        near = level[idx[0], idx[1]]
        fill = np.isnan(level) & np.isfinite(foot_low) & (low >= near - SINK)
        hf[fill] = near[fill]
    hf = np.minimum(hf, low + SINK)
    s = node(sup)
    on_face = np.abs(sup[:, 2] - hf[s[:, 0], s[:, 1]]) > LEVEL_TOL
    if on_face.any():
        q = limb[on_face]
        nb = node(q)[:, :, None, :] + np.array([(a, b) for a in (-1, 0, 1) for b in (-1, 0, 1)])
        side = np.abs(q[:, :, None, :2] - (mp + nb * DX)) - DX / 2
        gap = np.linalg.norm(np.maximum(side, 0.0), axis=-1)
        gap[hf[nb[..., 0], nb[..., 1]] <= q[:, :, None, 2]] = np.inf
        on_face[np.flatnonzero(on_face)[gap.min(axis=(1, 2)) <= step]] = False
    return hf, mp, int(on_face.sum())


def inpaint_terrain(motion: ParcMotion) -> tuple[np.ndarray, np.ndarray, float]:
    pts, body = character_points(motion)
    low, sup = supports(motion, pts)
    t, i = np.nonzero(sup)
    limbs = [np.flatnonzero(body == _BODY_NAMES.index(b)) for b in LIMBS]
    m = max(len(k) for k in limbs)
    cols = np.stack([np.resize(k, m) for k in limbs])
    limb = pts[t[:, None], cols[i]]
    flat = pts.reshape(-1, 3)
    foot = np.isin(np.tile(body, len(pts)), [_BODY_NAMES.index(b) for b in FEET])
    box = np.stack([flat[:, :2].min(axis=0), flat[:, :2].max(axis=0)])
    n, step = INPAINT_OFFSETS, DX / INPAINT_OFFSETS
    err = np.array([[_heightfield(low[sup], limb, flat, foot, box, np.array([a, b]) * step, step)[2]
                     for b in range(n)] for a in range(n)])
    best = err == err.min()
    margin = ndimage.distance_transform_cdt(np.tile(best, (3, 3)), metric="chessboard")[n:2 * n, n:2 * n]
    a, b = np.unravel_index(np.where(best, margin, -1).argmax(), best.shape)
    hf, mp, _ = _heightfield(low[sup], limb, flat, foot, box, np.array([a, b]) * step, step)
    return hf, mp, DX


def original_clips(release: str | Path) -> list[Path]:
    root = Path(release) / ORIGINAL_DIR
    return sorted(f for f in root.rglob("*.pkl")
                  if f.relative_to(root).parts[0] not in EXCLUDED_CATEGORIES and not f.stem.endswith("_flipped"))


def copy_path(path: str | Path) -> Path | None:
    p = Path(path)
    if len(p.parents) < 3 or p.parents[1].name != ORIGINAL_DIR:
        return None
    return p.parents[2] / COPY_DIR / p.parent.name / p.name


def load_motion(path: str | Path) -> tuple[ParcMotion, str]:
    with open(path, "rb") as f:
        container = pickle.load(f)
    if isinstance(container, dict) and "terrain_data" in container:
        return read_parc(path), "file"
    motion = read_original(path)
    copy = copy_path(path)
    if copy is not None and copy.is_file():
        other = read_parc(copy)
        if (len(other.root_pos) == len(motion.root_pos)
                and np.abs(body_poses(other)[1] - body_poses(motion)[1]).max() <= COPY_TOL):
            return replace(motion, hf=other.hf, min_point=other.min_point, dx=other.dx), "copy"
    hf, mp, dx = inpaint_terrain(motion)
    return replace(motion, hf=hf, min_point=mp, dx=dx), "inpainted"


@dataclass
class ParcClip:
    source: Source
    terrain: np.ndarray
    scale: float
    depth_max: float
    motion: ParcMotion
    terrain_source: str

    @property
    def ground(self) -> np.ndarray:
        return ground.boxes_of_corners(self.terrain)


def parc_clip(path: str | Path, robot: Robot, out_fps: float = timing.OUTPUT_FPS) -> ParcClip:
    if robot.parc is None:
        raise ValueError(f"{robot.asset_dir}: no {PARC_FILE}; tools/bind_robot.py binds the robot to PARC's character")
    motion, terrain_source = load_motion(path)
    s = float(robot.parc["height_scale"])
    src = character_source(motion, robot.parc, s, out_fps)
    terrain = np.array([b * s for b in terrain_boxes(motion.hf, motion.min_point, motion.dx, TERRAIN_DEPTH)])
    depth = -float(ground.distance(ground.boxes_of_corners(terrain), src.targets).min()) / s
    return ParcClip(source=src, terrain=terrain, scale=s, depth_max=max(depth, 0.0), motion=motion,
                    terrain_source=terrain_source)


def load_clip(clip_file: str | Path, robot: Robot, out_fps: float = timing.OUTPUT_FPS) -> Clip:
    clip = parc_clip(clip_file, robot, out_fps)
    m, s = clip.motion, clip.scale

    def arrays(info: dict) -> dict:
        return dict(terrain_hf=m.hf * s, terrain_min_point=m.min_point * s, terrain_dx=np.float64(m.dx * s),
                    terrain_boxes=clip.terrain, terrain_source=np.asarray(clip.terrain_source), scale=np.float64(s))

    return Clip(source=clip.source, ground=clip.ground, name=Path(clip_file).stem,
                info=dict(clip=str(clip_file), scale=s, subject_height=float(np.ptp(_ZERO_POINTS[:, 2])),
                          terrain_source=clip.terrain_source, source_depth_max_mm=1e3 * clip.depth_max),
                arrays=arrays, files={PARC_FILE: robot.asset_dir / PARC_FILE},
                slots={k: robot.parc[k] for k in BINDING_SLOT_FIELDS})
