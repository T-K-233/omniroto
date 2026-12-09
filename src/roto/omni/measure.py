from dataclasses import replace

import mujoco
import numpy as np

from .. import collision, kin
from ..ground import FLOOR
from ..retarget import qa
from ..retarget.clip import clip_robot
from ..retarget.contacts import COUNT_FADE, fade
from . import objects
from .config import OmniConfig

KEPT_GAP = 0.01
PEN_DEPTH = 0.005
QUERY = 0.5
FRAME_SLACK = 2


def object_measures(q: np.ndarray, clip, robot, cfg) -> dict:
    robot = clip_robot(clip, robot)
    model, _, obj_body, obj_geom = objects.model_with_scene(robot.model_path, FLOOR, clip.objects)
    data = mujoco.MjData(model)
    slots = robot.slots
    slot_bid = np.array([model.body(str(n)).id for n in slots["body_names"]], dtype=int)
    local = np.asarray(slots["local_pos"], dtype=np.float64)
    bodies = [b for b in np.unique(slot_bid) if collision.collision_geoms(model, b)]
    pairs = [(b, i) for i in range(len(obj_body)) for b in bodies]
    cp = collision.CollisionPairs(model, np.array([[b, obj_body[i]] for b, i in pairs]),
                                  [(collision.collision_geoms(model, b), [int(obj_geom[i])]) for b, i in pairs])
    T = len(q)
    d, p = np.empty((T, len(pairs))), np.empty((T, len(slot_bid), 3))
    mocap = model.body_mocapid[obj_body]
    for t in range(T):
        data.mocap_pos[mocap] = [o.pos[t] for o in clip.objects]
        data.mocap_quat[mocap] = [o.quat[t] for o in clip.objects]
        kin.forward(model, data, q[t])
        d[t] = cp.distances(model, data, QUERY)
        p[t] = kin.point_positions(data.xpos, data.xmat.reshape(-1, 3, 3), slot_bid, local)[0]
    src = objects.SourceDistances(clip.source.targets, clip.objects, objects.MESH_FAR)
    h = np.stack([src.h[i][:, slot_bid == b].min(axis=1) for b, i in pairs], axis=1)
    touch = h <= cfg.obj_contact_full
    gap = d[touch] * 1000
    gap_err = np.abs(d - h)[h <= cfg.obj_contact_zero] * 1000
    err = [np.linalg.norm(p[:, slot_bid == b] - clip.source.targets[:, slot_bid == b], axis=2).mean(axis=1)[touch[:, k]]
           for k, (b, i) in enumerate(pairs)]
    slip = []
    for o, x, hs in zip(clip.objects, src.x, src.h):
        f = fade(hs, cfg.obj_contact_full, cfg.obj_contact_zero) >= COUNT_FADE
        on = f[:-1] & f[1:]
        rel = np.diff(o.local(p), axis=0) - np.diff(x, axis=0)
        slip.append(np.linalg.norm(rel[on], axis=1) * clip.source.fps * 100)
    slip, err = np.concatenate(slip), np.concatenate(err)

    def stat(f, x, *a):
        return float(f(x, *a)) if np.size(x) else float("nan")

    names = [f"{model.body(int(b)).name}:{clip.objects[i].name}" for (b, i), on in zip(pairs, touch.any(axis=0)) if on]
    ends = np.setdiff1d(np.arange(1, model.nbody), model.body_parentid)
    end = np.array([b in ends for b, _ in pairs])
    end_gap = d[:, end][touch[:, end]] * 1000
    return dict(obj_gap_mm_med=stat(np.median, gap), obj_gap_mm_p95=stat(np.percentile, gap, 95),
                obj_contact_frames=int(gap.size), obj_kept=stat(np.mean, gap <= KEPT_GAP * 1000),
                obj_gap_err_mm_med=stat(np.median, gap_err),
                end_gap_mm_med=stat(np.median, end_gap), end_gap_mm_p95=stat(np.percentile, end_gap, 95),
                end_kept=stat(np.mean, end_gap <= KEPT_GAP * 1000), end_contact_frames=int(end_gap.size),
                obj_pen_max_mm=float(np.maximum(-d, 0.0).max() * 1000),
                obj_pen_frac=float((d.min(axis=1) < -PEN_DEPTH).mean()),
                obj_slip_cms_med=stat(np.median, slip), obj_slip_cms_p95=stat(np.percentile, slip, 95),
                obj_slip_steps=int(slip.size), obj_hand_err_mm=stat(np.mean, err) * 1000, obj_contact_pairs=names)


def tracking(q: np.ndarray, clip, robot) -> dict:
    robot = clip_robot(clip, robot)
    model = kin.load_model(robot.model_path)
    data = mujoco.MjData(model)
    slots = robot.slots
    bid = np.array([model.body(str(n)).id for n in slots["body_names"]], dtype=int)
    use = np.asarray(slots["point_costs"]) > 0
    e = []
    for t in range(len(q)):
        kin.forward(model, data, q[t])
        p = kin.point_positions(data.xpos, data.xmat.reshape(-1, 3, 3), bid, np.asarray(slots["local_pos"], float))[0]
        e.append(np.linalg.norm(p[use] - clip.source.targets[t][use], axis=1))
    e = np.concatenate(e) * 1000
    return dict(track_mm_mean=float(e.mean()), track_mm_p95=float(np.percentile(e, 95)))


def measure(q: np.ndarray, clip, robot, cfg: OmniConfig | None = None) -> dict:
    cfg = cfg or OmniConfig()
    T = min(len(q), len(clip.source.targets))
    if abs(len(q) - len(clip.source.targets)) > FRAME_SLACK:
        raise ValueError(f"{len(q)} frames, the clip has {len(clip.source.targets)}")
    if T < len(clip.source.targets):
        src = clip.source
        clip = replace(clip, source=replace(src, targets=src.targets[:T], normal_targets=src.normal_targets[:T],
                                            toe=src.toe[:T], heel=src.heel[:T]),
                       objects=tuple(replace(o, points=o.vertices, pos=o.pos[:T], quat=o.quat[:T])
                                     for o in clip.objects))
    q = q[:T]
    model = kin.load_model(robot.model_path)
    src = clip.source
    rec = dict(frames=T, qa=dict(qa.trajectory_metrics(model, q, src.fps, src.toe, src.heel,
                                                       clip_robot(clip, robot).slots, src.targets, clip.ground, cfg),
                                 vel_cap_hits=0, flags=[]),
               **tracking(q, clip, robot), **object_measures(q, clip, robot, cfg))
    joints, dofs, qadr = qa.hinges(model)
    dq = np.abs(np.diff(q[:, qadr], axis=0))
    rec["qa"]["vel_cap_hits"] = int((dq > 1.001 * qa.velocity_limits(model)[dofs] / src.fps).sum())
    rec["limit_viol_deg"] = float(np.rad2deg(np.maximum(model.jnt_range[joints, 0] - q[:, qadr],
                                                        q[:, qadr] - model.jnt_range[joints, 1]).max()))
    return rec
