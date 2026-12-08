"""Solve one clip under one variant of the object and interaction-mesh terms and measure it.

    python scripts/omni_run.py body19 INPUT.npz OUT_DIR --variant both --start 10 --end 22 --meshes meshes.json:hiphi
    python scripts/omni_run.py soma CLIP.bvh OUT_DIR --variant mesh_hard

Writes OUT_DIR/<variant>/<stem>.npz (the output of ``roto.solve_clip``) and <stem>.json: the summary record with the
object measures of ``object_measures``. VARIANTS lists the settings of each variant on top of the defaults.
"""
import argparse
import json
import time
from pathlib import Path

import mujoco
import numpy as np

import roto
from roto import collision, kin
from roto.datasets import body19, soma
from roto.ground import FLOOR
from roto.retarget import objects
from roto.retarget.clip import clip_robot
from roto.retarget.contacts import COUNT_FADE, fade

OFF = dict(w_obj_contact=0.0, w_obj_gap=0.0)
W_MESH = 100.0
VARIANTS = {
    "base": dict(objects=False),                                   # roto 0.1.0: the objects are not in the problem
    "coll": dict(**OFF),                                           # objects as colliders only
    "contact": dict(),                                             # (a) the object contact rule
    "mesh": dict(**OFF, w_mesh=W_MESH),                            # (b) the interaction mesh
    "both": dict(w_mesh=W_MESH),                                   # (a) + (b)
    "combined": dict(w_mesh=W_MESH, w_ground_gap=100.0),           # (a) + (b) + ground rows along the normal
    "combined_hard": dict(w_mesh=W_MESH, w_ground_gap=100.0, stance="hard"),
    "base_hard": dict(objects=False, stance="hard"),
    "omni": dict(**OFF, w_mesh=W_MESH, w_point=0.02, w_normal=0.01, stance="hard"),   # the mesh leads, feet pinned
}
KEPT_GAP = 0.01    # m, a source contact frame is kept when the robot collider is within this of the object
PEN_DEPTH = 0.005  # m, a penetration deeper than this counts in obj_pen_frac
QUERY = 0.5        # m, cutoff of the measured collider distances


def object_measures(q: np.ndarray, clip, robot, cfg) -> dict:
    """Measures of the solution ``q`` against the scene objects of ``clip``, whatever the solve knew of them.

    Per pair of a robot body with slots and colliders and an object: h the least source distance of the body's slots
    to the object, d the distance of the body's collider to it. Source contact frames have h <= obj_contact_full.
    - obj_gap_mm_med, obj_gap_mm_p95: d over the source contact frames of every pair; obj_contact_frames: their count.
    - obj_kept: share of them with d <= KEPT_GAP.
    - end_gap_mm_med, end_gap_mm_p95, end_kept, end_contact_frames: the same over the pairs of the hands and feet
      (the bodies without a child body).
    - obj_gap_err_mm_med: |d - h| over the frames with h <= obj_contact_zero: how far the robot's distance to the
      object is from the source's.
    - obj_pen_max_mm: deepest collider penetration over every frame and pair; obj_pen_frac: share of frames with a
      pair deeper than PEN_DEPTH.
    - obj_slip_cms_med, obj_slip_cms_p95: per slot-step in source contact (fade >= COUNT_FADE at t and t+1), the
      speed of the robot slot relative to the object less that of its source slot, cm/s; obj_slip_steps: their count.
    - obj_hand_err_mm: mean distance of the robot slots of the contact bodies to their source slots over the source
      contact frames."""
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
    ends = np.setdiff1d(np.arange(1, model.nbody), model.body_parentid)   # hands and feet: bodies without a child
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
    """track_mm_mean, track_mm_p95: distance of every tracked robot slot to its source slot over the clip."""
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


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("kind", choices=("body19", "soma"))
    ap.add_argument("input")
    ap.add_argument("out")
    ap.add_argument("--variant", required=True)
    ap.add_argument("--robot", default="unitree_g1")
    ap.add_argument("--rig", default=str(soma.RIG))
    ap.add_argument("--start", type=float, default=0.0)
    ap.add_argument("--end", type=float)
    ap.add_argument("--meshes", help="FILE.json:KEY, the object type -> OBJ map of body19 clips")
    ap.add_argument("--kinds", help="comma-separated object types to keep (default: every type with a mesh)")
    ap.add_argument("--set", action="append", default=[], metavar="NAME=VALUE", help="SqpConfig override")
    ap.add_argument("--name", help="output folder (default: the variant)")
    args = ap.parse_args()
    opts = dict(VARIANTS[args.variant])
    for kv in args.set:
        k, v = kv.split("=")
        opts[k] = v if k == "stance" else type(getattr(roto.SqpConfig(), k))(float(v))
    use_objects = opts.pop("objects", True)
    cfg = roto.SqpConfig(**opts)
    robot = roto.load_robot(args.robot)
    t0 = time.perf_counter()
    if args.kind == "soma":
        clip = full = soma.load_clip(args.input, robot, args.rig)
    else:
        meshes = None
        if args.meshes:
            path, key = args.meshes.rsplit(":", 1)
            meshes = json.loads(Path(path).read_text())[key]
        full = body19.load_clip(args.input, robot, args.rig, args.start, args.end, meshes,
                                None if not args.kinds else tuple(args.kinds.split(",")))
        clip = full if use_objects else body19.without_objects(full)
    out = Path(args.out) / (args.name or args.variant)
    out.mkdir(parents=True, exist_ok=True)
    rec = roto.solve_clip(clip, robot, out / f"{full.name}.npz", t0=t0, cfg=cfg)
    with np.load(out / f"{full.name}.npz") as z:
        q = z["qpos"].astype(np.float64)
        final = json.loads(str(z["info"]))["final"]
    rec.update(variant=args.name or args.variant, robot=args.robot, cost=final, **tracking(q, full, robot))
    if full.objects:
        rec.update(object_measures(q, full, robot, cfg))
        if not clip.objects:   # the solve had no objects: store them for the viewer
            with np.load(out / f"{full.name}.npz") as z:
                arrays = {k: z[k] for k in z.files}
            np.savez_compressed(out / f"{full.name}.npz", **arrays, **full.arrays({}))
    (out / f"{full.name}.json").write_text(json.dumps(rec, indent=1))
    keep = ("frames", "seconds", "iterations", "reason", "track_mm_mean", "obj_gap_mm_med", "obj_gap_mm_p95",
            "obj_kept", "end_gap_mm_med", "end_kept", "obj_gap_err_mm_med", "obj_pen_max_mm", "obj_slip_cms_med",
            "obj_hand_err_mm")
    print(json.dumps({k: rec[k] for k in keep if k in rec} | {k: rec["qa"][k] for k in ("slip_cms", "hover_mm_med",
          "jerk_p99", "selfcol_max_mm", "flags")}))


if __name__ == "__main__":
    main()
