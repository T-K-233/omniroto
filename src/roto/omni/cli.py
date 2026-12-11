import argparse
import json
import time
from dataclasses import fields
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from ..cli import rate
from ..datasets import soma, timing
from ..retarget import clip as core_clip
from ..retarget.config import SqpConfig
from ..retarget.problem import load_robot
from . import body19
from .config import OmniConfig
from .measure import measure, object_measures, tracking
from .solver import solve_clip

OFF = dict(w_obj_contact=0.0, w_obj_gap=0.0)
FLAT = dict(w_mesh=0.0, w_ground_gap=0.0)
VARIANTS = {
    "base": None,
    "coll": dict(**OFF, **FLAT),
    "contact": dict(**FLAT),
    "mesh": dict(**OFF, w_ground_gap=0.0),
    "both": dict(w_ground_gap=0.0),
    "combined": dict(),
    "combined_hard": dict(stance="hard"),
    "base_hard": dict(objects=False, stance="hard", **FLAT),
    "omni": dict(**OFF, w_ground_gap=0.0, w_point=0.02, w_normal=0.01, stance="hard"),
}
SUMMARY = ("frames", "seconds", "iterations", "reason", "track_mm_mean", "obj_gap_mm_med", "obj_gap_mm_p95", "obj_kept",
           "end_gap_mm_med", "end_kept", "obj_gap_err_mm_med", "obj_pen_max_mm", "obj_slip_cms_med", "obj_hand_err_mm")
QA_SUMMARY = ("slip_cms", "hover_mm_med", "jerk_p99", "selfcol_max_mm", "flags")


def config(variant: str, sets: list[str]) -> tuple[SqpConfig, bool]:
    opts = VARIANTS[variant]
    cls = SqpConfig if opts is None else OmniConfig
    opts = dict(opts or {})
    use_objects = opts.pop("objects", True) and cls is OmniConfig
    types = {f.name: type(f.default) for f in fields(cls)}
    for kv in sets:
        k, v = kv.split("=")
        if k not in types:
            raise SystemExit(f"--set {k}: no setting of {cls.__name__}")
        opts[k] = v if types[k] is str else types[k](float(v))
    return cls(**opts), use_objects


def load(args, robot):
    meshes = None
    if args.meshes:
        path, key = args.meshes.rsplit(":", 1)
        meshes = json.loads(Path(path).read_text())[key]
    return body19.load_clip(args.input, robot, args.rig, args.start, args.end, meshes,
                            None if not args.kinds else tuple(args.kinds.split(",")), args.fps)


def run(args) -> None:
    cfg, use_objects = config(args.variant, args.set)
    robot = load_robot(args.robot)
    t0 = time.perf_counter()
    full = soma.load_clip(args.input, robot, args.rig, args.fps) if args.kind == "soma" else load(args, robot)
    clip = full if use_objects or args.kind == "soma" else body19.without_objects(full)
    out = Path(args.out) / (args.name or args.variant)
    out.mkdir(parents=True, exist_ok=True)
    npz = out / f"{full.name}.npz"
    if isinstance(cfg, OmniConfig):
        rec = solve_clip(clip, robot, npz, t0=t0, cfg=cfg)
    else:
        rec = core_clip.solve_clip(clip, robot, npz, t0=t0, cfg=cfg)
    with np.load(npz) as z:
        q = z["qpos"].astype(np.float64)
        final = json.loads(str(z["info"]))["final"]
    rec.update(variant=args.name or args.variant, robot=args.robot, cost=final, **tracking(q, full, robot))
    if getattr(full, "objects", ()):
        rec.update(object_measures(q, full, robot, cfg if isinstance(cfg, OmniConfig) else OmniConfig()))
        if not getattr(clip, "objects", ()):
            with np.load(npz) as z:
                arrays = {k: z[k] for k in z.files}
            np.savez_compressed(npz, **arrays, **full.arrays({}))
    (out / f"{full.name}.json").write_text(json.dumps(rec, indent=1))
    print(json.dumps({k: rec[k] for k in SUMMARY if k in rec} | {k: rec["qa"][k] for k in QA_SUMMARY}))


def measure_qpos(args) -> None:
    robot = load_robot(args.robot)
    clip = load(args, robot)
    qpos = Path(args.qpos) / f"{clip.name}.npz" if Path(args.qpos).is_dir() else Path(args.qpos)
    with np.load(qpos) as z:
        q = z["qpos"].astype(np.float64)
        seconds = float(z["seconds"]) if "seconds" in z.files else float("nan")
    try:
        measured = measure(q, clip, robot)
    except ValueError as e:
        raise SystemExit(f"{qpos}: {e}") from None
    rec = dict(stem=clip.name, variant=args.variant, robot=args.robot, frames=len(q), seconds=seconds, iterations=0,
               reason="stationary") | measured
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(rec, indent=1))
    print(json.dumps({k: rec[k] for k in ("frames", "track_mm_mean", "end_gap_mm_med", "end_kept", "obj_pen_max_mm")}))


def export(args) -> None:
    robot = load_robot(args.robot)
    clip = load(args, robot)
    with np.load(args.input) as z:
        data = {k: z[k] for k in z.files}
    lo, hi = clip.info["window"]
    s, fps = clip.info["scale"], float(data["fps"])
    tau = timing.source_frames(hi - lo, fps, s, args.fps)
    rot = Rotation.from_quat(data["quat"][lo:hi].reshape(-1, 4)[:, [1, 2, 3, 0]]).as_matrix().reshape(hi - lo, 19, 3, 3)
    rot, pos = timing.resample(rot, data["pos"][lo:hi].astype(np.float64), tau)
    down = np.array([0.0, 0.0, clip.info["source_floor"]["z0"]])
    quat = Rotation.from_matrix(rot.reshape(-1, 3, 3)).as_quat()[:, [3, 0, 1, 2]].reshape(len(tau), 19, 4)
    rest = s * data["rest"].astype(np.float64)
    np.savez_compressed(args.out, fps=args.fps, stem=clip.name, bodies=np.asarray(body19.BODIES), pos=s * (pos - down),
                        quat=quat, rest=rest, scale=s, human_height=float(rest[:, 2].max()),
                        skin=clip.source.targets, **clip.arrays({}))


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="roto-omni")
    sub = ap.add_subparsers(dest="command", required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--robot", default="unitree_g1")
    common.add_argument("--rig", default=str(soma.RIG))
    common.add_argument("--start", type=float, default=0.0)
    common.add_argument("--end", type=float)
    common.add_argument("--fps", type=rate, default=timing.OUTPUT_FPS, metavar="F",
                        help="output frame rate (default: 30)")
    common.add_argument("--meshes", help="FILE.json:KEY, the object type -> OBJ map of body19 clips")
    common.add_argument("--kinds", help="comma-separated object types to keep (default: every type with a mesh)")
    p = sub.add_parser("run", parents=[common], help="solve one clip")
    p.add_argument("kind", choices=("body19", "soma"))
    p.add_argument("input")
    p.add_argument("out")
    p.add_argument("--variant", default="combined", choices=VARIANTS)
    p.add_argument("--set", action="append", default=[], metavar="NAME=VALUE", help="config override")
    p.add_argument("--name", help="output folder (default: the variant)")
    p.set_defaults(func=run)
    p = sub.add_parser("measure", parents=[common], help="measure the qpos of another retargeter on a body19 clip")
    p.add_argument("input")
    p.add_argument("qpos", help="npz with qpos, or a folder of STEM.npz")
    p.add_argument("out")
    p.add_argument("--variant", default="other")
    p.set_defaults(func=measure_qpos)
    p = sub.add_parser("export", parents=[common], help="write a body19 clip as scaled 19-body poses with its objects")
    p.add_argument("input")
    p.add_argument("out")
    p.set_defaults(func=export)
    args = ap.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
