"""Measure the output of another retargeter on a clip of the object study, with the measures of omni_run.py.

    python scripts/omni_measure.py body19 INPUT.npz QPOS.npz OUT.json --start 10 --end 22 --meshes meshes.json:hiphi

QPOS.npz holds ``qpos`` (T, nq) on roto's robot model at 30 fps, frame k at the time of frame k of the roto clip, in
the scaled world of the roto clip (``body19.load_clip``): the same objects at the same poses. ``export`` writes that
scaled scene for the other tool:

    python scripts/omni_measure.py export INPUT.npz SCENE.npz --start 10 --end 22 --meshes meshes.json:hiphi
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).parent))
import omni_run  # noqa: E402

import roto  # noqa: E402
from roto import kin  # noqa: E402
from roto.datasets import body19, soma, timing  # noqa: E402
from roto.retarget import qa  # noqa: E402
from roto.retarget.clip import clip_robot  # noqa: E402


def export(args, clip, robot) -> None:
    """The scaled scene of ``clip``: the 19 bodies and the objects in the world of the roto clip, at 30 fps."""
    with np.load(args.input) as z:
        data = {k: z[k] for k in z.files}
    lo, hi = clip.info["window"]
    s, fps = clip.info["scale"], float(data["fps"])
    tau = timing.source_frames(hi - lo, fps, s)
    rot = Rotation.from_quat(data["quat"][lo:hi].reshape(-1, 4)[:, [1, 2, 3, 0]]).as_matrix().reshape(hi - lo, 19, 3, 3)
    rot, pos = timing.resample(rot, data["pos"][lo:hi].astype(np.float64), tau)
    down = np.array([0.0, 0.0, clip.info["source_floor"]["z0"]])
    quat = Rotation.from_matrix(rot.reshape(-1, 3, 3)).as_quat()[:, [3, 0, 1, 2]].reshape(len(tau), 19, 4)
    rest = s * data["rest"].astype(np.float64)
    np.savez_compressed(args.out, fps=30.0, stem=clip.name, bodies=np.asarray(body19.BODIES), pos=s * (pos - down),
                        quat=quat, rest=rest, scale=s, human_height=float(rest[:, 2].max()),
                        skin=clip.source.targets, **clip.arrays({}))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("kind", choices=("body19", "export"))
    ap.add_argument("input")
    ap.add_argument("qpos", nargs="?")
    ap.add_argument("out")
    ap.add_argument("--robot", default="unitree_g1")
    ap.add_argument("--rig", default=str(soma.RIG))
    ap.add_argument("--start", type=float, default=0.0)
    ap.add_argument("--end", type=float)
    ap.add_argument("--meshes")
    ap.add_argument("--kinds")
    ap.add_argument("--variant", default="other")
    args = ap.parse_args()
    robot = roto.load_robot(args.robot)
    path, key = args.meshes.rsplit(":", 1)
    clip = body19.load_clip(args.input, robot, args.rig, args.start, args.end, json.loads(Path(path).read_text())[key],
                            None if not args.kinds else tuple(args.kinds.split(",")))
    if args.kind == "export":
        return export(args, clip, robot)
    if Path(args.qpos).is_dir():   # a folder of outputs named by the clip
        args.qpos = str(Path(args.qpos) / f"{clip.name}.npz")
    with np.load(args.qpos) as z:
        q = z["qpos"].astype(np.float64)
        seconds = float(z["seconds"]) if "seconds" in z.files else float("nan")
    T = min(len(q), len(clip.source.targets))
    if abs(len(q) - len(clip.source.targets)) > 2:
        raise ValueError(f"{args.qpos}: {len(q)} frames, the clip has {len(clip.source.targets)}")
    if T < len(clip.source.targets):   # a tool that drops the last frames: measure the frames it has
        src = clip.source
        from dataclasses import replace
        clip = replace(clip, source=replace(src, targets=src.targets[:T], normal_targets=src.normal_targets[:T],
                                            toe=src.toe[:T], heel=src.heel[:T]),
                       objects=tuple(replace(o, points=o.vertices, pos=o.pos[:T], quat=o.quat[:T])
                                     for o in clip.objects))
    q = q[:T]
    cfg = roto.SqpConfig()
    model = kin.load_model(robot.model_path)
    src = clip.source
    rec = dict(stem=clip.name, variant=args.variant, robot=args.robot, frames=T, seconds=seconds, iterations=0,
               reason="stationary",
               qa=dict(qa.trajectory_metrics(model, q, src.fps, src.toe, src.heel, clip_robot(clip, robot).slots,
                                             src.targets, clip.ground, cfg), vel_cap_hits=0, flags=[]),
               **omni_run.tracking(q, clip, robot), **omni_run.object_measures(q, clip, robot, cfg))
    joints, dofs, qadr = qa.hinges(model)
    dq = np.abs(np.diff(q[:, qadr], axis=0))
    rec["qa"]["vel_cap_hits"] = int((dq > 1.001 * qa.velocity_limits(model)[dofs] / src.fps).sum())
    rec["limit_viol_deg"] = float(np.rad2deg(np.maximum(model.jnt_range[joints, 0] - q[:, qadr],
                                                        q[:, qadr] - model.jnt_range[joints, 1]).max()))
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(rec, indent=1))
    print(json.dumps({k: rec[k] for k in ("frames", "track_mm_mean", "end_gap_mm_med", "end_kept", "obj_pen_max_mm")}))


if __name__ == "__main__":
    main()
