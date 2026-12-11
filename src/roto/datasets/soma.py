import functools
import os
from dataclasses import replace
from pathlib import Path
from typing import TextIO

import numpy as np
from scipy.spatial.transform import Rotation

from .. import _core
from ..retarget.clip import Clip, build_problem, write_npz
from ..retarget.problem import Problem, Robot, Source
from . import timing

RIG = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache") / "roto" / "soma_rig.npz"
SHAPE_FILE = Path("soma_shapes", "soma_base_fit_mhr_params.npz")
MHR_SIZES = {"identity_params": 45, "scale_params": 68, "pose_params": 136}
CHUNK = 256
STANCE_BAND = 0.01
CLAMP = 0.05
LIFT_GAP = 0.03
OTHER_GAP = 0.03
LIFTED_LEVEL = 0.01
PRIOR_Z0 = -0.017
MIN_STANCE = 10


def read_bvh_header(f: TextIO) -> tuple[list[str], list[int], np.ndarray, list[list[str]], int | None, float | None]:
    names, parents, offsets, channels, stack, n_frames, frame_time = [], [], [], [], [], None, None
    for line in f:
        tok = line.split()
        if not tok:
            continue
        if tok[0] in ("ROOT", "JOINT"):
            names.append(tok[1].split(":")[-1])
            parents.append(stack[-1] if stack else -1)
            offsets.append(np.zeros(3))
            channels.append([])
            stack.append(len(names) - 1)
        elif tok[0] == "End":
            stack.append(None)
        elif tok[0] == "OFFSET" and stack[-1] is not None:
            offsets[stack[-1]] = np.array(tok[1:4], dtype=np.float64)
        elif tok[0] == "CHANNELS":
            channels[stack[-1]] = tok[2:]
        elif tok[0] == "}":
            stack.pop()
        elif tok[0] == "Frames:":
            n_frames = int(tok[1])
        elif tok[0] == "Frame" and tok[1] == "Time:":
            frame_time = float(tok[2])
            break
    return names, parents, np.array(offsets), channels, n_frames, frame_time


def read_bvh(path: str | Path, dtype=np.float32) -> tuple[list[str], list[int], np.ndarray, list[list[str]],
                                                          np.ndarray, float]:
    kind = np.dtype(dtype)
    if kind not in (np.float32, np.float64):
        raise ValueError(f"read_bvh reads float32 or float64 rows, not {kind}")
    with open(path) as f:
        names, parents, offsets, channels, n_frames, frame_time = read_bvh_header(f)
        text = f.read()
    width = sum(map(len, channels))
    rows = _core.bvh_rows(text, width, kind == np.float64)
    if rows is not None and frame_time is not None and len(rows) == n_frames:
        return names, parents, offsets, channels, rows, frame_time
    counts = [len(line.split()) for line in text.split("\n") if line.strip()]
    if frame_time is None:
        raise ValueError(f"{path}: no Frame Time line")
    if not n_frames or len(counts) != n_frames:
        raise ValueError(f"{path}: {len(counts)} motion rows for Frames: {n_frames}")
    bad = next((i for i, n in enumerate(counts) if n != width), None)
    if bad is not None:
        raise ValueError(f"{path}: motion row {bad} has {counts[bad]} values, its channels need {width}")
    raise ValueError(f"{path}: a motion row holds a value that is not a plain decimal number")


def local_pose(names: list[str], channels: list[list[str]], values: np.ndarray,
               soma: dict) -> tuple[np.ndarray, np.ndarray]:
    index = {n: i for i, n in enumerate(soma["public_joint_names"].tolist())}
    if set(names) != set(index):
        raise ValueError(f"BVH joints {sorted(set(names) ^ set(index))} differ from the SOMA public joints")
    rot = np.tile(np.eye(3), (len(values), len(index), 1, 1))
    hips = np.zeros((len(values), 3))
    col = 0
    for name, ch in zip(names, channels):
        cols = values[:, col:col + len(ch)].astype(np.float64)
        col += len(ch)
        p = index[name]
        if p == 0:
            continue
        r = [i for i, c in enumerate(ch) if c.endswith("rotation")]
        if r and not soma["finger_mask"][p]:
            order = "".join(ch[i][0].upper() for i in r)
            rot[:, p] = Rotation.from_euler(order, cols[:, r], degrees=True).as_matrix()
        if p == soma["hips_index"]:
            for i, c in enumerate(ch):
                if c.endswith("position"):
                    hips[:, "XYZ".index(c[0].upper())] = cols[:, i] * 0.01
    return rot, hips


def forward_kinematics(rot: np.ndarray, hips: np.ndarray, soma: dict) -> np.ndarray:
    G = np.zeros(rot.shape[:2] + (4, 4))
    G[..., 3, 3] = 1
    G[..., :3, :3] = rot
    G[..., :3, 3] = soma["public_local_translations"]
    G[:, soma["hips_index"], :3, 3] = hips
    for j, parent in enumerate(soma["public_parent_ids"]):
        if parent >= 0:
            G[:, j] = G[:, parent] @ G[:, j]
    return G


def _qmul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    (ax, ay, az, aw), (bx, by, bz, bw) = np.moveaxis(a, -1, 0), np.moveaxis(b, -1, 0)
    return np.stack([aw * bx + ax * bw + ay * bz - az * by, aw * by - ax * bz + ay * bw + az * bx,
                     aw * bz + ax * by - ay * bx + az * bw, aw * bw - ax * bx - ay * by - az * bz], -1)


def _twist_x(q: np.ndarray) -> np.ndarray:
    q = np.where(q[..., 3:] < 0, -q, q)
    return 4.0 * np.arctan2(q[..., 0], q[..., 3] + np.linalg.norm(q, axis=-1))


def skinning_rig(G: np.ndarray, soma: dict) -> np.ndarray:
    conj = np.array([-1, -1, -1, 1.0])
    qbind = soma["bind_quaternions"].astype(np.float64) * conj
    qalign = soma["segment_align_quaternions"].astype(np.float64)

    def aligned(ids):
        q = Rotation.from_matrix(G[:, ids, :3, :3].reshape(-1, 3, 3)).as_quat().reshape(len(G), len(ids), 4)
        return _qmul(_qmul(q, qbind[ids]), qalign)

    q_start, q_end = aligned(soma["segment_start_ids"]), aligned(soma["segment_end_ids"])
    q_parent = aligned(soma["segment_parent_ids"])
    twist = np.zeros(G.shape[:2])
    twist[:, soma["segment_end_ids"]] = _twist_x(_qmul(q_start * conj, q_end))
    rev = soma["segment_reverse"]
    twist[:, soma["segment_start_ids"][rev]] = _twist_x(_qmul(q_parent * conj, q_start))[:, rev]
    angles = twist @ soma["twist_angle_matrix"].T.astype(np.float64)

    A = np.tile(np.eye(4), (len(G), int(soma["n_target_joints"]), 1, 1))
    A[:, soma["control_target_ids"]] = G[:, soma["control_source_ids"]]
    local = np.tile(np.eye(4), angles.shape + (1, 1))
    local[..., :3, :3] = soma["twist_local_rotations"] @ Rotation.from_rotvec(
        angles.reshape(-1, 1) * [1.0, 0.0, 0.0]).as_matrix().reshape(angles.shape + (3, 3))
    local[..., :3, 3] = soma["twist_local_translations"]
    A[:, soma["twist_target_ids"]] = A[:, soma["twist_parent_ids"]] @ local
    return A


def skin(A: np.ndarray, soma: dict) -> np.ndarray:
    ids = soma["skin_joint_ids"]
    M = (A[:, ids] @ soma["inverse_bind"][ids].astype(np.float64))[:, :, :3, :]
    blend = (soma["skin_weights"].astype(np.float64) @ M.reshape(len(A), len(ids), 12)).reshape(len(A), -1, 3, 4)
    return np.einsum("fvab,vb->fva", blend[..., :3], soma["rest_vertices"].astype(np.float64)) + blend[..., 3]


def to_retarget_frame(p: np.ndarray, soma: dict) -> np.ndarray:
    return (p @ soma["soma_to_retarget"].T.astype(np.float64)) * soma["smpl_scale"]


def _unit(x: np.ndarray) -> np.ndarray:
    return x / np.linalg.norm(x, axis=-1, keepdims=True)


def face_frames(tri: np.ndarray) -> np.ndarray:
    d1, d2 = tri[..., 1, :] - tri[..., 0, :], tri[..., 2, :] - tri[..., 0, :]
    e1, n = _unit(d1), _unit(np.cross(d1, d2))
    return np.stack([e1, np.cross(n, e1), n], -1)


def slot_points(v: np.ndarray, soma: dict) -> np.ndarray:
    return np.einsum("fkcx,kc->fkx", v[:, soma["slot_face_vertices"]], soma["slot_bary"].astype(np.float64))


def slot_normals(v: np.ndarray, soma: dict) -> np.ndarray:
    return _core.slot_normals(np.ascontiguousarray(v, dtype=np.float64),
                              np.asarray(soma["normal_face_vertices"], np.int64),
                              np.ascontiguousarray(soma["normal_m"], dtype=np.float64),
                              np.asarray(soma["normal_slot"], np.int64), len(soma["slot_ids"]))


def build_rig(shape, soma_x: str | Path) -> dict[str, np.ndarray]:
    import torch
    from soma import SOMALayer

    def a(x) -> np.ndarray:
        return x.detach().numpy()

    torch.set_num_threads(1)
    layer = SOMALayer(data_root=Path(soma_x), identity_model_type="mhr", device="cpu", mode="torch", lod="mid",
                      enable_procedural_transforms=True, correctives_model_path=None)
    p = {k: torch.from_numpy(np.asarray(shape[k], np.float32).reshape(1, n)) for k, n in MHR_SIZES.items()}
    names = [str(n) for n in layer._public_joint_names]
    with torch.no_grad():
        out = layer(torch.zeros(1, len(names) - 1, 3), p["identity_params"], scale_params=p["scale_params"],
                    transl=torch.zeros(1, 3), apply_correctives=False, absolute_pose=False,
                    kwargs={"bone_length_flexibles": p["pose_params"][:, 130:136]})
    bs, pt = layer.batched_skinning, layer.procedural_transforms
    v, j = a(out["vertices"][0]), a(out["transforms"][0, :, :3, 3])
    center, tw = j[names.index("Spine1")], a(pt.twist_target_ids)
    return {
        "public_joint_names": np.asarray(names), "public_parent_ids": np.asarray(bs.source_joint_parent_ids, np.int64),
        "public_local_translations": a(bs.source_local_translations[0]),
        "hips_index": np.asarray(bs.source_global_translation_joint_idx, np.int64),
        "finger_mask": np.array([n not in ("LeftHand", "RightHand") and n.startswith(("LeftHand", "RightHand"))
                                 for n in names]),
        "n_target_joints": np.asarray(len(layer.rig_data["joint_names"]), np.int64),
        "control_source_ids": a(pt.control_source_ids), "control_target_ids": a(pt.control_target_ids),
        "twist_target_ids": tw, "twist_parent_ids": a(pt.twist_parent_target_ids),
        "twist_local_rotations": a(bs.local_rotations[0])[tw],
        "twist_local_translations": a(bs.local_translations[0])[tw],
        "twist_angle_matrix": a(pt.rotation_parameter_matrices_by_mode[0]),
        "bind_quaternions": a(pt.source_bind_quaternions),
        "segment_align_quaternions": a(pt.segment_bind_align_quaternions),
        "segment_start_ids": a(pt.segment_start_source_ids), "segment_end_ids": a(pt.segment_end_source_ids),
        "segment_parent_ids": a(pt.segment_parent_source_ids), "segment_reverse": a(pt.segment_reverse_mask),
        "inverse_bind": a(bs.inverse_bind_transform[0]), "faces": np.asarray(layer.rig_data["triangles"], np.int32),
        "rest_vertices": a(bs.bind_shapes[0]), "skin_weights": a(bs.skinning_weights),
        "template_vertices": v - center, "template_joints": j - center,
    }


def prepare(bones_seed: str | Path, soma_x: str | Path | None = None, rig: str | Path = RIG) -> Path:
    shape = Path(bones_seed) / SHAPE_FILE
    if not shape.is_file():
        raise FileNotFoundError(f"{shape}: not found; give the BONES-SEED download directory, which holds {SHAPE_FILE}")
    if soma_x is None:
        from soma.assets import get_assets_dir
        soma_x = get_assets_dir()
    with np.load(shape) as z:
        fields = build_rig(z, soma_x)
    write_npz(rig, **fields)
    return Path(rig)


@functools.cache
def load_rig(rig: str | Path = RIG) -> dict[str, np.ndarray]:
    if not Path(rig).is_file():
        raise FileNotFoundError(f"{rig}: no SOMA rig; build it from your BONES-SEED download with "
                                "roto prepare --bones-seed <BONES-SEED directory>")
    with np.load(rig) as z:
        return {k: z[k] for k in z.files}


def bound_rig(robot: Robot, rig: str | Path = RIG) -> dict[str, np.ndarray]:
    r, b = load_rig(rig), robot.soma
    F, faces = r["faces"], b["normal_face_ids"]
    ids = np.unique(F[faces]).astype(np.int32)
    local = np.full(len(r["rest_vertices"]), -1, dtype=np.int32)
    local[ids] = np.arange(len(ids))
    W, T, corners = r["skin_weights"][ids], r["template_vertices"][ids], local[F[faces]]
    joints = np.flatnonzero(W.any(0)).astype(np.int32)
    m = np.einsum("nji,nj->ni", face_frames(T.astype(np.float64)[corners]), b["robot_tpose_normals"][b["normal_slot"]])
    return {**b, **r, "vertex_ids": ids, "slot_face_vertices": local[F[b["slot_face_ids"]]],
            "normal_face_vertices": corners, "rest_vertices": r["rest_vertices"][ids], "template_vertices": T,
            "skin_joint_ids": joints, "skin_weights": W[:, joints], "normal_m": m,
            "smpl_scale": b["robot_height"] / np.ptp(r["template_vertices"][:, 1])}


def frame_rate(frame_time: float) -> int:
    return round(1.0 / frame_time)


def source_from_bvh(bvh_path: str | Path, soma: dict, out_fps: float = timing.OUTPUT_FPS) -> Source:
    names, _, _, channels, values, frame_time = read_bvh(bvh_path)
    tau = timing.source_frames(len(values), frame_rate(frame_time), float(soma["smpl_scale"]), out_fps)
    public = soma["public_joint_names"].tolist()
    feet = [public.index(n) for n in ("LeftToeBase", "RightToeBase", "LeftFoot", "RightFoot")]
    tg, nt, ft = [], [], []
    for c in range(0, len(tau), CHUNK):
        t = tau[c:c + CHUNK]
        lo, hi = int(t[0]), int(np.ceil(t[-1]))
        rot, hips = timing.resample(*local_pose(names, channels, values[lo:hi + 1], soma), t - lo)
        G = forward_kinematics(rot, hips, soma)
        v = to_retarget_frame(skin(skinning_rig(G, soma), soma), soma)
        tg.append(slot_points(v, soma))
        nt.append(slot_normals(v, soma))
        ft.append(to_retarget_frame(G[:, feet][..., :3, 3], soma))
    ft = np.concatenate(ft)
    return Source(fps=out_fps, targets=np.concatenate(tg), normal_targets=np.concatenate(nt),
                  toe=ft[:, :2], heel=ft[:, 2:])


def _resting(z: np.ndarray) -> np.ndarray:
    return z <= np.percentile(z, 5) + STANCE_BAND


def estimate_floor(targets: np.ndarray, body_names, foot_bodies) -> dict:
    names = np.asarray(body_names)
    notes: list[str] = []
    z = np.stack([targets[:, names == body, 2].min(axis=1) for body in foot_bodies])
    stance = np.stack([_resting(zf) for zf in z])
    levels = [float(np.median(zf[on])) for zf, on in zip(z, stance)]
    rests = np.ones(2, dtype=bool)
    if abs(levels[0] - levels[1]) > LIFT_GAP:
        lifted = int(np.argmax(levels))
        side, other = ("left", "right") if lifted == 0 else ("right", "left")
        rests[lifted] = False
        notes.append(f"{side} foot never rests ({(levels[lifted] - levels[1 - lifted]) * 1000:.0f} mm "
                     f"above the {other} foot); using the {other} foot")
    stance = stance[rests].any(axis=0)
    z0 = float(np.median(z[rests].min(axis=0)[stance]))
    n_stance = int(stance.sum())
    z_left, z_right = np.where(rests, levels, z0).tolist()

    all_min = targets[:, :, 2].min(axis=1)
    z_all = float(np.median(all_min[_resting(all_min)]))
    if z0 - z_all > OTHER_GAP:
        if z0 > LIFTED_LEVEL:
            notes.append(f"both feet lifted ({z0 * 1000:.0f} mm; lowest resting slot at {z_all * 1000:.0f} mm); "
                         f"floor from the dataset prior {PRIOR_Z0 * 1000:.0f} mm")
            z0 = z_left = z_right = PRIOR_Z0
            n_stance = 0
        else:
            notes.append(f"a non-foot slot rests {(z0 - z_all) * 1000:.0f} mm below the feet (lying or seated)")
    if 0 < n_stance < MIN_STANCE:
        notes.append(f"only {n_stance} stance frames; floor from the dataset prior {PRIOR_Z0 * 1000:.0f} mm")
        z0 = z_left = z_right = PRIOR_Z0
        n_stance = 0
    bodies, counts = np.unique(names[targets[:, :, 2].argmin(axis=1)], return_counts=True)
    top = bodies[counts.argmax()]
    if top not in foot_bodies:
        notes.append(f"lowest slot is on {top} in {counts.max() / len(targets):.0%} of frames")
    if abs(z0) > CLAMP:
        notes.append(f"z0 {z0 * 1000:.0f} mm clamped to +-{CLAMP * 1000:.0f} mm")
    z0, z_left, z_right = np.clip([z0, z_left, z_right], -CLAMP, CLAMP).tolist()
    return dict(z0=z0, z_left=z_left, z_right=z_right, n_stance_frames=n_stance, note="; ".join(notes) or "ok")


def load_clip(bvh: str | Path, robot: Robot, rig: str | Path = RIG, out_fps: float = timing.OUTPUT_FPS) -> Clip:
    soma = bound_rig(robot, rig)
    src, slots, s = source_from_bvh(bvh, soma, out_fps), robot.slots, float(soma["smpl_scale"])
    floor = estimate_floor(src.targets / s, slots["body_names"], slots["foot_body_names"])
    down = np.array([0.0, 0.0, s * floor["z0"]])
    return Clip(source=replace(src, targets=src.targets - down, toe=src.toe - down, heel=src.heel - down),
                name=Path(bvh).stem, info=dict(bvh=str(bvh), scale=s, source_floor=floor),
                files={"soma_rig": Path(rig)})


def problem_from_bvh(bvh_path: str | Path, robot: Robot, rig: str | Path = RIG) -> Problem:
    return build_problem(load_clip(bvh_path, robot, rig), robot)
