"""Clips of 19 human bodies with scene objects: slot points and normals on the SOMA skin carried by the bodies.

    clip = load_clip("LM13_session_033.npz", robot, start=10.0, end=22.0)     # Clip with ``objects``

The input npz holds one human clip at its source rate, world frame z up, metres, floor at z = 0: ``fps``, ``bodies``
(the names of BODIES), ``pos`` (T, 19, 3) the body origins, ``quat`` (T, 19, 4) w, x, y, z the body rotations from
the T-pose (identity: standing, facing +x, left along +y, arms out sideways) and ``rest`` (19, 3) the bodies in that
T-pose. With objects: ``obj_names``, ``obj_types``, ``obj_pos`` (N, T, 3), ``obj_quat`` (N, T, 4), optional
``obj_scale`` (N, T) and ``obj_valid`` (N, T); a mesh vertex v of object i is at obj_scale R(obj_quat) v + obj_pos.
``meshes`` maps an object type to its OBJ file. RoboMoCap and HiPHI clips come in this format.

The source has no skin of its own, so the SOMA skin of the rig (``roto.datasets.soma``) rides on the 19 bodies: every
skinning joint belongs to one body (``JOINT_BODY``), each body carries its part of the T-pose skin rigidly, and linear
blend skinning with the weights summed per body joins the parts. The skin takes the size of the human from the leg
length (``human_scale``); thighs, shins, upper arms and forearms stretch along their bone to the human's lengths, and
the torso stretches vertically to the human's shoulder height. The world, with its objects, then scales by the robot
height over the human height (``scale``), and the time rule of every source applies (``timing``).
"""
from dataclasses import replace
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from ..retarget.clip import Clip
from ..retarget.objects import SceneObject
from ..retarget.problem import Robot, Source
from . import soma as soma_reader
from . import timing

BODIES = ("pelvis", "left_hip", "left_knee", "left_foot", "left_toe", "right_hip", "right_knee", "right_foot",
          "right_toe", "waist", "chest", "neck", "head", "left_shoulder", "left_elbow", "left_hand", "right_shoulder",
          "right_elbow", "right_hand")
#: SOMA public joint at the origin of each body.
BODY_JOINT = {"pelvis": "Hips", "left_hip": "LeftLeg", "left_knee": "LeftShin", "left_foot": "LeftFoot",
              "left_toe": "LeftToeBase", "right_hip": "RightLeg", "right_knee": "RightShin", "right_foot": "RightFoot",
              "right_toe": "RightToeBase", "waist": "Spine1", "chest": "Chest", "neck": "Neck1", "head": "Head",
              "left_shoulder": "LeftArm", "left_elbow": "LeftForeArm", "left_hand": "LeftHand",
              "right_shoulder": "RightArm", "right_elbow": "RightForeArm", "right_hand": "RightHand"}
#: Body of each SOMA public joint that is no body origin; every other public joint follows its parent.
JOINT_BODY = {"Root": "pelvis", "Spine2": "waist", "LeftShoulder": "chest", "RightShoulder": "chest", "Neck2": "neck"}
TORSO = ("pelvis", "waist", "chest", "neck", "head")
#: Limb bodies that stretch along the bone to the next body.
BONES = {"left_hip": "left_knee", "left_knee": "left_foot", "right_hip": "right_knee", "right_knee": "right_foot",
         "left_shoulder": "left_elbow", "left_elbow": "left_hand", "right_shoulder": "right_elbow",
         "right_elbow": "right_hand"}


def read_obj_vertices(path: str | Path) -> np.ndarray:
    """(V, 3) vertices of the OBJ file ``path``."""
    rows = [line.split()[1:4] for line in Path(path).read_text().splitlines() if line.startswith("v ")]
    return np.asarray(rows, dtype=np.float64)


def joint_bodies(rig: dict) -> np.ndarray:
    """(n_target_joints,) index into BODIES of every joint of the skinning rig: a public joint by BODY_JOINT and
    JOINT_BODY, else the body of its parent; a twist joint the body of its parent in the rig."""
    names, parents = rig["public_joint_names"].tolist(), rig["public_parent_ids"]
    named = {j: b for b, j in BODY_JOINT.items()} | JOINT_BODY
    public = np.zeros(len(names), dtype=int)
    for i, n in enumerate(names):   # parents come first
        public[i] = BODIES.index(named[n]) if n in named else public[parents[i]]
    out = np.zeros(int(rig["n_target_joints"]), dtype=int)
    out[rig["control_target_ids"]] = public[rig["control_source_ids"]]
    done = np.zeros(len(out), dtype=bool)
    done[rig["control_target_ids"]] = True
    todo = list(zip(rig["twist_target_ids"].tolist(), rig["twist_parent_ids"].tolist()))
    while todo:
        rest = [(j, p) for j, p in todo if not done[p]]
        for j, p in todo:
            if done[p]:
                out[j], done[j] = out[p], True
        if len(rest) == len(todo):
            raise ValueError("a twist joint of the rig has no posed ancestor")
        todo = rest
    return out


def _align(u: np.ndarray, v: np.ndarray) -> np.ndarray:
    """The least rotation (3, 3) that turns the unit vector ``u`` onto the unit vector ``v``."""
    axis = np.cross(u, v)
    s, c = np.linalg.norm(axis), float(u @ v)
    return np.eye(3) if s < 1e-12 else Rotation.from_rotvec(axis / s * np.arctan2(s, c)).as_matrix()


def rest_skin(rig: dict, rest: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """The skin of the human in the T-pose ``rest`` (19, 3), as each body carries it -> (offsets (19, V, 3): vertex v
    relative to the origin of body b when it belongs to b; weights (V, 19): the blend weights summed per body;
    human_scale: the human's leg length over that of the SOMA T-pose).

    A torso body carries the SOMA T-pose skin at human_scale, stretched vertically about the pelvis so that the
    shoulder joints reach the human's shoulder height. A limb body carries it about its own joint, stretched along its
    bone to the human's bone length and turned by the least rotation onto the human's bone direction. Hands, feet and
    toes carry it about their joint at human_scale."""
    names = rig["public_joint_names"].tolist()
    to_world = rig["soma_to_retarget"].astype(np.float64)
    joints = rig["template_joints"].astype(np.float64) @ to_world.T
    verts = rig["template_vertices"].astype(np.float64) @ to_world.T
    a = np.stack([joints[names.index(BODY_JOINT[b])] for b in BODIES])   # the SOMA joint of every body
    i = {b: k for k, b in enumerate(BODIES)}

    def leg(p: np.ndarray) -> float:
        return float(sum(np.linalg.norm(p[i[f"{s}_{x}"]] - p[i[f"{s}_{y}"]]) for s in ("left", "right")
                         for x, y in (("hip", "knee"), ("knee", "foot"))))

    s_h = leg(rest) / leg(a)
    sh = [i["left_shoulder"], i["right_shoulder"]]
    up = (rest[sh, 2].mean() - rest[i["pelvis"], 2]) / (s_h * (a[sh, 2].mean() - a[i["pelvis"], 2]))
    off = np.empty((len(BODIES), len(verts), 3))
    for b, k in i.items():
        if b in TORSO:
            off[k] = rest[i["pelvis"]] + s_h * (verts - a[i["pelvis"]]) * [1.0, 1.0, up] - rest[k]
        elif b in BONES:
            c = i[BONES[b]]
            u, v = a[c] - a[k], rest[c] - rest[k]
            lu, lv = np.linalg.norm(u), np.linalg.norm(v)
            u, v = u / lu, v / lv
            S = np.eye(3) + (lv / (s_h * lu) - 1.0) * np.outer(u, u)
            off[k] = s_h * (verts - a[k]) @ (_align(u, v) @ S).T
        else:
            off[k] = s_h * (verts - a[k])
    W = np.zeros((len(verts), len(BODIES)))
    np.add.at(W.T, joint_bodies(rig)[rig["skin_joint_ids"]], rig["skin_weights"].astype(np.float64).T)
    return off, W / W.sum(axis=1, keepdims=True), s_h


def skin(pos: np.ndarray, rot: np.ndarray, off: np.ndarray, W: np.ndarray) -> np.ndarray:
    """(F, V, 3) skin vertices of the body origins ``pos`` (F, 19, 3) and rotations ``rot`` (F, 19, 3, 3):
    sum_b W_vb (pos_b + rot_b off_bv)."""
    v = np.zeros((len(pos), W.shape[0], 3))
    for b in range(W.shape[1]):
        use = np.flatnonzero(W[:, b] > 0)
        v[:, use] += W[use, b, None] * (pos[:, b, None] + np.einsum("fij,vj->fvi", rot[:, b], off[b, use]))
    return v


def load_clip(npz: str | Path, robot: Robot, rig: str | Path = soma_reader.RIG, start: float = 0.0,
              end: float | None = None, meshes: dict | None = None, kinds: tuple | None = None) -> Clip:
    """The Clip of the seconds ``start`` to ``end`` (default: the end) of the 19-body clip ``npz`` on ``robot``, with
    the SOMA rig ``rig``. ``meshes`` maps object types to OBJ files; an object without a mesh, of a type outside
    ``kinds`` (None: every type) or with an invalid pose in the window is left out.

    The world scales by ``scale`` = robot height / human height, the human height being ``human_scale`` times the
    height of the SOMA T-pose; the objects scale with it. Output frame k is the source at time k / (30 sqrt(scale))
    (``timing``). The floor of the clip (``soma.estimate_floor`` on the human skin) moves to z = 0, the objects with
    it. Info: ``scale``, ``human_scale``, ``source_floor``, ``window`` (the source frames) and ``objects`` (names)."""
    soma = soma_reader.bound_rig(robot, rig)
    with np.load(npz) as z:
        data = {k: z[k] for k in z.files}
    if tuple(data["bodies"].tolist()) != BODIES:
        raise ValueError(f"{npz}: bodies differ from {BODIES}")
    fps = float(data["fps"])
    lo = int(round(start * fps))
    hi = len(data["pos"]) if end is None else min(len(data["pos"]), int(round(end * fps)) + 1)
    if hi - lo < 2:
        raise ValueError(f"{npz}: the window {start} to {end} s holds {hi - lo} frames")
    off, W, s_h = rest_skin(soma, data["rest"].astype(np.float64))
    s = float(soma["smpl_scale"]) / s_h
    tau = timing.source_frames(hi - lo, fps, s)
    rot = Rotation.from_quat(data["quat"][lo:hi].reshape(-1, 4)[:, [1, 2, 3, 0]]).as_matrix().reshape(hi - lo, 19, 3, 3)
    rot, pos = timing.resample(rot, data["pos"][lo:hi].astype(np.float64), tau)
    tg, nt = [], []
    for c in range(0, len(tau), soma_reader.CHUNK):
        v = skin(pos[c:c + soma_reader.CHUNK], rot[c:c + soma_reader.CHUNK], off, W)
        tg.append(soma_reader.slot_points(v, soma))
        nt.append(soma_reader.slot_normals(v, soma))
    targets, normals = np.concatenate(tg), np.concatenate(nt)
    floor = soma_reader.estimate_floor(targets, robot.slots["body_names"], robot.slots["foot_body_names"])
    down = np.array([0.0, 0.0, floor["z0"]])
    feet = [BODIES.index(b) for b in ("left_toe", "right_toe", "left_foot", "right_foot")]
    ft = s * (pos[:, feet] - down)
    src = Source(fps=timing.OUTPUT_FPS, targets=s * (targets - down), normal_targets=normals, toe=ft[:, :2],
                 heel=ft[:, 2:])
    scene = []
    if "obj_names" in data:
        for i, (name, kind) in enumerate(zip(data["obj_names"].tolist(), data["obj_types"].tolist())):
            if kind not in (meshes or {}) or (kinds is not None and kind not in kinds):
                continue
            if "obj_valid" in data and not data["obj_valid"][i, lo:hi].all():
                continue
            scale = data["obj_scale"][i, lo:hi] if "obj_scale" in data else np.ones(hi - lo)
            if np.ptp(scale) > 1e-6 * scale[0]:
                raise ValueError(f"{npz}: object {name} changes its scale in the window")
            q = data["obj_quat"][i, lo:hi].astype(np.float64)
            orot = Rotation.from_quat(q[:, [1, 2, 3, 0]]).as_matrix()[:, None]
            orot, opos = timing.resample(orot, data["obj_pos"][i, lo:hi].astype(np.float64), tau)
            scene.append(SceneObject(name=f"{i}_{name}", points=s * float(scale[0]) * read_obj_vertices(meshes[kind]),
                                     pos=s * (opos - down),
                                     quat=Rotation.from_matrix(orot[:, 0]).as_quat()[:, [3, 0, 1, 2]]))
    scene = tuple(scene)

    def arrays(info: dict) -> dict:
        return ({} if not scene else
                dict(obj_names=np.asarray([o.name for o in scene]), obj_pos=np.stack([o.pos for o in scene]),
                     obj_quat=np.stack([o.quat for o in scene]),
                     **{f"obj_vertices_{i}": o.vertices for i, o in enumerate(scene)},
                     **{f"obj_faces_{i}": o.faces for i, o in enumerate(scene)}))

    stem = Path(npz).stem
    return Clip(source=src, name=f"{stem}_{lo}_{hi}",
                info=dict(input=str(npz), scale=s, human_scale=s_h, source_floor=floor, window=[lo, hi],
                          objects=[o.name for o in scene]),
                files={"soma_rig": Path(rig)}, arrays=arrays, objects=scene)


def without_objects(clip: Clip) -> Clip:
    """``clip`` with no scene object: the same source, solved as roto solves a clip without objects."""
    return replace(clip, objects=(), arrays=None)
