#!/usr/bin/env python3
"""Build retarget_slots.npz: the robot-side static data of a retarget model, from the model and the arguments.

    build_retarget_slots.py ASSET_DIR --model FILE --foot-bodies LEFT RIGHT --center-body BODY
        [--bind-root X Y Z] [--bind-qpos JOINT=RAD ...] [--out retarget_slots.npz]

ASSET_DIR holds the MJCF ``FILE``; the output is ASSET_DIR/retarget_slots.npz unless --out names another file. It holds
the model file, the bind pose, the foot and centre bodies, the part names, the floor samples and the doc of every
field; tools/bind_robot.py then adds the slot fields.

The bind pose is the hand-set rest pose the slots are bound in: the root at ``--bind-root`` (default the origin) with
the identity quaternion, each hinge of ``--bind-qpos`` at its angle, every other hinge at zero. ``--foot-bodies``
names the bodies of the left and right sole slots (read by the source floor estimate and the QA sole tracks),
``--center-body`` the body whose frame holds the robot T-pose normals of soma_targets.npz (UMR's point_cloud_center).

The floor is a plane, so in every pose the lowest point of a body is a vertex of the convex hull H of its visual
meshes. The floor samples of a body are a subset S of the vertices of H with every vertex of H within FLOOR_HULL_TOL
of conv(S); the lowest visual point is then at most FLOOR_HULL_TOL below the lowest sample in every pose, and samples
kept at z >= FLOOR_HULL_TOL (the solver's ground_margin) keep the whole visual surface at z >= 0.
"""
import argparse
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
import numpy as np
from scipy.optimize import nnls
from scipy.spatial import ConvexHull, cKDTree

from roto.kin import visual_meshes
from roto.retarget.config import SqpConfig
from roto.retarget.problem import bind_qpos

FLOOR_HULL_TOL = SqpConfig.ground_margin   # m, samples kept at z >= ground_margin keep the visual surface at z >= 0
SUM_ROW_WEIGHT = 1e3     # NNLS weight of the row sum(lam) = 1 against the coordinate rows (m)
NEIGHBOR_RADIUS = 0.04   # m, a vertex is tested against the hull of the kept vertices within this distance
# UMR body-segment schema smplx_55_to_19_upper_arm_v1: the segment of part id i (the same for every robot)
PART_NAMES = ["", "rightHand", "rightUpLeg", "leftArm", "head", "leftLeg", "leftFoot", "torso", "rightFoot", "rightArm",
              "leftHand", "rightLeg", "leftForeArm", "rightForeArm", "leftUpLeg", "hips", "leftShoulder",
              "rightShoulder", "leftUpperArm", "rightUpperArm"]
DOC = {
    "slot_ids": "(K,) int32. Index of each selected slot in the SOMA-to-robot surface correspondence of UMR; the "
                "per-frame targets of a clip follow this order.",
    "body_names": "(K,) str. Model body that rigidly carries the slot.",
    "local_pos": "(K, 3) float64, m. Slot point in the frame of its body.",
    "local_normals": "(K, 3) float64. Outward unit surface normal of the slot in the frame of its body.",
    "point_costs": "(K,) float64. Point-tracking weight per slot; the solver multiplies it by w_point. 0 leaves the "
                   "point untracked.",
    "normal_costs": "(K,) float64. Normal weight per slot from the correspondence; the solver tracks the normal of "
                    "every slot with normal_costs > 0 at the flat weight w_normal.",
    "part_ids": "(K,) int32. Source body segment (SMPL-X 19-segment labels on SOMA) of each slot; part_names[part_id] "
                "names it.",
    "part_names": "(20,) str. Segment name per part id; index 0 is unused.",
    "bind_joint_names": "(J,) str. The hinge joints of the model in model order.",
    "bind_joint_qpos": "(J,) float64, rad. Hinge values of the bind pose, the pose the slots were bound in (UMR "
                       "tpose_qpos).",
    "bind_root_pos": "(3,) float64, m. Free-joint position of the bind pose.",
    "bind_root_quat": "(4,) float64. Free-joint quaternion (w, x, y, z) of the bind pose.",
    "bind_world_pos": "(K, 3) float64, m. Slot world positions at the bind pose (forward kinematics of local_pos).",
    "bind_world_normals": "(K, 3) float64. Slot world normals at the bind pose (forward kinematics of local_normals).",
    "floor_body_names": "(N,) str. Body of each floor sample.",
    "floor_local_pos": "(N, 3) float64, m. Floor sample in the frame of its body: a subset of the convex-hull "
                       "vertices of the body's visual meshes whose hull is within floor_hull_tol of every hull vertex.",
    "floor_hull_tol": "() float64, m. Every visual-mesh vertex of a body lies within this distance of the convex hull "
                      "of the body's floor samples, so samples at z >= floor_hull_tol keep the visual surface at z >= "
                      "0.",
    "foot_body_names": "(2,) str. Bodies of the left and right sole slots: the source floor estimate reads their slot "
                       "targets, the QA its sole tracks from their visual meshes.",
    "center_body": "() str. Body whose frame holds the robot T-pose normals of soma_targets.npz (UMR "
                   "point_cloud_center).",
    "model_file": "() str. MJCF these fields refer to, relative to this file.",
}


def distance_to_hull(v: np.ndarray, pts: np.ndarray) -> float:
    """Distance from ``v`` to the convex hull of ``pts`` (non-negative least squares with the row sum(lam) = 1 weighted
    by SUM_ROW_WEIGHT)."""
    A = np.vstack([pts.T, SUM_ROW_WEIGHT * np.ones(len(pts))])
    lam, _ = nnls(A, np.r_[v, SUM_ROW_WEIGHT])
    return float(np.linalg.norm(pts.T @ lam - v))


def hull_subset(H: np.ndarray, tol: float) -> np.ndarray:
    """Indices of a subset S of the hull vertices ``H`` with every vertex of H within ``tol`` of conv(S).

    S starts with the extreme vertices along 64 fixed directions and grows over passes at tolerances 8, 4, 2 and 1
    times ``tol``: a vertex joins S when its distance to the hull of the S members within NEIGHBOR_RADIUS of it exceeds
    the pass tolerance. S only grows, and the hull of a subset of S lies inside conv(S), so the final pass bounds the
    distance of every vertex to conv(S) by ``tol``.
    """
    rng = np.random.default_rng(0)
    U = rng.normal(size=(64, 3))
    U /= np.linalg.norm(U, axis=1, keepdims=True)
    kept = sorted(set(np.argmax(H @ U.T, axis=0).tolist()))
    for t in (8 * tol, 4 * tol, 2 * tol, tol):
        tree, base, added = cKDTree(H[kept]), list(kept), []
        kept_set = set(kept)
        for i in rng.permutation(len(H)):
            if i in kept_set:
                continue
            nb = ([base[j] for j in tree.query_ball_point(H[i], NEIGHBOR_RADIUS)]
                  + [a for a in added if np.sum((H[a] - H[i]) ** 2) < NEIGHBOR_RADIUS * NEIGHBOR_RADIUS])
            if not nb or distance_to_hull(H[i], H[nb]) > t:
                added.append(i)
                kept.append(i)
                kept_set.add(i)
        kept.sort()
    return np.array(kept)


def floor_fields(model: mujoco.MjModel) -> tuple[np.ndarray, np.ndarray]:
    """(floor_body_names (N,), floor_local_pos (N, 3)) of retarget_slots.npz: the floor samples of every body with a
    visual mesh (``hull_subset`` of its hull at FLOOR_HULL_TOL)."""
    data = mujoco.MjData(model)
    mujoco.mj_kinematics(model, data)
    verts: dict[int, list[np.ndarray]] = {}
    for g, v in visual_meshes(model):
        b = int(model.geom_bodyid[g])
        if b == 0:   # geoms of the world body are not part of the robot
            continue
        world = v @ data.geom_xmat[g].reshape(3, 3).T + data.geom_xpos[g]
        verts.setdefault(b, []).append((world - data.xpos[b]) @ data.xmat[b].reshape(3, 3))
    ids, pts = [], []
    for b in sorted(verts):
        P = np.concatenate(verts[b])
        H = P[np.unique(ConvexHull(P).vertices)]
        H = H[np.lexsort(H.T[::-1])]
        k = hull_subset(H, FLOOR_HULL_TOL)
        ids.append(np.full(len(k), b))
        pts.append(H[k])
    return np.asarray([model.body(int(b)).name for b in np.concatenate(ids)]), np.concatenate(pts)


def bind_fk(model: mujoco.MjModel, slots) -> tuple[mujoco.MjData, np.ndarray, np.ndarray]:
    """(data at the bind pose, slot world positions (K, 3), slot world normals (K, 3)) of the retarget_slots fields
    ``slots``: forward kinematics of local_pos and local_normals at the bind pose."""
    data = mujoco.MjData(model)
    data.qpos[:] = bind_qpos(model, slots)
    mujoco.mj_kinematics(model, data)
    sb = np.array([model.body(str(n)).id for n in slots["body_names"]])
    R = data.xmat[sb].reshape(-1, 3, 3)
    pos = data.xpos[sb] + np.einsum("nij,nj->ni", R, slots["local_pos"])
    return data, pos, np.einsum("nij,nj->ni", R, slots["local_normals"])


def read_mjcf(path: Path) -> tuple[str, ET.Element]:
    """(text before the root element, root element with its comments kept) of the MJCF ``path``."""
    text = path.read_text()
    head = text[: text.index("<mujoco")]
    return head, ET.fromstring(text[len(head):], parser=ET.XMLParser(target=ET.TreeBuilder(insert_comments=True)))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("asset_dir", type=Path)
    ap.add_argument("--model", required=True, help="MJCF file name in ASSET_DIR")
    ap.add_argument("--foot-bodies", nargs=2, required=True, metavar=("LEFT", "RIGHT"))
    ap.add_argument("--center-body", required=True)
    ap.add_argument("--bind-root", nargs=3, type=float, default=[0.0, 0.0, 0.0], metavar=("X", "Y", "Z"),
                    help="root position of the bind pose, m (default: the origin)")
    ap.add_argument("--bind-qpos", nargs="+", default=[], metavar="JOINT=RAD",
                    help="hinge angles of the bind pose; every other hinge is at zero")
    ap.add_argument("--out", type=Path, help="output file (default: ASSET_DIR/retarget_slots.npz)")
    args = ap.parse_args()
    model = mujoco.MjModel.from_xml_path(str(args.asset_dir / args.model))
    for name in (*args.foot_bodies, args.center_body):
        model.body(name)   # raises KeyError for a body the model does not have
    hinges = [model.joint(j).name for j in range(model.njnt) if model.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE]
    angles = {name: float(rad) for name, rad in (a.split("=") for a in args.bind_qpos)}
    if set(angles) - set(hinges):
        raise SystemExit(f"--bind-qpos: no hinge {sorted(set(angles) - set(hinges))} in the model")
    out = {
        "bind_joint_names": np.asarray(hinges), "bind_joint_qpos": np.array([angles.get(n, 0.0) for n in hinges]),
        "bind_root_pos": np.array(args.bind_root), "bind_root_quat": np.array([1.0, 0.0, 0.0, 0.0]),
        "part_names": np.asarray(PART_NAMES), "floor_hull_tol": np.asarray(FLOOR_HULL_TOL),
        "foot_body_names": np.asarray(args.foot_bodies), "center_body": np.asarray(args.center_body),
        "model_file": np.asarray(args.model),
    }
    out["floor_body_names"], out["floor_local_pos"] = floor_fields(model)
    for k, v in DOC.items():
        out[f"doc__{k}"] = np.asarray(v)
    path = args.out or args.asset_dir / "retarget_slots.npz"
    np.savez_compressed(path, **out)
    print(f"{path}: {len(hinges)} hinges, {len(out['floor_local_pos'])} floor samples on "
          f"{len(set(out['floor_body_names'].tolist()))} bodies")


if __name__ == "__main__":
    main()
