#!/usr/bin/env python3
"""Build the synthetic SOMA BVH clip of the tests and its reference file.

    build_fixture_clip.py OUT_DIR [--soma-x DIR]

OUT_DIR/soma_rig.npz is the SOMA rig at the MHR mean identity, all shape parameters zero (``soma.build_rig`` on the
SOMA-X assets DIR; default: those of the installed py-soma-x): a human of the public SOMA-X model, not of a dataset.
The clip is 160 BVH frames at 120 fps (40 output frames on the A3) on its public skeleton (the OFFSETs are the rest
local translations in cm; soma.py does not read them). Each joint's world rotation is its bind-pose rotation
(bind_quaternions) turned by a world rotation that is a function of time alone:

- the body stands on slightly bent knees; the left foot steps 0.25 m forward from 0.2 to 0.5 s and the right foot
  follows from 0.5 to 0.8 s (each lifted 6 cm), and the pelvis moves 0.25 m forward from 0.15 to 0.85 s;
- the arms hang down and swing against the legs, the elbows slightly bent;
- from 0.85 to 1.33 s the body crouches 0.22 m with both feet flat, the torso leaning forward and the arms reaching
  forward.

Each leg is a two-link chain in the sagittal plane: the hip and knee angles about the SOMA x axis place the ankle on
its foot track exactly (a planted foot does not slide), and the foot stays flat. The timing curves are quintic
smoothsteps or sine bumps, so velocities and accelerations are continuous. Root channels are zero; the Hips channels
hold its position (cm) and rotation; finger channels hold their bind-pose rotations (soma.py sets the fingers to the
identity). Rotations are intrinsic ZYX Euler angles in degrees, six decimals.

OUT_DIR/soma_ref.npz holds the BVH text, the source targets of ``soma.source_from_bvh`` on the default robot with
that rig (slot points, slot normals, toe and heel tracks) and its solve after 3 SQP iterations (``fixed_finger_qpos``,
``fixed_finger_iterations``; ``tests/test_solver.py``). Needs torch and py-soma-x (dependency group prepare).
"""
import argparse
import tempfile
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from roto.datasets.soma import MHR_SIZES, bound_rig, build_rig, load_rig, problem_from_bvh, source_from_bvh
from roto.retarget import SqpConfig, load_robot, solve

FPS = 120
FRAMES = 160
KNEE_DROP = 0.02       # m, the pelvis below its bind height while walking: knees slightly bent
STEP = 0.25            # m, the length of each step
LIFT = 0.06            # m, the foot lift of a step
CROUCH = 0.22          # m, the pelvis drop of the crouch
LEAN = 0.35            # rad, the torso lean at the bottom of the crouch
ABDUCTION = 12.0       # deg, the hanging arm away from straight down
ELBOW = 0.3            # rad, the elbow bend while walking (0.5 rad more at the bottom of the crouch)
SWING = 0.3            # rad, the arm swing amplitude
REACH = 0.6            # rad, the forward arm swing at the bottom of the crouch


def smoothstep(t: np.ndarray, a: float, b: float) -> np.ndarray:
    """0 before a, 1 after b, the quintic 10 u^3 - 15 u^4 + 6 u^5 between."""
    u = np.clip((t - a) / (b - a), 0.0, 1.0)
    return u ** 3 * (10.0 - 15.0 * u + 6.0 * u ** 2)


def bump(t: np.ndarray, a: float, b: float) -> np.ndarray:
    """sin^2 over [a, b], 0 outside."""
    u = np.clip((t - a) / (b - a), 0.0, 1.0)
    return np.sin(np.pi * u) ** 2


def rot_x(angle: np.ndarray) -> np.ndarray:
    """(..., 3, 3) rotations about x: (y, z) turns by ``angle``."""
    c, s = np.cos(angle), np.sin(angle)
    R = np.zeros(np.shape(angle) + (3, 3))
    R[..., 0, 0] = 1.0
    R[..., 1, 1], R[..., 1, 2], R[..., 2, 1], R[..., 2, 2] = c, -s, s, c
    return R


def rot_z(angle: float) -> np.ndarray:
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def plane_angle(v: np.ndarray) -> np.ndarray:
    """Angle of the (y, z) part of v (..., 3), the angle that rot_x adds to."""
    return np.arctan2(v[..., 2], v[..., 1])


def leg_ik(hip: np.ndarray, ankle: np.ndarray, thigh: np.ndarray, shin: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """World rotation angles about x (T,) of the thigh and the shin that carry the bind vectors thigh, shin (3,) from
    the hip (T, 3) to the ankle (T, 3), knee forward (+z). The x part of ankle - hip must be thigh.x + shin.x."""
    p = ankle - hip
    r1, r2, rp = np.hypot(*thigh[1:]), np.hypot(*shin[1:]), np.hypot(p[:, 1], p[:, 2])
    k = np.clip((rp ** 2 - r1 ** 2 - r2 ** 2) / (2.0 * r1 * r2), -1.0, 1.0)
    best = None
    for sign in (1.0, -1.0):
        rel = plane_angle(thigh) - plane_angle(shin) + sign * np.arccos(k)        # shin angle - thigh angle
        reach = thigh + rot_x(rel) @ shin
        a1 = plane_angle(p) - plane_angle(reach)
        knee_z = (rot_x(a1) @ thigh)[:, 2]
        if best is None or np.all(knee_z > best[2]):
            best = (a1, a1 + rel, knee_z)
    return best[0], best[1]


def bind_pose(soma: dict) -> tuple[np.ndarray, np.ndarray]:
    """World rotations (J, 3, 3) and positions (J, 3) of the public joints at the bind pose, SOMA frame. The Root
    rotation is the identity: soma.py does not read the Root channels."""
    B = Rotation.from_quat(soma["bind_quaternions"].astype(np.float64)).as_matrix()
    B[0] = np.eye(3)
    t = soma["public_local_translations"].astype(np.float64)
    P = t.copy()
    for j, parent in enumerate(soma["public_parent_ids"]):
        if 0 <= parent != j:
            P[j] = P[parent] + B[parent] @ t[j]
    return B, P


def descendants(parents: np.ndarray, root: int) -> list[int]:
    """``root`` and every joint below it."""
    out = [root]
    for j, parent in enumerate(parents):   # a parent precedes its children
        if parent in out and j != parent:
            out.append(j)
    return out


def joint_motion(soma: dict) -> tuple[np.ndarray, np.ndarray]:
    """World rotations (T, J, 3, 3) of the public joints and the Hips position (T, 3), metres, SOMA frame."""
    names = soma["public_joint_names"].tolist()
    parents = soma["public_parent_ids"]
    ix = {n: i for i, n in enumerate(names)}
    B, P = bind_pose(soma)
    t = np.arange(FRAMES) / FPS
    crouch = smoothstep(t, 0.85, 1.33)
    walk = smoothstep(t, 0.15, 0.85)
    swing = bump(t, 0.2, 0.5) - bump(t, 0.5, 0.8)      # > 0 while the left leg swings forward
    lean = LEAN * crouch
    D = np.tile(np.eye(3), (FRAMES, len(names), 1, 1))  # world rotation of each joint away from its bind rotation

    # the torso, head and arms lean forward with the crouch; the pelvis tilts half as far
    D[:, descendants(parents, ix["Spine1"])] = rot_x(lean)[:, None]
    D[:, ix["Hips"]] = rot_x(0.5 * lean)
    # each arm hangs ABDUCTION out from straight down, swings against its leg and bends at the elbow
    for side, out, fwd in (("Left", 1.0, -swing), ("Right", -1.0, swing)):
        arm = P[ix[f"{side}ForeArm"]] - P[ix[f"{side}Arm"]]
        down = rot_z(np.deg2rad(-90.0 + out * ABDUCTION) - np.arctan2(arm[1], arm[0]))
        reach = SWING * fwd + REACH * crouch
        D[:, ix[f"{side}Arm"]] = rot_x(lean - reach) @ down
        D[:, descendants(parents, ix[f"{side}ForeArm"])] = (rot_x(lean - reach - ELBOW - 0.5 * crouch) @ down)[:, None]

    hips = np.tile(P[ix["Hips"]], (FRAMES, 1))
    hips[:, 1] -= KNEE_DROP + CROUCH * crouch
    hips[:, 2] += STEP * walk
    R_hips = D[:, ix["Hips"]]
    for side, (a, b) in (("Left", (0.2, 0.5)), ("Right", (0.5, 0.8))):
        h, k, f = (ix[f"{side}{n}"] for n in ("Leg", "Shin", "Foot"))
        hip = hips + R_hips @ (P[h] - P[ix["Hips"]])
        ankle = np.tile(P[f], (FRAMES, 1))
        ankle[:, 2] += STEP * smoothstep(t, a, b)
        ankle[:, 1] += LIFT * bump(t, a, b)
        a1, a2 = leg_ik(hip, ankle, P[k] - P[h], P[f] - P[k])
        D[:, h], D[:, k] = rot_x(a1), rot_x(a2)
        D[:, descendants(parents, f)] = np.eye(3)     # the foot stays flat
    return D @ B, hips


def bvh_text(soma: dict) -> str:
    """The BVH file of the clip: the public skeleton, FRAMES motion rows at FPS."""
    names = soma["public_joint_names"].tolist()
    parents = soma["public_parent_ids"]
    offsets = soma["public_local_translations"].astype(np.float64) * 100.0
    children = {j: [c for c in range(len(names)) if parents[c] == j and c != j] for j in range(len(names))}
    lines, order = ["HIERARCHY"], []

    def write(j: int, depth: int) -> None:
        pad = " " * depth
        rot = "Zrotation Yrotation Xrotation"
        lines.extend([f"{pad}{'ROOT' if depth == 0 else 'JOINT'} {names[j]}", f"{pad}{{",
                      f"{pad}  OFFSET {offsets[j, 0]:.6f} {offsets[j, 1]:.6f} {offsets[j, 2]:.6f}",
                      f"{pad}  CHANNELS 6 Xposition Yposition Zposition {rot}" if depth < 2 else
                      f"{pad}  CHANNELS 3 {rot}"])
        order.append(j)
        for c in children[j]:
            write(c, depth + 1)
        if not children[j]:
            lines.extend([f"{pad}  End Site", f"{pad}  {{", f"{pad}    OFFSET 0.000000 0.000000 0.000000",
                          f"{pad}  }}"])
        lines.append(f"{pad}}}")

    write(0, 0)
    R, hips = joint_motion(soma)
    B, _ = bind_pose(soma)
    local = R.copy()                                   # Root: the identity, so Hips keeps its world rotation
    for j, parent in enumerate(parents):
        if 0 <= parent != j:
            local[:, j] = np.swapaxes(R[:, parent], -1, -2) @ R[:, j]
        if soma["finger_mask"][j]:
            local[:, j] = B[parent].T @ B[j]
    euler = Rotation.from_matrix(local.reshape(-1, 3, 3)).as_euler("ZYX", degrees=True).reshape(FRAMES, -1, 3)
    lines += ["MOTION", f"Frames: {FRAMES}", f"Frame Time: {1.0 / FPS:.6f}"]
    hips_index = int(soma["hips_index"])
    for f in range(FRAMES):
        row = []
        for j in order:
            if j == 0:
                row += [0.0] * 6
            elif j == hips_index:
                row += list(hips[f] * 100.0) + list(euler[f, j])
            else:
                row += list(euler[f, j])
        lines.append(" ".join(f"{x:.6f}" for x in row))
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out_dir", type=Path)
    ap.add_argument("--soma-x", type=Path, help="SOMA-X assets (default: download those of the installed py-soma-x)")
    args = ap.parse_args()
    if args.soma_x is None:
        from soma.assets import get_assets_dir
        args.soma_x = get_assets_dir()
    rig = args.out_dir / "soma_rig.npz"
    np.savez_compressed(rig, **build_rig({k: np.zeros(n, np.float32) for k, n in MHR_SIZES.items()}, args.soma_x))
    robot = load_robot()
    text = bvh_text(load_rig(rig))
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "fixture.bvh"
        path.write_text(text)
        src = source_from_bvh(path, bound_rig(robot, rig))
        q, info = solve(problem_from_bvh(path, robot, rig), SqpConfig(max_iter=3))
    doc = ("bvh: the synthetic SOMA BVH clip of tools/build_fixture_clip.py (160 frames at 120 fps); targets, "
           "normal_targets, toe, heel: soma.source_from_bvh of that clip on the default robot with the rig "
           f"soma_rig.npz ({len(src.targets)} frames), float32; "
           "fixed_finger_qpos, fixed_finger_iterations: the solve of that clip on the default robot after 3 SQP "
           "iterations")
    np.savez_compressed(args.out_dir / "soma_ref.npz", bvh=np.array(text), stem=np.array("fixture"),
                        slot_ids=robot.soma["slot_ids"], targets=src.targets.astype(np.float32),
                        normal_targets=src.normal_targets.astype(np.float32), toe=src.toe.astype(np.float32),
                        heel=src.heel.astype(np.float32), fixed_finger_qpos=q,
                        fixed_finger_iterations=np.array(info["iterations"]), doc=np.array(doc))
    print(f"{args.out_dir}: {len(src.targets)} frames, fixed-finger solve {info['iterations']} iterations, "
          f"{info['reason']}")


if __name__ == "__main__":
    main()
