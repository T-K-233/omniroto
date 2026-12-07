#!/usr/bin/env python3
"""Bake the robot T-pose slot normals into soma_targets.npz.

    bake_soma_normals.py ASSET_DIR

ASSET_DIR holds retarget_slots.npz, soma_targets.npz and the MJCF of model_file. nR of a slot
(``robot_tpose_normals``) is its robot normal at the bind pose, in the center_body frame with SOMA axes:
(x, y, z)_soma = (y, z, x)_center.
"""
import argparse
import sys
from pathlib import Path

import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_retarget_slots import bind_fk  # noqa: E402

CENTER_TO_SOMA = [1, 2, 0]


def robot_tpose_normals(model: mujoco.MjModel, slots: dict) -> np.ndarray:
    """(K, 3) slot normals at the bind pose in the frame of slots["center_body"], SOMA axes."""
    data, _, world = bind_fk(model, slots)
    n = world @ data.xmat[model.body(str(slots["center_body"])).id].reshape(3, 3)
    return (n / np.linalg.norm(n, axis=1, keepdims=True))[:, CENTER_TO_SOMA]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("asset_dir", type=Path)
    args = ap.parse_args()
    slots = dict(np.load(args.asset_dir / "retarget_slots.npz"))
    model_path = args.asset_dir / str(slots["model_file"])
    nR = robot_tpose_normals(mujoco.MjModel.from_xml_path(str(model_path)), slots)
    path = args.asset_dir / "soma_targets.npz"
    z = dict(np.load(path))
    if not np.array_equal(z["slot_ids"], slots["slot_ids"]):
        raise SystemExit("slot_ids of soma_targets.npz and retarget_slots.npz differ")
    z["robot_tpose_normals"] = nR
    np.savez_compressed(path, **z)
    print(f"{path}: nR of {len(nR)} slots on {model_path.name}")


if __name__ == "__main__":
    main()
