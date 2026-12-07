#!/usr/bin/env python3
"""Make each hand of a retarget model with hand hulls one sphere: the hand collider of the simulator that trains on
the retargeted clips.

    build_hand_sphere.py ASSET_DIR LEFT RIGHT X Y Z R

ASSET_DIR holds a model whose hand bodies LEFT and RIGHT carry hulls (meshes ``left_hand``, ``right_hand``,
tools/build_hand_hull.py); the MJCF and retarget_slots.npz are rewritten, soma_targets.npz when the slots exist. Each
hull mesh takes the vertices of an icosphere (ICO_LEVEL subdivisions) of radius R (m) centred at (X, Y, Z) (m) in the
hand body frame, the left hand as given and the right hand mirrored in y, so the robot touches the terrain where the
simulated robot does. The icosphere is the visual surface of the hand (build_colliders.py builds its collider from
it). build_hand_hull.py then rebuilds the floor samples and, where slots exist, moves the hand slots onto it and
bakes the T-pose normals. unitree_g1 uses the hand collider of the G1 in an unpublished fork of mjlab that trains on
the retargeted clips: a sphere of 0.04 m at (0.05, 0, 0) on each wrist_yaw link.
"""
import argparse
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_hand_hull import HULLS, fmt  # noqa: E402
from build_retarget_slots import read_mjcf  # noqa: E402

ICO_LEVEL = 3   # subdivisions of the icosahedron: 642 vertices, the faces within 0.01 mm of a 40 mm sphere


def icosphere(level: int) -> np.ndarray:
    """Unit vectors (n, 3) of the vertices of an icosahedron subdivided ``level`` times."""
    t = (1.0 + 5.0 ** 0.5) / 2.0
    v = [(-1, t, 0), (1, t, 0), (-1, -t, 0), (1, -t, 0), (0, -1, t), (0, 1, t), (0, -1, -t), (0, 1, -t), (t, 0, -1),
         (t, 0, 1), (-t, 0, -1), (-t, 0, 1)]
    v = [np.array(p, float) / np.linalg.norm(p) for p in v]
    f = [(0, 11, 5), (0, 5, 1), (0, 1, 7), (0, 7, 10), (0, 10, 11), (1, 5, 9), (5, 11, 4), (11, 10, 2), (10, 7, 6),
         (7, 1, 8), (3, 9, 4), (3, 4, 2), (3, 2, 6), (3, 6, 8), (3, 8, 9), (4, 9, 5), (2, 4, 11), (6, 2, 10), (8, 6, 7),
         (9, 8, 1)]
    for _ in range(level):
        mid, out = {}, []

        def m(a, b):
            if (a, b) not in mid:
                p = v[a] + v[b]
                v.append(p / np.linalg.norm(p))
                mid[(a, b)] = mid[(b, a)] = len(v) - 1
            return mid[(a, b)]

        for a, b, c in f:
            ab, bc, ca = m(a, b), m(b, c), m(c, a)
            out += [(a, ab, ca), (b, bc, ab), (c, ca, bc), (ab, bc, ca)]
        f = out
    return np.array(v)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("asset_dir", type=Path)
    ap.add_argument("hand_bodies", nargs=2, metavar=("LEFT", "RIGHT"), help="the left and right hand bodies")
    ap.add_argument("centre", type=float, nargs=3, metavar="X", help="sphere centre in the left hand body frame, m")
    ap.add_argument("radius", type=float, metavar="R", help="sphere radius, m")
    args = ap.parse_args()
    d = args.asset_dir
    slots = dict(np.load(d / "retarget_slots.npz"))
    xml = d / str(slots["model_file"])
    model = mujoco.MjModel.from_xml_path(str(xml))
    head, root = read_mjcf(xml)
    meshes = {el.get("name"): el for el in root.find("asset").iter("mesh")}
    for k, (name, hname) in enumerate(zip(args.hand_bodies, HULLS)):
        model.body(name)   # raises KeyError for a body the model does not have
        if mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_MESH, hname) < 0:
            raise SystemExit(f"{xml}: no hand hull {hname}; run build_hand_hull.py first")
        c = np.array(args.centre) * ([1.0, -1.0, 1.0] if k == 1 else 1.0)   # the right hand: mirrored in y
        meshes[hname].set("vertex", fmt(c + args.radius * icosphere(ICO_LEVEL)))   # the hand body frame
        print(f"{name}: sphere centre {np.round(1000 * c, 2)} mm, radius {1000 * args.radius:.2f} mm")
    xml.write_text(head + ET.tostring(root, encoding="unicode") + "\n")
    subprocess.run([sys.executable, str(Path(__file__).with_name("build_hand_hull.py")), str(d), *args.hand_bodies],
                   check=True)


if __name__ == "__main__":
    main()
