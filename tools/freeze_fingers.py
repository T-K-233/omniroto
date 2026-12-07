#!/usr/bin/env python3
"""Pose the frozen fingers of a fixed-finger retarget model at given joint angles, in place: the input of
build_hand_hull.py.

    freeze_fingers.py MJCF UPSTREAM_MJCF ANGLES_JSON

MJCF is a fixed-finger retarget model with hand hulls (build_hand_hull.HULLS, build_hand_hull.py): its finger links
are bodies without joints or geoms. UPSTREAM_MJCF is the MJCF it derives from, with the finger joints and hand meshes.
ANGLES_JSON maps every finger joint of the upstream hands to its angle (rad), driven joints at their coupled values.
The script rewrites MJCF with, under each hand body:
- every finger body at its upstream frame turned about its joint axis by its angle (each finger joint lies at its body
  origin);
- the geoms of the upstream hand body other than its visual link mesh (the palm mesh and the collision geoms, which
  build_hand_hull.py replaces by the hull) and the visual mesh geoms of every upstream finger body;
- no hull geom and no hull mesh asset.
The mesh assets of MJCF are the meshes of the robot: an upstream geom of a mesh that MJCF does not declare (a camera
on the hand, for example) is not part of it and is not copied.
build_hand_hull.py then makes the hand hulls of this pose. The header comment of MJCF is kept.
"""
import argparse
import copy
import json
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_hand_hull import HULLS, fmt, is_visual  # noqa: E402
from build_retarget_slots import read_mjcf  # noqa: E402


def vec(el: ET.Element, key: str, default: str) -> np.ndarray:
    return np.array(el.get(key, default).split(), float)


def hull_bodies(root: ET.Element) -> dict[str, ET.Element]:
    """{hull name: body element} of the bodies that carry a geom of a hull mesh (HULLS)."""
    out = {}
    for b in root.iter("body"):
        for g in b.findall("geom"):
            if g.get("mesh") in HULLS:
                out[g.get("mesh")] = b
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mjcf", type=Path)
    ap.add_argument("upstream_mjcf", type=Path)
    ap.add_argument("angles", type=Path)
    args = ap.parse_args()
    head, root = read_mjcf(args.mjcf)
    up_bodies = {b.get("name"): b for b in ET.parse(args.upstream_mjcf).getroot().iter("body")}
    angles = json.loads(args.angles.read_text())
    asset = root.find("asset")
    mesh_assets = {m.get("name"): m for m in asset.findall("mesh")}
    used = set()
    for hull, hand in hull_bodies(root).items():
        for g in list(hand.findall("geom")):
            if g.get("mesh") == hull:
                hand.remove(g)
        asset.remove(mesh_assets[hull])
        for body in hand.iter("body"):
            up = up_bodies[body.get("name")]
            if body is not hand:
                q = vec(up, "quat", "1 0 0 0")
                for j in up.findall("joint"):
                    if np.any(vec(j, "pos", "0 0 0")) or j.get("name") not in angles:
                        raise SystemExit(f"{j.get('name')}: off its body origin or without an angle")
                    r = np.zeros(4)
                    mujoco.mju_axisAngle2Quat(r, vec(j, "axis", "0 0 1"), angles[j.get("name")])
                    mujoco.mju_mulQuat(q, q.copy(), r)
                    used.add(j.get("name"))
                body.set("quat", fmt(q))
            at = 1 if body.find("inertial") is not None else 0
            for g in up.findall("geom"):
                if g.get("mesh") is not None and g.get("mesh") not in mesh_assets:
                    continue
                if (is_visual(g) and g.get("mesh") and g.get("mesh") != body.get("name")) or (
                        body is hand and not is_visual(g)):
                    body.insert(at, copy.deepcopy(g))
                    at += 1
    if set(angles) - used:
        raise SystemExit(f"{args.angles}: angles of no finger joint: {sorted(set(angles) - used)}")
    ET.indent(root, space="  ")
    args.mjcf.write_text(head + ET.tostring(root, encoding="unicode") + "\n")
    print(f"{args.mjcf}: {len(used)} finger joints frozen at the angles of {args.angles}")


if __name__ == "__main__":
    main()
