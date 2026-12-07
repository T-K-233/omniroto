"""Retarget one BONES-SEED SOMA BVH clip onto the AgiBot A3; write the npz of roto one.

    uv run python examples/soma_bvh_a3.py CLIP.bvh OUT.npz [--robot NAME]

NAME is a robot of roto.ROBOTS; unitree_g1 solves the clip on the Unitree G1.
"""
import argparse
import json

import roto
from roto.datasets import soma

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("bvh", help="SOMA BVH file of the clip (120 fps)")
ap.add_argument("out", help="output npz file")
ap.add_argument("--robot", default="a3_ultra_t3d0", choices=roto.ROBOTS, help="robot (default: %(default)s)")
args = ap.parse_args()

robot = roto.load_robot(args.robot)
clip = soma.load_clip(args.bvh, robot)            # the floor z = 0
record = roto.solve_clip(clip, robot, args.out)   # solve, QA record, npz
print(json.dumps(record))
