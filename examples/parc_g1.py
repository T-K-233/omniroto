"""Retarget one PARC clip onto the Unitree G1 on the clip's block terrain; write the npz of
``roto parc --robot unitree_g1``.

    uv run python examples/parc_g1.py CLIP.pkl OUT.npz [--robot NAME]

CLIP.pkl is a clip file of PARC's dec_release directory. NAME is a robot with a PARC binding (parc_targets.npz):
unitree_g1 or a3_ultra_t3d0.
"""
import argparse
import json

import roto
from roto.datasets import parc

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("clip", help="PARC clip file: an original of the release or a file with terrain")
ap.add_argument("out", help="output npz file")
ap.add_argument("--robot", default="unitree_g1", choices=("unitree_g1", "a3_ultra_t3d0"),
                help="robot (default: %(default)s)")
args = ap.parse_args()

robot = roto.load_robot(args.robot)
clip = parc.load_clip(args.clip, robot)           # the terrain is the ground of the clip
record = roto.solve_clip(clip, robot, args.out)   # solve, QA record, npz with the terrain fields
print(json.dumps(record))
