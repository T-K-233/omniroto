import sys

import roto
from roto.datasets import soma

robot = roto.load_robot("a3_ultra_t3d0")                 # AgiBot A3 Ultra T3.0, closed fists
clip = soma.load_clip(sys.argv[1], robot)                # one SOMA BVH clip
record = roto.solve_clip(clip, robot, sys.argv[2])       # one SQP over the whole clip, QA, the npz of `roto one`
print(record["frames"], record["iterations"], record["reason"])
print(record["qa"])
