"""Print the main fields of the npz of one solved clip: trajectory, joints, solver stop, hard violations and QA.

    uv run python examples/inspect_output.py OUT.npz

docs/output.md lists every field. The npz loads without pickle and without roto.
"""
import argparse
import json

import numpy as np

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("npz", help="output npz of roto one or parc, or of roto.solve_clip")
args = ap.parse_args()

z = np.load(args.npz)
info = json.loads(str(z["info"]))
print(f"stem {z['stem']}: qpos {z['qpos'].shape} {z['qpos'].dtype} at {float(z['fps'])} fps")
print("joints:", ", ".join(z["joint_names"]))
print(f"solver: {info['iterations']} iterations, stop {info['reason']}")
print("max violations:", info["max_violations"])
print("QA:", json.dumps(info["qa"], indent=1))
print("other fields:", ", ".join(k for k in z.files if k not in ("qpos", "fps", "stem", "joint_names", "info")))
