"""Replay the npz of one solved clip in the MuJoCo viewer, on its floor or its PARC terrain.

    uv run python examples/view_output.py OUT.npz [--robot NAME]

The robot is NAME, else the one of roto.ROBOTS whose MJCF md5 the npz records (info versions). The viewer needs a
display and glfw, from the viewer group:

    uv sync --group viewer
"""
import argparse
import hashlib
import json
import time
from pathlib import Path

import mujoco
import numpy as np

import roto

GROUND = [0.75, 0.75, 0.7, 1.0]   # rgba


def output_robot(info: dict) -> str:
    """The name of roto.ROBOTS whose MJCF has the md5 that the output info records."""
    assets = info["versions"]["assets"]
    for name in roto.ROBOTS:
        mjcf = Path(roto.load_robot(name).model_path)
        if assets.get(mjcf.name) == hashlib.md5(mjcf.read_bytes()).hexdigest():
            return name
    raise SystemExit("no robot of roto.ROBOTS has the MJCF of this output: pass --robot")


def scene(z: dict, robot: roto.Robot) -> mujoco.MjModel:
    """The robot model with a light and the ground of the output: its terrain boxes, else the floor plane z = 0."""
    spec = mujoco.MjSpec.from_file(robot.model_path)
    world = spec.worldbody
    world.add_light(type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL, pos=[0, 0, 5], dir=[0.3, 0.3, -1], castshadow=False)
    if "terrain_boxes" in z:
        for i, box in enumerate(z["terrain_boxes"]):
            spec.add_mesh(name=f"terrain{i}", uservert=box.ravel())
            world.add_geom(type=mujoco.mjtGeom.mjGEOM_MESH, meshname=f"terrain{i}", rgba=GROUND, contype=0,
                           conaffinity=0)
    else:
        world.add_geom(type=mujoco.mjtGeom.mjGEOM_PLANE, size=[0, 0, 0.05], rgba=GROUND, contype=0, conaffinity=0)
    return spec.compile()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("npz", help="output npz of roto one or parc, or of roto.solve_clip")
    ap.add_argument("--robot", choices=roto.ROBOTS, help="robot (default: the robot of the output's MJCF md5)")
    args = ap.parse_args()
    import mujoco.viewer  # needs glfw (the viewer group); imported after the arguments, so --help works without it

    z = dict(np.load(args.npz))
    robot = roto.load_robot(args.robot or output_robot(json.loads(str(z["info"]))))
    model = scene(z, robot)
    if [model.joint(j).name for j in range(model.njnt)] != z["joint_names"].tolist():
        raise SystemExit(f"the joints of {args.npz} are not those of {robot.model_path}")
    data, dt = mujoco.MjData(model), 1.0 / float(z["fps"])
    with mujoco.viewer.launch_passive(model, data) as viewer:
        while viewer.is_running():
            for t in range(len(z["qpos"])):
                start = time.perf_counter()
                with viewer.lock():
                    data.qpos[:] = z["qpos"][t]
                    mujoco.mj_forward(model, data)
                viewer.sync()
                time.sleep(max(0.0, dt - (time.perf_counter() - start)))
                if not viewer.is_running():
                    break


if __name__ == "__main__":
    main()
