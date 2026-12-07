# Quickstart

Run each example from the repository root with `uv run` ([installation.md](installation.md#steps)).

## A source without data

```python
import numpy as np

import roto

robot = roto.load_robot("unitree_g1")                          # Unitree G1 29-DoF
T = 30                                                         # 1 s at 30 fps
points = robot.slots["bind_world_pos"]                         # (K, 3) slot points of the bind pose, m, z up
points = points - [0.0, 0.0, points[:, 2].min()]               # stand on the floor z = 0
normals = robot.slots["bind_world_normals"]                    # (K, 3) their unit normals
lean = 0.15 * np.sin(np.linspace(0.0, 2.0 * np.pi, T))         # forward shift per m of height at each frame
targets = points + lean[:, None, None] * points[None, :, 2:] * np.array([1.0, 0.0, 0.0])
src = roto.Source(fps=30.0, targets=targets, normal_targets=np.repeat(normals[None], T, axis=0),
                  toe=np.zeros((T, 0, 3)), heel=np.zeros((T, 0, 3)))   # toe and heel feed the QA record only
q, info = roto.solve(roto.problem_from_source(src, robot))     # one SQP over the whole clip, with the floor z = 0
print(q.shape, info["iterations"], info["reason"])
```

This is `examples/synthetic_source.py`.

A slot is a point on the robot surface that tracks one point of the source. `robot.slots` holds the fields of
`retarget_slots.npz`; `bind_world_pos` and `bind_world_normals` are the slot points and normals in the bind pose. The
lean moves every target forward by up to 0.15 m per m of its height, and back.

`roto.Source` holds the target point and normal of every slot at every frame. `toe` and `heel`, the source toe and
ankle tracks, feed only the QA record of `solve_clip`. `roto.problem_from_source(src, robot)` makes a `roto.Problem`
on the floor z = 0, the default ground (`roto.ground.FLOOR`). `roto.solve` returns `q`, the (30, 36) joint
trajectory, and the solver info.

## A SOMA BVH clip

```python
import sys

import roto
from roto.datasets import soma

robot = roto.load_robot("a3_ultra_t3d0")                 # AgiBot A3 Ultra T3.0, closed fists
clip = soma.load_clip(sys.argv[1], robot)                # one SOMA BVH clip
record = roto.solve_clip(clip, robot, sys.argv[2])       # one SQP over the whole clip, QA, the npz of `roto one`
print(record["frames"], record["iterations"], record["reason"])
print(record["qa"])
```

This is `examples/quickstart.py`:

```
uv run python examples/quickstart.py CLIP.bvh OUT.npz
```

On BONES-SEED `jump_and_land_light_001__A001` (288 output frames) it prints `288 30 max_iter`.
[examples/README.md](../examples/README.md) lists one script per source and the run time of each example.

- `roto.load_robot("a3_ultra_t3d0")` reads `assets/a3_ultra_t3d0`: the MJCF, the slots (`retarget_slots.npz`) and
  the SOMA binding (`soma_targets.npz`). It takes a name of `roto.ROBOTS` or an asset directory path
  ([robots.md](robots.md)).
- `soma.load_clip(path, robot)` reads the BVH and poses the SOMA rig of `roto prepare`
  ([installation.md](installation.md#soma-rig)) at 30 fps, with the clip's durations times sqrt(s) for a robot at the
  scale s ([formulation.md](formulation.md#sources)). It returns a
  `roto.Clip`: the source targets (`clip.source`) and the floor z = 0. `parc.load_clip` has the same call
  ([sources.md](sources.md)).
- `roto.solve_clip(clip, robot, out)` runs the warm start and the SQP with the default `roto.SqpConfig`, computes the
  QA record and writes the npz `out`, as `roto one` does. It returns the clip's summary record
  ([output.md](output.md#in-python)).

To solve without writing a file, call the two steps of `solve_clip`:

```python
problem = roto.build_problem(clip, robot)                # the clip on the robot: everything the solver reads
q, info = roto.solve(problem)                            # q: (T, nq) float64 MuJoCo qpos; info: the solver info
```

`roto.solve(problem, roto.SqpConfig(max_iter=10))` sets another iteration budget.

The command line does the same:

```
uv run roto one CLIP.bvh OUT.npz                      # on the A3
uv run roto one CLIP.bvh OUT.npz --robot unitree_g1   # on the G1
```
