# roto

roto retargets human motion onto MuJoCo humanoid robots. It solves each clip as one trajectory optimization over the
robot joint positions at every frame, with one SQP over the whole clip.

| name | what it is |
|---|---|
| `roto.Robot` | one asset directory: the MJCF, its slots and its source bindings (`roto.load_robot`, `roto.ROBOTS`) |
| `roto.Source` | the target point and normal of every robot slot at every frame of one clip |
| `roto.Clip` | a source with its ground and output fields; what a reader's `load_clip` returns |
| `roto.Problem` | one clip on one robot: everything the solver reads (`roto.build_problem`, `roto.problem_from_source`) |
| `roto.SqpConfig` | the weights, margins and iteration budget |
| `roto.solve` | one SQP over the whole clip; it returns `(q, info)` |
| `roto.solve_clip` | `solve`, then the QA record and the npz of the command line |
| `roto.omni` | OmniRoto mode: the same, with scene objects ([omniroto.md](omniroto.md)) |

## Quickstart

This example needs no data: the G1 bind pose, leaning forward and back over its feet.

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

This example solves one SOMA BVH clip on the A3:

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

[quickstart.md](quickstart.md) explains each line.

## Pages

- [installation.md](installation.md): platform, pinned versions, the C++ core
- [quickstart.md](quickstart.md): the quickstart line by line
- [sources.md](sources.md): the input files of each source, and a source of your own
- [robots.md](robots.md): the robots, their files, and adding a robot
- [cli.md](cli.md): the `roto` command
- [output.md](output.md): the npz, the solver info, the summary line, the QA record
- [formulation.md](formulation.md): the cost, the hard constraints, the solver, the known limitations
- [development.md](development.md): layout, tests, lint, docs build, tools
- [gallery.md](gallery.md): the comparison gallery: the tools, their versions, the clips and the measures
- [api.rst](api.rst): the API reference
