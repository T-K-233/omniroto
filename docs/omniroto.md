# OmniRoto mode

OmniRoto is roto with scene objects. `roto.omni` adds terms to roto's whole-clip problem
([formulation.md](formulation.md#objects-and-the-interaction-mesh)):

- non-penetration: every robot collider keeps `obj_margin` from every object;
- the object contact rule: tangential rows in the frame of the object, and gap rows along its normal that bring a hand
  or foot onto an object it touches in the source;
- the interaction mesh of OmniRetarget: the Laplacian energy over the slots, object samples and floor points;
- ground gap rows, which hold a stance foot at its source height, and an optional hard stance.

roto mode (`roto`, `roto.retarget`) never imports `roto.omni`. Both modes run on the same engine
(`roto._core.Engine`); roto mode passes it no object terms.

```
roto.omni         OmniRoto mode; imports roto.retarget and the core
  config.py       OmniConfig: SqpConfig plus the object, mesh and ground gap settings; the defaults are OmniRoto
  objects.py      SceneObject (a convex hull with a pose per frame), the object contact and gap rows
  mesh.py         InteractionMesh: the Laplacian of the source mesh at every frame
  problem.py      ObjectProblem and ObjectClip: a Problem and a Clip with objects
  solver.py       OmniSolver (roto's Solver with its scene hooks filled), solve, solve_clip
  body19.py       the reader of 19-body clips with objects
  measure.py      the object measures: hand gap, penetration, slip, tracking
  cli.py          the roto-omni command
```

## Python

This example needs no data: the G1 leans forward and back with its right hand on a box that leans with it.

```python
import numpy as np

import roto
from roto import omni

robot = roto.load_robot("unitree_g1")                          # Unitree G1 29-DoF
T = 30                                                         # 1 s at 30 fps
points = robot.slots["bind_world_pos"]                         # (K, 3) slot points of the bind pose (arms out), m
points = points - [0.0, 0.0, points[:, 2].min()]               # stand on the floor z = 0
normals = robot.slots["bind_world_normals"]                    # (K, 3) their unit normals
lean = 0.15 * np.sin(np.linspace(0.0, 2.0 * np.pi, T))         # forward shift per m of height at each frame
targets = points + lean[:, None, None] * points[None, :, 2:] * np.array([1.0, 0.0, 0.0])
src = roto.Source(fps=30.0, targets=targets, normal_targets=np.repeat(normals[None], T, axis=0),
                  toe=np.zeros((T, 0, 3)), heel=np.zeros((T, 0, 3)))
hand = points[robot.slots["body_names"] == "right_wrist_yaw_link"]   # the right hand slots
top = hand[:, 2].min()                                         # the box top touches the lowest of them
corners = np.array([[x, y, z] for x in (-0.1, 0.1) for y in (-0.1, 0.1) for z in (-0.3, 0.0)])
pos = np.column_stack([hand[:, 0].mean() + lean * top, np.full(T, hand[:, 1].mean()), np.full(T, top)])
box = omni.SceneObject("box", corners, pos, np.tile([1.0, 0.0, 0.0, 0.0], (T, 1)))   # leans with the hand
q, info = omni.solve(omni.problem_from_source(src, robot, objects=(box,)))   # OmniRoto: omni.OmniConfig()
print(q.shape, info["iterations"], info["reason"], info["n_gap_rows"])
```

`uv run python examples/synthetic_object.py` prints `(30, 36)`, the SQP iterations, the stop reason and the number
of gap rows. `omni.solve_clip` solves an `ObjectClip` and writes the npz of roto, as `roto.solve_clip` does.

## Command line

```
roto-omni run body19 CLIP.npz OUT --meshes MESHES.json:KEY [--start S] [--end S] [--kinds A,B] [--variant V]
              [--set NAME=VALUE] [--name DIR] [--robot ROBOT] [--rig RIG] [--fps F]
roto-omni run soma CLIP.bvh OUT [--variant V] [--set NAME=VALUE] [--name DIR] [--robot ROBOT] [--rig RIG] [--fps F]
roto-omni measure CLIP.npz QPOS OUT.json --meshes MESHES.json:KEY [--start S] [--end S] [--kinds A,B] [--fps F]
roto-omni export CLIP.npz OUT.npz --meshes MESHES.json:KEY [--start S] [--end S] [--kinds A,B] [--fps F]
```

| command | does |
|---|---|
| `run` | solves one clip, writes `OUT/VARIANT/STEM.npz` and its record `STEM.json`, and prints a summary line |
| `measure` | writes the same record for the qpos of another retargeter (an npz with `qpos`, or a folder of `STEM.npz`) |
| `export` | writes the clip as roto scales it: the 19 body poses, the skin points and the objects, for other retargeters |

`--start` and `--end` cut a window in seconds. `--meshes FILE.json:KEY` maps each object type to an OBJ file;
`--kinds` keeps only some types. `--set` overrides one setting of the variant. `--fps` sets the output frame rate
(default 30). `measure` takes the rate of the qpos. The default robot is `unitree_g1`.

| variant | settings |
|---|---|
| `combined` (default) | OmniRoto: `OmniConfig()` |
| `base` | roto: `SqpConfig()`, with the objects left out of the problem (they are still measured) |
| `coll` | non-penetration only |
| `contact` | non-penetration and the object contact rule |
| `mesh` | non-penetration and the interaction mesh |
| `both` | non-penetration, the object contact rule and the interaction mesh |
| `combined_hard` | `combined` with `stance="hard"` |
| `base_hard` | no object, no mesh, `stance="hard"` |
| `omni` | the weights of OmniRetarget: the interaction mesh, light point tracking, hard stance |

The record adds to the summary record of roto the tracking error (`track_mm_mean`, `track_mm_p95`) and the object
measures. At the frames where a source body is within `obj_contact_full` of an object: the gap of its colliders
(`obj_gap_mm_med`, `obj_gap_mm_p95`; `end_*` for the hands and feet), and the share of gaps under 1 cm (`obj_kept`,
`end_kept`). It also records the deepest penetration of an object (`obj_pen_max_mm`) and the slip of the contact
slots relative to the object (`obj_slip_cms_med`).

## 19-body clips

`roto.omni.body19.load_clip` reads an npz of 19 body poses with objects:

| field | content |
|---|---|
| `fps` | frame rate |
| `bodies` | the 19 body names, `body19.BODIES` in order |
| `pos`, `quat` | (T, 19, 3) body positions, m, z up, and (T, 19, 4) orientations, w x y z |
| `rest` | (19, 3) body positions of the rest pose, m |
| `obj_names`, `obj_types` | (N,) the objects and their types; optional |
| `obj_pos`, `obj_quat` | (N, T, 3) and (N, T, 4) object poses |
| `obj_scale` | (N, T) object scale; optional, constant over the window |
| `obj_valid` | (N, T) tracked frames; optional, an object with an untracked frame in the window is left out |

The reader skins the SOMA rig on the 19 bodies, scales the human and its objects to the robot (by leg length), times
them by roto's time rule and puts the source floor at z = 0. An object is the convex hull of the vertices of its
OBJ file. The output npz adds the objects in the robot frame (`obj_names`, `obj_pos`, `obj_quat`, `obj_vertices_i`,
`obj_faces_i`), and its info adds `n_objects`, `n_gap_rows` and the reader fields (`input`, `scale`, `window`,
`objects`, `source_floor`).

The datasets are not included; they come from their providers.
