# Robots

A robot is one asset directory under `assets/`. `roto.load_robot(robot)` reads it and returns a `roto.Robot`. `robot`,
like the option `--robot`, is a name of `roto.ROBOTS` or an asset directory path. Only a str is a name:
`Path("unitree_g1")` and `"./unitree_g1"` are paths.

| name | robot | qpos | default of |
|---|---|---|---|
| `a3_ultra_t3d0` | AgiBot A3 Ultra T3.0, fingers frozen in a closed fist | 38 (31 hinges) | `one`, `run`, `parc`, `run_parc` |
| `unitree_g1` | Unitree G1 29-DoF of mjlab, sphere hands | 36 (29 hinges) | |

qpos is the root position, the root quaternion (w, x, y, z), then the hinges in model order.

## Files of a robot directory

| file | content |
|---|---|
| the MJCF (`model_file` of `retarget_slots.npz`) | the model the solver loads: a free root joint, the hinges with their joint ranges and velocity limits (source in the asset README) |
| `retarget_slots.npz` | the robot side: the slots (body, point, normal, weights), the bind pose, the floor samples, the foot bodies and the body of the T-pose normal frame |
| `soma_targets.npz` | the SOMA binding: the slot faces of the SOMA mesh and their barycentric weights, the robot T-pose normals and the robot height; the SOMA rig comes from `roto prepare` |
| `parc_targets.npz` | the PARC binding: the slots bound to the bodies of PARC's character and the scale |
| `fist_fingers.json` | a robot with frozen fingers: the finger joint angles of the closed fist |
| `urdf/` | a robot whose limits are written from a URDF: that URDF |
| `LICENSE`, `licenses/` | the license of the upstream robot description |

Every robot's joint limits are read from its MJCF: each hinge's `range` and its `<custom>` numeric
`velocity_limit/<joint>` (rad/s). The asset README states their source. A directory that ships the URDF the limits
were written from (`urdf/*.urdf`) is tested against it. `retarget_slots.npz` and `soma_targets.npz` describe each
field in the file as `doc__<field>`. The output info of a
clip holds the md5 of the MJCF and of the npz files its reader reads. The README of each asset directory gives its
model and its rebuild: [a3_ultra_t3d0](../assets/a3_ultra_t3d0/README.md),
[unitree_g1](../assets/unitree_g1/README.md).

## Collision geometry

`tools/build_colliders.py` builds the collision geoms of every robot from its visual meshes by one rule (exact form in
its docstring):

- Each body with visual meshes gets one collider, the convex hull of all its visual meshes in the body frame.
- A body that is not an end link is dropped when its visual surface lies within 3 mm of the colliders of its
  neighbours over a grid of 5 values across the range of each joint between them. Its collider collides with no geom,
  so it is in no self-collision pair.

The self-collision pairs (`collision.tree_pairs`) are the body pairs at least three joints apart. A pair of at most
three joints that those joints keep within 1 mm on more than half of their grid is left out; the shipped robots have
none (the G1 pelvis and torso are within 1 mm on 4 % of their grid). The floor samples and the ground metrics of the QA
read the visual meshes; its self-collision metrics read the colliders.

| robot | colliders | hull vertices | dropped bodies | self-collision pairs |
|---|---|---|---|---|
| `a3_ultra_t3d0` | 32 | 147 to 1829 | waist roll, ankle pitch | 352 |
| `unitree_g1` | 30 | 130 to 3658 | waist roll, ankle pitch | 303 |

`tools/build_colliders.py <MJCF>` rewrites the MJCF in place. It is the last tool of an asset build that writes the
MJCF; on the shipped MJCFs under MuJoCo 4.0.1 it reproduces the shipped geoms.

## Provenance

[THIRD_PARTY_NOTICES.md](../THIRD_PARTY_NOTICES.md) gives the source and license of each robot description. The
humanoid slots come from the correspondence method of [UMR](https://github.com/hanyang9/UMR), which
`tools/bind_robot.py` ports: a network trained on surface points of the human T-pose and of the robot bind pose pairs
each skin point with a robot point, and UMR's body-segment table picks the slots and their weights. The humanoid bind
poses come from UMR. The shipped SOMA binding is the output of that port on the T-pose of the SOMA rig of
`roto prepare` (py-soma-x on the SOMA-X assets, at the uniform shape of BONES-SEED); the G1 model comes from mjlab.
The training seed of that binding is 4 for both robots: of the seeds 0 to 4, the best-scoring draw that passes the
test suite. Each draw retargets 1000 BONES-SEED clips per robot; its score is the sum of the z-scored means of two
errors of the retargeted clips, the bone-direction error and the debiased world keypoint error against the source. A
draw scores only with no penetration, self-collision, tendon, joint-limit or branch-flip violation and at most 52 (A3)
or 3 (G1) clips stopped at `max_iter`. On the A3, seed 2 scores best but fails
`test_two_warm_starts_in_one_basin_give_one_solution` (`tests/test_solver.py`), so the A3 takes seed 4, the next by
score. The rule was written down before the scores of seeds 1 to 4, except the test suite: that condition was added
after seed 2 scored best. The caps are 1.25 times, rounded down, the `max_iter` stops of an earlier binding on the same
clips (A3 42, G1 3).

The model files and floor samples are builds under MuJoCo 4.0.1, the outputs of `tools/bind_robot.py` under MuJoCo
3.3.7. Another MuJoCo version can give other convex hulls and floor samples.

## Adding a robot

The tools build the files of an asset directory from the robot's MJCF and limits; `--help` prints the arguments of
each. The model has a free root joint, hinges only and no equality constraints.

1. `tools/write_urdf_limits.py` writes the joint ranges and velocity limits of a URDF into the MJCF. A model whose
   limits have another source holds the same `<custom>` block of `velocity_limit/<joint>` numerics.
2. A humanoid: `tools/build_retarget_slots.py` writes `retarget_slots.npz` from the model and its arguments: the bind
   pose, the foot and centre bodies and the floor samples. `tools/build_hand_hull.py` gives each hand body named on
   its command line one convex hull, and `tools/build_hand_sphere.py` then makes that hull a sphere.
   `tools/freeze_fingers.py` poses the frozen fingers of a model with hand hulls; the A3 rebuild runs it first. The
   hand tools leave the mesh assets of the meshes they replace in the MJCF.
3. `tools/build_colliders.py`, the last tool that writes the MJCF.
4. A humanoid: `tools/bind_robot.py` binds the slots of the final model to the SOMA skin, and to PARC's character
   (`parc_targets.npz`). It reads the visual meshes, so it runs after the colliders. Its SOMA call binds to the
   T-pose of a SOMA rig of `roto prepare` and writes `soma_targets.npz`: the binding and the axis change
   `soma_to_retarget`.

`tools/bind_robot.py` does not import roto and runs in an environment of its own: Python 3.12 with the versions of
`tools/bind_requirements.txt` (torch 2.4.1, MuJoCo 3.3.7, trimesh with Embree), the versions that wrote the shipped
bindings. `uv run` makes that environment apart from the roto environment and runs the tool in it:

```
uv run --no-project --python 3.12 --with-requirements tools/bind_requirements.txt \
    python tools/bind_robot.py ASSET_DIR RIG.npz
```
