# OmniRoto

[![OmniRoto, roto and OmniRetarget on the same clips with an object, on the G1](docs/_static/omniroto_gallery.webp)](docs/gallery.md#omniroto-on-clips-with-an-object)

OmniRoto is roto with scene objects: an object contact rule and the interaction mesh of OmniRetarget as terms of roto's
whole-clip problem ([docs/formulation.md](docs/formulation.md#objects-and-the-interaction-mesh)). The animation sets it
beside roto 0.1.0 and OmniRetarget on four clips ([docs/gallery.md](docs/gallery.md#omniroto-on-clips-with-an-object));
roto's own gallery of clips without objects is on that page too.

The package has two modes on one solver engine:

| mode | for | package | settings | command |
|---|---|---|---|---|
| roto | clips on the floor or a PARC terrain | `roto` | `roto.SqpConfig` | `roto` |
| OmniRoto | clips with scene objects | `roto.omni` | `roto.omni.OmniConfig` | `roto-omni` |

`roto.omni` extends roto's problem, solver and settings by subclassing them, and roto mode never imports it
([docs/omniroto.md](docs/omniroto.md)).

roto retargets human motion onto MuJoCo humanoid robots. It solves each clip as one trajectory optimization over the
robot joint positions at every frame, with one sequential quadratic programming (SQP) solve over the whole clip.
Joint ranges, the ranges of the MJCF's limited fixed tendons, joint velocity limits and the ground (the floor, or a PARC
terrain) are hard constraints that every SQP iterate holds. The outputs are training data for robot motion-tracking policies.

## Robots and sources

| robot | model | SOMA BVH | PARC |
|---|---|---|---|
| `a3_ultra_t3d0` | AgiBot A3 Ultra T3.0, fingers in a closed fist | default | default |
| `unitree_g1` | Unitree G1 29-DoF of mjlab, sphere hands | yes | yes |

A source needs its binding in the robot's asset directory: `soma_targets.npz` for SOMA BVH, `parc_targets.npz` for
PARC ([docs/robots.md](docs/robots.md)). SOMA BVH also needs the SOMA rig of BONES-SEED, which `roto prepare` builds
from your own BONES-SEED download ([Install](#install)).

## Install

Linux x86_64 with AVX2 and FMA, [uv](https://docs.astral.sh/uv/) and a C++ toolchain (gcc, g++, make):

```
git clone https://github.com/T-K-233/omniroto && cd omniroto
uv sync              # Python 3.14 environment; builds roto's C++ core
uv run roto --help
```

SOMA BVH clips need the SOMA rig, which `roto prepare` builds once from your own BONES-SEED download into
`~/.cache/roto/soma_rig.npz`. Its group `prepare` (torch with its CUDA libraries, warp-lang and py-soma-x) adds about
6 GB:

```
uv sync --group prepare
uv run roto prepare --bones-seed BONES_SEED_DIR
```

roto runs from its source checkout, which holds the robot assets. [docs/installation.md](docs/installation.md) gives
the pinned versions, the SOMA rig and the C++ core.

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

`uv run python examples/synthetic_source.py` runs it in under 1 s and prints `(30, 36)`, the SQP iterations and the
stop reason `stationary`.

This example solves one BONES-SEED SOMA BVH clip on the A3 and writes its npz:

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

Run it as `uv run python examples/quickstart.py CLIP.bvh OUT.npz`. [docs/quickstart.md](docs/quickstart.md) explains
each line; [examples/](examples/README.md) holds one script per source.

OmniRoto mode solves a clip with objects: `omni.solve(omni.problem_from_source(src, robot, objects=(box,)))`, with
`box` an `omni.SceneObject`, a convex hull with a pose at every frame. `uv run python examples/synthetic_object.py`
runs the leaning G1 with its right hand on a box, with no data ([docs/omniroto.md](docs/omniroto.md#python)).

## Inputs

| source | commands | input |
|---|---|---|
| SOMA BVH (BONES-SEED) | `one`, `run` | a BVH clip at 120 fps of the release tree `soma_uniform/bvh/` |
| PARC | `parc`, `run_parc` | a PARC clip file (pkl) at 30 fps; `run_parc`: the release directory |

[docs/sources.md](docs/sources.md) gives the files and fields of each input. The datasets come from their providers
([THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md#data-not-included)).

## Command line

```
uv run roto prepare --bones-seed BONES_SEED_DIR
uv run roto one CLIP.bvh OUT.npz
uv run roto run --stems STEMS.txt --bvh-root BVH_ROOT --out OUT --workers N
uv run roto parc CLIP.pkl OUT.npz
uv run roto run_parc --release RELEASE --out OUT --workers N
uv run roto-omni run body19 CLIP.npz OUT --meshes MESHES.json:KEY
```

`prepare` builds the SOMA rig once. `--robot` takes a robot name or an asset directory path. `run` and `run_parc`
solve each clip in its own process. `roto-omni run` solves one 19-body clip with its objects
([docs/omniroto.md](docs/omniroto.md#command-line)).
[docs/cli.md](docs/cli.md) gives every option.

## Output

Each solved clip is one npz:

| field | content |
|---|---|
| `qpos` | float32 (T, nq): root position, root quaternion (w, x, y, z), the hinges in model order |
| `fps` | the output frame rate: 30.0, or the value of `--fps` |
| `joint_names` | the model joints, the free root joint first |
| `stem` | the clip name |
| `info` | JSON: the solver info, the QA record `qa`, and `versions` (git commit, md5 of the robot asset files and the SOMA rig) |

A robot at the scale s (its length over the human's) plays the clip with its durations times sqrt(s), so it falls at g
in flight. A PARC clip adds its terrain. `run` and `run_parc` append one line per clip to `OUT/summary.jsonl`.
[docs/output.md](docs/output.md) gives every field.

## Documentation

- [docs/installation.md](docs/installation.md): platform, pinned versions, the C++ core
- [docs/quickstart.md](docs/quickstart.md): the quickstart line by line
- [docs/sources.md](docs/sources.md): the input files of each source, and a source of your own
- [docs/robots.md](docs/robots.md): the robots, their files, and adding a robot
- [docs/cli.md](docs/cli.md): the `roto` command
- [docs/omniroto.md](docs/omniroto.md): OmniRoto mode: clips with objects, `roto.omni` and `roto-omni`
- [docs/output.md](docs/output.md): the npz, the solver info, the summary line, the QA record
- [docs/formulation.md](docs/formulation.md): the cost, the hard constraints, the solver, the known limitations
- [docs/development.md](docs/development.md): layout, tests, lint, docs build, tools
- [docs/gallery.md](docs/gallery.md): the comparison gallery: the tools, their versions, the clips and the measures
- [CONTRIBUTING.md](CONTRIBUTING.md) and [CHANGELOG.md](CHANGELOG.md): the checks of a change, the changes of a version

## Acknowledgements

- [UMR](https://github.com/hanyang9/UMR): the humanoid slots come from UMR's correspondence pipeline.
  `tools/bind_robot.py` ports its surface correspondence network and its body-segment table of slot counts and
  weights, and the slot normals use its transport of the robot T-pose normal. The humanoid bind poses come from UMR.
  The shipped SOMA binding is the output of that port on the T-pose of the SOMA rig of `roto prepare`.
- [NVIDIA SOMA-X](https://huggingface.co/nvidia/SOMA-X): `roto prepare` builds the SOMA rig with the SOMA layer of
  py-soma-x on the SOMA-X assets; the test rig `tests/data/soma_rig.npz` is SOMA-X at the MHR mean identity.
- [Eigen](https://eigen.tuxfamily.org): the linear algebra of the C++ core, which evaluates the frames and solves
  every QP with its own interior-point method.
- [HPIPM](https://github.com/giaf/hpipm): the step QP keeps HPIPM's view of a trajectory QP, one stage per frame
  factored stage by stage.
- [OCS2](https://github.com/leggedrobotics/ocs2): as in OCS2's SQP solver, each iteration solves one optimal-control
  QP with one stage per frame.
- [mjlab](https://github.com/mujocolab/mjlab): the G1 model and meshes (commit 55182f0); the sphere hands
  (`tools/build_hand_sphere.py`) are the hand collider of the G1 in an unpublished fork of mjlab.
- [MuJoCo](https://github.com/google-deepmind/mujoco), [nanobind](https://github.com/wjakob/nanobind), the robot
  descriptions of AgiBot and Unitree, and the dataset PARC
  ([THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)).
- BONES-SEED: Training data includes Motion Data by Bones Studio ([https://bones.studio/](https://bones.studio/)).
  Use of the underlying dataset is subject to the BONES Motion Capture Dataset License Agreement. `roto prepare`
  builds the SOMA rig at the uniform SOMA shape of BONES-SEED from the user's own download; roto holds no data of the
  dataset.

## License

roto is licensed under the Apache License 2.0 ([LICENSE](LICENSE)). The robot descriptions, the SOMA test rig of
SOMA-X, the parts ported from UMR and NumPy and the PARC character constants keep their upstream licenses;
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) lists each.
