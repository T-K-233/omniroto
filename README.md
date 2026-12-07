# roto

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
PARC. SOMA BVH also needs the SOMA rig of BONES-SEED, which `roto.datasets.soma.prepare` builds from your own
BONES-SEED download ([Install](#install)).

## Install

Linux x86_64 with AVX2 and FMA, [uv](https://docs.astral.sh/uv/) and a C++ toolchain (gcc, g++, make, patch):

```
git clone https://github.com/qiayuanl/roto && cd roto
uv sync              # Python 3.14 environment; builds roto's C++ core
```

SOMA BVH clips need the SOMA rig, which `roto.datasets.soma.prepare` builds once from your own BONES-SEED download
into `~/.cache/roto/soma_rig.npz`. Its group `prepare` (torch with its CUDA libraries, warp-lang and py-soma-x) adds
about 6 GB:

```
uv sync --group prepare
uv run python -c "from roto.datasets import soma; print(soma.prepare('BONES_SEED_DIR'))"
```

roto runs from its source checkout, which holds the robot assets.

## Inputs

Each reader of `roto.datasets` has `load_clip(input, robot, ...)`. `roto.retarget.solve_clip` solves the clip with one
SQP over the whole clip, adds the QA record and writes the output npz.

| source | reader | input |
|---|---|---|
| SOMA BVH (BONES-SEED) | `roto.datasets.soma` | a BVH clip at 120 fps of the release tree `soma_uniform/bvh/` |
| PARC | `roto.datasets.parc` | a PARC clip file (pkl) at 30 fps |

A robot at the scale s (its length over the human's) plays the clip with its durations times sqrt(s), so it falls at g
in flight. The datasets come from their providers ([THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md#data-not-included)).

## Acknowledgements

- [UMR](https://github.com/hanyang9/UMR): the humanoid slots come from UMR's correspondence pipeline, and the slot
  normals use its transport of the robot T-pose normal. The humanoid bind poses come from UMR.
- [NVIDIA SOMA-X](https://huggingface.co/nvidia/SOMA-X): `roto.datasets.soma.prepare` builds the SOMA rig with the
  SOMA layer of py-soma-x on the SOMA-X assets; the test rig `tests/data/soma_rig.npz` is SOMA-X at the MHR mean
  identity.
- [HPIPM](https://github.com/giaf/hpipm) and [BLASFEO](https://github.com/giaf/blasfeo): HPIPM, on BLASFEO's linear
  algebra, solves every QP. The C++ core links both and patches HPIPM.
- [OCS2](https://github.com/leggedrobotics/ocs2): as in OCS2's SQP solver, each iteration solves one optimal-control
  QP with one stage per frame.
- [mjlab](https://github.com/mujocolab/mjlab): the G1 model and meshes (commit 55182f0); the sphere hands
  (`tools/build_hand_sphere.py`) are the hand collider of the G1 in an unpublished fork of mjlab.
- [MuJoCo](https://github.com/google-deepmind/mujoco), [nanobind](https://github.com/wjakob/nanobind), the robot
  descriptions of AgiBot and Unitree, and the dataset PARC
  ([THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)).
- BONES-SEED: Training data includes Motion Data by Bones Studio ([https://bones.studio/](https://bones.studio/)).
  Use of the underlying dataset is subject to the BONES Motion Capture Dataset License Agreement.
  `roto.datasets.soma.prepare` builds the SOMA rig at the uniform SOMA shape of BONES-SEED from the user's own
  download; roto holds no data of the dataset.

## License

roto is licensed under the Apache License 2.0 ([LICENSE](LICENSE)). The robot descriptions, the SOMA test rig of
SOMA-X, the parts ported from UMR and NumPy and the PARC character constants keep their upstream licenses;
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) lists each.
