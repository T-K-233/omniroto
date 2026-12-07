# roto

roto retargets human motion onto MuJoCo humanoid robots. It solves each clip as one trajectory optimization over the
robot joint positions at every frame, with one sequential quadratic programming (SQP) solve over the whole clip.
Joint ranges, the ranges of the MJCF's limited fixed tendons, joint velocity limits and the ground (the floor, or a
terrain of boxes) are hard constraints that every SQP iterate holds. The outputs are training data for robot
motion-tracking policies.

## Robots

| robot | model |
|---|---|
| `a3_ultra_t3d0` | AgiBot A3 Ultra T3.0, fingers in a closed fist |
| `unitree_g1` | Unitree G1 29-DoF of mjlab, sphere hands |

Each robot is a directory of `assets/` with its MJCF, its meshes and its binding files.

## Install

Linux x86_64 with AVX2 and FMA, [uv](https://docs.astral.sh/uv/) and a C++ toolchain (gcc, g++, make, patch):

```
git clone https://github.com/qiayuanl/roto && cd roto
uv sync              # Python 3.14 environment; builds roto's C++ core
```

roto runs from its source checkout, which holds the robot assets.

## Acknowledgements

- [UMR](https://github.com/hanyang9/UMR): the humanoid slots come from UMR's correspondence pipeline. The humanoid
  bind poses come from UMR.
- [HPIPM](https://github.com/giaf/hpipm) and [BLASFEO](https://github.com/giaf/blasfeo): HPIPM, on BLASFEO's linear
  algebra, solves every QP. The C++ core links both and patches HPIPM.
- [OCS2](https://github.com/leggedrobotics/ocs2): as in OCS2's SQP solver, each iteration solves one optimal-control
  QP with one stage per frame.
- [mjlab](https://github.com/mujocolab/mjlab): the G1 model and meshes (commit 55182f0); the sphere hands are the
  hand collider of the G1 in an unpublished fork of mjlab.
- [MuJoCo](https://github.com/google-deepmind/mujoco), [nanobind](https://github.com/wjakob/nanobind) and the robot
  descriptions of AgiBot and Unitree ([THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)).

## License

roto is licensed under the Apache License 2.0 ([LICENSE](LICENSE)). The robot descriptions, the robot slots from UMR and
the parts ported from NumPy keep their upstream licenses; [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) lists
each.
