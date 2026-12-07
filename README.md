# roto

roto is a Python package for whole-trajectory motion retargeting of human motion onto MuJoCo humanoid robots. Its C++
core, the extension module `roto._core`, holds the numeric kernels. The Python modules on it: `roto.kin` (kinematics
helpers), `roto.hull` (the signed distance to a convex hull), `roto.collision` (the self-collision pairs of a robot),
`roto.ground` (the static ground of a clip) and `roto.ocp` (the HPIPM step QPs).

## Install

Linux x86_64 with AVX2 and FMA, [uv](https://docs.astral.sh/uv/) and a C++ toolchain (gcc, g++, make, patch):

```
git clone https://github.com/qiayuanl/roto && cd roto
uv sync              # Python 3.14 environment; builds roto's C++ core
```

## Acknowledgements

- [HPIPM](https://github.com/giaf/hpipm) and [BLASFEO](https://github.com/giaf/blasfeo): HPIPM, on BLASFEO's linear
  algebra, solves every QP. The C++ core links both and patches HPIPM.
- [MuJoCo](https://github.com/google-deepmind/mujoco) and [nanobind](https://github.com/wjakob/nanobind)
  ([THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)).

## License

roto is licensed under the Apache License 2.0 ([LICENSE](LICENSE)). The parts ported from NumPy keep their upstream
license; [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) lists each third-party work.
