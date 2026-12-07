# Third-party notices

The repository holds files and data derived from the third-party works below, each under its own license. The roto
code is licensed under the Apache License 2.0 (`LICENSE`).

## Included in the repository

| work | license | what roto holds | where |
|---|---|---|---|
| [AgibotTech/A3-A3U-robot-model](https://github.com/AgibotTech/A3-A3U-robot-model), commit 589f508 | Mulan Permissive Software License v2 (AgiBot) | the A3 Ultra T3.0 meshes and URDF, and the MJCF built from them | `assets/a3_ultra_t3d0/` (license text in `licenses/MulanPSL-2.0.txt`) |
| [mjlab](https://github.com/mujocolab/mjlab), commit 55182f0 | Apache-2.0 (Copyright 2025, The mjlab Developers) | the G1 29-DoF MJCF (`src/mjlab/asset_zoo/robots/unitree_g1/xmls/g1.xml`) and its STL meshes, from which the MJCF of roto is built | `assets/unitree_g1/` (license text: `LICENSE` of roto, the same Apache-2.0 text) |
| [unitreerobotics/unitree_ros](https://github.com/unitreerobotics/unitree_ros) | BSD-3-Clause (Copyright (c) 2016-2022 HangZhou YuShu TECHNOLOGY CO.,LTD., "Unitree Robotics") | the G1 29-DoF description that the meshes of mjlab's G1 come from | `assets/unitree_g1/meshes/` (license text in `assets/unitree_g1/LICENSE`) |
| [UMR](https://github.com/hanyang9/UMR), commit d1cdaed | MIT (Copyright (c) 2026 Hanyang Cao and UMR contributors) | the port of its surface correspondence method, its body-segment table and its character table, and the humanoid bind poses; the slots of every robot are outputs of the port (the SOMA binding on the T-pose of the SOMA rig of BONES-SEED, the PARC binding on PARC's character); the segment names of its body-segment schema; its transport of the robot T-pose normal in the slot normals of both readers | `tools/bind_robot.py`, the npz files of every robot directory, `tools/build_retarget_slots.py` (`PART_NAMES`), `src/roto/datasets/soma.py` (`slot_normals`), `src/roto/datasets/parc.py` (`character_source`) (license text in `licenses/UMR.txt`) |
| [NVIDIA SOMA-X](https://huggingface.co/nvidia/SOMA-X), v0.3.4, with its identity model MHR, the Momentum Human Rig of [Meta](https://github.com/facebookresearch/MHR) | Apache-2.0 (Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES); MHR: Apache-2.0 (Copyright (c) Meta Platforms, Inc. and affiliates) | the face ids of the SOMA mesh in the SOMA binding; the test rig, the SOMA rig at the MHR mean identity (all shape parameters zero), and the skeleton of the fixture clip, which comes from that rig. `roto.datasets.soma.prepare` builds the SOMA rig of BONES-SEED with py-soma-x on these assets, outside the repository | `soma_targets.npz` of every robot directory, `tests/data/soma_rig.npz`, `tests/data/soma_ref.npz` |
| [PARC](https://github.com/mshoe/PARC), commit 846ed98 | BSD-3-Clause (Copyright (c) 2023, Xue Bin Peng) and MIT for its modifications (Copyright (c) 2025 Michael Xu) | the body offsets, joint layout and collision geometry of PARC's character (`data/assets/humanoid.xml`), and the character points of the PARC binding | `src/roto/datasets/parc.py` (`CHAR_BODIES`, `CHAR_DOFS`, `CHAR_HINGE_AXIS`, `CHAR_GEOMS`), `parc_targets.npz` (license text in `licenses/PARC.txt`) |
| [NumPy](https://github.com/numpy/numpy) 2.5.5 | BSD-3-Clause (Copyright (c) 2005-2025, NumPy Developers) | the port of its pairwise summation (`pairwise_sum` of `numpy/_core/src/umath/loops_utils.h.src`) | `cpp/fp.hpp` (`row_sum`; license text in `licenses/numpy.txt`) |
| [HPIPM](https://github.com/giaf/hpipm) 0.1.4 and [BLASFEO](https://github.com/giaf/blasfeo) 0.1.4.3 | BSD-2-Clause (Copyright (C) 2019 Gianluca Frison) | the patch of HPIPM: context lines of HPIPM files, new HPIPM files, and a function derived from `blasfeo_hp_dsyrk_dpotrf_ln_mn` of BLASFEO | `cpp/patches/hpipm-structured-rows.patch` (license texts in `cpp/licenses/HPIPM.txt` and `cpp/licenses/BLASFEO.txt`) |

The 35 STL files of `assets/unitree_g1/meshes/` are byte-equal copies of those of mjlab's G1
(`src/mjlab/asset_zoo/robots/unitree_g1/xmls/assets/` at commit 55182f0).

## Built into the C++ core at install

The repository holds only the HPIPM patch (above) and the license text of each. The build of the C++ module
`roto._core` links each statically, so a built module holds their code. A roto wheel carries this file and the
license texts of `cpp/licenses/` and `licenses/` in its metadata (`license-files` of `pyproject.toml`).

| work | license | use | license text |
|---|---|---|---|
| [BLASFEO](https://github.com/giaf/blasfeo) 0.1.4.3 | BSD-2-Clause (Copyright (C) 2019 Gianluca Frison) | the linear algebra of HPIPM | `cpp/licenses/BLASFEO.txt` |
| [HPIPM](https://github.com/giaf/hpipm) 0.1.4, patched | BSD-2-Clause (Copyright (C) 2019 Gianluca Frison) | the QP solver of the SQP steps and of the warm start | `cpp/licenses/HPIPM.txt` |
| [nanobind](https://github.com/wjakob/nanobind) 2.15.0 | BSD-3-Clause (Copyright (c) 2022 Wenzel Jakob) | the Python bindings of `roto._core` | `cpp/licenses/nanobind.txt` |
| [robin-map](https://github.com/Tessil/robin-map), part of nanobind | MIT (Copyright (c) 2017 Thibaut Goetghebuer-Planchon) | the hash maps of nanobind | `cpp/licenses/robin-map.txt` |

The build downloads the BLASFEO and HPIPM release tarballs, checks their SHA-256 and patches HPIPM with
`cpp/patches/hpipm-structured-rows.patch`. nanobind comes from PyPI into the build environment.

## Installed from PyPI

numpy, scipy and MuJoCo (the mujoco-core package) install from PyPI under their own licenses. `roto._core` links the
libmujoco of mujoco-core dynamically, so the module holds no MuJoCo code.

## Data not included

Get each of these from its provider, under its license:

- BONES-SEED SOMA BVH clips and the uniform SOMA shape `soma_shapes/soma_base_fit_mhr_params.npz`
  ([bones-studio/seed](https://huggingface.co/datasets/bones-studio/seed)), under the
  [BONES-SEED Dataset License Agreement](https://bones.studio/info/seed-license). Training data includes Motion Data
  by Bones Studio ([https://bones.studio/](https://bones.studio/)). Use of the underlying dataset is subject to the
  BONES Motion Capture Dataset License Agreement. The repository holds no data of BONES-SEED:
  `roto.datasets.soma.prepare` builds the SOMA rig at the uniform shape from the user's own download into the user's
  cache.
- PARC clips and terrains (`dec_release`, [mxucg/PARC](https://huggingface.co/datasets/mxucg/PARC))

No test fixture holds such clips: the fixture clip `tests/data/soma_ref.npz` is synthetic
(`tools/build_fixture_clip.py`), on the skeleton of the test rig above.
