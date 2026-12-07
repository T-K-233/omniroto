# Installation

roto runs from its source checkout: it reads the robot assets from `assets/` and records the checkout's git commit in
every output.

## Platform

- Linux x86_64 with AVX2 and FMA.
- [uv](https://docs.astral.sh/uv/). It installs Python 3.14 (`.python-version`) when the machine has none.
- For the C++ core `roto._core`: gcc and g++ (C++17), make, patch and network access to GitHub. scikit-build-core
  fetches CMake 3.26 or later when the machine has none.

## Steps

Install from a checkout of the repository:

```
git clone https://github.com/qiayuanl/roto && cd roto
uv sync              # Python 3.14 environment; builds roto's C++ core
uv run roto --help
```

`uv sync` makes the environment `.venv` in the checkout from `uv.lock`: roto, editable, with the default group `dev`.
It builds the C++ core `roto._core` with BLASFEO and patched HPIPM in 20 to 40 s. `uv sync --group NAME` adds the
group NAME ([Pinned versions](#pinned-versions)) and removes the packages of other groups. `uv run CMD` runs CMD in
`.venv`. `uv sync` and `uv run` build the core again after a change under `cpp/` or to `CMakeLists.txt`
(`[tool.uv] cache-keys` in `pyproject.toml`). The solver is single-threaded; a batch runs one clip per process
(`roto run`), and each process gets one OpenMP and BLAS thread unless the environment sets another count
([cli.md](cli.md#drivers)).

## SOMA rig

roto holds no data of BONES-SEED. A SOMA BVH clip of BONES-SEED needs the SOMA rig at the uniform shape of the
dataset, and `roto prepare` builds it once from your own BONES-SEED download, the directory that holds
`soma_shapes/soma_base_fit_mhr_params.npz`. It reads only `soma_shapes/` (6 MB); the clips come from the archive
`soma_uniform.tar.gz` (45 GB, [sources.md](sources.md#soma-bvh-bones-seed)). BONES-SEED is gated on Hugging Face:
accept its license on [its page](https://huggingface.co/datasets/bones-studio/seed) and log in with
`uv run hf auth login`. The Hugging Face CLI `hf` of the group `prepare` then downloads `soma_shapes/` alone:

```
uv sync --group prepare   # py-soma-x, torch, warp-lang
uv run hf download bones-studio/seed --repo-type dataset --include "soma_shapes/*" --local-dir BONES_SEED_DIR
uv run roto prepare --bones-seed BONES_SEED_DIR
```

The group `prepare` adds about 6 GB to `.venv`, most of it torch with its CUDA libraries. `roto prepare` downloads
the SOMA-X assets of py-soma-x 0.3.4 from Hugging Face, about 860 MB, into the Hugging Face cache (`--soma-x DIR`
takes a local copy), builds the rig on the CPU in about a minute and writes `$XDG_CACHE_HOME/roto/soma_rig.npz`
(default `~/.cache/roto`; `--soma-rig FILE` writes another file, which `roto one` and `roto run` then take with
`--soma-rig FILE`). A command or `load_clip` that needs the rig without it raises an error that names `roto prepare`.
PARC clips do not need it.

The build runs on the CPU in one torch thread, so it is bit-repeatable: the shape file of BONES-SEED and the versions
of the group give the reference rig, md5 `b4d94b898fd5b5c48f32c9b9b903894b`, on every run on AMD Zen 4. The shipped
SOMA bindings are bound to this rig. py-soma-x on a GPU gives a rig that differs in the low bits (up to 0.025 mm at
the skin vertices), and so other SOMA BVH outputs.

## Pinned versions

`pyproject.toml` pins every dependency to one exact version, and `uv.lock` pins every package of the environment:

| package | version | group |
|---|---|---|
| numpy | 2.5.5 | runtime |
| scipy | 1.18.1 | runtime |
| mujoco-core | 4.0.1 | runtime (MuJoCo without glfw); build: the MuJoCo headers and libmujoco |
| pytest, pytest-xdist, ruff | 9.2.0, 3.8.0, 0.17.6 | `dev` |
| glfw | 2.11.0 | `viewer`: the window of `mujoco.viewer` (`examples/view_output.py`) |
| sphinx, sphinx-book-theme, myst-parser, sphinx-copybutton | 9.2.0, 1.4.0, 5.2.0, 0.5.2 | `doc` |
| py-soma-x, torch, warp-lang | 0.3.4, 2.15.0, 1.20.0 | `prepare`: `roto prepare` and the tools that build a SOMA rig |
| scikit-build-core, nanobind | 1.1.2, 2.15.0 | build |

The same input on the same versions and the same CPU type gives the same `qpos`, bit for bit, with one BLAS thread;
on another CPU the last bits can differ ([C++ core](#c-core)). For identical bits, set
`OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1`. Another MuJoCo version can build other convex hulls from
the same meshes, and so other solutions.

## C++ core

The extension module `roto._core` (nanobind) holds the costly parts of the solver: the HPIPM step QPs, the Jacobians,
the collision distances, the ground rows, the hull distances and the BVH rows. The install builds it with
scikit-build-core from `CMakeLists.txt` and `cpp/`.

The build downloads the BLASFEO 0.1.4.3 and HPIPM 0.1.4 release tarballs from GitHub and checks their SHA-256;
`ROTO_TARBALLS=DIR` takes `blasfeo-0.1.4.3.tar.gz` and `hpipm-0.1.4.tar.gz` from the absolute path DIR, with the same
check. BLASFEO builds for the target `X64_INTEL_HASWELL` and HPIPM for `AVX`; the module links both statically and
the libmujoco of the mujoco package dynamically.

The patch `cpp/patches/hpipm-structured-rows.patch` changes the interior-point iteration of HPIPM on a trajectory QP
in two ways: it skips the rows of a stage's constraint matrix that are zero at either end, and in products with a
stage's dynamics matrix (zeros and ones) it adds only the nonzero terms. Both skip exact zeros only, so the solution
has the same bits as with stock HPIPM.

The C++ spells every floating-point operation in the order in which numpy 2.5.5 evaluates the same expression
(`cpp/fp.hpp`) and builds with `-ffp-contract=off`, so each part gives the bits of its numpy expression. These are the
orders of numpy with OpenBLAS on AMD Zen 4; on another CPU numpy can round in another order, and the outputs can
differ in the last bits from those on AMD Zen 4.

## Model cache

`kin.load_model` caches each compiled robot model as a `.mjb` file in `$XDG_CACHE_HOME/roto` (default
`~/.cache/roto`), named by the sha256 of the MuJoCo version, the compile recipe and every file the MJCF names. A cached
load skips the compile, about 1 s per robot. A missing or damaged file compiles again, so the `.mjb` files are safe to
delete. A file takes about 85 to 140 MB, and a changed asset file adds a new one. The folder also holds the SOMA rig
`soma_rig.npz` of `roto prepare`, which only `roto prepare` makes again.
