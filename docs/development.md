# Development

## Layout

The package has four layers above its core; imports point down only. `tests/test_api.py` checks that `import roto`,
the core, `roto.retarget` and `roto.omni` load no module above them.

```
roto.cli         the roto command; imports any layer, and only the tests import it
roto.omni        OmniRoto mode: the scene objects, the interaction mesh, the 19-body reader and roto-omni;
                 imports roto.datasets, roto.retarget and the core
roto.datasets    the motion readers; import the core and roto.retarget
roto.retarget    the retarget formulation (roto mode); imports the core only
roto (core)      kin, collision, ground, hull, ocp and the C++ module _core; numpy, scipy and mujoco only
```

`roto.omni` extends roto mode by subclassing: `OmniConfig` adds settings to `SqpConfig`, `ObjectProblem` and
`ObjectClip` add the objects to `Problem` and `Clip`, and `OmniSolver` fills the four scene hooks of `Solver`
(`scene_model`, `scene_rows`, `scene_pairs`, `scene_settings`). Without objects and with its terms off, it gives
roto mode's solution to the bit.

The files of the checkout; [Tools](#tools) describes `tools/`, and [Speed](#speed) `scripts/bench.py`:

```
src/roto/
  __init__.py     the public names, which load roto.retarget on first use: `import roto` imports no submodule
  kin.py          kinematics: body-fixed points, tangent-space integration, the model cache
  collision.py    the self-collision pairs (tree_pairs), pair distances and gradients, rest clearances
  ground.py       the static ground of a clip: boxes, and the distance and ground normal of points
  hull.py         the convex hull distance of the collider and hand-hull tools
  ocp.py          the step QPs from dense stages: the trajectory QP of the SQP and the one-frame QP
  cli.py          the roto command and the drivers of run and run_parc
  retarget/       problem.py (Source, Problem, Robot), clip.py (Clip, build_problem, solve_clip), config.py
                  (SqpConfig), solver.py (the SQP), warm.py (the warm start), contacts.py (the ground contact
                  rule), qa.py (the QA record)
  datasets/       soma.py (with the source floor of BONES-SEED), parc.py: one reader per source, each with load_clip;
                  timing.py, the time rule of every source
  omni/           OmniRoto mode: config.py (OmniConfig), objects.py (SceneObject, the object rows), mesh.py (the
                  interaction mesh), problem.py (ObjectProblem, ObjectClip), solver.py (OmniSolver), body19.py (the
                  reader of 19-body clips), measure.py (the object measures), cli.py (roto-omni)
cpp/              the C++ of roto._core (engine.cpp the solver's engine, qp.hpp the step QP, dense.hpp its dense
                  kernels, hull.hpp the hull distance) and the license texts of the code it builds in
tools/            the scripts that build the asset files and the fixture clip of the tests
scripts/bench.py  the speed bench
examples/         the quickstarts and one script per source
tests/            the pytest suite; tests/data/soma_ref.npz is the fixture clip, soma_rig.npz its SOMA rig
```

## Tests

```
uv run pytest -q -n 16            # 16 processes (pytest-xdist); a test on real data skips where its data is absent
```

`uv sync` installs the default group `dev`: pytest, pytest-xdist and ruff ([installation.md](installation.md#steps)).

The tests on real data read their data from environment variables (`tests/conftest.py`). With the variable unset or
the data absent, the test skips with a reason ending in `(set ROTO_<VAR>)`.

| variable | value |
|---|---|
| `ROTO_BVH` | the BONES-SEED SOMA BVH tree (`<date>/<key>.bvh`); its tests also need the SOMA rig of `roto prepare` |
| `ROTO_CLIPS` | the clip of each role of the tests on `ROTO_BVH`, `<role>=<date>__<key>` pairs separated by commas; the roles are `crawl`, `jump`, `pirouette`, `dusting`, `sit`, `stand_up` and `crouch` |
| `ROTO_PARC` | PARC's `dec_release` directory |

The repository names no BONES-SEED clip of these roles; their tests check values of the maintainers' clips.

`tests/test_bind.py` tests `tools/bind_robot.py` and skips without torch and trimesh ([Tools](#tools)): the fields
it writes into `soma_targets.npz` against the shipped files, and, with embreex, its snap to the exterior of the robot
meshes.

The other tests solve the fixture clip `tests/data/soma_ref.npz`: a synthetic 160-frame SOMA BVH at 120 fps (40
output frames on the A3) in which the body takes two steps, swings its arms and crouches. Its human is
`tests/data/soma_rig.npz`, the SOMA rig at the MHR mean identity of the public SOMA-X model (all shape parameters
zero), so the tests need no data of a dataset. `tools/build_fixture_clip.py` writes the rig, the clip, its source targets and its A3 solve after 3 SQP
iterations (dependency group `prepare`):

```
uv sync --group prepare
uv run python tools/build_fixture_clip.py tests/data
```

## Invariants

The C++ core relies on these facts without checking them at run time. Each has a proof and a test that searches for
a counterexample over random inputs (`tests/test_engine.py`, `tests/test_properties.py`).

| invariant | why it holds | test |
|---|---|---|
| The thread count changes no bit of a QP or of a solution, also when it changes between the SQP iterations of a solve. | A frame is evaluated by one thread from its own inputs, with its own `mjData`. Every sum over the frames (merit, residual norms, the dot products of the interior-point step) is taken per frame in a fixed order (by fours, in the lanes of a vector) and added in the order of the frames after the parallel loop; the step length and the residual norms are extrema, which have no order. The factor always runs from both ends, also on one thread. A thread's context (its `mjData` and scratch) carries nothing from one call to the next, so the engine can take more threads between calls. | `test_the_step_qp_does_not_depend_on_the_thread_count`, `test_the_solution_does_not_depend_on_the_thread_count`, `test_a_solve_whose_threads_change_between_iterations_gives_the_same_bits` |
| The factor from both ends is a factor of the same matrix. | The reduced Hessian is symmetric positive definite (every stage Hessian holds `W_DAMP` I). Eliminating the frames of a positive definite matrix in any order leaves a positive definite Schur complement, so every pivot block of the order first .. m - 1, last .. m + 2, m, m + 1 has a Cholesky factor, and the two fronts share no block before the two middle frames. | `test_the_step_qp_is_the_dense_minimiser_at_every_clip_length` |
| The ground distance changes by at most the motion of the point. | The signed distance to a box is 1-Lipschitz, and so is the least of several. So the samples of a body lie no nearer than the distance of its origin less their radius (the bodies that `FloorSamples` does not measure), a root shift of length s raises no distance by more than s (`restore_ground`), and a geom whose ball lies above the band and above the top of another ball holds neither the lowest point nor a point in the band (`qa._robot_tracks`). | `test_ground_distance_changes_by_at_most_the_motion_of_the_point`, `test_ground_distances_are_exact_near_the_ground_and_for_wanted_pairs` |
| The largest face-plane value of a point outside a hull is at most its distance. | Each face plane bounds a half-space that holds the hull, and the distance to a set is at least the distance to a set that holds it. So the value that stands in beyond `far` never reports a point nearer than it is. | `test_hull_distance_is_the_least_triangle_distance` |
| The tree of the hull distance returns the distance of the scan of every triangle, in any order of visit. | A box (of a node or of a triangle) is skipped only when its distance is more than the least triangle distance so far by over 1e-13 m, above the rounding of both, and the box holds its triangles. So every triangle whose computed distance is the least is measured, and of equal ones the lowest index wins. | `test_hull_distance_is_the_least_triangle_distance` |
| The cells of a hull give the distance and the normal of its tree to the bit. | A cell lists every plane whose value somewhere in the cell reaches the largest of the planes' least values there, so the largest plane of any of its points is listed; and every triangle whose box is no farther from the cell than the triangle nearest its centre is from its farthest point, so the nearest triangle of any of its points is listed. Both bounds carry 1e-9 m over their rounding, the listed planes and triangles are measured with the operations of the tree, and the nearest triangle does not depend on the order of visit. | `test_the_cells_of_a_hull_give_the_distance_of_its_tree` |
| The broad phase of the pair distances skips no pair under the cutoff. | The gap of two bounding spheres, and the gap of two boxes along a face normal of either (a projection on a unit axis shortens every distance), are lower bounds of the geom distance. | `test_a_pair_distance_is_the_least_of_its_geom_pairs` |
| The trials of an iteration and its second-order correction leave its step QP: a QP solved after them in the iteration (at a halved trust region, with the ground rows a trial missed, or the correction) is the QP of the iterate. | Only `assemble` writes the stages `lin_` and the second differences `c_`, the pass with Jacobians; a trial and `evaluate` run the pass without them and keep their second differences local, and `correct` writes the copy `soc_`. | `test_the_trials_and_the_correction_of_an_iteration_leave_its_step_qp` |

One property does not hold in general and the code says so: the hard rows of a step QP are made reachable one by
one (`ocp.reachable`), and several rows together can still exclude every step of the box. The QP then fails with a
status, and the SQP rejects the step.

## Lint

```
uv run ruff check                 # pycodestyle errors, pyflakes and import order at 120 columns (pyproject.toml)
```

roto does not run `ruff format`.

## Docs

The pages of `docs/` are Markdown that GitHub renders. Sphinx builds them into HTML with MyST, plus the API reference
(`docs/api.rst`):

```
uv sync --group doc
uv run sphinx-build -W docs _html
```

`-W` turns every warning into an error, so a broken link between pages fails the build. The build imports roto and
runs no solve. CI runs it.

## Tools

`tools/` holds the scripts that build the asset files (slots, normals, joint limits, hand hulls, colliders); they are
not part of the package. Run one from the checkout with `uv run python tools/<name>.py`; `--help` gives its arguments.
`tools/bind_robot.py` runs in an environment of its own (`tools/bind_requirements.txt`) and needs torch also for
`--help`.
[robots.md](robots.md#adding-a-robot) gives the steps for a new robot.

## Speed

`scripts/bench.py` compares the end-to-end speed of a base and a candidate code tree. It runs the command line on each
clip of a list with each tree, in ABBA order, on one core per clip. The env file of a tree is a shell file that sets
`PY` to the interpreter of the tree's environment (`uv sync` in the tree), for example
`export PY=BASE_TREE/.venv/bin/python`.

```
scripts/bench.py run clips.txt runs.jsonl --base BASE_TREE BASE_ENV.sh --cand CAND_TREE CAND_ENV.sh --repeats 3
scripts/bench.py report runs.jsonl    # per clip: median wall ratio, same qpos; per cell: median, min, geomean
```

A line of `clips.txt` is `CELL NAME ARGS`, for example
`g1 jog one /data/bvh/jog.bvh {out} --robot {code}/assets/unitree_g1`. `{code}` is the tree of the run and `{out}` its
output file.
