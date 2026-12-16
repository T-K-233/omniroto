# Changelog

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the versions follow
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- `--fps` of `roto` and `roto-omni`, and `out_fps` of `timing.source_frames` and the readers, set the output frame
  rate. The default stays 30 fps.
- `SceneObject.holds`, the robot bodies that hold an object at each frame. They touch it also where the source leaves a
  gap of up to 0.25 m.

### Fixed

- `obj_snap` did not act on a hand or foot with a body fixed to it, so such a hand stayed a few cm off the object. The
  `qpos` of a clip with objects changes for these robots. The `end_*` fields of `omni.measure` count them now.

## [0.2.0] - 2026-12-09

### Added

- OmniRoto mode, the subpackage `roto.omni` (docs/omniroto.md): roto's problem with scene objects
  (`ObjectProblem`, `ObjectClip`, `SceneObject`), rigid convex objects with a given pose per frame. The colliders keep
  off them, and the object contact rule holds the slots that touch an object in the source on it: tangential rows in
  the frame of the object and gap rows along its normal. It adds the interaction mesh of OmniRetarget as a cost term
  of the whole-clip problem (`w_mesh`, `omni/mesh.py`), ground gap rows along the ground normal (`w_ground_gap`) and
  a heavier weight on planted ground rows (`stance="hard"`, `w_stance`). Its settings `OmniConfig` extend
  `SqpConfig` and default to OmniRoto; its solver `OmniSolver` extends `Solver` through four scene hooks. roto mode
  (`roto`, `roto.retarget`) never imports `roto.omni`, and its settings and problem have none of these terms.
- The C++ engine of the solver (`roto._core.Engine`, `cpp/engine.cpp`): the frame evaluation, the stages of the step
  QPs, the line-search trials, the frame problems of the warm start and the root shift run in C++ on OpenMP threads
  (`ROTO_THREADS`); Python keeps the control flow. The gap rows read the hull distance from a grid of cells over
  the hull, with the values of the tree to the bit.
- A reader of 19-body clips with objects, scaled to the robot with their objects (`roto.omni.body19`), the object
  measures (`roto.omni.measure`) and the command `roto-omni` (`run`, `measure`, `export`).

### Changed

- The step QPs are solved by roto's own interior-point method on the block-pentadiagonal Hessian of the steps
  (`cpp/qp.hpp`, on Eigen and roto's dense kernels `cpp/dense.hpp`), factored from both ends of the clip, an
  iteration in three passes over the frames; HPIPM and BLASFEO are no longer built or linked.
  This changes every output in its last digits: over the 21 study clips the merit differs by at most 9.6e-4 relative
  (3.2e-6 without the interaction mesh) with the same stops, and the hard constraints hold to the same 1e-6.
- `collision.CollisionPairs.query` returns the gradients of its distances and takes no earlier query or pair
  selection; `kin` holds no Jacobians (the engine computes them).
- `roto run` and `roto run_parc` fork their children from a server that has imported the solver and loaded the robot,
  start the clips longest first and share `--workers` cores among them: a clip long against the run gets the fewest
  threads that bring it under the run's expected time (`cli.allot`, by Amdahl's law), and the cores of finished
  clips go to the clips still running (`ROTO_THREADS_FILE`, read at each SQP iteration). The server also loads the
  SOMA rig and reads the git state of `versions` once, and reports a child's end at once (pidfd), when the driver
  starts the next clip. Outputs are unchanged to the bit.
- The engine runs the threads it is given (`ROTO_THREADS`) where `OMP_NUM_THREADS` is lower, and takes more between
  calls (`Engine.set_threads`). roto sets `GOMP_SPINCOUNT=30000` in place of `OMP_WAIT_POLICY=passive`: idle threads
  spin about 0.3 ms between loops, and a clip on 16 threads solves in 0.57 of the time. The loops of a step QP run
  on one thread per 64 frames, two at least when the engine has two.
- `collision.tree_pairs` and `retarget.qa.hull_points` are computed once per model object (`kin.per_model`), with
  read-only arrays.
- The locked pass of the warm start runs with the other two: it follows the pass in time order and starts at the
  frame where that pass leaves a locked interval (`warm.follow_job`). On 16 threads the warm start of a 5283-frame
  clip takes 3.4 s against 6.4 s; every result keeps its bits.

## [0.1.0] - 2026-12-07

### Added

- Whole-trajectory retargeting of human motion onto MuJoCo humanoid robots: one SQP over the whole clip, with HPIPM
  step QPs of one stage per frame in the C++ core `roto._core`. Joint ranges, the ranges of the MJCF's limited fixed
  tendons, joint velocity limits and the ground are hard constraints that every SQP iterate holds.
- The ground of a clip: a set of boxes, each finite or a floor z <= c (the floor plane z = 0, or the blocks of a PARC
  terrain). On every box the floor samples, and on every finite box also the collider of every robot body (the convex
  hull of its visual meshes), keep `ground_margin`; a root translation clears them, and the slots near the source
  ground copy the source motion along the ground.
- The warm start of the SQP: the same problem solved frame by frame in three passes (in time order, in reverse, and
  in time order with every two-branch chain of three hinges held on the joint-space branch of the bind pose), one pass
  picked per frame by dynamic programming on the objective of the trajectory problem.
- Two sources: SOMA BVH clips of BONES-SEED (`roto.datasets.soma`) and PARC clips on their block terrain
  (`roto.datasets.parc`). roto holds no data of BONES-SEED: `roto prepare` builds the SOMA rig from the user's own
  download.
- One time rule for every source (`roto.datasets.timing`): a robot at the scale s plays a clip at 30 fps with its
  durations times sqrt(s), so speeds scale by sqrt(s), accelerations stay, and the robot falls at g in flight.
- Two robots: the AgiBot A3 Ultra T3.0 with closed fists and the Unitree G1 29-DoF of mjlab with its sphere hands,
  each bound to the SOMA skin and to PARC's character.
- The `roto` command: `prepare`, `one`, `run`, `parc` and `run_parc`.
- The install with `uv sync` from the committed `uv.lock`; every command runs with `uv run`
  ([docs/installation.md](docs/installation.md)).
- The Python API: `roto.load_robot`, `roto.ROBOTS`, `roto.Robot`, `roto.Source`, `roto.Clip`, `roto.Problem`,
  `roto.build_problem`, `roto.problem_from_source`, `roto.SqpConfig`, `roto.solve`, `roto.Solver`,
  `roto.solve_clip`, and `load_clip` in each reader of `roto.datasets`.
- The QA record of every solved clip, and in every output the md5 of the robot asset files and of the input files of
  its reader (the SOMA rig, `parc_targets.npz`).
- `tools/`: the builds of the files of a robot directory, among them `tools/build_colliders.py`, the collider of every
  robot body from its visual meshes, and `tools/bind_robot.py`, the binder of the robot slots, with its pinned
  environment `tools/bind_requirements.txt`.
- `examples/`, `scripts/bench.py` and the documentation in `docs/`.
- The Apache License 2.0 (`LICENSE`).

[Unreleased]: https://github.com/T-K-233/omniroto/compare/v0.2.0...HEAD
[0.2.0]: https://github.com/T-K-233/omniroto/releases/tag/v0.2.0
[0.1.0]: https://github.com/qiayuanl/roto/releases/tag/v0.1.0
