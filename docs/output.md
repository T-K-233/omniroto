# Output

`roto one`, `parc` and `roto.solve_clip` write one npz per clip. `run` writes `OUT/<date>/<key>.npz`, `run_parc`
`OUT/<category>/<name>.npz`, and both append one summary line per clip to `OUT/summary.jsonl`.

## The npz of a clip

| field | content |
|---|---|
| `qpos` | float32 (T, nq): root position, root quaternion (w, x, y, z), the hinges in model order |
| `fps` | 30.0 |
| `joint_names` | the model joints, the free root joint first |
| `stem` | the stem |
| `info` | JSON: the [solver info](#solver-info), `qa` (the [QA record](#qa-record)), `versions` and the fields of the reader |

`versions` holds `git_commit` and `git_dirty` of the checkout (null without git or outside a git checkout of its own;
for the clips of a driver, as they were when its fork server imported the code its children run) and `assets`: the md5 of the MJCF, `retarget_slots.npz`, `soma_targets.npz` and the other files the reader reads, by
file name (`parc_targets.npz` for PARC); the SOMA rig of a SOMA BVH clip has the key `soma_rig`, whatever its file
name.

Reader fields of `info` and extra npz fields:

| source | `info` | extra npz fields |
|---|---|---|
| SOMA BVH | `bvh`, `scale`, `source_floor` (the floor estimate, in m of the human: `z0`, `z_left`, `z_right`, `n_stance_frames`, `note`) | |
| PARC | `clip`, `scale`, `subject_height`, `terrain_source`, `source_depth_max_mm` | `terrain_hf`, `terrain_min_point`, `terrain_dx`, `terrain_boxes` (B, 8, 3), `terrain_source`, `scale` |

- `scale` is the scale s of the robot over the human: positions scale by s and durations by sqrt(s), so a clip of T
  frames at 30 fps gives floor((T - 1) sqrt(s)) + 1 frames at 30 fps ([formulation.md](formulation.md#sources)).
- PARC: the output frame, terrain included, is the PARC world times s.

## Solver info

`roto.solve(problem)` returns `(q, info)`: `q` is the (T, nq) float64 qpos, `info` a dict.

| key | content |
|---|---|
| `iterations`, `reason` | SQP iterations and the stop: `stationary`, `trust_region_collapsed` or `max_iter` |
| `time_s`, `time_split` | wall time of the solve (s) and its split into `assembly`, `qp` and `line_search` |
| `frames`, `fps` | the frame count and rate of `q` |
| `warm_start` | the warm start: wall time, QP solves and failures, the iterations and largest violations of the pass picked at each frame, the frames picked from the pass in time order, the reverse pass and the locked pass (`n_pick`), the frames of the blend solved again out of the ground (`ground_frames`) and those that solve leaves in it (`ground_left`), `shift_max` (the length of the largest root shift that cleared it of the ground) |
| `initial`, `final` | the cost terms and violations of the warm start and of the solution |
| `max_violations` | the largest `ground`, `limit`, `tendon`, `velocity`, `contact` and `collision` violation of the solution |
| `n_contact_rows`, `n_contact_slot_frames`, `n_floor_samples`, `n_collision_pairs`, `n_hull_pairs` | the size of the problem (`n_hull_pairs`: collider and finite ground box pairs) |
| `qp_iters_total` | Interior-point iterations of the step QPs |
| `history` | one record per step QP: iteration (`iter`; a QP solved again with the ground rows that its trial crossed keeps it), trust region, QP status and iterations, step, merit, predicted decrease, line search |
| `config` | the `SqpConfig` of the solve |

## Summary lines

`OUT/summary.jsonl` holds one JSON line per finished clip: `stem` and `status` (ok, error, crash, timeout,
missing_bvh, missing_clip). A solved clip adds `frames`, `seconds`, `solve_seconds`, `iterations`, `reason`,
`max_violations` and `qa`. A failed one adds `returncode`, `frames` and
`seconds`; a timeout's `returncode` is null when the driver stopped the child and -14 when the child's own SIGALRM
ended it. A missing one adds `bvh` or `clip`. A retry appends another line, so the last line of a stem is its state.

## QA record

`qa` (`retarget/qa.py`, whose docstrings define each metric):

| group | keys |
|---|---|
| solver measures | `ground_mm`, `collision_mm`, `coll_min_dist_mm`, `vel_cap_hits`, `vel_cap_joints`, `tendon_viol_max` |
| reader | `source_floor`: the floor estimate of a SOMA BVH clip, null on a PARC clip |
| trajectory metrics | `pen_max_mm`, `selfcol_frac`, `selfcol_max_mm`, `slip_cms`, `jerk_p99`, `root_acc_p99`, `limit_viol_max_deg` |
| source contacts against the robot slots | `contact_disagree_cms_med`, `contact_disagree_cms_p95`, `contact_steps`, `hover_mm_med`, `hover_mm_p95`, `contact_slot_frames` |
| ground slip of the robot surface | `ground_slip_cms_mean`, `ground_slip_cms_p95`, `ground_contact_steps` |
| flags | `flags`: ground, collision, vel_cap, source_floor, stop (the solve stopped before its stationarity test held) |

Every metric measures heights as the signed distance to the ground of the clip (`roto.ground.distance`): on the floor
plane the height above z = 0, on a PARC terrain the distance to the nearest block. The source contacts are the contact
rows of the solve ([formulation.md](formulation.md#ground)) whose fade is at least 0.5 (a source distance of at most
2 cm), a source foot is in stance near the clip minima of its toe and heel heights, and a robot point rests on the
ground within 5 mm of it. `ground_mm` is the largest violation of the ground rows and `pen_max_mm` the depth inside
the ground of the deepest visual-mesh vertex. A clip without stance frames or contact steps records NaN in `slip_cms`
or the contact metrics, which strict JSON readers reject.

## In Python

`roto.solve_clip(clip, robot, out, stem=None, t0=None)` solves the clip, writes the npz `out` through a temporary file
and a rename, and returns the clip's summary record, which `roto one` and `parc` print as one JSON line.
`roto.solve(problem)` writes no file, and its `info` holds no `qa` and no `versions`; `roto.retarget.qa.clip_qa`
computes the QA record of a solution.
