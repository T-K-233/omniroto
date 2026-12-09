# Examples

Short scripts on the public API. Each source example calls `roto.load_robot`, the `load_clip` of one reader and
`roto.solve_clip`: it writes the npz of the matching `roto` command and prints its summary record (`quickstart.py`:
its frames, iterations, stop and QA record). Run them from the repository root with `uv run`, for example
`uv run python examples/synthetic_source.py` ([docs/installation.md](../docs/installation.md#steps)). `NAME` is a
robot of `roto.ROBOTS`; for `parc_g1.py`, one with a PARC binding.

| script | input | robot | the same as |
|---|---|---|---|
| `synthetic_source.py` | none: the bind pose of the robot, leaning | `unitree_g1` | |
| `synthetic_object.py` | none: the same with the right hand on a box (OmniRoto mode, `roto.omni`) | `unitree_g1` | |
| `quickstart.py CLIP.bvh OUT.npz` | one SOMA BVH clip | `a3_ultra_t3d0` | `roto one` |
| `soma_bvh_a3.py CLIP.bvh OUT.npz [--robot NAME]` | one SOMA BVH clip | `a3_ultra_t3d0` | `roto one` |
| `parc_g1.py CLIP.pkl OUT.npz [--robot NAME]` | one PARC clip file | `unitree_g1` | `roto parc --robot unitree_g1` |
| `inspect_output.py OUT.npz` | an output npz | | |
| `view_output.py OUT.npz [--robot NAME]` | an output npz | the robot of the npz | |

`view_output.py` replays an output in the MuJoCo viewer, on the floor or its PARC terrain, and finds the robot by the
MJCF md5 in the output info. It needs the `viewer` group: `uv sync --group viewer`.

## Run time

One process on an Intel Core Ultra 9 285K, on one thread (`ROTO_THREADS=1`) and on the default 16:

| example | clip | output frames | 1 thread | 16 threads | iterations, stop |
|---|---|---|---|---|---|
| `synthetic_source.py` | the leaning G1 bind pose | 30 | 0.4 s | 0.4 s | 4, `stationary` |
| `synthetic_object.py` | the same with the right hand on a box | 30 | 0.6 s | 0.6 s | 5, `stationary` |
| `quickstart.py`, `soma_bvh_a3.py` | BONES-SEED `jump_and_land_light_001__A001` on the A3 | 288 | 3.9 s | 1.9 s | 30, `max_iter` |
| `soma_bvh_a3.py --robot unitree_g1` | BONES-SEED `kneeling_start_001__A022` on the G1 | 138 | 2.0 s | 1.2 s | 16, `stationary` |

The time is the whole script, the median of three runs. `parc_g1.py` (PARC `beyond_speed_vault_005` on the G1,
83 frames) is not timed here; with 0.1.0 it took 7 s on one core of an x86_64 server, 11 iterations, `stationary`. [docs/formulation.md](../docs/formulation.md#solver) lists the stops.

## Data

| data | used by | provider |
|---|---|---|
| BONES-SEED SOMA BVH clips (`soma_uniform/bvh/`) | `quickstart.py`, `soma_bvh_a3.py` | huggingface.co/datasets/bones-studio/seed |
| PARC `dec_release` | `parc_g1.py` | huggingface.co/datasets/mxucg/PARC |
