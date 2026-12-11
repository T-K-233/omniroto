# Command line

The `roto` command solves clips from files and writes one npz per clip ([output.md](output.md)). Run it from the
checkout with `uv run`, for example `uv run roto one CLIP.bvh OUT.npz` ([installation.md](installation.md#steps)).

```
roto prepare --bones-seed BONES_SEED_DIR [--soma-x DIR] [--soma-rig RIG]
roto one CLIP.bvh OUT.npz [--stem STEM] [--summary FILE] [--robot ROBOT] [--soma-rig RIG] [--fps F] [--timeout S]
roto run --stems STEMS.txt --bvh-root BVH_ROOT --out OUT --workers N [--robot ROBOT] [--soma-rig RIG] [--fps F]
         [--force] [--limit N]
roto parc CLIP.pkl OUT.npz [--stem STEM] [--summary FILE] [--robot ROBOT] [--fps F] [--timeout S]
roto run_parc --release RELEASE --out OUT --workers N [--robot ROBOT] [--fps F] [--force] [--limit N]
```

| command | does |
|---|---|
| `prepare` | builds the SOMA rig at the uniform shape of BONES-SEED from your BONES-SEED download, once ([installation.md](installation.md#soma-rig)) |
| `one` | one SOMA BVH clip |
| `run` | every clip of a stem list, each with `one` in its own child process |
| `parc` | one PARC clip on its block terrain |
| `run_parc` | every original clip of a PARC release, each with `parc` in its own child process |

[sources.md](sources.md) gives the input files of each command. The `roto-omni` command of OmniRoto mode solves one
clip with objects ([omniroto.md](omniroto.md#command-line)).

## Options

- `--robot ROBOT`: a name of `roto.ROBOTS` (the checkout's `assets/<name>`) or an asset directory path such as
  `./<name>` ([robots.md](robots.md)). Default `a3_ultra_t3d0`.
- `--soma-rig RIG` (`prepare`, `one`, `run`): the SOMA rig file that `prepare` writes and `one` reads. Default
  `$XDG_CACHE_HOME/roto/soma_rig.npz` (`~/.cache/roto/soma_rig.npz`). `run` passes it to each child.
- `--bones-seed DIR` (`prepare`): the BONES-SEED download directory, which holds
  `soma_shapes/soma_base_fit_mhr_params.npz`. `--soma-x DIR`: the SOMA-X assets; default: download those of the
  installed py-soma-x.
- `--stem STEM`: the clip name in its output and summary line. Default: the input name without `.bvh` or `.pkl`.
- `--summary FILE`: append the summary line of the clip to FILE ([output.md](output.md#summary-lines)).
- `--fps F`: the output frame rate ([formulation.md](formulation.md#sources)). Default 30.
- `--timeout S` (`one`, `parc`): end the process with SIGALRM after S seconds.
- `--force` (`run`, `run_parc`): solve clips whose output exists. `--limit N`: the first N clips.
- `roto --version`: print the version.

## Drivers

A stem of `run` is `<date>__<key>`, one per line (a key may contain a space). Its BVH is
`BVH_ROOT/<date>/<key>.bvh`, and its output `OUT/<date>/<key>.npz`. BVH_ROOT is the tree `soma_uniform/bvh/` of the
BONES-SEED release ([sources.md](sources.md#soma-bvh-bones-seed)). The stems of every clip of the tree:

```
(cd BVH_ROOT && for f in */*.bvh; do k=${f#*/}; echo "${f%%/*}__${k%.bvh}"; done) > STEMS.txt
```

A clip `<category>/<name>.pkl` of `run_parc` has the stem `<category>__<name>` and the output
`OUT/<category>/<name>.npz`.

`run` and `run_parc` (`cli.drive`) run each clip in a child process with a timeout of the larger of 90 min and 0.9 s
per output frame. The child gets the same timeout, so it ends even when its driver dies. The children fork from one
server process that has imported the solver and loaded the robot, the SOMA rig and the git state of `versions`, so a
clip does not pay for the interpreter, the imports, the model, the rig or git (on Linux; elsewhere, or when the server
cannot start, each child starts its own interpreter). The server reports each child's end at once (by its pidfd), and
the driver then starts the next clip. The server, and so every child, gets `OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS`
and `MKL_NUM_THREADS` at 1 where the environment does not set them.

`--workers N` is both the most children at once and the cores they share. The clips start longest first. A clip
gets one thread, or, when it is long against the run, the fewest threads that bring it under the run's expected
time, at most 16 (`cli.allot`: a clip's time taken as its frames, and on k threads as 1 + 0.3 (k - 1) of that over
k); the clips of several threads fit in N together, and the threads of the running children stay within N. So a
long run solves one clip per core, the most clips per hour, and a run with a few long clips spreads the cores over
them. Once every clip has started,
each core a finished clip frees goes to the clips still running, the longest running first: a clip reads its thread
count (`ROTO_THREADS_FILE`) at each SQP iteration. The thread count changes no bit of a solution. Where the
environment sets `ROTO_THREADS`, every child runs that many threads and keeps them.

The drivers skip clips whose output exists, so a stopped run resumes. They write
every output through a temporary file and a rename, append each summary line to `OUT/summary.jsonl`, and print
throughput and ETA. A running child holds an exclusive lock on its log `OUT/logs/<stem>.log`, so drivers that share
`OUT` never solve one clip twice at once. The log of a failed clip stays.

`run` reads every BVH header at the start, a few minutes for 130k clips. A resume retries the failed clips, and each
timeout costs at least 90 min. A long run, detached from the terminal:

```
setsid nohup roto run --stems STEMS.txt --bvh-root BVH_ROOT --out OUT --workers 64 > OUT.log 2>&1 &
```

## Exit codes

- 2, before any work: a missing input path (the input, `--release` or its `initial/`, `--stems`, `--bvh-root`, the
  robot directory or one of its files, `parc_targets.npz` for `parc` and `run_parc`), with the line
  `roto <command>: <path>: not found`, which lists the robot names for a `--robot` that is neither a name nor a
  directory and names the source checkout for a name without its directory; or a `--workers`, `--limit` or
  `--timeout` below 1.
- 2, `prepare`: a `--bones-seed` directory without `soma_shapes/soma_base_fit_mhr_params.npz` or another missing
  file, with the line `roto prepare: <path>: ...`; or a module of the dependency group `prepare` missing, with the
  line `roto prepare: no module <name>` and the install command of the group.
- 1: a stem list with a line that is not `<date>__<key>`. The message names the file, the count of such lines and the
  first one.
- 1, after the run: `run` or `run_parc` with a failed clip or a missing input. Its summary line holds the status, and
  the progress line of a missing input names its path.
- Any other error ends the command with a traceback.
