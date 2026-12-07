"""Retarget human motion clips onto a MuJoCo robot.

    roto prepare --bones-seed DIR [--soma-x DIR] [--soma-rig RIG]
    roto run --stems FILE --bvh-root DIR --out DIR --workers N [--robot ROBOT] [--soma-rig RIG] [--force] [--limit N]
    roto one BVH OUT.npz [--stem STEM] [--summary FILE] [--robot ROBOT] [--soma-rig RIG] [--timeout S]
    roto parc CLIP_PKL OUT.npz [--stem STEM] [--summary FILE] [--robot ROBOT] [--timeout S]
    roto run_parc --release DIR --out DIR --workers N [--robot ROBOT] [--force] [--limit N]

prepare  builds the SOMA rig at the uniform shape of BONES-SEED from the user's BONES-SEED download (once)
run    solves every BONES-SEED SOMA BVH clip of a stem list, each in its own child process (one)
one    solves one SOMA BVH clip
parc   solves one PARC clip on its block terrain, the ground of the clip
run_parc  solves every original clip of a PARC release, each in its own child process (parc)

ROBOT is a robot name of roto.ROBOTS or the path of a robot asset directory; the help of a command lists the names.
The README describes the input files (section "Inputs") and the output files (section "Output").
"""
import argparse
import fcntl
import json
import math
import os
import pickle
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import NamedTuple, TextIO

import numpy as np

from . import __version__
from .datasets import parc, soma, timing
from .retarget.clip import solve_clip
from .retarget.problem import CHECKOUT_HINT, PARC_FILE, ROBOTS, SLOTS_FILE, SOMA_FILE, load_robot, robot_dir

# s per output frame: a margin above the solve time of BONES-SEED clips on the A3
TIMEOUT_S_PER_FRAME = 0.9
TIMEOUT_MIN_S = 5400.0   # s
# the OpenMP and BLAS threads of a driver's child where the environment does not set them: one clip per core
CHILD_THREADS = {"OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}


def clip_frames(path: Path, scale: float) -> int:
    """Output frame count (``timing.source_frames``) on a robot at the scale ``scale`` of an original PARC clip (.pkl)
    or of a BVH clip (any other file) by its header; 0 when the file cannot be read as one (the clip then gets
    TIMEOUT_MIN_S)."""
    try:
        if path.suffix == ".pkl":
            motion = parc.read_original(path)
            n, fps = len(motion.root_pos), motion.fps
        else:
            with open(path) as f:
                header = soma.read_bvh_header(f)
            n, fps = header[4], soma.frame_rate(header[5])
        return len(timing.source_frames(n, fps, scale)) if n else 0
    except (OSError, ValueError, IndexError, TypeError, EOFError, ZeroDivisionError, pickle.UnpicklingError):
        return 0


def append_summary(path: Path, rec: dict) -> None:
    """Append one JSON line under an exclusive file lock."""
    with open(path, "a") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        f.write(json.dumps(rec) + "\n")


def claim(log: Path) -> TextIO | None:
    """The clip's log, opened and exclusively locked, or None while another driver's child holds it. The child
    inherits the lock through its stdout, so the clip stays claimed until the child exits."""
    fh = open(log, "a")
    try:
        fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        fh.close()
        return None
    fh.truncate(0)
    return fh


class Job(NamedTuple):
    """One clip of a driver (``drive``)."""

    stem: str
    source: Path       # the input file of the clip
    dst: Path          # its output npz
    argv: list[str]    # the child's command after ``roto``, before --stem, --summary, --robot and --timeout


def drive(jobs: list[Job], scale: float, noun: str, kind: str, out: Path, workers: int, force: bool,
          robot: str) -> int:
    """Solve the ``jobs`` whose output does not exist (all with ``force``), each in its own child process, at most
    ``workers`` at once, so a native crash or a timeout loses only that clip; return the count of failed clips and
    missing inputs. A clip's timeout is max(TIMEOUT_MIN_S, TIMEOUT_S_PER_FRAME x frames), frames = ``clip_frames`` at
    the robot's ``scale``; the child gets it as ``--timeout`` and ends itself there even when the driver is gone. Every
    finished clip appends one line to OUT/summary.jsonl: the child for a solved clip, after its output is in place; the
    driver for a failed clip or a missing input (status missing_<kind>). The child's log OUT/logs/<stem>.log is the
    clip's claim (``claim``) and stays when the clip fails. A child gets the environment with ``CHILD_THREADS`` for
    the variables it does not set. Progress lines name the clips by ``noun``."""
    (out / "logs").mkdir(parents=True, exist_ok=True)
    summary = out / "summary.jsonl"
    todo = [(j, clip_frames(j.source, scale)) for j in jobs if force or not j.dst.exists()]
    total_frames, n_jobs = sum(f for _, f in todo), len(todo)
    print(f"{len(jobs)} {noun}, {len(jobs) - n_jobs} done already, {n_jobs} to run ({total_frames} frames), "
          f"{workers} workers", flush=True)
    running, done, failed, frames_done, t_start = {}, 0, 0, 0, time.monotonic()
    pending = list(reversed(todo))
    while pending or running:
        while pending and len(running) < workers:
            (stem, source, dst, argv), frames = pending.pop()
            if not source.exists():
                append_summary(summary, {"stem": stem, "status": f"missing_{kind}", kind: str(source)})
                done, failed = done + 1, failed + 1
                print(f"[{done}/{n_jobs}] missing {stem}  {source}  failed {failed}", flush=True)
                continue
            log = out / "logs" / f"{stem}.log"
            fh = claim(log)
            if fh is None or (not force and dst.exists()):   # another driver runs it or has finished it
                total_frames -= frames
                n_jobs -= 1
                if fh is not None:
                    fh.close()
                    log.unlink()
                continue
            limit = max(TIMEOUT_MIN_S, TIMEOUT_S_PER_FRAME * frames)
            p = subprocess.Popen([sys.executable, "-m", "roto.cli", *argv, "--stem", stem, "--summary", str(summary),
                                  "--robot", robot, "--timeout", str(math.ceil(limit))],
                                 stdout=fh, stderr=subprocess.STDOUT, env={**CHILD_THREADS, **os.environ})
            running[p] = (stem, dst, frames, log, fh, time.monotonic(), limit)
        time.sleep(0.5)
        for p in list(running):
            stem, dst, frames, log, fh, t0, limit = running[p]
            rc = p.poll()
            if rc is None and time.monotonic() - t0 < limit:
                continue
            if rc is None:
                p.kill()
                p.wait()
            del running[p]
            if rc == 0:   # the child appended its summary line
                status = "ok"
                log.unlink()
            else:
                status = "timeout" if rc in (None, -signal.SIGALRM) else ("crash" if rc < 0 else "error")
                Path(f"{dst}.tmp{p.pid}").unlink(missing_ok=True)
                append_summary(summary, dict(stem=stem, status=status, returncode=rc, frames=frames,
                                             seconds=round(time.monotonic() - t0, 2)))
                failed += 1
            fh.close()
            done += 1
            frames_done += frames
            el = time.monotonic() - t_start
            rate = frames_done / el
            eta = (total_frames - frames_done) / rate if rate > 0 else float("inf")
            print(f"[{done}/{n_jobs}] {status:7s} {stem}  failed {failed}  {done / el * 3600:.0f} clips/h  "
                  f"{rate:.1f} frames/s  elapsed {el / 3600:.2f} h  ETA {eta / 3600:.2f} h", flush=True)
    return failed


def run(args: argparse.Namespace) -> int:
    """Solve every stem of ``args.stems`` with ``one`` (``drive``; ``args.limit``: the first N). A stem is
    "<date>__<key>": its BVH is BVH_ROOT/<date>/<key>.bvh and its output OUT/<date>/<key>.npz."""
    scale = float(soma.bound_rig(load_robot(args.robot), args.soma_rig)["smpl_scale"])
    out = Path(args.out)
    stems = [s.strip() for s in Path(args.stems).read_text().splitlines() if s.strip()]   # a key may contain a space
    bad = [s for s in stems if "__" not in s]
    if bad:
        raise SystemExit(f"{args.stems}: {len(bad)} stems are not <date>__<key>, first {bad[0]!r}")
    jobs = []
    for s in stems[:args.limit]:
        date, key = s.split("__", 1)
        bvh, dst = Path(args.bvh_root) / date / f"{key}.bvh", out / date / f"{key}.npz"
        jobs.append(Job(s, bvh, dst, ["one", str(bvh), str(dst), "--soma-rig", str(args.soma_rig)]))
    return drive(jobs, scale, "stems", "bvh", out, args.workers, args.force, args.robot)


def run_parc(args: argparse.Namespace) -> int:
    """Solve every original clip of the PARC release ``args.release`` (``parc.original_clips``; ``args.limit``: the
    first N) with ``parc`` (``drive``). Clip <category>/<name>.pkl has the stem <category>__<name> and the output
    OUT/<category>/<name>.npz."""
    out = Path(args.out)
    jobs = []
    for c in parc.original_clips(args.release)[:args.limit]:
        dst = out / c.parent.name / f"{c.stem}.npz"
        jobs.append(Job(f"{c.parent.name}__{c.stem}", c, dst, ["parc", str(c), str(dst)]))
    return drive(jobs, float(load_robot(args.robot).parc["height_scale"]), "clips", "clip", out, args.workers,
                 args.force, args.robot)


def input_paths(args: argparse.Namespace):
    """The input files and directories of the command ``args.cmd`` in the order they are checked: the positional
    input, --release and its folder of originals, --stems, --bvh-root, then the robot asset directory
    (``robot_dir``), its npz files (parc_targets.npz for ``parc`` and ``run_parc``) and its MJCF."""
    for name in ("input", "release", "stems", "bvh_root"):
        if getattr(args, name, None):
            yield Path(getattr(args, name))
            if name == "release":
                yield Path(args.release) / parc.ORIGINAL_DIR
    if args.cmd in ("one", "run"):
        yield Path(args.soma_rig)
    robot = robot_dir(args.robot)
    yield from (robot, robot / SLOTS_FILE, robot / SOMA_FILE)
    if args.cmd in ("parc", "run_parc"):
        yield robot / PARC_FILE
    with np.load(robot / SLOTS_FILE) as z:
        yield robot / str(z["model_file"])


def positive(s: str) -> int:
    """An int of at least 1 (an argparse type)."""
    if int(s) < 1:
        raise argparse.ArgumentTypeError(f"{s} is less than 1")
    return int(s)


def main(argv: list[str] | None = None) -> int | None:
    """The ``roto`` command. ``run`` and ``run_parc`` return 1 when a clip failed or its input is missing, else 0."""
    ap = argparse.ArgumentParser(prog="roto", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--version", action="version", version=f"roto {__version__}")
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("prepare", help="build the SOMA rig of BONES-SEED from your BONES-SEED download (once)")
    b.add_argument("--bones-seed", required=True, metavar="DIR",
                   help=f"the BONES-SEED download directory, which holds {soma.SHAPE_FILE}")
    b.add_argument("--soma-x", metavar="DIR", help="SOMA-X assets (default: download those of the installed py-soma-x)")
    r = sub.add_parser("run", help="solve every stem of a list, one child process per clip")
    r.add_argument("--stems", required=True, help="file of stems, one <date>__<key> per line")
    r.add_argument("--bvh-root", required=True, help="directory of the BVH files: <date>/<key>.bvh of each stem")
    o = sub.add_parser("one", help="solve one SOMA BVH clip")
    c = sub.add_parser("parc", help="solve one PARC clip on its block terrain")
    q = sub.add_parser("run_parc", help="solve every original clip of a PARC release, one child process per clip")
    q.add_argument("--release", required=True, help="PARC dec_release directory")
    for p, unit, outputs in ((r, "stems", "<date>/<key>.npz of each stem"),
                             (q, "clips", "<category>/<name>.npz of each clip")):
        p.add_argument("--out", required=True, help=f"output directory: {outputs}, summary.jsonl and logs/<stem>.log")
        p.add_argument("--workers", type=positive, required=True, help="child processes at once")
        p.add_argument("--force", action="store_true", help="solve clips whose output exists")
        p.add_argument("--limit", type=positive, help=f"first N {unit} only")
    for p, name, text in ((o, "bvh", "SOMA BVH file of the clip"),
                          (c, "clip", "PARC clip file: an original of the release or a file with terrain")):
        p.add_argument("input", metavar=name, help=text)
        p.add_argument("out", help="output npz file")
    for p, note, default in ((o, " (run passes it to each child)", "the name of the input; a BVH file without .bvh"),
                             (c, " (run_parc passes it to each child)", "the name of the input without .pkl")):
        p.add_argument("--stem", help=f"stem written to the output and the summary line (default: {default})")
        p.add_argument("--summary", help="append the summary line of the clip to this file" + note)
    robots = f"robot name ({', '.join(ROBOTS)}) or asset directory with its MJCF, retarget_slots.npz, soma_targets.npz"
    for p, extra in ((r, ""), (o, ""), (c, " and parc_targets.npz"), (q, " and parc_targets.npz")):
        p.add_argument("--robot", metavar="ROBOT", default="a3_ultra_t3d0",
                       help=f"{robots}{extra} (default: a3_ultra_t3d0, the AgiBot A3 Ultra T3.0)")
    for p, note in ((b, "output file"), (r, "SOMA rig (run passes it to each child)"), (o, "SOMA rig")):
        p.add_argument("--soma-rig", metavar="RIG", default=soma.RIG, help=f"{note} (default: {soma.RIG})")
    for p, driver in ((o, "run"), (c, "run_parc")):
        p.add_argument("--timeout", type=positive, metavar="S",
                       help=f"end the process with SIGALRM after S seconds ({driver} passes the timeout of the clip)")
    args = ap.parse_args(argv)
    if args.cmd == "prepare":
        try:
            print(soma.prepare(args.bones_seed, args.soma_x, args.soma_rig))
        except FileNotFoundError as e:
            b.exit(2, f"{b.prog}: {e}\n")
        except ImportError as e:
            b.exit(2, f"{b.prog}: no module {e.name} (install the dependency group prepare: uv sync --group prepare)\n")
        return 0
    for path in input_paths(args):
        if not path.exists():
            hint = ""
            if path == robot_dir(args.robot):   # a --robot that is no directory
                hint = CHECKOUT_HINT if args.robot in ROBOTS else f"ROBOT: {', '.join(ROBOTS)} or an asset directory"
                hint = f" ({hint})"
            elif args.cmd in ("one", "run") and path == Path(args.soma_rig):
                hint = " (build it from your BONES-SEED download: roto prepare --bones-seed DIR)"
            sub.choices[args.cmd].exit(2, f"{sub.choices[args.cmd].prog}: {path}: not found{hint}\n")
    if getattr(args, "timeout", None):
        signal.alarm(args.timeout)
    if args.cmd in ("run", "run_parc"):
        return 1 if (run if args.cmd == "run" else run_parc)(args) else 0
    t0 = time.perf_counter()
    robot = load_robot(args.robot)
    clip = soma.load_clip(args.input, robot, args.soma_rig) if args.cmd == "one" else parc.load_clip(args.input, robot)
    rec = solve_clip(clip, robot, args.out, args.stem or clip.name, t0)
    if args.summary:
        append_summary(Path(args.summary), rec)
    print(json.dumps(rec), flush=True)


if __name__ == "__main__":
    sys.exit(main())
