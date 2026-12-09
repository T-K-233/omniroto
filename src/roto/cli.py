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
import select
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import time
import traceback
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
MAX_CLIP_THREADS = 16   # the most threads a driver gives one clip: past them a clip gains little
SERIAL = 0.3            # the share of a clip's time that more threads do not shorten (``allot``)
FORK_SERVER = True      # a driver forks its children from a preloaded server (``Children``) where the platform has one
SERVER_START_S = 600.0  # s, the longest wait for the fork server to load the robot


def allot(frames: list[int], workers: int) -> list[int]:
    """Threads of each clip of a driver on ``workers`` cores, a clip's time on one thread taken as its frames and on k
    threads as 1 + SERIAL (k - 1) of that over k (Amdahl's law): for the least target time at which the core time
    (each clip its time on k threads times k) fits in ``workers`` times the target and the clips of more than one
    thread, which start first, fit in the cores together, each clip gets the fewest threads that bring it under the
    target, at most MAX_CLIP_THREADS and ``workers`` (the most for a clip that no count brings under). A long run
    keeps one thread per clip, which loses nothing to Amdahl; a run of few clips spreads the cores over its long
    clips. The threads change no bit of a solution."""
    f = np.asarray(frames, dtype=float)
    most = min(MAX_CLIP_THREADS, workers)

    def counts(target: float) -> np.ndarray:
        room = target - SERIAL * f   # f (1 - SERIAL) / k + SERIAL f <= target
        with np.errstate(divide="ignore", invalid="ignore"):
            k = np.where(room > 0, np.ceil(f * (1 - SERIAL) / room), most)
        return np.clip(np.where(f <= target, 1, k), 1, most).astype(int)

    lo, hi = 0.0, max(float(f.sum()), 1.0)   # at hi every clip has one thread and the core time fits
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        k = counts(mid)
        if (f * (1 + SERIAL * (k - 1))).sum() <= workers * mid and k[k > 1].sum() <= workers:
            hi = mid
        else:
            lo = mid
    return counts(hi).tolist()


def preload(robot: str, rig: str | None = None) -> None:
    """Import the solver and load ``robot`` with the tables of its model (``kin.per_model``), the SOMA rig ``rig``
    (``soma.load_rig``) and the git state of the outputs' versions (``clip.GIT``: the children run the code imported
    here), so a child forked after this starts with them."""
    from . import collision, kin
    from .retarget import clip, contacts, mesh, objects, qa, solver, warm  # noqa: F401
    model = kin.load_model(load_robot(robot).model_path)
    collision.tree_pairs(model)
    qa.hull_points(model)
    if rig:
        soma.load_rig(rig)
    clip.GIT = clip.git_state()


def _child(argv: list[str], fd: int, threads: int, threads_file: str | None) -> None:
    """The body of a forked child: ``main(argv)`` with stdout and stderr on the file descriptor ``fd``, ``threads``
    threads and the thread file ``threads_file`` (``roto.threads``), then exit with its code (1 on an exception, the
    code of a SystemExit)."""
    rc = 1
    try:
        os.dup2(fd, 1)
        os.dup2(fd, 2)
        os.close(fd)
        os.environ["ROTO_THREADS"] = str(threads)
        if threads_file:
            os.environ["ROTO_THREADS_FILE"] = threads_file
        rc = main(argv) or 0
    except SystemExit as e:
        rc = e.code if isinstance(e.code, int) else int(e.code is not None)
    except BaseException:
        traceback.print_exc()
    finally:
        try:
            sys.stdout.flush()
            sys.stderr.flush()
        finally:
            os._exit(rc)


def serve(fd: int, robot: str, rig: str = "") -> None:
    """The fork server of a driver (``Children``) on the socket ``fd``: ``preload(robot, rig)``, then per request
    (JSON argv, threads and thread file, with the child's log as the one passed file descriptor) fork a child
    (``_child``) and answer its pid; report each child's exit code (as subprocess gives it: minus the signal) as soon
    as it ends, which its pidfd tells (every 0.05 s by polling where the system has no pidfd). Ends when the driver
    closes the socket; children still running end at their own timeouts."""
    sock = socket.socket(fileno=fd)
    os.environ["ROTO_THREADS"] = "1"   # no OpenMP thread pool in the server: a forked child starts its own
    preload(robot, rig or None)
    sock.send(b'{"ready": true}')
    waiting, polled = {}, set()   # pidfd -> pid of a child; the children without a pidfd

    def ended(pid: int, status: int) -> None:
        sock.send(json.dumps({"exit": pid, "rc": os.waitstatus_to_exitcode(status)}).encode())

    try:
        while True:
            ready = select.select([sock, *waiting], [], [], 0.05 if polled else None)[0]
            if sock in ready:
                msg, fds, _, _ = socket.recv_fds(sock, 1 << 20, 1)
                if not msg:
                    return
                req = json.loads(msg)
                pid = os.fork()
                if pid == 0:
                    sock.close()
                    for k in waiting:
                        os.close(k)
                    _child(req["argv"], fds[0], req["threads"], req["threads_file"])
                os.close(fds[0])
                try:
                    waiting[os.pidfd_open(pid)] = pid
                except (AttributeError, OSError):   # no pidfd_open (before Linux 5.3)
                    polled.add(pid)
                sock.send(json.dumps({"started": pid}).encode())
            for k in ready:
                if k is not sock:
                    pid = waiting.pop(k)
                    os.close(k)
                    ended(*os.waitpid(pid, 0))
            for pid in list(polled):
                got, status = os.waitpid(pid, os.WNOHANG)
                if got:
                    polled.discard(pid)
                    ended(got, status)
    except (BrokenPipeError, ConnectionResetError):   # the driver is gone
        return


class Forked(NamedTuple):
    """A child of the fork server."""

    pid: int


class Children:
    """The child processes of a driver, each running ``roto`` with an argv: forked from a server that has imported
    the solver and loaded the robot (``serve``) where the platform and ``FORK_SERVER`` allow it and the server starts,
    else started with subprocess.Popen. A child's stdout and stderr are its clip's log, and it holds the log's lock.
    The server, and a Popen child, get ``env``; the server preloads ``robot`` and the SOMA rig ``rig``."""

    def __init__(self, robot: str, env: dict, rig: str | None = None):
        self.env, self.sock, self.server, self.exits = env, None, None, {}
        if not (FORK_SERVER and sys.platform == "linux"):
            return
        mine, theirs = socket.socketpair(socket.AF_UNIX, socket.SOCK_SEQPACKET)
        try:
            self.server = subprocess.Popen(
                [sys.executable, "-c", "import sys; from roto.cli import serve; serve(int(sys.argv[1]), *sys.argv[2:])",
                 str(theirs.fileno()), robot, rig or ""], pass_fds=[theirs.fileno()], env=env, stdin=subprocess.DEVNULL)
            theirs.close()
            self.sock = mine
            if self._next(SERVER_START_S) != {"ready": True}:
                raise OSError("the fork server did not start")
        except (OSError, ValueError) as e:
            self._drop(e, kill=True)

    def _drop(self, why: Exception, kill: bool = False) -> None:
        """Start every later child with its own interpreter. The server ends when its socket closes (``kill``: at
        once); children it forked run on, and their exit codes are lost (``poll``)."""
        print(f"fork server: {why}; starting each child with its own interpreter", flush=True)
        if self.sock is not None:
            self.sock.close()
        if self.server is not None and kill:
            self.server.kill()
            self.server.wait()
        self.sock = None

    def _next(self, timeout: float | None) -> dict | None:
        """The next message of the server other than an exit (those go to ``exits``), or None when none comes within
        ``timeout`` s (None: wait for it)."""
        end = None if timeout is None else time.monotonic() + timeout
        while select.select([self.sock], [], [], None if end is None else max(0.0, end - time.monotonic()))[0]:
            msg = self.sock.recv(1 << 16)
            if not msg:
                raise OSError("the fork server ended")
            m = json.loads(msg)
            if "exit" not in m:
                return m
            self.exits[m["exit"]] = m["rc"]
        return None

    def start(self, argv: list[str], log: TextIO, threads: int, threads_file: str | None = None):
        """Start a child on ``argv`` with ``threads`` threads and the thread file ``threads_file`` -> its handle (with
        ``pid``)."""
        if self.sock is not None:
            req = {"argv": argv, "threads": threads, "threads_file": threads_file}
            try:
                socket.send_fds(self.sock, [json.dumps(req).encode()], [log.fileno()])
                m = self._next(None)
                return Forked(m["started"])
            except (OSError, KeyError, TypeError) as e:
                self._drop(e)
        env = {**self.env, "ROTO_THREADS": str(threads)}
        if threads_file:
            env["ROTO_THREADS_FILE"] = threads_file
        return subprocess.Popen([sys.executable, "-m", "roto.cli", *argv], stdout=log, stderr=subprocess.STDOUT,
                                env=env)

    LOST = "lost"   # ``poll`` of a forked child that has ended after its server was dropped: no exit code

    def wait(self, timeout: float) -> None:
        """Return once a forked child has ended (at once when one has and ``poll`` has not taken it), else after
        ``timeout`` s; ``timeout`` s with Popen children, which tell nobody when they end."""
        if self.exits:
            return
        if self.sock is None:
            time.sleep(timeout)
            return
        try:
            if select.select([self.sock], [], [], timeout)[0]:
                self._next(0.0)
        except OSError as e:
            self._drop(e)

    def poll(self, child) -> int | str | None:
        """The exit code of ``child`` (minus the signal that ended it), None while it runs, or LOST."""
        if not isinstance(child, Forked):
            return child.poll()
        if self.sock is not None and child.pid not in self.exits:
            try:
                self._next(0.0)
            except OSError as e:
                self._drop(e)
        if child.pid in self.exits:
            return self.exits.pop(child.pid)
        if self.sock is None:   # nobody reports this child: it has ended when its pid is gone
            try:
                os.kill(child.pid, 0)
            except ProcessLookupError:
                return self.LOST
        return None

    def kill(self, child) -> None:
        """Kill ``child`` and wait until it is gone."""
        if not isinstance(child, Forked):
            child.kill()
            child.wait()
            return
        try:
            os.kill(child.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        try:
            while self.sock is not None and child.pid not in self.exits:
                self._next(1.0)
        except OSError as e:
            self._drop(e)
        self.exits.pop(child.pid, None)

    def close(self) -> None:
        if self.sock is not None:
            self.sock.close()
            self.sock = None
        if self.server is not None:
            self.server.wait()
            self.server = None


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
          robot: str, rig: str | None = None) -> int:
    """Solve the ``jobs`` whose output does not exist (all with ``force``), each in its own child process, at most
    ``workers`` at once, so a native crash or a timeout loses only that clip; return the count of failed clips and
    missing inputs. A clip's timeout is max(TIMEOUT_MIN_S, TIMEOUT_S_PER_FRAME x frames), frames = ``clip_frames`` at
    the robot's ``scale``; the child gets it as ``--timeout`` and ends itself there even when the driver is gone. Every
    finished clip appends one line to OUT/summary.jsonl: the child for a solved clip, after its output is in place; the
    driver for a failed clip or a missing input (status missing_<kind>). The child's log OUT/logs/<stem>.log is the
    clip's claim (``claim``) and stays when the clip fails. Progress lines name the clips by ``noun``.

    ``workers`` is also the core budget: the clips start longest first, each with the threads of ``allot``, and the
    threads of the running children stay within ``workers``. Once every clip has started, the cores that clips free
    go to the clips still running, the longest running first (up to MAX_CLIP_THREADS each), through each child's
    thread file (``roto.threads``). Where the environment sets ROTO_THREADS, every child runs that many and keeps
    them. The children fork from a server that has loaded the robot and the SOMA rig ``rig`` (``Children``); the
    server, and so every child, gets the environment with ``CHILD_THREADS`` for the variables it does not set. The
    driver starts the next clip as soon as a child ends."""
    (out / "logs").mkdir(parents=True, exist_ok=True)
    summary = out / "summary.jsonl"
    todo = [(j, clip_frames(j.source, scale)) for j in jobs if force or not j.dst.exists()]
    todo.sort(key=lambda jf: -jf[1])   # longest first: the run does not end on one long clip
    fixed = os.environ.get("ROTO_THREADS", "").strip()
    threads = ([max(1, min(workers, int(fixed)))] * len(todo) if fixed.isdigit()
               else allot([f for _, f in todo], workers))
    total_frames, n_jobs = sum(f for _, f in todo), len(todo)
    print(f"{len(jobs)} {noun}, {len(jobs) - n_jobs} done already, {n_jobs} to run ({total_frames} frames), "
          f"{workers} workers", flush=True)
    children = Children(robot, {**CHILD_THREADS, **os.environ}, rig) if n_jobs else None
    files = None if fixed.isdigit() or not n_jobs else tempfile.mkdtemp(prefix="roto-threads-")
    running, done, failed, frames_done, t_start, busy = {}, 0, 0, 0, time.monotonic(), 0
    serial = iter(range(n_jobs))   # thread file names
    pending = list(reversed([(*jf, n) for jf, n in zip(todo, threads)]))
    while pending or running:
        while pending and (not running or busy + pending[-1][2] <= workers):
            (stem, source, dst, argv), frames, n = pending.pop()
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
            tf = None if files is None else os.path.join(files, str(next(serial)))
            if tf is not None:
                write_threads(tf, n)
            p = children.start([*argv, "--stem", stem, "--summary", str(summary), "--robot", robot, "--timeout",
                                str(math.ceil(limit))], fh, n, tf)
            running[p] = (stem, dst, frames, log, fh, time.monotonic(), limit, n, tf)
            busy += n
        if files is not None and not pending and busy < workers:
            busy += spread(running, workers - busy)
        children.wait(0.1 if children.sock is None else 1.0)   # the timeouts are checked at least once a second
        for p in list(running):
            stem, dst, frames, log, fh, t0, limit, n, tf = running[p]
            rc = children.poll(p)
            if rc is None and time.monotonic() - t0 < limit:
                continue
            if rc is Children.LOST:   # a solved clip has its output and its summary line from the child
                rc = 0 if dst.exists() else -signal.SIGKILL
            if rc is None:
                children.kill(p)
            del running[p]
            busy -= n
            if tf is not None:
                Path(tf).unlink(missing_ok=True)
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
    if children is not None:
        children.close()
    if files is not None:
        shutil.rmtree(files, ignore_errors=True)
    return failed


def write_threads(path: str, n: int) -> None:
    """Put ``n`` in the thread file ``path`` of a child (``roto.threads``), atomically."""
    with open(f"{path}.tmp", "w") as f:
        f.write(f"{n}\n")
    os.replace(f"{path}.tmp", path)


def spread(running: dict, free: int) -> int:
    """Give ``free`` cores to the children of ``running`` (a driver's: index 5 the start time, 7 the threads, 8 the
    thread file), one at a time to each in turn, the longest running first, up to MAX_CLIP_THREADS each; rewrite the
    thread files that changed -> the cores given."""
    order = sorted((p for p in running if running[p][7] < MAX_CLIP_THREADS), key=lambda p: running[p][5])
    more = dict.fromkeys(order, 0)
    given = 0
    while given < free and order:
        for p in list(order):
            if given == free:
                break
            more[p] += 1
            given += 1
            if running[p][7] + more[p] >= MAX_CLIP_THREADS:
                order.remove(p)
    for p, k in more.items():
        if k:
            e = running[p]
            running[p] = (*e[:7], e[7] + k, e[8])
            write_threads(e[8], e[7] + k)
    return given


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
    return drive(jobs, scale, "stems", "bvh", out, args.workers, args.force, args.robot, str(args.soma_rig))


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
        p.add_argument("--workers", type=positive, required=True,
                       help="child processes at once and the cores they share")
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
