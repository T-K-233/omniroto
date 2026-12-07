#!/usr/bin/env python3
"""Time two code trees on the same clips, interleaved, end to end (docs/development.md, Speed).

    scripts/bench.py run CLIPS OUT.jsonl --base CODE ENVSH --cand CODE ENVSH [--repeats 3] [--cores LIST]
    scripts/bench.py report OUT.jsonl

CLIPS has one clip per line, ``CELL NAME ARGS...``: ARGS are the arguments of ``python -m roto.cli``, or a script
path ending in .py and its arguments. ``{code}`` in ARGS is the code tree of the run, ``{out}`` its output npz. Lines
starting with # are comments.

Each clip runs on one core of --cores (such as 160-255 or 0,2,4; default: the cores the process may use), base and
candidate in ABBA order, --repeats times each; clips run in parallel on separate cores. A run is the wall time of a
fresh interpreter: import, load, solve and output. Its environment is ENVSH sourced (it sets PY, a venv interpreter
holding the package of CODE, editable for a tree with roto._core), plus PYTHONPATH=CODE/src, one BLAS and OpenMP
thread and no GPU. Each run appends one JSON line to OUT.jsonl: cell, clip, side, repeat, core, wall_s, solve_s (the
solver's time_s), q_sha256 (sha256 of the qpos bytes) and rc.

report prints per clip the median base wall over the median candidate wall and whether all runs gave the same
q_sha256; per cell, the median, minimum and geometric mean of these ratios.
"""
import argparse
import hashlib
import json
import os
import statistics
import subprocess
import sys
import tempfile
import threading
import time

import numpy as np


def cores_of(spec: str) -> list[int]:
    out = []
    for part in spec.split(","):
        lo, _, hi = part.partition("-")
        out += list(range(int(lo), int(hi or lo) + 1))
    return out


def available_gb() -> int:
    """Available memory in GB (free -g)."""
    out = subprocess.run(["free", "-g"], capture_output=True, text=True, check=True).stdout
    return int(out.split("\n")[1].split()[6])


def env_of(envsh: str, code: str) -> dict:
    out = subprocess.run(["bash", "-c", f'source "{envsh}" > /dev/null && env -0'], capture_output=True, check=True)
    env = dict(kv.split("=", 1) for kv in out.stdout.decode().split("\0") if "=" in kv)
    env.update(PYTHONPATH=f"{code}/src", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
               CUDA_VISIBLE_DEVICES="")
    return env


def one_run(clip: dict, side: dict, rep: int, core: int, tmp: str) -> dict:
    out = os.path.join(tmp, f"{clip['cell']}.{clip['name']}.{side['name']}.{rep}.npz")
    args = [a.replace("{code}", side["code"]).replace("{out}", out) for a in clip["args"]]
    cmd = [side["py"], "-P", *args] if args[0].endswith(".py") else [side["py"], "-m", "roto.cli", *args]
    t = time.perf_counter()
    r = subprocess.run(["taskset", "-c", str(core), *cmd], env=side["env"], capture_output=True, text=True)
    wall = time.perf_counter() - t
    row = dict(cell=clip["cell"], clip=clip["name"], side=side["name"], repeat=rep, core=core, wall_s=round(wall, 3),
               solve_s=None, q_sha256=None, rc=r.returncode)
    if r.returncode == 0 and os.path.exists(out):
        z = np.load(out)
        row["q_sha256"] = hashlib.sha256(z["qpos"].tobytes()).hexdigest()
        row["solve_s"] = json.loads(str(z["info"])).get("time_s")
        os.remove(out)
    else:
        row["stderr"] = r.stderr[-2000:]
    return row


def run(a) -> None:
    sides = []
    for name, (code, envsh) in (("base", a.base), ("cand", a.cand)):
        code = os.path.abspath(code)
        env = env_of(envsh, code)
        sides.append(dict(name=name, code=code, env=env, py=env.get("PY", sys.executable)))
    clips = []
    for line in open(a.clips):
        if line.strip() and not line.startswith("#"):
            cell, name, *args = line.split()
            clips.append(dict(cell=cell, name=name, args=args))
    print(f"bench.py: {len(clips)} clips, {a.repeats} repeats per side, {available_gb()} GB available",
          flush=True)
    lock = threading.Lock()
    free = cores_of(a.cores) if a.cores else sorted(os.sched_getaffinity(0))
    log = open(a.out, "a")

    def clip_runs(clip, core):
        order = [sides[(k + k // 2) % 2] for k in range(2 * a.repeats)]   # A B B A A B B A ...
        for k, side in enumerate(order):
            row = one_run(clip, side, k // 2, core, tmp)
            with lock:
                log.write(json.dumps(row) + "\n")
                log.flush()
        with lock:
            free.append(core)

    with tempfile.TemporaryDirectory(prefix="bench.") as tmp:
        threads = []
        for clip in sorted(clips, key=lambda c: c["cell"]):
            while True:
                with lock:
                    core = free.pop(0) if free else None
                if core is not None:
                    break
                time.sleep(1)
            threads.append(threading.Thread(target=clip_runs, args=(clip, core)))
            threads[-1].start()
        for th in threads:
            th.join()
    report(a.out)


def report(path: str) -> None:
    rows = [json.loads(line) for line in open(path)]
    by = {}
    for r in rows:
        by.setdefault((r["cell"], r["clip"]), {}).setdefault(r["side"], []).append(r)
    cells = {}
    print(f"{'cell':10s} {'clip':60s} {'base s':>8s} {'cand s':>8s} {'ratio':>6s}  same q")
    for (cell, clip), sides in sorted(by.items()):
        base, cand = sides.get("base", []), sides.get("cand", [])
        ok = [r for r in base + cand if r["rc"] == 0]
        if not base or not cand or len(ok) < len(base + cand):
            print(f"{cell:10s} {clip:60s} failed runs: {len(base + cand) - len(ok)}")
            continue
        mb, mc = statistics.median(r["wall_s"] for r in base), statistics.median(r["wall_s"] for r in cand)
        same = len({r["q_sha256"] for r in ok}) == 1
        cells.setdefault(cell, []).append(mb / mc)
        print(f"{cell:10s} {clip[:60]:60s} {mb:8.1f} {mc:8.1f} {mb / mc:6.3f}  {'yes' if same else 'NO'}")
    print(f"\n{'cell':10s} {'clips':>5s} {'median':>7s} {'min':>7s} {'geomean':>7s}")
    for cell, rs in cells.items():
        g = float(np.exp(np.mean(np.log(rs))))
        print(f"{cell:10s} {len(rs):5d} {statistics.median(rs):7.3f} {min(rs):7.3f} {g:7.3f}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("clips")
    r.add_argument("out")
    r.add_argument("--base", nargs=2, required=True, metavar=("CODE", "ENVSH"))
    r.add_argument("--cand", nargs=2, required=True, metavar=("CODE", "ENVSH"))
    r.add_argument("--repeats", type=int, default=3)
    r.add_argument("--cores")
    p = sub.add_parser("report")
    p.add_argument("out")
    a = ap.parse_args()
    if a.cmd == "run":
        run(a)
    else:
        report(a.out)


if __name__ == "__main__":
    main()
