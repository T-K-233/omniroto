"""The roto command end to end: run and resume, --force, --limit, input path checks, robot names, the threads of a
child and timeouts."""
import argparse
import itertools
import json
import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest

import conftest
import roto
from roto import cli
from roto.retarget import ROBOTS, clip
from roto.retarget.problem import REPO_ROOT


def test_run_one_clip_and_resume(tmp_path, model):
    stem = "000000__fixture clip__A001"
    (tmp_path / "bvh" / "000000").mkdir(parents=True)
    conftest.write_fixture_bvh(tmp_path / "bvh" / "000000" / "fixture clip__A001.bvh")
    (tmp_path / "bvh" / "000000" / "empty__A001.bvh").write_text("")
    (tmp_path / "stems.txt").write_text(f"{stem}\n000000__empty__A001\n000000__missing__A001\n")
    cmd = [sys.executable, "-m", "roto.cli", "run", "--stems", str(tmp_path / "stems.txt"), "--bvh-root",
           str(tmp_path / "bvh"), "--out", str(tmp_path / "out"), "--workers", "1", "--soma-rig", str(conftest.RIG)]
    r = subprocess.run(cmd, capture_output=True, text=True)
    missing = tmp_path / "bvh" / "000000" / "missing__A001.bvh"
    assert r.returncode == 1 and f"missing 000000__missing__A001  {missing}" in r.stdout
    rows = {r["stem"]: r["status"]
            for r in map(json.loads, (tmp_path / "out" / "summary.jsonl").read_text().splitlines())}
    assert rows == {stem: "ok", "000000__empty__A001": "error", "000000__missing__A001": "missing_bvh"}, rows
    assert sorted(p.name for p in (tmp_path / "out" / "000000").iterdir()) == ["fixture clip__A001.npz"]
    assert sorted(p.name for p in (tmp_path / "out" / "logs").iterdir()) == ["000000__empty__A001.log"]
    out_npz = tmp_path / "out" / "000000" / "fixture clip__A001.npz"
    conftest.check_fixture_output(out_npz, conftest.robot())
    z = np.load(out_npz)
    assert float(z["fps"]) == 30.0 and str(z["stem"]) == stem and len(z["joint_names"]) == model.njnt
    out = subprocess.run(cmd, capture_output=True, text=True).stdout
    assert "1 done already, 2 to run" in out
    assert len((tmp_path / "out" / "summary.jsonl").read_text().splitlines()) == 5


def test_a_missing_input_path_exits_with_code_2(tmp_path, capsys):
    bvh = conftest.write_fixture_bvh(tmp_path / "clip.bvh")
    (tmp_path / "robot").mkdir()
    (tmp_path / "soma_only").mkdir()   # a robot with the SOMA binding only
    for name in ("retarget_slots.npz", "soma_targets.npz"):
        shutil.copy(REPO_ROOT / "assets" / "unitree_g1" / name, tmp_path / "soma_only")
    for argv, path in ((["one", str(tmp_path / "no.bvh"), "o.npz"], tmp_path / "no.bvh"),
                       (["one", str(bvh), "o.npz", "--robot", str(tmp_path / "robot"), "--soma-rig", str(conftest.RIG)],
                        tmp_path / "robot" / "retarget_slots.npz"),
                       (["run_parc", "--release", str(tmp_path / "no"), "--out", str(tmp_path), "--workers", "1"],
                        tmp_path / "no"),
                       (["run_parc", "--release", str(tmp_path), "--out", str(tmp_path), "--workers", "1"],
                        tmp_path / "initial"),
                       (["parc", str(bvh), "o.npz", "--robot", str(tmp_path / "soma_only")],
                        tmp_path / "soma_only" / "parc_targets.npz")):
        with pytest.raises(SystemExit) as e:
            cli.main(argv)
        assert e.value.code == 2 and capsys.readouterr().err == f"roto {argv[0]}: {path}: not found\n"
    with pytest.raises(SystemExit) as e:
        cli.main(["one", str(bvh), "o.npz", "--soma-rig", str(tmp_path / "rig.npz")])
    hint = "(build it from your BONES-SEED download: roto prepare --bones-seed DIR)"
    assert e.value.code == 2 and capsys.readouterr().err == f"roto one: {tmp_path / 'rig.npz'}: not found {hint}\n"
    with pytest.raises(SystemExit) as e:
        cli.main(["run", "--stems", str(bvh), "--bvh-root", str(tmp_path), "--out", str(tmp_path), "--workers", "0"])
    assert e.value.code == 2 and "argument --workers: 0 is less than 1" in capsys.readouterr().err


def test_prepare_without_its_shape_file_or_its_group_exits_with_code_2(tmp_path, monkeypatch, capsys):
    """roto prepare on a directory without the BONES-SEED shape file, then without the modules of the dependency group
    prepare: exit 2 with one line each."""
    shape = tmp_path / "soma_shapes" / "soma_base_fit_mhr_params.npz"
    with pytest.raises(SystemExit) as e:
        cli.main(["prepare", "--bones-seed", str(tmp_path)])
    err = capsys.readouterr().err
    assert e.value.code == 2 and err.startswith(f"roto prepare: {shape}: not found") and err.count("\n") == 1
    shape.parent.mkdir()
    shape.touch()
    for name in ("soma", "soma.assets"):   # an import of py-soma-x raises ImportError
        monkeypatch.setitem(sys.modules, name, None)
    with pytest.raises(SystemExit) as e:
        cli.main(["prepare", "--bones-seed", str(tmp_path), "--soma-rig", str(tmp_path / "rig.npz")])
    err = capsys.readouterr().err
    assert e.value.code == 2 and err.startswith("roto prepare: no module soma") and err.count("\n") == 1
    assert "--group prepare" in err and not (tmp_path / "rig.npz").exists()


def test_robot_takes_a_name_or_an_asset_directory(tmp_path, monkeypatch, capsys):
    """--robot: a name of ROBOTS is the repo's asset directory, even with a directory of that name in the working
    directory; any other value is a path, and a missing one lists the names."""
    bvh = conftest.write_fixture_bvh(tmp_path / "clip.bvh")
    monkeypatch.chdir(tmp_path)
    Path("unitree_g1").mkdir()
    for robot, asset_dir in (("unitree_g1", REPO_ROOT / "assets" / "unitree_g1"), ("./unitree_g1", Path("unitree_g1"))):
        args = argparse.Namespace(cmd="one", input=str(bvh), robot=robot, soma_rig=conftest.RIG)
        assert list(itertools.islice(cli.input_paths(args), 3)) == [bvh, conftest.RIG, asset_dir]
    with pytest.raises(SystemExit) as e:
        cli.main(["one", str(bvh), "o.npz", "--robot", "g1", "--soma-rig", str(conftest.RIG)])
    assert e.value.code == 2
    assert capsys.readouterr().err == f"roto one: g1: not found (ROBOT: {', '.join(ROBOTS)} or an asset directory)\n"


def test_version_prints_the_package_version(capsys):
    with pytest.raises(SystemExit) as e:
        cli.main(["--version"])
    assert e.value.code == 0 and capsys.readouterr().out == f"roto {roto.__version__}\n"


def test_limit_keeps_the_first_n_stems(tmp_path, capsys):
    (tmp_path / "stems.txt").write_text("000000__a\n000000__b\n000000__c\n")
    argv = ["run", "--stems", str(tmp_path / "stems.txt"), "--bvh-root", str(tmp_path), "--out", str(tmp_path / "out"),
            "--workers", "1", "--soma-rig", str(conftest.RIG), "--limit"]
    assert cli.main([*argv, "2"]) == 1
    assert capsys.readouterr().out.startswith("2 stems, 0 done already, 2 to run")
    rows = [json.loads(s) for s in (tmp_path / "out" / "summary.jsonl").read_text().splitlines()]
    assert [(r["stem"], r["status"]) for r in rows] == [("000000__a", "missing_bvh"), ("000000__b", "missing_bvh")]
    with pytest.raises(SystemExit) as e:
        cli.main([*argv, "0"])
    assert e.value.code == 2 and "argument --limit: 0 is less than 1" in capsys.readouterr().err


def fake_run(tmp_path, monkeypatch, seconds: int, *extra: str) -> list[dict]:
    """Summary lines of ``run`` on one stem with a stand-in child that logs its arguments to calls.txt and its
    ``cli.CHILD_THREADS`` variables to threads.txt, and sleeps ``seconds``."""
    (tmp_path / "bvh" / "000000").mkdir(parents=True, exist_ok=True)
    conftest.write_fixture_bvh(tmp_path / "bvh" / "000000" / "clip.bvh")
    (tmp_path / "stems.txt").write_text("000000__clip\n")
    child = tmp_path / "child.sh"
    threads = " ".join(f"${k}" for k in cli.CHILD_THREADS)
    child.write_text(f'#!/bin/sh\necho "$@" >> {tmp_path / "calls.txt"}\n'
                     f'echo "{threads}" >> {tmp_path / "threads.txt"}\nexec sleep {seconds}\n')
    child.chmod(0o755)
    monkeypatch.setattr(sys, "executable", str(child))
    monkeypatch.setattr(cli, "FORK_SERVER", False)   # each child is the stand-in itself
    cli.main(["run", "--stems", str(tmp_path / "stems.txt"), "--bvh-root", str(tmp_path / "bvh"),
              "--out", str(tmp_path / "out"), "--workers", "1", "--soma-rig", str(conftest.RIG), *extra])
    summary = tmp_path / "out" / "summary.jsonl"
    return [json.loads(s) for s in summary.read_text().splitlines()] if summary.exists() else []


def test_force_solves_a_clip_whose_output_exists(tmp_path, monkeypatch, capsys):
    (tmp_path / "out" / "000000").mkdir(parents=True)
    (tmp_path / "out" / "000000" / "clip.npz").touch()
    fake_run(tmp_path, monkeypatch, 0)
    assert "1 done already, 0 to run" in capsys.readouterr().out and not (tmp_path / "calls.txt").exists()
    fake_run(tmp_path, monkeypatch, 0, "--force")
    assert "0 done already, 1 to run" in capsys.readouterr().out
    assert (tmp_path / "calls.txt").read_text().split()[:3] == ["-m", "roto.cli", "one"]


def test_a_child_runs_one_blas_thread_unless_the_environment_sets_it(tmp_path, monkeypatch):
    for k in cli.CHILD_THREADS:
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("MKL_NUM_THREADS", "4")
    fake_run(tmp_path, monkeypatch, 0)
    assert list(cli.CHILD_THREADS) == ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"]
    assert (tmp_path / "threads.txt").read_text().split() == ["1", "1", "4"]


def test_a_child_past_its_timeout_is_stopped(tmp_path, monkeypatch):
    monkeypatch.setattr(cli, "TIMEOUT_MIN_S", 1.0)
    monkeypatch.setattr(cli, "TIMEOUT_S_PER_FRAME", 0.0)
    rows = fake_run(tmp_path, monkeypatch, 30)
    assert [(r["status"], r["returncode"]) for r in rows] == [("timeout", None)] and rows[0]["seconds"] < 10
    assert (tmp_path / "calls.txt").read_text().split()[-2:] == ["--timeout", "1"]
    assert sorted(p.name for p in (tmp_path / "out" / "logs").iterdir()) == ["000000__clip.log"]


def test_a_child_ends_itself_at_its_timeout(tmp_path):
    bvh = conftest.write_fixture_bvh(tmp_path / "clip.bvh")
    code = "import sys, time; from roto import cli; cli.solve_clip = lambda *a: time.sleep(60); cli.main()"
    r = subprocess.run([sys.executable, "-c", code, "one", str(bvh), str(tmp_path / "o.npz"), "--timeout", "1",
                        "--soma-rig", str(conftest.RIG)], timeout=50)
    assert r.returncode == -signal.SIGALRM


def test_a_clip_gets_threads_only_when_it_is_longer_than_its_share_of_the_cores():
    """``allot``: one thread per clip in a long run; a clip over its share of the cores gets more, a longer clip never
    fewer than a shorter one, the clips of several threads fit in the cores together, and the run (its longest clip
    or its core time over the cores) takes no longer than with one thread per clip."""
    assert cli.allot([100] * 1000, 64) == [1] * 1000                     # a long run: one clip per core
    assert cli.allot([0, 0], 8) == [1, 1] and cli.allot([7], 1) == [1] and cli.allot([50, 50], 3) == [1, 1]
    assert cli.allot([10_000, 10], 64) == [cli.MAX_CLIP_THREADS, 1]      # past 1 / SERIAL shares: the most
    assert cli.allot([300, 100, 100], 10) == [8, 1, 1]
    rng = np.random.default_rng(0)
    for _ in range(50):
        frames, workers = rng.integers(1, 3000, size=int(rng.integers(1, 40))).tolist(), int(rng.integers(1, 130))
        k = np.array(cli.allot(frames, workers))
        f = np.array(frames, dtype=float)
        assert ((1 <= k) & (k <= min(cli.MAX_CLIP_THREADS, workers))).all()
        assert (k[f <= f.sum() / workers] == 1).all()                    # under its share: one thread
        o = np.argsort(f, kind="stable")
        assert (np.diff(k[o]) >= 0).all()                                # longer clips, as many threads or more
        core = f * (1 + cli.SERIAL * (k - 1))                           # a clip's time on k threads, times k
        span = max((core / k).max(), core.sum() / workers)
        assert span <= max(f.max(), f.sum() / workers) * (1 + 1e-9)      # no longer than one thread per clip
        assert k[k > 1].sum() <= workers                                 # the clips of several threads together


def test_freed_cores_go_to_the_longest_running_clips_in_turn(tmp_path):
    """``spread``: one core at a time to each running clip, the longest running first, none past MAX_CLIP_THREADS;
    each changed thread file holds the new count."""
    def child(start, n, name):
        cli.write_threads(str(tmp_path / name), n)
        return (name, None, 0, None, None, start, 0.0, n, str(tmp_path / name))
    running = {"a": child(5.0, 1, "a"), "b": child(1.0, 2, "b"), "c": child(3.0, cli.MAX_CLIP_THREADS, "c")}
    assert cli.spread(running, 3) == 3
    assert [running[k][7] for k in "abc"] == [2, 4, cli.MAX_CLIP_THREADS]
    assert [(tmp_path / k).read_text() for k in "abc"] == ["2\n", "4\n", f"{cli.MAX_CLIP_THREADS}\n"]
    assert cli.spread(running, 100) == 2 * cli.MAX_CLIP_THREADS - 6
    assert [running[k][7] for k in "abc"] == [cli.MAX_CLIP_THREADS] * 3 and cli.spread(running, 5) == 0


def stalled_clip(tmp_path, name: str, timeout: int):
    """argv of ``one`` on a FIFO that no one writes (the child blocks reading it) and the clip's claimed log."""
    fifo = tmp_path / f"{name}.bvh"
    os.mkfifo(fifo)
    log = cli.claim(tmp_path / f"{name}.log")
    return ["one", str(fifo), str(tmp_path / f"{name}.npz"), "--soma-rig", str(conftest.RIG), "--timeout",
            str(timeout)], log


@pytest.mark.skipif(sys.platform != "linux", reason="the fork server runs on Linux")
def test_the_fork_server_ends_kills_and_keeps_the_claims_of_its_children(tmp_path):
    """A forked child ends itself at its timeout, and the driver's wait returns as soon as it has; a killed one is
    gone at once; each holds the lock of its own log and of no other, so a clip's claim ends with its child."""
    children = cli.Children("a3_ultra_t3d0", {**cli.CHILD_THREADS, **os.environ}, str(conftest.RIG))
    try:
        assert children.sock is not None
        argv_a, log_a = stalled_clip(tmp_path, "a", 1)
        argv_b, log_b = stalled_clip(tmp_path, "b", 100)
        a = children.start(argv_a, log_a, 1)
        b = children.start(argv_b, log_b, 2)
        assert isinstance(a, cli.Forked) and isinstance(b, cli.Forked)
        log_a.close(), log_b.close()
        assert cli.claim(tmp_path / "a.log") is None and cli.claim(tmp_path / "b.log") is None
        time.sleep(3)   # a ends at its timeout: its exit comes before the answer to the next start
        argv_c, log_c = stalled_clip(tmp_path, "c", 1)
        c = children.start(argv_c, log_c, 1)
        log_c.close()
        assert isinstance(c, cli.Forked) and children.sock is not None
        assert children.poll(a) == -signal.SIGALRM
        t0 = time.monotonic()
        children.wait(60.0)   # c ends at its timeout of 1 s
        assert time.monotonic() - t0 < 30 and children.poll(c) == -signal.SIGALRM
        assert children.poll(b) is None
        fh = cli.claim(tmp_path / "a.log")   # free once its child is gone, while b still runs
        assert fh is not None
        fh.close()
        children.kill(b)
        fh = cli.claim(tmp_path / "b.log")
        assert fh is not None
        fh.close()
    finally:
        children.close()


@pytest.mark.skipif(sys.platform != "linux", reason="the fork server runs on Linux")
def test_a_forked_child_writes_the_bits_of_roto_one(tmp_path):
    """The fork server's child (preloaded robot and model tables, two threads) and ``roto one`` in a fresh process
    give the same qpos bytes."""
    bvh = conftest.write_fixture_bvh(tmp_path / "clip.bvh")
    argv = ["one", str(bvh), str(tmp_path / "forked.npz"), "--soma-rig", str(conftest.RIG)]
    children = cli.Children("a3_ultra_t3d0", {**cli.CHILD_THREADS, **os.environ})
    try:
        with open(tmp_path / "forked.log", "w") as log:
            child = children.start(argv, log, 2)
            rc = None
            while rc is None:
                time.sleep(0.05)
                rc = children.poll(child)
        assert rc == 0, (tmp_path / "forked.log").read_text()
    finally:
        children.close()
    r = subprocess.run([sys.executable, "-m", "roto.cli", "one", str(bvh), str(tmp_path / "fresh.npz"), "--soma-rig",
                        str(conftest.RIG)], capture_output=True, text=True, env={**os.environ, "ROTO_THREADS": "1"})
    assert r.returncode == 0, r.stderr
    assert np.load(tmp_path / "forked.npz")["qpos"].tobytes() == np.load(tmp_path / "fresh.npz")["qpos"].tobytes()


def test_versions_without_git(monkeypatch, tmp_path):
    monkeypatch.setenv("PATH", str(tmp_path))
    v = clip.versions(conftest.robot())
    assert v["git_commit"] is None and v["git_dirty"] is None and len(v["assets"]) == 3
