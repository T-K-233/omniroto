import json
import subprocess
import sys
from dataclasses import fields

import numpy as np
import pytest

import conftest
from roto import omni
from roto.datasets import soma
from roto.omni import cli
from roto.retarget import Solver, SqpConfig
from roto.retarget.problem import REPO_ROOT

EXAMPLE = REPO_ROOT / "examples" / "synthetic_object.py"


def test_the_object_example_solves_without_data():
    run = subprocess.run([sys.executable, str(EXAMPLE)], capture_output=True, text=True, check=True)
    shape, iterations, reason, gap_rows = run.stdout.rsplit(" ", 3)
    assert shape == "(30, 36)" and reason == "stationary" and int(gap_rows) > 0


def test_the_omni_settings_extend_the_roto_settings_and_default_to_omniroto():
    core = {f.name for f in fields(SqpConfig)}
    assert core < {f.name for f in fields(omni.OmniConfig)}
    assert {k: getattr(omni.OmniConfig(), k) for k in core} == vars(SqpConfig())
    assert omni.OmniConfig().w_mesh > 0 and omni.OmniConfig().w_ground_gap > 0


def test_without_objects_and_terms_omniroto_is_roto_to_the_bit(tmp_path):
    prob = conftest.fixture_problem(tmp_path, conftest.robot())
    q, info = Solver(prob, SqpConfig()).solve()
    q_o, info_o = omni.OmniSolver(prob, omni.OmniConfig(w_mesh=0.0, w_ground_gap=0.0)).solve()
    assert np.array_equal(q, q_o) and info["final"] == info_o["final"] and info_o["n_gap_rows"] == 0


def test_solve_clip_writes_the_npz_of_a_clip_with_an_object(tmp_path):
    robot = conftest.robot()
    core = soma.load_clip(conftest.write_fixture_bvh(tmp_path / "clip.bvh"), robot, conftest.RIG)
    T = len(core.source.targets)
    c = core.source.targets.mean(axis=1) + [0.4, 0.0, 0.0]
    box = omni.SceneObject("box", np.array([[x, y, z] for x in (-.1, .1) for y in (-.1, .1) for z in (-.1, .1)]), c,
                           np.tile([1.0, 0, 0, 0], (T, 1)))
    clip = omni.ObjectClip(**vars(core), objects=(box,))
    rec = omni.solve_clip(clip, robot, tmp_path / "out.npz", cfg=omni.OmniConfig(max_iter=2, w_mesh=1.0))
    with np.load(tmp_path / "out.npz") as z:
        info = json.loads(str(z["info"]))
    assert rec["status"] == "ok" and info["n_objects"] == 1 and info["config"]["w_mesh"] == 1.0 and "qa" in info


def test_the_variants_of_roto_omni():
    cfg, objects = cli.config("base", [])
    assert type(cfg) is SqpConfig and cfg == SqpConfig() and not objects
    cfg, objects = cli.config("combined", [])
    assert cfg == omni.OmniConfig() and objects
    cfg, objects = cli.config("base_hard", ["max_iter=3", "obj_snap=0", "stance=soft"])
    assert not objects and cfg.max_iter == 3 and cfg.obj_snap is False and cfg.stance == "soft" and cfg.w_mesh == 0
    with pytest.raises(SystemExit, match="w_mesh"):
        cli.config("base", ["w_mesh=1"])


def test_an_object_has_a_pose_at_every_frame(tmp_path):
    base = conftest.fixture_problem(tmp_path, conftest.robot())
    T = len(base.targets)
    box = omni.SceneObject("box", np.array([[x, y, z] for x in (0, 1) for y in (0, 1) for z in (0, 1)], float),
                           np.zeros((T - 1, 3)), np.tile([1.0, 0, 0, 0], (T - 1, 1)))
    with pytest.raises(ValueError, match="poses for"):
        omni.ObjectProblem(**vars(base), objects=(box,))
