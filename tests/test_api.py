"""The public API: the lazy names of the roto package, the import rules of the layers, the robot names of load_robot,
and the clip readers with their ground (the floor plane for a SOMA clip, the terrain boxes of a PARC clip). The PARC
test needs ROTO_PARC."""
import subprocess
import sys

import numpy as np
import pytest

import conftest
import roto
from roto import ground, retarget
from roto.datasets import parc, soma
from roto.retarget import ROBOTS, build_problem, load_robot
from roto.retarget.problem import ASSET_DIR, REPO_ROOT

RUNNING = conftest.PARC / "initial" / "running" / "dm_beyond_running_000.pkl"   # an original with a terrain copy
CORE = "roto.kin, roto.collision, roto.ground, roto.hull, roto.ocp"
ABOVE = {"roto": ("roto.",), CORE: ("roto.retarget", "roto.datasets", "roto.cli"),   # the modules a layer must not load
         "roto.retarget": ("roto.datasets", "roto.cli")}


def test_every_root_name_is_the_object_of_roto_retarget():
    assert sorted(roto.__all__) == sorted(retarget.__all__) and set(roto.__all__) <= set(dir(roto))
    assert "TYPE_CHECKING" not in dir(roto)
    for name in roto.__all__:
        assert getattr(roto, name) is getattr(retarget, name)
    assert roto.__version__ == "0.1.0"
    with pytest.raises(AttributeError):
        roto.no_such_name


@pytest.mark.parametrize("modules", ABOVE, ids=["roto", "core", "retarget"])
def test_a_layer_loads_no_module_above_it(modules):
    """Layer import rules (docs/development.md, Layout): ``import roto`` loads no package module, the core modules
    none of roto.retarget, roto.datasets or roto.cli, roto.retarget none of roto.datasets or roto.cli. Each check runs
    in a fresh process because conftest loads every layer into this one."""
    code = f"import sys, {modules}; roto.__version__; print(*sys.modules)"
    loaded = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout.split()
    assert set(modules.split(", ")) <= set(loaded) and [m for m in loaded if m.startswith(ABOVE[modules])] == []


@pytest.mark.parametrize("name", ROBOTS)
def test_a_robot_name_loads_its_asset_directory(name):
    by_name, by_path = load_robot(name), load_robot(REPO_ROOT / "assets" / name)
    assert by_name.asset_dir == by_path.asset_dir and by_name.model_path == by_path.model_path


def test_the_default_robot_is_the_a3():
    assert load_robot().asset_dir == ASSET_DIR == load_robot("a3_ultra_t3d0").asset_dir


def test_an_unknown_robot_raises_and_lists_the_names(tmp_path, monkeypatch):
    with pytest.raises(ValueError, match=f"^g1: no robot name \\({', '.join(ROBOTS)}\\) and no asset directory$"):
        load_robot("g1")
    monkeypatch.setattr("roto.retarget.problem.REPO_ROOT", tmp_path)   # an install outside the source checkout
    with pytest.raises(ValueError, match="unitree_g1: not found .*checkout"):
        load_robot("unitree_g1")
    with pytest.raises(ValueError, match="no asset directory"):
        load_robot(tmp_path / "unitree_g1")


@pytest.mark.parametrize("name", ["a3_ultra_t3d0", "unitree_g1"])
def test_a_soma_clip_on_a_robot_with_feet_stands_on_the_floor(tmp_path, name):
    """soma.load_clip of the fixture BVH: the floor plane under the source shifted by its floor estimate on the human
    times the source scale, the file stem and info bvh, scale and source_floor; its problem is that of
    problem_from_bvh."""
    robot = load_robot(name)
    bvh = conftest.write_fixture_bvh(tmp_path / "fixture clip.bvh")
    clip, rig = soma.load_clip(bvh, robot, conftest.RIG), soma.bound_rig(robot, conftest.RIG)
    src, s = soma.source_from_bvh(bvh, rig), float(rig["smpl_scale"])
    floor = soma.estimate_floor(src.targets / s, robot.slots["body_names"], robot.slots["foot_body_names"])
    assert np.array_equal(clip.ground, ground.FLOOR) and clip.name == "fixture clip" and s != 1.0
    assert clip.info == {"bvh": str(bvh), "scale": s, "source_floor": floor} and floor["note"] == "ok"
    assert np.array_equal(clip.source.targets[..., 2], src.targets[..., 2] - s * floor["z0"])
    assert clip.files == {"soma_rig": conftest.RIG} and clip.arrays is None
    p, ref = build_problem(clip, robot), soma.problem_from_bvh(bvh, robot, conftest.RIG)
    assert np.array_equal(p.ground, ref.ground) and p.model_path == ref.model_path
    assert np.array_equal(p.targets, ref.targets) and np.array_equal(p.normal_targets, ref.normal_targets)


@pytest.mark.skipif(not RUNNING.exists(), reason=f"PARC clip {RUNNING.stem} absent (set ROTO_PARC)")
def test_a_parc_clip_stands_on_its_terrain():
    robot = load_robot()
    clip = parc.load_clip(RUNNING, robot)
    assert clip.ground.shape == (len(clip.arrays({})["terrain_boxes"]), 6)
    assert clip.files == {"parc_targets.npz": robot.asset_dir / "parc_targets.npz"}
    assert len(clip.source.targets[0]) == len(clip.slots["slot_ids"]) == len(robot.parc["character_body_names"])
    assert clip.name == RUNNING.stem and list(clip.info) == ["clip", "scale", "subject_height", "terrain_source",
                                                             "source_depth_max_mm"]
    assert np.array_equal(build_problem(clip, robot).ground, clip.ground)


def test_solve_clip_of_a_source_without_foot_tracks(tmp_path):
    """solve_clip of a Source with (T, 0, 3) toe and heel tracks writes its npz; the QA record has no slip."""
    robot, T = load_robot("unitree_g1"), 3
    src = roto.Source(30.0, np.repeat(robot.slots["bind_world_pos"][None], T, axis=0),
                      np.repeat(robot.slots["bind_world_normals"][None], T, axis=0), np.zeros((T, 0, 3)),
                      np.zeros((T, 0, 3)))
    rec = roto.solve_clip(roto.Clip(src, "still", {}), robot, tmp_path / "still.npz")
    assert np.isnan(rec["qa"]["slip_cms"]) and (tmp_path / "still.npz").is_file()
    absent = roto.Clip(src, "still", {}, files={"absent": tmp_path / "absent"})
    with pytest.raises(FileNotFoundError):   # a missing input file raises before the solve
        roto.solve_clip(absent, robot, tmp_path / "absent.npz")
    assert not (tmp_path / "absent.npz").exists()
