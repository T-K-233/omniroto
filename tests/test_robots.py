"""Every robot asset directory: consistent assets, one hull collider per body, the URDF limits of the MJCF where a URDF
exists, and roto one --robot on the fixture."""
import dataclasses
import subprocess
import sys
import xml.etree.ElementTree as ET

import mujoco
import numpy as np
import pytest

import conftest
from roto import collision, kin
from roto.datasets import soma
from roto.retarget import Solver, SqpConfig, load_robot, solve
from roto.retarget.problem import ASSET_DIR

ASSETS = sorted(p.parent for p in ASSET_DIR.parent.glob("*/retarget_slots.npz"))


@pytest.mark.parametrize("asset_dir", ASSETS, ids=lambda p: p.name)
def test_assets_agree(asset_dir):
    robot = load_robot(asset_dir)
    model = kin.load_model(robot.model_path)
    s, src = robot.slots, soma.bound_rig(robot, conftest.RIG)
    names = set(s["body_names"].tolist())
    assert len(s["foot_body_names"]) == 2 and set(s["foot_body_names"].tolist()) <= names
    bodies = {model.body(b).name for b in range(model.nbody)}
    assert {str(s["center_body"]), *(str(n) for n in s["floor_body_names"])} <= bodies
    # samples at z >= ground_margin keep the visual surface at z >= 0 only if floor_hull_tol <= ground_margin
    assert float(s["floor_hull_tol"]) <= SqpConfig().ground_margin
    # at the T-pose template every face rotation is the SOMA -> retarget axis change, so every slot normal is the
    # robot T-pose normal in retarget axes
    v = soma.to_retarget_frame(src["template_vertices"].astype(np.float64)[None], src)
    n = soma.slot_normals(v, src)[0]
    assert np.abs(n - src["robot_tpose_normals"] @ src["soma_to_retarget"].T.astype(np.float64)).max() < 1e-12


@pytest.mark.parametrize("asset_dir", ASSETS, ids=lambda p: p.name)
def test_every_body_with_visual_meshes_has_one_collider(asset_dir):
    """Every body with visual meshes has one collider (the convex hull of those meshes, tools/build_colliders.py);
    those of the waist roll and the ankle pitch links are in no self-collision pair and collide with no geom."""
    m = kin.load_model(load_robot(asset_dir).model_path)
    vis = {int(m.geom_bodyid[g]) for g, _ in kin.visual_meshes(m)}
    col = {b: collision.collision_geoms(m, b) for b in range(1, m.nbody)}
    assert {b for b, g in col.items() if g} == vis and all(len(col[b]) == 1 for b in vis)
    out = sorted(vis - set(collision.tree_pairs(m).ravel().tolist()))
    assert sorted(m.body(b).name.lower() for b in out) == ["left_ankle_pitch_link", "right_ankle_pitch_link",
                                                          "waist_roll_link"]
    assert all(m.geom_conaffinity[g] == 0 and not (m.geom_contype[g] & m.geom_conaffinity).any() for b in out
               for g in col[b])


def test_solver_needs_ground_margin_at_least_floor_hull_tol(tmp_path):
    robot = load_robot()
    problem = conftest.fixture_problem(tmp_path, robot)
    with pytest.raises(ValueError, match="floor_hull_tol"):
        Solver(problem, SqpConfig(ground_margin=0.5 * float(robot.slots["floor_hull_tol"])))


def test_solver_takes_no_equality_constraint(tmp_path, monkeypatch):
    robot = load_robot("unitree_g1")
    with open(robot.model_path) as f:
        text = f.read().replace('meshdir="meshes/"', f'meshdir="{robot.asset_dir / "meshes"}"')
    xml = tmp_path / "weld.xml"
    xml.write_text(text.replace("</mujoco>", '<equality><weld body1="pelvis" body2="torso_link"/></equality></mujoco>'))
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))   # the compiled model of the copy stays out of the user's cache
    with pytest.raises(ValueError, match="no equality constraints"):
        Solver(dataclasses.replace(conftest.fixture_problem(tmp_path, robot), model_path=str(xml)), SqpConfig())


def test_problem_needs_finite_targets_and_a_positive_fps(tmp_path):
    problem = conftest.fixture_problem(tmp_path, load_robot())
    for name in ("targets", "normal_targets"):
        bad = getattr(problem, name).copy()
        bad[3, 7, 1] = np.nan
        with pytest.raises(ValueError, match=f"^{name} holds non-finite"):
            dataclasses.replace(problem, **{name: bad})
    for fps in (0.0, -30.0, np.nan, np.inf):
        with pytest.raises(ValueError, match="^fps is"):
            dataclasses.replace(problem, fps=fps)


@pytest.mark.parametrize("asset_dir", ASSETS, ids=lambda p: p.name)
def test_every_hinge_has_a_range_and_a_velocity_limit(asset_dir):
    """The joint limits of every robot are read from its MJCF: each hinge has a finite range and a positive finite
    velocity limit (custom numeric velocity_limit/<joint>)."""
    model = kin.load_model(load_robot(asset_dir).model_path)
    joints, dof, _ = kin.hinges(model)
    assert np.all(model.jnt_limited[joints]) and np.all(np.isfinite(model.jnt_range[joints]))
    assert np.all(model.jnt_range[joints, 0] < model.jnt_range[joints, 1])
    v = kin.velocity_limits(model)[dof]
    assert np.all(np.isfinite(v) & (v > 0))


# a robot directory that ships the URDF its limits were written from (urdf/*.urdf, tools/write_urdf_limits.py)
@pytest.mark.parametrize("asset_dir", [p for p in ASSETS if any((p / "urdf").glob("*.urdf"))], ids=lambda p: p.name)
def test_joint_limits_are_those_of_the_shipped_urdf(asset_dir):
    """Every MJCF hinge has the <limit lower upper velocity> of the shipped URDF joint of the same name."""
    model = kin.load_model(load_robot(asset_dir).model_path)
    (urdf,) = (asset_dir / "urdf").glob("*.urdf")
    limit = {j.get("name"): j.find("limit")
             for j in ET.parse(urdf).getroot().iter("joint") if j.find("limit") is not None}
    v = kin.velocity_limits(model)
    for j in range(1, model.njnt):
        lim = limit[model.joint(j).name]
        assert tuple(model.jnt_range[j]) == (float(lim.get("lower")), float(lim.get("upper"))), model.joint(j).name
        assert v[model.jnt_dofadr[j]] == float(lim.get("velocity")), model.joint(j).name
    assert np.all(np.isinf(v[:6]))


def test_velocity_limits_need_every_hinge():
    spec = mujoco.MjSpec.from_file(load_robot(ASSETS[0]).model_path)
    spec.delete(spec.numerics[0])
    with pytest.raises(ValueError, match="velocity_limit/"):
        kin.velocity_limits(spec.compile())


@pytest.mark.parametrize("asset_dir", ASSETS, ids=lambda p: p.name)
def test_velocity_rows_are_the_joint_limits(tmp_path, asset_dir):
    """The velocity rows of the step QP bound each hinge step by that joint's own limit / fps."""
    solver = Solver(conftest.fixture_problem(tmp_path, load_robot(asset_dir)), SqpConfig())
    v = kin.velocity_limits(solver.model)[solver.hinge_dof]
    assert np.ptp(v) > 0.0
    q = np.tile(solver.bind_qpos, (solver.T, 1))
    q[:, solver.hinge_qpos] += 0.01 * np.arange(solver.T)[:, None]
    stages = solver.assemble(q, 0.1)[0]
    for st in stages[:-1]:
        assert np.allclose(st.vel_hi, v / solver.fps - 0.01) and np.allclose(st.vel_lo, -v / solver.fps - 0.01)
    assert stages[-1].vel_hi is None
    # the merit: frame 1 moved by twice each joint's limit exceeds it by v / fps into and v / fps - 0.02 out of frame 1
    q[1, solver.hinge_qpos] = q[0, solver.hinge_qpos] + 2.0 * v / solver.fps
    terms = solver.evaluate(q)
    assert (np.isclose(terms.vel_sum, (2.0 * v / solver.fps - 0.02).sum())
            and np.isclose(terms.vel_max, v.max() / solver.fps))


# test_cli runs the default robot
@pytest.mark.parametrize("asset_dir", [p for p in ASSETS if p.name != ASSET_DIR.name], ids=lambda p: p.name)
def test_one_clip_on_robot(tmp_path, asset_dir):
    bvh = conftest.write_fixture_bvh(tmp_path / "fixture.bvh")
    out = tmp_path / "out.npz"
    subprocess.run([sys.executable, "-m", "roto.cli", "one", str(bvh), str(out), "--robot", str(asset_dir),
                    "--soma-rig", str(conftest.RIG)], check=True, capture_output=True, text=True)
    conftest.check_fixture_output(out, load_robot(asset_dir))


def _model_bytes(model: mujoco.MjModel) -> bytes:
    buf = np.zeros(mujoco.mj_sizeModel(model), dtype=np.uint8)
    mujoco.mj_saveModel(model, None, buf)
    return buf.tobytes()


@pytest.mark.parametrize("asset_dir", ASSETS, ids=lambda p: p.name)
def test_a_cached_model_is_the_compiled_model(asset_dir, tmp_path, monkeypatch):
    """load_model compiles, writes <model_key>.mjb, and reads the same model back from it; a damaged copy compiles
    again."""
    xml = load_robot(asset_dir).model_path
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    kin.load_model.cache_clear()
    try:
        cold = kin.load_model(xml)
        copy = tmp_path / "roto" / f"{kin.model_key(xml)}.mjb"
        assert copy.is_file()
        kin.load_model.cache_clear()
        warm = kin.load_model(xml)
        assert _model_bytes(warm) == _model_bytes(cold) == _model_bytes(kin.compile_model(xml))
        copy.write_bytes(b"not a model")
        kin.load_model.cache_clear()
        assert _model_bytes(kin.load_model(xml)) == _model_bytes(cold)
    finally:
        kin.load_model.cache_clear()


def test_the_model_key_covers_the_meshes_of_another_folder(tmp_path):
    """A model whose meshdir is another folder: the meshes it names there are in its key. A named file that is absent
    raises FileNotFoundError."""
    meshes = ASSET_DIR.parent / "unitree_g1" / "meshes"
    xml = tmp_path / "m.xml"
    xml.write_text(f'<mujoco><compiler meshdir="{meshes}"/><asset><mesh file="pelvis.STL"/></asset></mujoco>')
    assert meshes / "pelvis.STL" in kin.model_files(xml)
    xml.write_text('<mujoco><asset><mesh file="gone.stl"/></asset></mujoco>')
    with pytest.raises(FileNotFoundError):
        kin.model_files(xml)


@pytest.mark.parametrize("asset_dir", ASSETS, ids=lambda p: p.name)
def test_the_tendon_rows_of_every_robot(tmp_path, asset_dir):
    """The solver keeps at most one row per end of each limited fixed tendon of the MJCF, and every stage carries them
    after its ground rows; a robot without such a row has the ground rows as its hard rows (the same arrays)."""
    robot = load_robot(asset_dir)
    solver = Solver(conftest.fixture_problem(tmp_path, robot), SqpConfig())
    _, lo, _ = kin.tendon_rows(kin.load_model(robot.model_path))
    n = len(solver.ten_b)
    assert solver.ten_A.shape == (n, solver.nv) and n <= 2 * len(lo)
    q = np.tile(solver.bind_qpos, (solver.T, 1))
    for st in solver.assemble(q, 0.1)[0]:
        C, low = st.hard()
        if n:
            assert len(C) == len(st.C_ground) + n and np.array_equal(C[:len(st.C_ground)], st.C_ground)
        else:
            assert C is st.C_ground and low is st.l_ground


def test_a_fixed_tendon_bounds_the_solution(tmp_path, monkeypatch):
    """A limited fixed tendon over the left knee and hip pitch of the A3, a model without tendons, its upper end 0.05
    under the largest length of the solution without it: the solver keeps one row (the lower end -10 lies beyond the
    joint ranges), the solution with it stays in its range, the clip of a pose beyond it moves both hinges by half the
    excess, and the clip raises when the joint ranges cannot reach the tendon range."""
    robot = load_robot("a3_ultra_t3d0")
    problem = conftest.fixture_problem(tmp_path, robot)
    problem = dataclasses.replace(problem, targets=problem.targets[:20], normal_targets=problem.normal_targets[:20])
    model = kin.load_model(robot.model_path)
    adr = [model.jnt_qposadr[model.joint(n).id] for n in ("left_knee_joint", "left_hip_pitch_joint")]
    q0, _ = solve(problem)
    hi = float((q0[:, adr[0]] + q0[:, adr[1]]).max()) - 0.05
    with open(robot.model_path) as f:
        text = f.read().replace('meshdir="meshes/"', f'meshdir="{robot.asset_dir / "meshes"}"')
    xml = tmp_path / "tendon.xml"
    joints = "".join(f'<joint joint="{n}" coef="1"/>' for n in ("left_knee_joint", "left_hip_pitch_joint"))
    xml.write_text(text.replace("</mujoco>", f'<tendon><fixed limited="true" range="-10 {hi!r}">{joints}</fixed>'
                                '</tendon></mujoco>'))
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))   # the compiled model of the copy stays out of the user's cache
    tendon = dataclasses.replace(problem, model_path=str(xml))
    L, lo, up = kin.tendon_rows(kin.load_model(str(xml)))
    assert L.shape == (1, model.nv) and lo[0] == -10.0 and up[0] == hi
    assert sorted(np.flatnonzero(L[0])) == sorted(model.jnt_dofadr[model.joint(n).id]
                                                  for n in ("left_knee_joint", "left_hip_pitch_joint"))
    q, info = solve(tendon)
    assert float((q[:, adr[0]] + q[:, adr[1]]).max()) <= hi + 1e-6
    assert info["max_violations"]["tendon"] <= 1e-6 and info["max_violations"]["limit"] <= 1e-6
    solver = Solver(tendon, SqpConfig())
    assert np.array_equal(solver.ten_A, -L) and solver.ten_b[0] == -hi   # the joint ranges keep the length over -10
    t = int(np.argmax(q0[:, adr[0]] + q0[:, adr[1]]))
    qh = q0[t, solver.hinge_qpos]
    clipped = solver.clip_hinges(qh)
    moved = clipped - qh
    knee, hip = (int(np.flatnonzero(solver.hinge_qpos == a)[0]) for a in adr)
    assert np.allclose(moved[[knee, hip]], -0.025, atol=1e-5) and np.abs(np.delete(moved, [knee, hip])).max() < 1e-5
    far = tmp_path / "far.xml"   # a tendon range that the joint ranges cannot reach
    far.write_text(xml.read_text().replace(f'range="-10 {hi!r}"', 'range="-200 -100"'))
    solver = Solver(dataclasses.replace(problem, model_path=str(far)), SqpConfig())
    assert np.array_equal(solver.ten_A, -L) and solver.ten_b[0] == 100.0
    with pytest.raises(RuntimeError, match="no hinge values inside the joint and tendon ranges"):
        solver.clip_hinges(qh)
