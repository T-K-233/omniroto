import itertools
from dataclasses import replace

import mujoco
import numpy as np
import pytest

import conftest
from roto import kin
from roto.retarget import Solver, Source, SqpConfig, load_robot, problem_from_source, warm
from roto.retarget.solver import GROUND_NEAR

SIT = "sit"


@pytest.fixture(scope="module")
def sit():
    solver = Solver(conftest.clip_problem(SIT), SqpConfig())
    q, info = warm.sequential_warm_start(solver)
    return solver, q, info


def test_sequential_warm_start_converges_at_frame0_and_is_feasible_at_every_frame(sit):
    solver, q, info = sit
    f0 = solver.frame(0, q[0], False)
    assert np.sqrt(2.0 * f0.point / float(solver.w_slot.sum())) < 0.05
    assert f0.gp.h.min() >= solver.cfg.ground_margin - 1e-4
    assert min(solver.frame(t, q[t], False).dist.min() for t in range(len(q))) > 0.0
    assert info["qp_failed"] == 0
    assert np.all(np.abs(np.diff(q[:, solver.hinge_qpos], axis=0)) <= solver.vmax_frame + 1e-6)
    qh = q[:, solver.hinge_qpos]
    assert np.all(qh >= solver.hinge_lo - 1e-9) and np.all(qh <= solver.hinge_hi + 1e-9)


def test_a_frame_starts_from_the_last_pose_or_the_prediction_of_lower_merit(sit):
    solver, q, _ = sit
    m = solver.model
    assert np.array_equal(warm.FrameProblem(solver, 1, True, (1, q[0], None)).start(), q[0])
    last = []
    for t in range(2, len(q)):
        fp = warm.FrameProblem(solver, t, True, (1, q[t - 1], q[t - 2]))
        pred = kin.integrate(m, q[t - 1:t], kin.differentiate(m, q[t - 2:t - 1], q[t - 1:t]))[0]
        pred[solver.hinge_qpos] = np.clip(pred[solver.hinge_qpos], solver.hinge_lo, solver.hinge_hi)
        pred = solver.restore_ground(pred[None])[0]
        last.append(fp.pick_merit(q[t - 1]) <= fp.pick_merit(pred))
        assert np.array_equal(fp.start(), q[t - 1] if last[-1] else pred), t
    assert 0 < sum(last) < len(last)


STAND_UP = "stand_up"
CROUCH = "crouch"


@pytest.mark.parametrize("clip", [STAND_UP, CROUCH])
def test_frame0_keeps_the_solve_of_least_pick_merit(clip):
    solver = Solver(conftest.clip_problem(clip), SqpConfig())
    fp, hq = warm.FrameProblem(solver, 0, True), solver.hinge_qpos

    def paths(q0):
        q1 = warm.FrameProblem(solver, 0, False).solve(q0, warm.WARM_ITER_FIRST)[0]
        return [fp.solve(q, warm.WARM_ITER_FIRST)[0] for q in (q1, q0)]

    first = paths(warm.aligned_bind_pose(solver))
    q_mid = min(first, key=fp.pick_merit).copy()
    at = (q_mid[hq] - solver.hinge_lo < warm.LIMIT_TOL) | (solver.hinge_hi - q_mid[hq] < warm.LIMIT_TOL)
    assert at.any()
    q_mid[hq[at]] = 0.5 * (solver.hinge_lo[at] + solver.hinge_hi[at])
    assert np.array_equal(warm.frame0(solver)[0], min(first + paths(q_mid), key=fp.pick_merit))


def test_sequential_warm_start_wrists_follow_the_source_speed(sit):
    solver, q, _ = sit
    m, d = solver.model, solver.data
    names = np.array(solver.body_names)
    for side in ("left", "right"):
        body = f"{side}_wrist_yaw_Link"
        v_src = np.linalg.norm(np.diff(solver.targets[:, names == body].mean(axis=1), axis=0), axis=1) * solver.fps
        x = []
        for t in range(len(q)):
            kin.forward(m, d, q[t])
            x.append(d.xpos[m.body(body).id].copy())
        v = np.linalg.norm(np.diff(np.array(x), axis=0), axis=1) * solver.fps
        assert v.max() <= 2.0 * v_src.max(), side
        assert np.all(v <= 2.0 * v_src + 1.0), (side, int(np.argmax(v - 2.0 * v_src)))


FAR = np.array([[-np.inf, -np.inf, -np.inf, np.inf, np.inf, -100.0]])


def posed_solver(poses: np.ndarray, ground: np.ndarray = FAR) -> Solver:
    robot = conftest.robot()
    m = kin.load_model(robot.model_path)
    d = mujoco.MjData(m)
    bid = np.array([m.body(n).id for n in robot.slots["body_names"]], dtype=int)
    p, n = [], []
    for q in poses:
        kin.forward(m, d, q)
        xmat = d.xmat.reshape(-1, 3, 3)
        p.append(kin.point_positions(d.xpos, xmat, bid, robot.slots["local_pos"])[0])
        n.append(kin.point_offsets(xmat, bid, robot.slots["local_normals"]))
    empty = np.zeros((len(poses), 0, 3))
    src = Source(fps=30.0, targets=np.array(p), normal_targets=np.array(n), toe=empty, heel=empty)
    return Solver(problem_from_source(src, robot, ground=ground), SqpConfig())


@pytest.fixture(scope="module")
def far():
    q = conftest.robot().bind_qpos.copy()
    solver = posed_solver(q[None])
    locked = warm.lock_chains(solver, warm.locked_intervals(solver))
    q[solver.hinge_qpos] = np.clip(q[solver.hinge_qpos], solver.hinge_lo, solver.hinge_hi)
    room = solver.hinge_hi - locked.hinge_hi
    i = int(np.argmax(room))
    assert room[i] > 0.5
    poses = np.tile(q, (8, 1))
    poses[:, solver.hinge_qpos[i]] = locked.hinge_hi[i] + np.linspace(0.2, -0.2, 8)
    solver = posed_solver(poses)
    locked = warm.lock_chains(solver, warm.locked_intervals(solver))
    q_free, q_locked = warm.sequential_pass(solver, 1)[0], warm.sequential_pass(locked, 1)[0]
    return solver, poses, locked, i, q_free, q_locked


@pytest.fixture(scope="module")
def back(far):
    solver = posed_solver(far[1][::-1])
    intervals = warm.locked_intervals(solver)
    free, rev = warm.sequential_pass(solver, 1), warm.sequential_pass(solver, -1)
    n = warm.shared_frames(far[2], intervals, free[0])
    return solver, free, rev, warm.sequential_pass(warm.lock_chains(solver, intervals), 1, free, n), n


@pytest.fixture(scope="module")
def stepping(tmp_path_factory):
    solver = Solver(conftest.fixture_problem(tmp_path_factory.mktemp("clip"), conftest.robot()), SqpConfig())
    return solver, warm.sequential_pass(solver, 1)[0]


def _hard_constraints_hold(solver, q):
    qh = q[:, solver.hinge_qpos]
    return (np.all(np.abs(np.diff(qh, axis=0)) <= solver.vmax_frame + 1e-9)
            and np.all(qh >= solver.hinge_lo - 1e-9) and np.all(qh <= solver.hinge_hi + 1e-9))


def test_the_locked_pass_stays_on_the_bind_pose_branch(far):
    solver, _, locked, i, q_free, q_locked = far
    hq = solver.hinge_qpos
    assert q_free[0, hq[i]] > locked.hinge_hi[i] + 0.1
    assert np.all(q_locked[:, hq] >= locked.hinge_lo - 1e-9) and np.all(q_locked[:, hq] <= locked.hinge_hi + 1e-9)
    assert _hard_constraints_hold(solver, q_locked)


def test_a_chain_started_on_the_far_branch_ends_on_the_bind_pose_branch(far, model):
    hinge = {model.joint(j).name: k for k, j in enumerate(kin.hinges(model)[0])}
    arm = [hinge[f"left_{n}_joint"] for n in ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow")]
    roll = arm[1]
    locked, hq = far[2], far[0].hinge_qpos
    q = conftest.robot().bind_qpos.copy()
    q[hq] = np.clip(q[hq], far[0].hinge_lo, far[0].hinge_hi)
    q[hq[arm]] = q[hq[arm[0]]] - 2.0, locked.hinge_hi[roll] - 0.15, 1.4, 1.0
    solver = posed_solver(np.tile(q, (4, 1)))

    def slot_rms(qt):
        return np.sqrt(2.0 * solver.frame(3, qt, False).point / float(solver.w_slot.sum()))

    q_free = warm.sequential_pass(solver, 1)[0]
    assert q_free[0, hq[roll]] > locked.hinge_hi[roll] and slot_rms(q_free[-1]) > 0.005
    q_warm, info = warm.sequential_warm_start(solver)
    assert locked.hinge_lo[roll] <= q_warm[-1, hq[roll]] <= locked.hinge_hi[roll] and slot_rms(q_warm[-1]) < 0.001
    assert info["n_pick"] == [0, 0, 4] and _hard_constraints_hold(solver, q_warm)
    assert warm.sequential_warm_start(posed_solver(q[None]))[1]["n_pick"] == [0, 0, 1]


def test_the_locked_pass_takes_the_frames_before_the_far_branch(far, back):
    _, poses, locked, i, _, _ = far
    solver, (q_free, *_), _, (q_locked, *_), n = back
    assert 0 < n < len(poses) and warm.shared_frames(locked, warm.locked_intervals(solver), poses) == 0
    hq = solver.hinge_qpos
    assert q_free[n - 1, hq[i]] <= locked.hinge_hi[i] < q_free[n, hq[i]]
    assert np.array_equal(q_locked[:n], q_free[:n])
    assert np.all(q_locked[:, hq] >= locked.hinge_lo - 1e-9) and np.all(q_locked[:, hq] <= locked.hinge_hi + 1e-9)


class _Spy:
    def __init__(self, engine):
        self.engine, self.calls = engine, []

    def sequential(self, jobs):
        self.calls.append(self.engine.sequential(jobs))
        return self.calls[-1]

    def __getattr__(self, name):
        return getattr(self.engine, name)


def test_the_warm_start_blends_the_pick_among_its_passes(far, back, monkeypatch):
    solver, *passes, n = back
    cand = np.stack([p[0] for p in passes])
    pick = warm.pick_passes(solver, cand)
    monkeypatch.setattr(solver, "engine", _Spy(solver.engine))
    q, info = warm.sequential_warm_start(solver)
    assert np.array_equal(q, warm.blend(solver, cand, pick))
    assert info["n_pick"] == np.bincount(pick, minlength=3).tolist()
    (out,) = solver.engine.calls
    assert len(out) == 3 and out[2][4] == n
    short = posed_solver(far[1][:3:-1])
    short.engine = _Spy(short.engine)
    q, info = warm.sequential_warm_start(short)
    (out,) = short.engine.calls
    assert len(out) == 3 and out[2][4] == short.T and len(info["n_pick"]) == 3 and info["n_pick"][2] == 0


def test_the_reverse_pass_is_the_pass_in_time_order_of_the_clip_in_reverse(far, back):
    q_rev = warm.sequential_pass(far[0], -1)[0]
    assert np.allclose(q_rev, back[1][0][::-1], rtol=0.0, atol=1e-9)


def test_the_bind_pose_is_fitted_to_the_targets_of_its_frame(far):
    poses = np.tile(far[1][0], (2, 1))
    poses[1, 0] += 1.0
    solver = posed_solver(poses)
    q0, q1 = warm.aligned_bind_pose(solver, 0), warm.aligned_bind_pose(solver, 1)
    assert np.all(q0[solver.hinge_qpos] >= solver.hinge_lo) and np.all(q0[solver.hinge_qpos] <= solver.hinge_hi)
    assert np.allclose((q1 - q0)[:3], [1.0, 0.0, 0.0], rtol=0.0, atol=1e-9)


@pytest.mark.parametrize("step, both", [(1, False), (-1, False), (1, True)])
def test_a_solved_frame_is_stationary_in_the_merit_with_contact_rows(stepping, step, both):
    solver, q = stepping
    m, hq = solver.model, solver.hinge_qpos
    t = next(t for t in range(3, solver.T - 3) if len(solver.con_w[t - 1]) and len(solver.con_w[t]))
    rng = np.random.default_rng(0)

    def moved(k, dq):
        x = kin.integrate(m, q[k][None], dq[None])[0]
        x[hq] = solver.clip_hinges(x[hq])
        return x

    dq = 0.02 * rng.standard_normal(solver.nv)
    sides = ([(1, moved(t - 1, dq), moved(t - 2, dq)), (-1, moved(t + 1, dq), moved(t + 2, dq))] if both else
             [(step, moved(t - step, dq), None)])
    fp = warm.FrameProblem(solver, t, False, *sides, w_vel=warm.WARM_VEL)
    x = solver.restore_ground(moved(t, 0.02 * rng.standard_normal(solver.nv))[None])[0]
    cost, _, hard_max, *_ = fp.merit(x)
    assert hard_max <= warm.HARD_TOL
    for k in range(12):
        x_last, cost_last = x, cost
        x, _, hard_max, _ = fp.solve(x, warm.WARM_ITER_FIRST)
        cost = fp.merit(x)[0]
        assert cost <= cost_last and hard_max <= warm.HARD_TOL, k
        assert k != 0 or cost < cost_last
        assert k != 1 or np.abs(kin.differentiate(m, x_last[None], x[None])).max() < warm.STEP_TOL
    xh = x[hq]
    assert (xh - solver.hinge_lo).min() > 1e-3 and (solver.hinge_hi - xh).min() > 1e-3
    assert all((solver.vmax_frame - np.abs(xh - q1[hq])).min() > 1e-3 for _, q1, _ in sides)

    def ground(y):
        fr = solver.frame(t, y, False)
        return np.concatenate([fr.gp.h, fr.hull_d])

    on = ground(x) < solver.cfg.ground_margin + 1e-3
    free = np.eye(solver.nv)
    if on.any():
        _, S, Vt = np.linalg.svd(conftest.central_difference(m, x, lambda y: ground(y)[on]))
        free = Vt[int((S > 1e-6 * S[0]).sum()):].T

    def gradient(problem, prox=True):
        return conftest.central_difference(m, x, lambda y: problem.merit(y, prox)[0]) @ free

    g, g_track = gradient(fp), gradient(warm.FrameProblem(solver, t, False))
    scale = np.linalg.norm(g - g_track)
    assert np.linalg.norm(g) <= 1e-3 * scale
    assert np.linalg.norm(g - gradient(fp, False)) > 2e-3 * scale
    for s, q1, _ in sides:
        g_con = gradient(warm.FrameProblem(solver, t, False, (s, q1, None)), False) - g_track
        assert np.linalg.norm(g_con) > 5e-2 * scale


def test_the_contact_cost_of_an_interval_is_the_same_from_both_sides(stepping):
    solver, q = stepping
    t = next(t for t in range(3, solver.T - 3) if len(solver.con_w[t]) not in (0, len(solver.con_w[t - 1])))

    def added(k, s, step):
        alone = warm.FrameProblem(solver, k, False).merit(q[k])[0]
        return warm.FrameProblem(solver, k, False, (step, q[s], None), w_vel=warm.WARM_VEL).merit(q[k])[0] - alone

    vh = kin.differentiate(solver.model, q[t][None], q[t + 1][None])[0][solver.hinge_dof]
    assert added(t + 1, t, 1) > 0.5 * warm.WARM_VEL * float(vh @ vh) * (1 + 1e-6)
    assert np.isclose(added(t + 1, t, 1), added(t, t + 1, -1), rtol=1e-9, atol=0.0)
    end = warm.FrameProblem(solver, 0, False, (-1, q[1], q[2]))
    assert end.merit(q[0])[0] == end.merit(q[0], False)[0]


def test_pick_passes_has_the_least_trajectory_objective(tmp_path):
    problem = conftest.fixture_problem(tmp_path, conftest.robot())
    solver = Solver(replace(problem, targets=problem.targets[16:24], normal_targets=problem.normal_targets[16:24]),
                    SqpConfig())
    q = warm.sequential_pass(solver, 1)[0]
    hq, T = solver.hinge_qpos, len(q)
    rng = np.random.default_rng(0)
    cand = np.stack([q, q])
    for k in range(2):
        cand[k][:, hq] = np.clip(q[:, hq] + 0.01 * rng.standard_normal((T, len(hq))), solver.hinge_lo, solver.hinge_hi)
    cand[1][4:, 2] -= 0.003
    assert all(warm.FrameProblem(solver, t, True).merit(cand[1, t])[1] > 0 for t in range(4, T))

    def hard(t, qt):
        _, h, h_max, *_ = warm.FrameProblem(solver, t, True).merit(qt)
        return h * (h_max > warm.HARD_TOL)

    pen = warm.HARD_W * np.array([[hard(t, qt) for t, qt in enumerate(qs)] for qs in cand])

    def objective(path):
        terms = solver.evaluate(cand[path, np.arange(T)], coll_cutoff=solver.cfg.coll_margin)
        return terms.merit(solver.cfg) + pen[path, np.arange(T)].sum()

    assert any(len(w) for w in solver.con_w)
    pick = warm.pick_passes(solver, cand)
    least = min(objective(np.array(path)) for path in itertools.product((0, 1), repeat=T))
    assert np.isclose(objective(pick), least, rtol=1e-9, atol=0.0)
    assert 0 < pick.sum() and np.all(pick[4:] == 0)


def test_a_switch_over_the_velocity_bound_takes_the_fewest_frames(far):
    solver, poses = far[:2]
    hq, T = solver.hinge_qpos, len(poses)
    a, b = poses[0], poses[0].copy()
    b[hq] = np.clip(a[hq] + 2.5 * solver.vmax_frame, solver.hinge_lo, solver.hinge_hi)
    q = warm.blend(solver, np.stack([np.tile(a, (T, 1)), np.tile(b, (T, 1))]), (np.arange(T) >= 2).astype(int))
    n = int(np.ceil(((b - a)[hq] / solver.vmax_frame).max()))
    assert n == 3 and _hard_constraints_hold(solver, q) and np.allclose(q[:2], a, rtol=0.0, atol=1e-12)
    assert not np.allclose(q[n, hq], b[hq]) and np.allclose(q[n + 1:, hq], b[hq], rtol=0.0, atol=1e-12)


def test_a_frame_beside_the_side_of_a_box_keeps_out_of_it(model):
    q = conftest.robot().bind_qpos.copy()
    solver = posed_solver(q[None])
    hq, fs = solver.hinge_qpos, solver.floor_samples
    q[hq] = np.clip(q[hq], solver.hinge_lo, solver.hinge_hi)
    kin.forward(solver.model, solver.data, q)
    reach = kin.point_positions(solver.data.xpos, solver.data.xmat.reshape(-1, 3, 3), fs.bid, fs.local)[0][:, 1].min()
    solver = posed_solver(np.tile(q, (5, 1)), np.vstack([FAR, [[-50.0, -50.0, -100.0, 50.0, reach + 0.03, 3.0]]]))
    elbow = [model.joint(j).name for j in kin.hinges(model)[0]].index("right_elbow_joint")
    bent = q.copy()
    bent[hq[elbow]] -= 0.8
    fp, fr = warm.FrameProblem(solver, 2, True), solver.frame(2, bent, False)
    assert min(fr.gp.d.min(initial=np.inf), fr.hull_d.min(initial=np.inf)) >= solver.cfg.ground_margin + GROUND_NEAR
    assert fp.merit(bent)[2] == 0.0 and fp.merit(q)[2] > 0.03
    solver.engine.qp_counts()
    _, steps, hard_max, _ = fp.solve(bent, 1)
    assert steps == 1 and solver.engine.qp_counts()[:2] == (2, 0) and hard_max <= warm.HARD_TOL
    assert fp.solve(bent, warm.WARM_ITER_FIRST)[2] <= warm.HARD_TOL
    q_blend = warm.blend(solver, np.stack([np.tile(bent, (5, 1)), np.tile(q, (5, 1))]),
                         (np.arange(5) == 2).astype(int))
    depth = [warm.FrameProblem(solver, t, True).merit(q_blend[t])[4] for t in range(5)]
    assert depth[2] > 0.01 and max(depth[:2] + depth[3:]) == 0.0
    q_fix, n, left = warm.repair_ground(solver, q_blend)
    assert (n, left) == (1, 0) and np.array_equal(np.delete(q_fix, 2, 0), np.delete(q_blend, 2, 0))
    assert warm.FrameProblem(solver, 2, True).merit(q_fix[2])[4] == 0.0
    assert np.abs(q_fix[2, :3] - q_blend[2, :3]).max() < 1e-3 and np.abs(q_fix[2, 3:7] - q_blend[2, 3:7]).max() < 2e-3
    dh = q_fix[2, hq] - q_blend[2, hq]
    assert np.argmax(np.abs(dh)) == elbow and dh[elbow] < -0.2


def test_a_model_without_a_chain_has_no_locked_pass(far, monkeypatch):
    monkeypatch.setattr(warm, "hinge_chains", lambda model: [])
    solver, poses = far[:2]
    q, info = warm.sequential_warm_start(solver)
    assert info["n_pick"][2] == 0 and sum(info["n_pick"]) == len(poses) and _hard_constraints_hold(solver, q)
    one = posed_solver(poses[:1])
    q, info = warm.sequential_warm_start(one)
    assert info["n_pick"] == [1, 0, 0]
    assert np.allclose(q, warm.sequential_pass(one, 1)[0], rtol=0.0, atol=1e-12)


def test_singular_angles_of_orthogonal_and_parallel_axes():
    x, y, z = np.eye(3)
    assert np.allclose(warm.singular_angles(x, y, z), [np.pi / 2, -np.pi / 2])
    assert warm.singular_angles(x, y, y) == []


@pytest.mark.parametrize("name, locked", [
    ("unitree_g1", [(-106, 74), (-90, 30), (-90, 90), (-90, 90), (-90, 90), (-90, 90), (-90, 90), (-90, 90),
                    (-74, 106), (-30, 90)]),
    ("a3_ultra_t3d0", [(-95, 5), (-90, 90), (-90, 90), (-90, 90), (-90, 90), (-90, 90), (-90, 90), (-75, 30),
                       (-30, 75), (-5, 95)])])
def test_locked_intervals_hold_the_bind_pose(tmp_path, name, locked):
    solver = Solver(conftest.fixture_problem(tmp_path, load_robot(name)), SqpConfig())
    intervals = warm.locked_intervals(solver)
    assert sorted(tuple(np.degrees(x).round().astype(int).tolist()) for _, *x in intervals) == locked
    assert all(lo < solver.bind_qpos[solver.hinge_qpos[i]] < hi for i, lo, hi in intervals)
