import itertools

import numpy as np
import pytest

import conftest
import roto
from roto import _core, ground, ocp
from roto.hull import Hull, closest_on_triangles
from roto.omni import ObjectProblem, OmniConfig, OmniSolver, objects
from roto.retarget import SqpConfig, warm
from roto.retarget import solver as solver_mod
from roto.retarget.solver import Solver
from test_ocp import _dense_reference, _random_problem

SEEDS = range(6)


def _loose(prob: ocp.OcpProblem) -> ocp.OcpProblem:
    prob.delta = 1e3
    for st in prob.stages:
        st.vel_lo = st.vel_hi = None
        st.lb, st.ub = np.full(prob.nv, -1e3), np.full(prob.nv, 1e3)
    return prob


@pytest.mark.parametrize("T", [1, 2, 3, 15, 16, 17, 18, 33, 64])
def test_the_step_qp_is_the_dense_minimiser_at_every_clip_length(T):
    prob = _loose(_random_problem(T=T, nv=4, seed=T, with_contacts=T > 4))
    H, g = _dense_reference(prob)
    z = -np.linalg.solve(H, g)
    res = ocp.solve_step(prob, threads=2)
    assert res.status == 0
    assert np.abs(res.dq.ravel() - z).max() <= 1e-4 * max(1.0, np.abs(z).max())


@pytest.mark.parametrize("seed", SEEDS)
def test_the_step_qp_does_not_depend_on_the_thread_count(seed):
    rng = np.random.default_rng(seed)
    prob = _random_problem(T=int(rng.integers(16, 60) if seed % 2 else rng.integers(256, 520)), nv=5, seed=seed)
    for st in prob.stages:
        st.C_ground, st.l_ground = rng.normal(size=(2, prob.nv)), -rng.uniform(0.0, 0.05, size=2)
        st.C_coll, st.l_coll, st.w_coll = rng.normal(size=(3, prob.nv)), rng.normal(size=3) * 0.05, np.full(3, 50.0)
    one = ocp.solve_step(prob, threads=1)
    assert one.status == 0 and np.abs(one.dq).max() >= prob.delta * (1 - 1e-6)
    for n in (2, 3, 8):
        other = ocp.solve_step(prob, threads=n)
        assert other.iters == one.iters and np.array_equal(other.dq, one.dq), n
        assert other.pred == one.pred and other.slope == one.slope


@pytest.mark.parametrize("cfg", [SqpConfig(), OmniConfig(w_mesh=5.0, w_ground_gap=50.0)], ids=["base", "mesh"])
def test_the_solution_does_not_depend_on_the_thread_count(tmp_path, monkeypatch, cfg):
    prob = conftest.fixture_problem(tmp_path, conftest.robot())
    out = []
    for n in (1, 2, 5):
        monkeypatch.setenv("ROTO_THREADS", str(n))
        q, info = (OmniSolver if isinstance(cfg, OmniConfig) else Solver)(prob, cfg).solve()
        out.append((q, info["iterations"], info["final"], info["warm_start"]["qp_iters_total"]))
    for q, its, final, warm_its in out[1:]:
        assert np.array_equal(q, out[0][0]) and its == out[0][1] and final == out[0][2] and warm_its == out[0][3]


def test_a_solve_whose_threads_change_between_iterations_gives_the_same_bits(tmp_path, monkeypatch):
    prob, cfg = conftest.fixture_problem(tmp_path, conftest.robot()), SqpConfig()
    monkeypatch.setenv("ROTO_THREADS", "1")
    q1, info1 = Solver(prob, cfg).solve()
    path = tmp_path / "threads"
    counts = itertools.cycle([1, 4, 2, 7, 3])
    path.write_text("1\n")
    monkeypatch.setenv("ROTO_THREADS_FILE", str(path))
    seen = []
    real = roto.threads

    def threads():
        n = real()
        seen.append(n)
        path.write_text(f"{next(counts)}\n")
        return n
    monkeypatch.setattr(solver_mod, "threads", threads)
    q, info = Solver(prob, cfg).solve()
    assert len(set(seen)) > 2, seen
    assert np.array_equal(q, q1) and info["iterations"] == info1["iterations"] and info["final"] == info1["final"]


def test_the_trials_and_the_correction_of_an_iteration_leave_its_step_qp(tmp_path):
    sv = Solver(conftest.fixture_problem(tmp_path, conftest.robot()), SqpConfig())
    q = sv.restore_ground(warm.sequential_warm_start(sv)[0])
    delta = solver_mod.DELTA_MAX
    sv.linearise(q, delta)
    c = sv.engine.second_differences()
    step = sv.step(delta)
    assert step.status == 0 and np.abs(c).max() > 0
    tr = sv._trial(q, 3.0 * step.dq, 1.0)
    sv._trial(q, step.dq, 0.5)
    sv.evaluate(tr.q)
    sv.engine.correct(tr.q_step, tr.step, np.arange(0, len(q), 3, dtype=np.int64))
    assert np.array_equal(sv.engine.second_differences(), c)
    again = sv.step(delta)
    assert np.array_equal(again.dq, step.dq) and again.pred == step.pred and again.iters == step.iters
    corr = sv.step(delta, soc=True)
    names = {"sample", "pair", "hull", "covered"}
    stages = [ocp.Stage(**{k: v for k, v in s.items() if k not in names}) for s in sv.engine.stages(soc=True)]
    ref = ocp.solve_step(ocp.OcpProblem(stages=stages, c=c, lam=sv.lam, hinge_dof=sv.hinge_dof, delta=delta))
    assert corr.status == ref.status == 0
    assert np.abs(corr.dq - ref.dq).max() <= 1e-6 and abs(corr.pred - ref.pred) <= 1e-6 * max(1.0, abs(ref.pred))


@pytest.mark.parametrize("seed", SEEDS)
def test_hull_distance_is_the_least_triangle_distance(seed, monkeypatch):
    rng = np.random.default_rng(seed)
    size = rng.uniform(0.05, 0.3, size=3)
    h = Hull(rng.normal(size=(int(rng.integers(4, 400)), 3)) * size)
    x = rng.normal(size=(6000, 3)) * size * rng.uniform(1.0, 2.5)
    monkeypatch.setenv("ROTO_THREADS", "1")
    d, n = h.signed_distance(x)
    plane = (x @ h.nrm.T + h.off).max(axis=1)
    near = closest_on_triangles(x[:, None], h.tri[None, :, 0], h.tri[None, :, 1], h.tri[None, :, 2])
    scan = np.linalg.norm(x[:, None] - near, axis=2).min(axis=1)
    inside = plane <= 0
    assert inside.sum() > 20 and (~inside).sum() > 500
    assert np.abs(d[inside] - plane[inside]).max() < 1e-15
    assert np.abs(d[~inside] - scan[~inside]).max() < 1e-12
    assert np.abs(np.linalg.norm(n, axis=1) - 1).max() < 1e-9
    far = float(np.median(plane))
    df, nf = h.signed_distance(x, far=far)
    cut = plane >= far
    assert np.abs(df[cut] - plane[cut]).max() < 1e-15 and np.array_equal(df[~cut], d[~cut]) and np.all(df <= d + 1e-12)
    assert np.array_equal(nf[~cut], n[~cut])
    monkeypatch.setenv("ROTO_THREADS", "4")
    for a, b in zip(h.signed_distance(x), (d, n)):
        assert np.array_equal(a, b)


@pytest.mark.parametrize("seed", SEEDS)
def test_the_cells_of_a_hull_give_the_distance_of_its_tree(seed):
    rng = np.random.default_rng(seed)
    size = rng.uniform(0.05, 0.3, size=3)
    h = Hull(rng.normal(size=(int(rng.integers(4, 400)), 3)) * size)
    x = rng.normal(size=(20000, 3)) * size * rng.uniform(0.6, 2.5)
    x[:4000] = h.vertices[rng.integers(0, len(h.vertices), 4000)] + rng.normal(size=(4000, 3)) * 1e-3
    x[4000:4200] = h.vertices[rng.integers(0, len(h.vertices), 200)]
    d, n = _core.hull_distance(x, np.inf, *h._faces, 1)
    assert (d > 0).sum() > 2000 and (d < 0).sum() > 200
    for cell, threads in ((0.01, 1), (0.01, 4), (0.003, 2), (0.05, 2)):
        dc, nc = _core.hull_distance(x, np.inf, *h._faces, threads, cell)
        assert np.array_equal(dc, d) and np.array_equal(nc, n)


@pytest.mark.parametrize("seed", range(2))
def test_the_gap_cost_of_the_engine_is_the_gap_cost_of_its_rows(tmp_path, seed):
    base = conftest.fixture_problem(tmp_path, conftest.robot())
    T, rng = len(base.targets), np.random.default_rng(seed)
    pts = rng.normal(size=(400, 3))
    pts = pts / np.linalg.norm(pts, axis=1, keepdims=True) * [0.25, 0.2, 0.3] * (1 + 0.05 * rng.random((400, 1)))
    c = base.targets.mean(axis=1) + [0.15, 0.0, 0.0] + 0.006 * rng.normal(size=(T, 3)).cumsum(axis=0)
    quat = rng.normal(size=4)
    blob = objects.SceneObject("blob", pts, c, np.tile(quat / np.linalg.norm(quat), (T, 1)))
    sv = OmniSolver(ObjectProblem(**vars(base), objects=(blob,)), OmniConfig(w_ground_gap=50.0, w_mesh=0.0))
    q = np.tile(sv.bind_qpos, (T, 1))
    q[:, :3] = c + 0.1 * rng.normal(size=(T, 3))
    q[:, 2] = np.maximum(q[:, 2], 0.6)
    q[:, 7:] += 0.3 * rng.normal(size=(T, sv.model.nq - 7))
    rows = inside = 0
    for t in range(T):
        fr = sv.frame(t, q[t], False)
        cost, _ = objects.gap_cost(sv.gap[t], t, fr.p_s, sv.calm, sv.ground, sv.cfg.contact_delta)
        assert abs(cost - fr.gap) <= 1e-12 * max(1.0, cost), t
        for i, ks, *_ in sv.gap[t]:
            if i >= 0:
                R = sv.calm[i].rot[t]
                rows += len(ks)
                inside += int((sv.calm[i].signed_distance((fr.p_s[ks] - sv.calm[i].pos[t]) @ R)[0] < 0).sum())
    assert rows > 100 and inside > 0


@pytest.mark.parametrize("seed", SEEDS)
def test_ground_distance_changes_by_at_most_the_motion_of_the_point(seed):
    rng = np.random.default_rng(seed)
    lo = rng.uniform(-1.0, 1.0, size=(5, 3))
    boxes = ground.check(np.vstack([np.hstack([lo, lo + rng.uniform(0.05, 0.8, size=(5, 3))]),
                                    [-np.inf, -np.inf, -np.inf, np.inf, np.inf, rng.uniform(-1.0, 0.0)]]))
    x = rng.uniform(-1.5, 1.5, size=(20000, 3))
    step = rng.normal(size=x.shape) * rng.choice([1e-6, 1e-3, 0.03, 0.5], size=(len(x), 1))
    d, d2 = ground.distance(boxes, x), ground.distance(boxes, x + step)
    assert (d < 0).sum() > 100 and np.all(np.abs(d2 - d) <= np.linalg.norm(step, axis=1) + 1e-12)
    assert np.abs(np.linalg.norm(ground.normal(boxes, x), axis=1) - 1.0).max() < 1e-12
