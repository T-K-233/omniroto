"""The HPIPM step QPs (ocp.py): reachable hard rows, the trajectory QP against a dense reference, object reuse and
the one-frame dense QP."""
import numpy as np
import pytest

import conftest
from roto import _core, ocp

NV = 3


def _stage(nv=NV, **fields) -> ocp.Stage:
    """A Stage of ``nv`` dofs with the cost 0.5 |dq|^2, the box [-1, 1] and no rows; ``fields`` replace its fields."""
    base = dict(H=np.eye(nv), g=np.zeros(nv), lb=np.full(nv, -1.0), ub=np.full(nv, 1.0), C_ground=np.zeros((0, nv)),
                l_ground=np.zeros(0), C_coll=np.zeros((0, nv)), l_coll=np.zeros(0), w_coll=np.zeros(0))
    return ocp.Stage(**{**base, **fields})


def _problem(T=4, nf=(2, 2, 2, 2), ni=(1, 0, 1, 0), delta=0.1, l_ground=0.0, vel=0.5):
    """T frames of NV dofs, stage cost 0.5 |dq|^2 + 0.1 sum(dq), box [-1, 1] and trust region delta: nf[t] ground rows
    dq[0] >= l_ground, ni[t] soft rows dq[1] >= -0.5 (weight 100) and velocity rows |dq_{t+1} - dq_t| <= vel."""
    stages = [_stage(g=np.full(NV, 0.1), C_ground=np.tile([[1.0, 0.0, 0.0]], (nf[t], 1)),
                     l_ground=np.full(nf[t], l_ground), C_coll=np.tile([[0.0, 1.0, 0.0]], (ni[t], 1)),
                     l_coll=np.full(ni[t], -0.5), w_coll=np.full(ni[t], 1e2),
                     vel_lo=np.full(NV, -vel) if t < T - 1 else None, vel_hi=np.full(NV, vel) if t < T - 1 else None)
              for t in range(T)]
    return ocp.OcpProblem(stages=stages, c=np.zeros((T, NV)), lam=np.ones(NV), hinge_dof=np.arange(NV), delta=delta)


def test_unreachable_hard_row_binds_inside_the_box():
    """Ground rows dq[0] >= 0.5 beyond the box [-0.1, 0.1] move to r_max - ROW_INSET (r_max - r_min) in the trajectory
    QP and the frame QP, and bind there against the pull of the cost to -0.1; a reachable row keeps its bound."""
    prob = _problem(l_ground=0.5)
    moved = 0.1 - ocp.ROW_INSET * 0.2
    res = ocp.solve_step(prob, ocp.HpipmCache())
    assert res.status == 0 and np.allclose(res.dq[:, 0], moved, atol=1e-5)
    status, dq, _ = ocp.solve_frame_qp(prob.stages[0], prob.delta, ocp.DenseCache())
    assert status == 0 and abs(dq[0] - moved) < 1e-5
    assert np.array_equal(ocp.reachable(_problem(l_ground=0.05).stages[0], 0.1)[3], [0.05, 0.05])


def test_solve_step_meets_the_ground_rows_and_the_box():
    prob = _problem()
    res = ocp.solve_step(prob, ocp.HpipmCache())
    assert res.status == 0
    assert np.all(res.dq[:, 0] >= -1e-6)            # ground rows C dq >= 0
    assert np.all(np.abs(res.dq) <= prob.delta + 1e-6)


def test_solve_step_meets_the_velocity_rows():
    """A pull of the last frame far past the velocity rows: every hinge step stays within them."""
    prob = _problem(nf=(0, 0, 0, 0), ni=(0, 0, 0, 0), delta=1.0, vel=0.1)
    prob.stages[-1].g = np.full(NV, -50.0)
    res = ocp.solve_step(prob, ocp.HpipmCache())
    assert res.status == 0
    v = np.diff(res.dq, axis=0)
    assert np.all(np.abs(v) <= 0.1 + 1e-6)
    assert np.all(v[-1] >= 0.1 - 1e-3)                # the rows bind


def _pull_problem(g0, lb=-1.0, ub=1.0, delta=1.0, row=None):
    """Two frames of NV dofs, stage cost 0.5 |dq|^2 + g0' dq_0, box [lb, ub] on dq_0[0] and trust region delta; an
    optional ground row dq_0[0] >= row."""
    lo, hi = np.full(NV, -1.0), np.full(NV, 1.0)
    lo[0], hi[0] = lb, ub
    nf = 0 if row is None else 1
    stages = [_stage(g=np.asarray(g0, dtype=float), lb=lo, ub=hi,
                     C_ground=np.tile([[1.0, 0.0, 0.0]], (nf, 1)), l_ground=np.full(nf, row if nf else 0.0)),
              _stage()]
    return ocp.OcpProblem(stages=stages, c=np.zeros((2, NV)), lam=np.ones(NV), hinge_dof=np.array([0]), delta=delta)


@pytest.mark.parametrize("case,expected", [
    (dict(g0=[1.0, 0, 0], row=-0.1), 0.9),                  # ground row dq[0] >= -0.1: lam = 1 - 0.1
    (dict(g0=[1.0, 0, 0], lb=-0.05), 0.95),                    # joint range inside the trust region
    (dict(g0=[1.0, 0, 0], delta=0.05), 0.0),                   # trust region: not a constraint
    (dict(g0=[-1.0, 0, 0], lb=-0.5, ub=-0.2, delta=0.05), 1.2),   # collapsed box [-0.2, -0.2]: upper side = range
])
def test_frame_qp_lam_hard_is_the_largest_hard_multiplier(case, expected):
    """The one-frame QP of stage 0 of the pull problems: the multipliers of its ground rows and box sides."""
    prob = _pull_problem(**case)
    status, _, lam = ocp.solve_frame_qp(prob.stages[0], prob.delta, ocp.DenseCache())
    assert status == 0
    assert abs(lam - expected) < 1e-3


def _collision_problem(ni_mid: int):
    """Collision rows on frame 1 only: one slack row, then ``ni_mid - 1`` binding rows dq[1] >= 0.05."""
    T = 4
    stages = []
    for t in range(T):
        ni = ni_mid if t == 1 else 0
        stages.append(_stage(H=100 * np.eye(NV), C_coll=np.tile([[0.0, 1.0, 0.0]], (ni, 1)),
                             l_coll=np.array([-0.5, 0.05, 0.05][:ni]), w_coll=np.full(ni, 1e2)))
    return ocp.OcpProblem(stages=stages, c=np.zeros((T, NV)), lam=np.ones(NV), hinge_dof=np.arange(NV), delta=0.1)


def test_reused_objects_solve_the_same_qp_as_new_ones():
    """Objects of unchanged dimensions are reused with the new data and give the same step as new objects."""
    fresh = ocp.solve_step(_collision_problem(3), ocp.HpipmCache())
    cache = ocp.HpipmCache()
    other = _collision_problem(3)
    other.stages[1].l_coll = np.array([-0.5, -0.5, -0.5])
    ocp.solve_step(other, cache)
    reused = ocp.solve_step(_collision_problem(3), cache)
    assert cache.n_build == 1                         # same dimensions: the objects are reused
    assert fresh.status == 0 and reused.status == 0
    assert abs(fresh.dq[1, 1] - 0.05) < 1e-3          # w 1e2 against H 100: the binding rows hold
    assert np.abs(reused.dq - fresh.dq).max() < 1e-9
    small = ocp.solve_step(_collision_problem(1), cache)
    assert cache.n_build == 2                         # other dimensions: new objects in the larger QP's memory
    assert np.array_equal(small.dq, ocp.solve_step(_collision_problem(1), ocp.HpipmCache()).dq)


def test_ocp_qp_refuses_a_call_before_build():
    with pytest.raises(ValueError, match="build"):
        _core.OcpQp().solve()


def _random_problem(T=10, nv=5, seed=0, with_contacts=True):
    rng = np.random.default_rng(seed)
    stages = []
    for t in range(T):
        A = rng.normal(size=(nv, nv))
        st = _stage(nv, H=A @ A.T + np.eye(nv), g=rng.normal(size=nv),
                    vel_lo=np.full(nv, -0.5) if t < T - 1 else None, vel_hi=np.full(nv, 0.5) if t < T - 1 else None)
        if with_contacts and t < T - 1 and t != 3:      # stage 3 without rows
            m = int(rng.integers(1, 7))
            st.con_C, st.con_D = rng.normal(size=(m, nv)), rng.normal(size=(m, nv))
            st.con_grad, st.con_curv = rng.normal(size=m) * 1e3, rng.uniform(1e4, 2e5, size=m)
        stages.append(st)
    return ocp.OcpProblem(stages=stages, c=rng.normal(size=(T, nv)), lam=rng.uniform(1, 100, size=nv),
                          hinge_dof=np.arange(nv), delta=0.1)


def _dense_reference(prob):
    T, nv = len(prob.stages), prob.nv
    n = T * nv
    H, g = np.zeros((n, n)), np.zeros(n)
    for t, st in enumerate(prob.stages):
        H[t * nv:(t + 1) * nv, t * nv:(t + 1) * nv] += st.H
        g[t * nv:(t + 1) * nv] += st.g
    for k in range(1, T - 1):                  # 0.5 ||Lam^(1/2)(dq_{k+1} - 2 dq_k + dq_{k-1} + c_k)||^2
        D2 = np.zeros((nv, n))
        D2[:, (k + 1) * nv:(k + 2) * nv] = np.eye(nv)
        D2[:, k * nv:(k + 1) * nv] = -2 * np.eye(nv)
        D2[:, (k - 1) * nv:k * nv] = np.eye(nv)
        H += D2.T @ (prob.lam[:, None] * D2)
        g += D2.T @ (prob.lam * prob.c[k])
    for t, st in enumerate(prob.stages[:-1]):  # - con_grad' a + 0.5 a' diag(con_curv) a,  a = A z
        if st.con_C is not None:
            A = np.zeros((len(st.con_C), n))
            A[:, t * nv:(t + 1) * nv], A[:, (t + 1) * nv:(t + 2) * nv] = st.con_C, st.con_D
            H += A.T @ (st.con_curv[:, None] * A)
            g -= A.T @ st.con_grad
    return H, g


@pytest.mark.parametrize("with_contacts", [True, False])
def test_dense_gradient_is_the_linear_term_of_the_dense_reference(with_contacts):
    prob = _random_problem(with_contacts=with_contacts)
    g_ref = _dense_reference(prob)[1]
    assert np.abs(conftest.dense_gradient(prob) - g_ref).max() <= 1e-12 * np.abs(g_ref).max()


def test_step_is_the_dense_minimiser():
    """Inside a loose box and without rows the HPIPM step is the dense Newton step -H^-1 g."""
    prob = _random_problem(T=6, nv=4, seed=1)
    prob.delta = 1e3
    for st in prob.stages:
        st.vel_lo = st.vel_hi = None
        st.lb, st.ub = np.full(prob.nv, -1e3), np.full(prob.nv, 1e3)
    H, g = _dense_reference(prob)
    z = -np.linalg.solve(H, g)
    res = ocp.solve_step(prob, ocp.HpipmCache())
    assert res.status == 0
    assert np.abs(res.dq.ravel() - z).max() <= 1e-4 * max(1.0, np.abs(z).max())


def test_model_decrease_is_the_qp_objective_and_the_step_minimises_it():
    """model_decrease equals the dense QP objective (stage costs, second differences, contact model and L1 rows) at
    the step and at random points, and the HPIPM step decreases it at least as much as any fraction of it (all
    feasible, as the zero step and the step are)."""
    prob = _random_problem(T=8, nv=4, seed=2)
    rng = np.random.default_rng(5)
    nv = prob.nv
    for st in prob.stages:
        m = 3
        st.C_coll, st.l_coll, st.w_coll = rng.normal(size=(m, nv)), rng.normal(size=m) * 0.05, np.full(m, 50.0)
    H, g = _dense_reference(prob)

    def dense(z):
        dq = z.reshape(-1, nv)
        l1 = 0.0
        for t, st in enumerate(prob.stages):
            l1 += st.w_coll @ (np.maximum(st.l_coll - st.C_coll @ dq[t], 0.0) - np.maximum(st.l_coll, 0.0))
        return -(0.5 * z @ H @ z + g @ z + l1)

    res = ocp.solve_step(prob, ocp.HpipmCache())
    assert res.status == 0 and res.pred > 0.0
    assert res.pred == pytest.approx(dense(res.dq.ravel()), rel=1e-9)
    for _ in range(3):
        z = rng.normal(size=res.dq.size) * 0.05
        assert ocp.model_decrease(prob, z.reshape(-1, nv)) == pytest.approx(dense(z), rel=1e-9, abs=1e-12)
    for frac in (0.25, 0.5, 0.9):
        assert ocp.model_decrease(prob, frac * res.dq) <= res.pred * (1.0 + 1e-6)


def test_slope_is_the_derivative_of_the_predicted_decrease():
    """OcpResult.slope, the sum of the multipliers of the trust-region sides, matches the central difference of pred
    over the trust region on a QP whose trust region binds."""
    prob = _random_problem(T=6, nv=4, seed=3)
    for st in prob.stages:
        st.lb, st.ub = np.full(prob.nv, -10.0), np.full(prob.nv, 10.0)
    res = ocp.solve_step(prob, ocp.HpipmCache())
    assert res.status == 0 and res.slope > 0.0
    h = 1e-4 * prob.delta
    pred = []
    for d in (prob.delta - h, prob.delta + h):
        prob.delta = d
        pred.append(ocp.solve_step(prob, ocp.HpipmCache()).pred)
    assert (pred[1] - pred[0]) / (2 * h) == pytest.approx(res.slope, rel=1e-3)


def test_soft_rows_hold_by_their_own_weight():
    """Soft rows dq_0 >= 0.5 (weight 0.1) and dq_1 >= 0.5 (weight 10) against 0.5 |dq|^2: a row holds only when its
    weight exceeds its multiplier (0.5), so dq_0 stops at 0.1 and dq_1 reaches 0.5, in the frame QP and the OCP QP."""
    rows = dict(C_coll=np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]), l_coll=np.array([0.5, 0.5]),
                w_coll=np.array([0.1, 10.0]))
    status, dq, _ = ocp.solve_frame_qp(_stage(**rows), 1.0, ocp.DenseCache())
    assert status == 0
    assert dq[:2] == pytest.approx([0.1, 0.5], abs=1e-4)
    stages = [_stage(vel_lo=np.full(NV, -2.0), vel_hi=np.full(NV, 2.0), **rows), _stage()]
    res = ocp.solve_step(ocp.OcpProblem(stages=stages, c=np.zeros((2, NV)), lam=np.zeros(NV), hinge_dof=np.arange(NV),
                                        delta=1.0),
                         ocp.HpipmCache())
    assert res.status == 0
    assert res.dq[0, :2] == pytest.approx([0.1, 0.5], abs=1e-4)


def test_frame_qp_box_ground_and_soft_rows():
    # minimise 0.5 |dq - (1, -1, 0.5)|^2 with dq_0 + dq_1 >= 0.2 (hard), dq_2 <= 0.1 (L1 weight 100), box 0.8
    st = ocp.Stage(H=np.eye(NV), g=-np.array([1.0, -1.0, 0.5]), lb=np.full(NV, -np.inf), ub=np.full(NV, np.inf),
                   C_ground=np.array([[1.0, 1.0, 0.0]]), l_ground=np.array([0.2]),
                   C_coll=np.array([[0.0, 0.0, -1.0]]), l_coll=np.array([-0.1]), w_coll=np.array([100.0]))
    status, dq, _ = ocp.solve_frame_qp(st, 0.8, ocp.DenseCache())
    assert status == 0
    assert dq[0] + dq[1] >= 0.2 - 1e-6
    assert np.all(np.abs(dq) <= 0.8 + 1e-9)
    assert dq[2] == pytest.approx(0.1, abs=1e-4)          # the L1 weight is far above the pull of 0.4
    assert dq[0] == pytest.approx(0.8, abs=1e-4)          # box-limited
    assert dq[1] == pytest.approx(-0.6, abs=1e-4)         # ground row active: dq_1 = 0.2 - dq_0


TENDON = dict(C_ten=np.array([[-1.0, -1.0, 0.0]]), l_ten=np.array([-1.0]))   # a tendon row dq[0] + dq[1] <= 1


def test_tendon_rows_clip_the_frame_qp():
    """A pull to dq = (0.8, 0.8, 0): without the tendon row the frame QP reaches it, with it dq[0] + dq[1] = 1 and the
    row's multiplier 0.3 is lam_hard."""
    free = _stage(g=np.array([-0.8, -0.8, 0.0]))
    status, dq, _ = ocp.solve_frame_qp(free, 1.0, ocp.DenseCache())
    assert status == 0 and np.allclose(dq, [0.8, 0.8, 0.0], atol=1e-4)
    status, dq, lam = ocp.solve_frame_qp(ocp.Stage(**{**free.__dict__, **TENDON}), 1.0, ocp.DenseCache())
    assert status == 0 and np.allclose(dq, [0.5, 0.5, 0.0], atol=1e-4) and abs(lam - 0.3) < 1e-3


def test_tendon_rows_clip_the_trajectory_qp():
    """The same pull on every frame of a trajectory QP: each frame stops on its tendon row."""
    prob = _problem(nf=(0, 0, 0, 0), ni=(0, 0, 0, 0), delta=1.0, vel=1.0)
    for st in prob.stages:
        st.g = np.array([-0.8, -0.8, 0.0])
    assert np.all(ocp.solve_step(prob, ocp.HpipmCache()).dq[:, :2].sum(axis=1) > 1.5)
    for st in prob.stages:
        st.C_ten, st.l_ten = TENDON["C_ten"], TENDON["l_ten"]
    res = ocp.solve_step(prob, ocp.HpipmCache())
    assert res.status == 0 and np.allclose(res.dq[:, :2].sum(axis=1), 1.0, atol=1e-4)


def test_a_stage_without_tendon_rows_builds_the_same_qp():
    """Empty tendon rows leave the hard rows the ground rows (the same arrays) and the step bit for bit."""
    prob = _problem()
    base = ocp.solve_step(prob, ocp.HpipmCache())
    frame = ocp.solve_frame_qp(prob.stages[0], prob.delta, ocp.DenseCache())
    for st in prob.stages:
        st.C_ten, st.l_ten = np.zeros((0, NV)), np.zeros(0)
        C, lo = st.hard()
        assert C is st.C_ground and lo is st.l_ground
    again = ocp.solve_step(prob, ocp.HpipmCache())
    assert again.dq.tobytes() == base.dq.tobytes() and again.iters == base.iters
    status, dq, lam = ocp.solve_frame_qp(prob.stages[0], prob.delta, ocp.DenseCache())
    assert status == frame[0] and dq.tobytes() == frame[1].tobytes() and lam == frame[2]
