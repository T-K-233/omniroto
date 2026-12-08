"""Sequential warm start (``sequential_warm_start``): the clip's own problem solved frame by frame (``FrameProblem``:
Gauss-Newton steps, one HPIPM dense QP each, a box trust region and a line search on the exact L1 merit) in three
passes, a per-frame pick among them by the objective of the trajectory problem, a blend at each switch and a re-solve
of every blended frame in the ground."""
import copy
import time
from typing import TYPE_CHECKING

import mujoco
import numpy as np

from .. import kin, ocp
from ..collision import DISTMAX
from .config import DELTA_MAX, DELTA_MIN, FTOL, HARD_TOL, LINE_SEARCH_ALPHAS, RAISE_TOL, next_delta, relative_decrease

if TYPE_CHECKING:
    from .solver import FrameLin, RowIds, Solver

WARM_ITER_FIRST = 100   # Gauss-Newton steps of each solve of the first frame of a pass, and of a re-solve
WARM_ITER = 10          # Gauss-Newton steps of every later frame
WARM_VEL = 3.0          # rad^-2 frame^2, proximal weight of |q_t - q_s|^2 on the hinges, s the frame a pass comes from
STEP_TOL = 2e-3         # rad, or m: a frame step whose largest entry is under this ends the frame
HARD_W = 1e6            # weight of the hard violation in the merit that picks among poses (``FrameProblem.pick_merit``)
LIMIT_TOL = 1e-3        # rad: a hinge this close to a range limit is at it (``frame0``), two axes this close to
                        # parallel are parallel, a bind pose this close to a singular angle is on neither branch


def aligned_bind_pose(solver: Solver, t: int = 0) -> np.ndarray:
    """Bind pose with its hinges clipped to the joint and tendon ranges (``Solver.clip_hinges``), the root moved by the
    weighted rigid fit (Kabsch) of its tracked slots to the targets of frame ``t``, then moved out of the ground by
    ``Solver.restore_ground`` (a root translation that puts every floor sample and every collider ground_margin from
    the ground; a standing bind pose fitted to a crouch reaches into the ground)."""
    q = solver.bind_qpos.copy()
    q[solver.hinge_qpos] = solver.clip_hinges(q[solver.hinge_qpos])
    P, Q = slot_positions(solver, q)[solver.wmask], solver.targets[t][solver.wmask]
    w = solver.w_slot / solver.w_slot.sum()
    cp, cq = w @ P, w @ Q
    M = ((P - cp) * w[:, None]).T @ (Q - cq)
    U, _, Vt = np.linalg.svd(M)
    D = np.diag([1.0, 1.0, np.sign(np.linalg.det(Vt.T @ U.T))])
    R = Vt.T @ D @ U.T
    q[:3] = R @ q[:3] + (cq - R @ cp)
    q_fit, q_root = np.zeros(4), np.zeros(4)
    mujoco.mju_mat2Quat(q_fit, R.ravel())
    mujoco.mju_mulQuat(q_root, q_fit, q[3:7])
    q[3:7] = q_root / np.linalg.norm(q_root)
    return solver.restore_ground(q[None])[0]


def slot_positions(solver: Solver, q: np.ndarray) -> np.ndarray:
    """(K, 3) slot positions of pose ``q``."""
    m, d = solver.model, solver.data
    kin.forward(m, d, q)
    return kin.point_positions(d.xpos, d.xmat.reshape(-1, 3, 3), solver.slot_bid, solver.slot_local)[0]


class Side:
    """Fixed frames on one side of frame t: s = t - ``step`` is the neighbour (``step`` +1 for the frames before t, -1
    for those after), q1 = q_s, q2 = q_{s - step} or None; the contact interval between s and t is k-1 -> k."""

    def __init__(self, solver: Solver, t: int, step: int, q1: np.ndarray, q2: np.ndarray | None):
        self.step, self.q1, self.k = step, q1, (t if step == 1 else t + 1)
        self.v2 = None if q2 is None else kin.differentiate(solver.model, q2[None], q1[None])[0]
        self.n_con = len(solver.con_w[self.k - 1])
        self.p1 = slot_positions(solver, q1)   # slot positions of q_s


class FrameProblem:
    """Problem of frame ``t`` with the frames of ``sides`` fixed, each (step, q1, q2) as ``Side`` takes it: the side
    of a pass, the neighbours in ``repair_ground`` (one at a clip end), or none. ``collide`` keeps the collision term.

    It holds every term of the trajectory problem that involves q_t and no frame beyond the fixed ones: tracking of
    frame t; per side the second difference centred at s, (q_t - q_s) - (q_s - q_{s - step}), and with both sides the
    one centred at t (smoothness weights); per side the contact rows of the interval between s and t; the joint and
    tendon ranges, the ground rows and per side |q_t - q_s| <= v_j / fps per hinge j (all hard); the self-collision
    rows of frame t (L1, w_coll). In a pass (``w_vel`` = WARM_VEL), a proximal term 0.5 w_vel |q_t - q_s|^2 on the
    hinges keeps frame t on the joint-space branch of frame s (at a shoulder singularity the arm has two branches of
    equal tracking cost, and the other one can run into joint limits frames later); it is no term of the trajectory
    problem and none of ``pick_merit``. Each step QP holds the step damping (``Solver.frame``)."""

    def __init__(self, solver: Solver, t: int, collide: bool, *sides: tuple[int, np.ndarray, np.ndarray | None],
                 w_vel: float = 0.0):
        self.solver, self.t, self.w_vel = solver, t, w_vel
        self.w_coll = solver.cfg.w_coll if collide else 0.0
        self.sides = [Side(solver, t, *side) for side in sides]

    def _velocities(self, qt: np.ndarray) -> list[np.ndarray]:
        """q_t (-) q_s per side."""
        return [kin.differentiate(self.solver.model, side.q1[None], qt[None])[0] for side in self.sides]

    def _velocity_jacobians(self, qt: np.ndarray) -> list[np.ndarray]:
        """(nv, nv) Jacobian of q_t (-) q_s in the step of q_t per side: I, but on the root rotation dofs 3:6 the
        Jacobian of the log map (mjd_subQuat), as in ``solver.smooth_rotation_gradient``."""
        out = []
        for side in self.sides:
            J, D = np.eye(self.solver.nv), np.zeros(9)
            mujoco.mjd_subQuat(qt[3:7], side.q1[3:7], D, None)
            J[3:6, 3:6] = D.reshape(3, 3)
            out.append(J)
        return out

    def _contact(self, side: Side, p_s: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """``Solver.contact_huber`` of the interval between s and t of ``side`` at the slot positions ``p_s`` of t."""
        return self.solver.contact_huber(side.k, *(p_s, side.p1)[::side.step])

    def merit(self, qt: np.ndarray, prox: bool = True) -> tuple[float, float, float, float, float, FrameLin]:
        """Terms of the exact L1 merit cost + rho * hard (collision queries to coll_margin) -> (cost, plus the proximal
        term if ``prox``; hard violation, its largest entry, collision and ground violation, ``Solver.frame``)."""
        sv, cfg = self.solver, self.solver.cfg
        fr = sv.frame(self.t, qt, False, coll_cutoff=cfg.coll_margin)
        f = fr.point + fr.normal + fr.mesh + fr.gap
        v1 = self._velocities(qt)
        for side, v in zip(self.sides, v1):
            f += 0.5 * self.w_vel * prox * float(v[sv.hinge_dof] @ v[sv.hinge_dof])
            if side.v2 is not None:
                c = v - side.v2
                f += 0.5 * float(np.sum(sv.lam * c * c))
            if side.n_con:
                f += float(self._contact(side, fr.p_s)[1].sum())
        if len(v1) == 2:   # the second difference centred at t: -(sum of q_t (-) q_s over the two sides)
            c = v1[0] + v1[1]
            f += 0.5 * float(np.sum(sv.lam * c * c))
        fv = np.maximum(cfg.ground_margin - np.concatenate([fr.gp.h, fr.hull_d]), 0.0)
        ground = fv.sum()
        qh = qt[sv.hinge_qpos]
        lim, ten = sv.limit_violation(qh), sv.tendon_violation(qh)
        vel = [sv.velocity_violation(qh - side.q1[sv.hinge_qpos]) for side in self.sides]
        hard = sum((x.sum() for x in vel), ground + lim.sum() + ten.sum())
        hard_max = max(fv.max(initial=0.0), lim.max(), ten.max(initial=0.0), *(x.max() for x in vel))
        coll = float(np.maximum(sv.margin - fr.dist, 0.0).sum())
        return f + self.w_coll * coll, float(hard), float(hard_max), coll, float(ground), fr

    def pick_merit(self, qt: np.ndarray) -> float:
        """cost (no proximal term) + HARD_W * hard violation of ``qt``, counted when one violation exceeds HARD_TOL (a
        feasible pose has none): the merit that picks among poses (``frame0``, ``start``, ``pick_passes``)."""
        cost, hard, hard_max, *_ = self.merit(qt, False)
        return cost + HARD_W * hard * (hard_max > HARD_TOL)

    def start(self) -> np.ndarray:
        """Start pose in a pass: q_s, or the constant-velocity prediction q_s (+) (q_s (-) q_{s - step}) clipped to the
        joint and tendon ranges and restored clear of the ground when its ``pick_merit`` is lower (q_s without q2)."""
        sv, side = self.solver, self.sides[0]
        if side.v2 is None:
            return side.q1
        q = kin.integrate(sv.model, side.q1[None], side.v2[None])[0]
        q[sv.hinge_qpos] = sv.clip_hinges(q[sv.hinge_qpos])
        q = sv.restore_ground(q[None])[0]
        return side.q1 if self.pick_merit(side.q1) <= self.pick_merit(q) else q

    def stage(self, qt: np.ndarray, delta: float) -> tuple[ocp.Stage, RowIds]:
        """Linearised frame problem at ``qt`` -> (ocp.Stage, ``RowIds`` of its ground rows): the joint-range and
        velocity box, the ground rows of an SQP step over it at trust region ``delta`` (``Solver.ground_rows``), the
        tendon and collision rows; exact smoothness gradients (``_velocity_jacobians``) with identity Hessian blocks."""
        sv = self.solver
        fr = sv.frame(self.t, qt, True)
        H, g = fr.H, fr.g
        v1, J1 = self._velocities(qt), self._velocity_jacobians(qt)
        for side, v, J in zip(self.sides, v1, J1):
            H[sv.hinge_dof, sv.hinge_dof] += self.w_vel
            g[sv.hinge_dof] += self.w_vel * v[sv.hinge_dof]
            if side.v2 is not None:
                H = H + np.diag(sv.lam)
                g = g + J.T @ (sv.lam * (v - side.v2))
            if side.n_con:
                _, _, hg, hc = self._contact(side, fr.p_s)
                A = sv.contact_jacobian(side.k, fr.J_s, side.step == 1)
                H = H + A.T @ (A * hc[:, None])
                g = g - side.step * (A.T @ hg)   # the residual holds -p_t in time order and +p_t in reverse
        if len(v1) == 2:   # the second difference centred at t, of Jacobian J1[0] + J1[1]
            H = H + 4.0 * np.diag(sv.lam)
            g = g + (J1[0] + J1[1]).T @ (sv.lam * (v1[0] + v1[1]))
        near = (fr.dist < DISTMAX) & (self.w_coll > 0)   # every pair the distance query resolves
        qh = qt[sv.hinge_qpos]
        lb, ub = sv.hinge_box(qh)
        for side in self.sides:   # q_s holds the joint ranges, so the box holds q_s - qh
            q1h = side.q1[sv.hinge_qpos]
            lb[sv.hinge_dof] = np.maximum(lb[sv.hinge_dof], q1h - sv.vmax_frame - qh)
            ub[sv.hinge_dof] = np.minimum(ub[sv.hinge_dof], q1h + sv.vmax_frame - qh)
        C_ground, l_ground, rows = sv.ground_rows(fr, *ocp.box(lb, ub, delta))
        C_ten, l_ten = sv.tendon_rows(qh)
        return ocp.Stage(H=H, g=g, lb=lb, ub=ub, C_ground=C_ground, l_ground=l_ground,
                         C_coll=fr.grad[near], l_coll=sv.margin[near] - fr.dist[near],
                         w_coll=np.full(int(near.sum()), self.w_coll), C_ten=C_ten, l_ten=l_ten), rows

    def solve(self, q0: np.ndarray, max_iter: int, cache: ocp.DenseCache) -> tuple[np.ndarray, int, float, float]:
        """Gauss-Newton steps from ``q0`` -> (q_t, iterations, largest hard violation, coll violation). The merit
        weighs the hard violations by Powell's weight from the hard multipliers of each frame QP, from 0. Every step
        stays in its box, so every iterate holds the joint ranges and the velocity bounds. A trial that crosses a ground
        row the QP lacks (``Solver.missed_pairs``) ends the line search; the QP gets those rows and is solved again at
        the same trust region, in the same step, as in the SQP. A rejected step halves the trust region and keeps the
        linearisation, joined by the rows of the shortest trial (``Solver.trial_rows``) when that trial raised the
        ground or collision violation. The steps stop under DELTA_MIN and, while no hard violation exceeds HARD_TOL, at
        an accepted step of relative decrease under FTOL or length under STEP_TOL, or at a rejected step under STEP_TOL
        without new rows."""
        sv, q = self.solver, q0.copy()
        cost, hard, hard_max, coll, flo, _ = self.merit(q)
        rho, delta, st, it = 0.0, DELTA_MAX, None, 0   # rho: merit weight of the hard violations
        while it < max_iter:
            if st is None:
                st, rows = self.stage(q, delta)
            status, dq, lam = ocp.solve_frame_qp(st, delta, cache)
            accepted = missed = False
            if status == 0:
                rho = max(lam, 0.5 * (rho + lam))   # Powell's; an L1 merit is exact at a weight >= the multipliers
                merit = cost + rho * hard
                for alpha in LINE_SEARCH_ALPHAS:
                    q_try = kin.integrate(sv.model, q[None], dq[None], alpha)[0]
                    m_try = self.merit(q_try)
                    sample, hull = sv.missed_pairs(m_try[5].gp, m_try[5].hull_d, rows)
                    if missed := len(sample) + len(hull) > 0:
                        break
                    if accepted := m_try[0] + rho * m_try[1] < merit:
                        break
            if missed:
                rows = sv.add_ground_rows(st, rows, q, sample, hull)
                continue
            it += 1
            if not accepted:
                delta *= 0.5
                if delta < DELTA_MIN:
                    break
                n_rows = 0
                if status == 0 and ((self.w_coll > 0 and m_try[3] > coll + RAISE_TOL) or m_try[4] > flo + RAISE_TOL):
                    C_f, l_f, C_c, l_c, _ = sv.trial_rows(self.t, q_try, alpha * dq)   # of the shortest trial
                    if self.w_coll == 0:
                        C_c, l_c = C_c[:0], l_c[:0]
                    n_rows = ocp.append_ground_rows(st, C_f, l_f) + ocp.append_coll_rows(st, C_c, l_c, self.w_coll)
                if not n_rows and status == 0 and np.abs(dq).max() < STEP_TOL and hard_max <= HARD_TOL:
                    break
                continue
            q, (cost, hard, hard_max, coll, flo, _), st = q_try, m_try, None
            rel = relative_decrease(merit, cost + rho * hard)
            delta = next_delta(delta, alpha)
            if (rel < FTOL or alpha * np.abs(dq).max() < STEP_TOL) and hard_max <= HARD_TOL:
                break
        return q, it, hard_max, coll


def frame0(solver: Solver, cache: ocp.DenseCache, t: int = 0) -> tuple[np.ndarray, int, float, float]:
    """First frame ``t`` of a pass (0 in time order, T-1 in reverse) -> (q_t, steps of every solve, largest hard
    violation, coll violation): of two paths from each start pose, the solution of least ``FrameProblem.pick_merit``,
    the first on a tie. Path one solves without the collision term, so the limbs reach the source's arrangement (crossed
    legs, crossed arms) through each other, then with it; path two solves with it from the start pose, as a limb that
    path one takes through another body can stay caught inside it. The start poses are ``aligned_bind_pose`` and, when
    the pick from it has hinges within LIMIT_TOL of a range limit, that pick with those hinges at mid-range. Every solve
    runs up to WARM_ITER_FIRST steps. The first frame sets the joint-space branch of the arms that the pass keeps."""
    fp, hq, lo, hi = FrameProblem(solver, t, True), solver.hinge_qpos, solver.hinge_lo, solver.hinge_hi
    start, best, n = aligned_bind_pose(solver, t), (np.inf,), 0
    for _ in range(2):
        q1, n1, _, _ = FrameProblem(solver, t, False).solve(start, WARM_ITER_FIRST, cache)
        n += n1
        for q, k, hard_max, coll in (fp.solve(q1, WARM_ITER_FIRST, cache), fp.solve(start, WARM_ITER_FIRST, cache)):
            n, merit = n + k, fp.pick_merit(q)
            best = (merit, q, hard_max, coll) if merit < best[0] else best
        at = (best[1][hq] - lo < LIMIT_TOL) | (hi - best[1][hq] < LIMIT_TOL)
        if not at.any():
            break
        start = best[1].copy()
        start[hq[at]] = 0.5 * (lo[at] + hi[at])
    return best[1], n, best[2], best[3]


def sequential_pass(solver: Solver, step: int, cache: ocp.DenseCache, head: tuple[np.ndarray, ...] | None = None,
                    n_head: int = 0) -> tuple[np.ndarray, ...]:
    """One pass frame by frame, in time order (``step`` +1) or in reverse (-1) -> per frame (q (T, nq), Gauss-Newton
    steps (T,), largest hard violation (T,) in m or rad, collision violation (T,) in m). Its first frame is
    ``frame0``; every later frame starts from ``FrameProblem.start`` and runs up to WARM_ITER steps. With ``n_head``
    > 0 the first ``n_head`` frames of the pass are those of the pass ``head``, and the solve starts after them."""
    T, order = solver.T, range(solver.T)[::step]
    if n_head:
        q, iters, hard, coll = (a.copy() for a in head)
    else:
        q, iters, hard, coll = np.zeros((T, solver.model.nq)), np.zeros(T, dtype=int), np.zeros(T), np.zeros(T)
        t = order[0]
        q[t], iters[t], hard[t], coll[t] = frame0(solver, cache, t)
    for i in range(max(n_head, 1), T):
        t = order[i]
        fp = FrameProblem(solver, t, True, (step, q[t - step], q[t - 2 * step] if i > 1 else None), w_vel=WARM_VEL)
        q[t], iters[t], hard[t], coll[t] = fp.solve(fp.start(), WARM_ITER, cache)
    return q, iters, hard, coll


def hinge_chains(model: mujoco.MjModel) -> list[tuple[int, int, int]]:
    """Every three consecutive hinges of the kinematic tree -> (i1, i2, i3) into ``kin.hinges``, root side first."""
    body = model.jnt_bodyid[kin.hinges(model)[0]]
    last = {int(b): i for i, b in enumerate(body)}   # body -> its last hinge

    def parent(i: int) -> int | None:   # the nearest hinge above hinge i
        if i > 0 and body[i - 1] == body[i]:
            return i - 1
        b = int(model.body_parentid[body[i]])
        while b > 0 and b not in last:
            b = int(model.body_parentid[b])
        return last.get(b)

    up = [parent(i) for i in range(len(body))]
    return [(up[up[i]], up[i], i) for i in range(len(body)) if up[i] is not None and up[up[i]] is not None]


def singular_angles(u1: np.ndarray, u2: np.ndarray, u3: np.ndarray) -> list[float]:
    """Angles (rad) of the middle hinge of a chain at which its first axis is parallel to its third, from the unit
    axes ``u1``, ``u2``, ``u3`` (3,) at q = 0. The third axis turned by the middle angle q has the component
    E + A cos q + B sin q along the first (docs/formulation.md, Warm start); a singular angle is an extreme of it
    within LIMIT_TOL, as an angle, of +1 or -1. There the two angle triples of one orientation meet."""
    E = (u1 @ u2) * (u2 @ u3)
    A, B = u1 @ u3 - E, u1 @ np.cross(u2, u3)
    return [np.arctan2(s * B, s * A) for s in (1, -1) if np.arccos(min(s * E + np.hypot(A, B), 1.0)) < LIMIT_TOL]


def locked_intervals(solver: Solver) -> list[tuple[int, float, float]]:
    """Two-branch chains of the model -> (index of the middle hinge, lo, hi in rad) per chain: the chains
    (``hinge_chains``) whose middle hinge range holds a singular angle (``singular_angles``, at every turn of 2 pi).
    The locked interval reaches from the bind-pose angle to the nearest singular angle in the range on each side, or
    to the range end; a chain whose bind pose is within LIMIT_TOL of a singular angle is on neither branch."""
    m, d = solver.model, mujoco.MjData(solver.model)
    kin.forward(m, d, np.r_[0.0, 0.0, 0.0, 1.0, np.zeros(m.nq - 4)])   # root unmoved, every hinge at 0
    jid = kin.hinges(m)[0]
    u = d.xaxis[jid] / np.linalg.norm(d.xaxis[jid], axis=1, keepdims=True)
    out = []
    for i1, i2, i3 in hinge_chains(m):
        lo, hi, bind = solver.hinge_lo[i2], solver.hinge_hi[i2], solver.bind_qpos[solver.hinge_qpos[i2]]
        qs = np.sort([x + k * 2 * np.pi for x in singular_angles(u[i1], u[i2], u[i3]) for k in (-1, 0, 1)
                      if lo <= x + k * 2 * np.pi <= hi])
        if len(qs) and np.abs(qs - bind).min() >= LIMIT_TOL:
            j = int(np.searchsorted(qs, bind))
            out.append((i2, qs[j - 1] if j else lo, qs[j] if j < len(qs) else hi))
    return out


def lock_chains(solver: Solver, intervals: list[tuple[int, float, float]]) -> Solver:
    """Copy of ``solver`` whose joint ranges hold every locked interval of ``intervals`` (``locked_intervals``): the
    same problem on the bind pose's branch of every two-branch chain. The copy shares every other field."""
    locked = copy.copy(solver)
    locked.hinge_lo, locked.hinge_hi = solver.hinge_lo.copy(), solver.hinge_hi.copy()
    for i, lo, hi in intervals:
        locked.hinge_lo[i], locked.hinge_hi[i] = max(locked.hinge_lo[i], lo), min(locked.hinge_hi[i], hi)
    return locked


def shared_frames(locked: Solver, intervals: list[tuple[int, float, float]], q: np.ndarray) -> int:
    """Number of leading frames of the pass ``q`` (T, nq) whose poses hold every locked interval of ``intervals``.
    These poses hold the joint ranges of ``locked`` (``lock_chains``), so its pass in time order keeps them."""
    mid = [i for i, _, _ in intervals]
    qh = q[:, locked.hinge_qpos[mid]]
    outside = ((qh < locked.hinge_lo[mid]) | (qh > locked.hinge_hi[mid])).any(axis=1)
    return int(np.argmax(np.append(outside, True)))


def pick_passes(solver: Solver, cand: np.ndarray) -> np.ndarray:
    """Per-frame pick among the passes ``cand`` (K, T, nq) -> (T,) index of the picked pass: of the K^T trajectories
    that take each frame from one pass, the one of least objective of the trajectory problem (``Terms.merit``) plus
    HARD_W times the violation of the ground, joint and tendon ranges of every frame with a violation over HARD_TOL. The
    sum splits into terms of one frame (``FrameProblem.pick_merit``, no sides), two (the contact rows) and three (the
    second difference of every dof), so dynamic programming over the passes of two consecutive frames finds its least
    value; ties go to the lower pass index, the frames at the end of the clip first. ``blend`` holds the velocity
    bounds at a switch."""
    K, T = cand.shape[:2]
    frame = np.array([[FrameProblem(solver, t, True).pick_merit(q) for q in cand[:, t]] for t in range(T)])
    if T == 1:
        return np.argmin(frame, axis=1)
    p = np.array([[slot_positions(solver, q) for q in qs] for qs in cand])   # (K, T, slots, 3)
    pair = np.array([[[solver.contact_huber(t, p[j, t], p[i, t - 1])[1].sum() if len(solver.con_w[t - 1]) else 0.0
                       for j in range(K)] for i in range(K)] for t in range(1, T)])   # [t-1, pass at t-1, pass at t]
    v = np.array([[kin.differentiate(solver.model, cand[i, :-1], cand[j, 1:]) for j in range(K)] for i in range(K)])
    v = v.transpose(2, 0, 1, 3)   # [t, pass at t, pass at t+1]
    c = v[1:, None] - v[:-1, :, :, None]   # [t-1, passes at t-1, t, t+1]: second difference centred at t
    smooth = 0.5 * np.einsum("n,tijln->tijl", solver.lam, c * c)
    best, par = frame[0][:, None] + pair[0] + frame[1], np.zeros((T, K, K), dtype=int)
    for t in range(2, T):   # best: least sum over frames 0..t ending in the passes at t-1, t; par: the pass at t-2
        tot = best[:, :, None] + smooth[t - 2]
        par[t] = np.argmin(tot, axis=0)
        best = tot.min(axis=0) + pair[t - 1] + frame[t]
    pick = np.zeros(T, dtype=int)
    pick[-2:] = np.unravel_index(int(np.argmin(best)), best.shape)
    for t in range(T - 1, 1, -1):
        pick[t - 2] = par[t, pick[t - 1], pick[t]]
    return pick


def blend(solver: Solver, cand: np.ndarray, pick: np.ndarray) -> np.ndarray:
    """The picked poses of the passes ``cand`` (K, T, nq), ``pick`` (T,), with every switch blended -> q (T, nq).
    Frame t weighs pass k by W_tk: hinges and root position by the weighted sum, root orientation by the normalised
    weighted sum of the quaternions (signs matched to pass 0). W_0 is the pick of frame 0, and W_t = (1 - l) W_{t-1}
    + l e_{pick_t} with the largest l in [0, 1] at which every hinge step from the blend of frame t-1 holds its
    velocity bound. At l = 0 the step is the weighted sum of the passes' steps, each within its bound, so a switch
    takes the fewest frames the bounds allow. Every pass holds the joint and tendon ranges, linear in the hinges, and
    so does every blend; a blended frame can reach into the ground (``repair_ground``)."""
    hq, vmax = solver.hinge_qpos, solver.vmax_frame
    K, T = cand.shape[:2]
    W = np.zeros((T, K))
    W[0, pick[0]] = 1.0
    for t in range(1, T):
        mix = W[t - 1] @ cand[:, t, hq]
        a = mix - W[t - 1] @ cand[:, t - 1, hq]   # hinge step at l = 0
        d = cand[pick[t], t, hq] - mix            # its change per unit of l
        nz = d != 0.0
        lam = min(1.0, max(0.0, ((np.sign(d[nz]) * vmax[nz] - a[nz]) / d[nz]).min(initial=1.0)))
        W[t] = (1.0 - lam) * W[t - 1]
        W[t, pick[t]] += lam
    q = np.einsum("tk,ktn->tn", W, cand)
    sign = np.where(np.sum(cand[:1, :, 3:7] * cand[:, :, 3:7], axis=2) < 0.0, -1.0, 1.0)   # (K, T)
    quat = np.einsum("tk,kt,ktn->tn", W, sign, cand[:, :, 3:7])
    q[:, 3:7] = quat / np.linalg.norm(quat, axis=1, keepdims=True)
    return q


def repair_ground(solver: Solver, q: np.ndarray, cache: ocp.DenseCache) -> tuple[np.ndarray, int, int]:
    """Every frame of the blend ``q`` (T, nq) with a hard violation over HARD_TOL (in the ground: ``blend`` holds the
    other hard constraints) re-solved in time order from its own pose by up to WARM_ITER_FIRST steps with its
    neighbours fixed (one at a clip end) -> (q, frames re-solved, frames left with a hard violation over HARD_TOL).
    That frame problem holds every term of the trajectory problem that involves the frame, and its exact L1 merit takes
    the infeasible start, so a limb in the ground moves out of it while the rest of the body keeps its targets.
    ``Solver.solve`` shifts the root of a frame still in the ground clear (``Solver.restore_ground``)."""
    q, T, n_bad, n_left = q.copy(), len(q), 0, 0
    for t in range(T):
        if FrameProblem(solver, t, True).merit(q[t])[2] <= HARD_TOL:
            continue
        fp = FrameProblem(solver, t, True, *[(s, q[t - s], q[t - 2 * s] if 0 <= t - 2 * s < T else None)
                                             for s in (1, -1) if 0 <= t - s < T])
        q[t], _, hard_max, _ = fp.solve(q[t], WARM_ITER_FIRST, cache)
        n_bad += 1
        n_left += hard_max > HARD_TOL
    return q, n_bad, n_left


def sequential_warm_start(solver: Solver) -> tuple[np.ndarray, dict]:
    """Warm start of the trajectory SQP -> (q (T, nq), info): the passes (``sequential_pass``) in time order, in
    reverse (not in a one-frame clip) and on the bind pose's branch of every two-branch chain (``lock_chains``), then
    ``pick_passes``, ``blend`` and ``repair_ground``. The locked pass takes the frames of the pass in time order before
    the first one outside a locked interval (``shared_frames``); without such a frame that pass stands for it.

    info: the iteration and violation entries are those of the pass picked at each frame; ``n_pick`` counts the frames
    picked from the pass in time order, the reverse pass and the locked pass; ``ground_frames`` and ``ground_left``
    the frames ``repair_ground`` re-solves and those it leaves in violation."""
    t0, T, cache = time.perf_counter(), solver.T, ocp.DenseCache()
    passes = {0: sequential_pass(solver, 1, cache)}   # 0 in time order, 1 reverse, 2 locked
    if T > 1:
        passes[1] = sequential_pass(solver, -1, cache)
    intervals = locked_intervals(solver)
    locked = lock_chains(solver, intervals)
    n_shared = shared_frames(locked, intervals, passes[0][0])
    if n_shared < T:
        passes[2] = sequential_pass(locked, 1, cache, passes[0], n_shared)
    cand = np.stack([p[0] for p in passes.values()])
    pick = pick_passes(solver, cand)
    q, n_ground, n_left = repair_ground(solver, blend(solver, cand, pick), cache)
    iters, hard, coll = (np.stack([p[k] for p in passes.values()])[pick, np.arange(T)] for k in (1, 2, 3))
    wall = time.perf_counter() - t0
    return q, dict(time_s=round(wall, 2), s_per_frame=round(wall / T, 4), iters_frame0=int(iters[0]),
                   iters_mean=float(iters[1:].mean()) if T > 1 else 0.0, iters_max=int(iters.max()),
                   qp_solves=int(cache.n_solves), qp_failed=int(cache.n_failed), qp_iters_total=int(cache.iters_total),
                   hard_max=float(hard.max()), coll_max=float(coll.max()), n_coll_frames=int((coll > 0).sum()),
                   n_pick=np.bincount(np.array(list(passes))[pick], minlength=3).tolist(),
                   ground_frames=n_ground, ground_left=n_left)
