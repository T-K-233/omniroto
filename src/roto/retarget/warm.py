import copy
import time
from typing import TYPE_CHECKING

import mujoco
import numpy as np

from .. import kin
from .config import HARD_TOL

if TYPE_CHECKING:
    from .solver import Solver

WARM_ITER_FIRST = 100
WARM_ITER = 10
WARM_VEL = 3.0
STEP_TOL = 2e-3
HARD_W = 1e6
LIMIT_TOL = 1e-3


def aligned_bind_pose(solver: Solver, t: int = 0) -> np.ndarray:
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
    m, d = solver.model, solver.data
    kin.forward(m, d, q)
    return kin.point_positions(d.xpos, d.xmat.reshape(-1, 3, 3), solver.slot_bid, solver.slot_local)[0]


class FrameProblem:
    def __init__(self, solver: Solver, t: int, collide: bool, *sides: tuple[int, np.ndarray, np.ndarray | None],
                 w_vel: float = 0.0):
        self.solver, self.w_vel = solver, w_vel
        self.args = (t, collide, list(sides), w_vel)

    def merit(self, qt: np.ndarray, prox: bool = True) -> tuple[float, float, float, float, float]:
        sv = self.solver
        return sv.engine.frame_merit(*self.args, qt, prox, sv.hinge_lo, sv.hinge_hi)

    def pick_merit(self, qt: np.ndarray) -> float:
        cost, hard, hard_max, *_ = self.merit(qt, False)
        return cost + HARD_W * hard * (hard_max > HARD_TOL)

    def start(self) -> np.ndarray:
        sv, (t, _, sides, w_vel) = self.solver, self.args
        return sv.engine.frame_start(t, sides, w_vel, sv.hinge_lo, sv.hinge_hi)

    def solve(self, q0: np.ndarray, max_iter: int) -> tuple[np.ndarray, int, float, float]:
        sv, (t, collide, sides, w_vel) = self.solver, self.args
        return sv.engine.frame_solve(t, collide, sides, w_vel, q0, max_iter, sv.hinge_lo, sv.hinge_hi)


def frame0(solver: Solver, t: int = 0) -> tuple[np.ndarray, int, float, float]:
    fp, hq, lo, hi = FrameProblem(solver, t, True), solver.hinge_qpos, solver.hinge_lo, solver.hinge_hi
    start, best, n = aligned_bind_pose(solver, t), (np.inf,), 0
    for _ in range(2):
        q1, n1, _, _ = FrameProblem(solver, t, False).solve(start, WARM_ITER_FIRST)
        n += n1
        for q, k, hard_max, coll in (fp.solve(q1, WARM_ITER_FIRST), fp.solve(start, WARM_ITER_FIRST)):
            n, merit = n + k, fp.pick_merit(q)
            best = (merit, q, hard_max, coll) if merit < best[0] else best
        at = (best[1][hq] - lo < LIMIT_TOL) | (hi - best[1][hq] < LIMIT_TOL)
        if not at.any():
            break
        start = best[1].copy()
        start[hq[at]] = 0.5 * (lo[at] + hi[at])
    return best[1], n, best[2], best[3]


def pass_job(solver: Solver, step: int, head: tuple[np.ndarray, ...] | None = None, n_head: int = 0) -> tuple:
    T = solver.T
    if n_head:
        q, iters, hard, coll = (np.ascontiguousarray(a) for a in head)
    else:
        q, iters, hard, coll = np.zeros((T, solver.model.nq)), np.zeros(T, dtype=np.int64), np.zeros(T), np.zeros(T)
        t = 0 if step == 1 else T - 1
        q[t], iters[t], hard[t], coll[t] = frame0(solver, t)
    return step, solver.hinge_lo, solver.hinge_hi, q, iters, hard, coll, max(n_head, 1)


def follow_job(locked: Solver, intervals: list[tuple[int, float, float]]) -> tuple:
    T, nq = locked.T, locked.model.nq
    mid = np.array([i for i, _, _ in intervals], dtype=np.int64)
    return (1, locked.hinge_lo, locked.hinge_hi, np.zeros((T, nq)), np.zeros(T, dtype=np.int64), np.zeros(T),
            np.zeros(T), 1, 0, mid)


def sequential_pass(solver: Solver, step: int, head: tuple[np.ndarray, ...] | None = None,
                    n_head: int = 0) -> tuple[np.ndarray, ...]:
    return solver.engine.sequential([pass_job(solver, step, head, n_head)])[0]


def hinge_chains(model: mujoco.MjModel) -> list[tuple[int, int, int]]:
    body = model.jnt_bodyid[kin.hinges(model)[0]]
    last = {int(b): i for i, b in enumerate(body)}

    def parent(i: int) -> int | None:
        if i > 0 and body[i - 1] == body[i]:
            return i - 1
        b = int(model.body_parentid[body[i]])
        while b > 0 and b not in last:
            b = int(model.body_parentid[b])
        return last.get(b)

    up = [parent(i) for i in range(len(body))]
    return [(up[up[i]], up[i], i) for i in range(len(body)) if up[i] is not None and up[up[i]] is not None]


def singular_angles(u1: np.ndarray, u2: np.ndarray, u3: np.ndarray) -> list[float]:
    E = (u1 @ u2) * (u2 @ u3)
    A, B = u1 @ u3 - E, u1 @ np.cross(u2, u3)
    return [np.arctan2(s * B, s * A) for s in (1, -1) if np.arccos(min(s * E + np.hypot(A, B), 1.0)) < LIMIT_TOL]


def locked_intervals(solver: Solver) -> list[tuple[int, float, float]]:
    m, d = solver.model, mujoco.MjData(solver.model)
    kin.forward(m, d, np.r_[0.0, 0.0, 0.0, 1.0, np.zeros(m.nq - 4)])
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
    locked = copy.copy(solver)
    locked.hinge_lo, locked.hinge_hi = solver.hinge_lo.copy(), solver.hinge_hi.copy()
    for i, lo, hi in intervals:
        locked.hinge_lo[i], locked.hinge_hi[i] = max(locked.hinge_lo[i], lo), min(locked.hinge_hi[i], hi)
    return locked


def shared_frames(locked: Solver, intervals: list[tuple[int, float, float]], q: np.ndarray) -> int:
    mid = [i for i, _, _ in intervals]
    qh = q[:, locked.hinge_qpos[mid]]
    outside = ((qh < locked.hinge_lo[mid]) | (qh > locked.hinge_hi[mid])).any(axis=1)
    return int(np.argmax(np.append(outside, True)))


def pick_passes(solver: Solver, cand: np.ndarray) -> np.ndarray:
    K, T = cand.shape[:2]
    frame, pair = solver.engine.pick_terms(np.ascontiguousarray(cand), solver.hinge_lo, solver.hinge_hi)
    if T == 1:
        return np.argmin(frame, axis=1)
    v = np.array([[kin.differentiate(solver.model, cand[i, :-1], cand[j, 1:]) for j in range(K)] for i in range(K)])
    v = v.transpose(2, 0, 1, 3)
    c = v[1:, None] - v[:-1, :, :, None]
    smooth = 0.5 * np.einsum("n,tijln->tijl", solver.lam, c * c)
    best, par = frame[0][:, None] + pair[0] + frame[1], np.zeros((T, K, K), dtype=int)
    for t in range(2, T):
        tot = best[:, :, None] + smooth[t - 2]
        par[t] = np.argmin(tot, axis=0)
        best = tot.min(axis=0) + pair[t - 1] + frame[t]
    pick = np.zeros(T, dtype=int)
    pick[-2:] = np.unravel_index(int(np.argmin(best)), best.shape)
    for t in range(T - 1, 1, -1):
        pick[t - 2] = par[t, pick[t - 1], pick[t]]
    return pick


def blend(solver: Solver, cand: np.ndarray, pick: np.ndarray) -> np.ndarray:
    hq, vmax = solver.hinge_qpos, solver.vmax_frame
    K, T = cand.shape[:2]
    W = np.zeros((T, K))
    W[0, pick[0]] = 1.0
    for t in range(1, T):
        mix = W[t - 1] @ cand[:, t, hq]
        a = mix - W[t - 1] @ cand[:, t - 1, hq]
        d = cand[pick[t], t, hq] - mix
        nz = d != 0.0
        lam = min(1.0, max(0.0, ((np.sign(d[nz]) * vmax[nz] - a[nz]) / d[nz]).min(initial=1.0)))
        W[t] = (1.0 - lam) * W[t - 1]
        W[t, pick[t]] += lam
    q = np.einsum("tk,ktn->tn", W, cand)
    sign = np.where(np.sum(cand[:1, :, 3:7] * cand[:, :, 3:7], axis=2) < 0.0, -1.0, 1.0)
    quat = np.einsum("tk,kt,ktn->tn", W, sign, cand[:, :, 3:7])
    q[:, 3:7] = quat / np.linalg.norm(quat, axis=1, keepdims=True)
    return q


def repair_ground(solver: Solver, q: np.ndarray) -> tuple[np.ndarray, int, int]:
    q, T, n_bad, n_left = q.copy(), len(q), 0, 0
    for t in range(T):
        if FrameProblem(solver, t, True).merit(q[t])[2] <= HARD_TOL:
            continue
        fp = FrameProblem(solver, t, True, *[(s, q[t - s], q[t - 2 * s] if 0 <= t - 2 * s < T else None)
                                             for s in (1, -1) if 0 <= t - s < T])
        q[t], _, hard_max, _ = fp.solve(q[t], WARM_ITER_FIRST)
        n_bad += 1
        n_left += hard_max > HARD_TOL
    return q, n_bad, n_left


def sequential_warm_start(solver: Solver) -> tuple[np.ndarray, dict]:
    t0, T, e = time.perf_counter(), solver.T, solver.engine
    e.qp_counts(), e.seconds()
    jobs = [pass_job(solver, step) for step in ((1, -1) if T > 1 else (1,))]
    intervals = locked_intervals(solver)
    if intervals:
        locked = lock_chains(solver, intervals)
        own = shared_frames(locked, intervals, jobs[0][3][:1]) == 0
        jobs.append(pass_job(locked, 1) if own else follow_job(locked, intervals))
    out = e.sequential(jobs)
    passes = dict(enumerate(r[:4] for r in out[:2 if T > 1 else 1]))
    if intervals and (len(out[-1]) == 4 or out[-1][4] < T):
        passes[2] = out[-1][:4]
    cand = np.stack([p[0] for p in passes.values()])
    pick = pick_passes(solver, cand)
    q, n_ground, n_left = repair_ground(solver, blend(solver, cand, pick))
    n_solves, n_failed, qp_iters = e.qp_counts()
    seconds = [round(x, 3) for x in e.seconds()]
    iters, hard, coll = (np.stack([p[k] for p in passes.values()])[pick, np.arange(T)] for k in (1, 2, 3))
    wall = time.perf_counter() - t0
    return q, dict(time_s=round(wall, 2), s_per_frame=round(wall / T, 4), iters_frame0=int(iters[0]),
                   iters_mean=float(iters[1:].mean()) if T > 1 else 0.0, iters_max=int(iters.max()),
                   qp_solves=n_solves, qp_failed=n_failed, qp_iters_total=qp_iters, seconds=seconds,
                   hard_max=float(hard.max()), coll_max=float(coll.max()), n_coll_frames=int((coll > 0).sum()),
                   n_pick=np.bincount(np.array(list(passes))[pick], minlength=3).tolist(),
                   ground_frames=n_ground, ground_left=n_left)
