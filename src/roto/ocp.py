import time
from dataclasses import dataclass

import numpy as np

from . import _core

ROW_INSET = 0.1


@dataclass
class Stage:
    H: np.ndarray
    g: np.ndarray
    lb: np.ndarray
    ub: np.ndarray
    C_ground: np.ndarray
    l_ground: np.ndarray
    C_coll: np.ndarray
    l_coll: np.ndarray
    w_coll: np.ndarray
    vel_lo: np.ndarray | None = None
    vel_hi: np.ndarray | None = None
    con_C: np.ndarray | None = None
    con_D: np.ndarray | None = None
    con_grad: np.ndarray | None = None
    con_curv: np.ndarray | None = None
    C_ten: np.ndarray | None = None
    l_ten: np.ndarray | None = None

    def hard(self) -> tuple[np.ndarray, np.ndarray]:
        if self.C_ten is None or not len(self.C_ten):
            return self.C_ground, self.l_ground
        return np.vstack([self.C_ground, self.C_ten]), np.concatenate([self.l_ground, self.l_ten])


@dataclass
class OcpProblem:
    stages: list[Stage]
    c: np.ndarray
    lam: np.ndarray
    hinge_dof: np.ndarray
    delta: float

    @property
    def nv(self) -> int:
        return self.stages[0].H.shape[0]


@dataclass
class OcpResult:
    dq: np.ndarray
    status: int
    iters: int
    time_s: float
    note: str
    pred: float
    slope: float


def box(lb: np.ndarray, ub: np.ndarray, delta: float) -> tuple[np.ndarray, np.ndarray]:
    lx, ux = np.maximum(lb, -delta), np.minimum(ub, delta)
    bad = lx > ux
    ux = np.where(bad & (lb > 0.0), lx, ux)
    return np.where(bad & (ub < 0.0), ux, lx), ux


def reachable(stage: Stage, delta: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    lx, ux = box(stage.lb, stage.ub, delta)
    C, lo = stage.hard()
    a, b = C * lx, C * ux
    r_max, r_min = np.maximum(a, b).sum(axis=1), np.minimum(a, b).sum(axis=1)
    return lx, ux, C, np.where(lo > r_max, r_max - ROW_INSET * (r_max - r_min), lo)


def model_decrease(prob: OcpProblem, dq: np.ndarray) -> float:
    N = len(prob.stages) - 1
    m = 0.0
    for k, s in enumerate(prob.stages):
        x = dq[k]
        m += 0.5 * x @ s.H @ x + s.g @ x
        if 0 < k < N:
            a = prob.c[k] + dq[k + 1] - 2.0 * x + dq[k - 1]
            m += 0.5 * prob.lam @ (a * a - prob.c[k] * prob.c[k])
        if s.con_C is not None and len(s.con_C):
            a = s.con_C @ x + s.con_D @ dq[k + 1]
            m += 0.5 * s.con_curv @ (a * a) - s.con_grad @ a
        if len(s.l_coll):
            m += s.w_coll @ (np.maximum(s.l_coll - s.C_coll @ x, 0.0) - np.maximum(s.l_coll, 0.0))
    return -float(m)


def _pack(stages: list[Stage], delta: float, lam: np.ndarray, c: np.ndarray, hinge_dof) -> tuple:
    st, T, nv = stages, len(stages), stages[0].H.shape[0]
    hinge = np.asarray(hinge_dof if any(s.vel_lo is not None for s in st[:-1]) else [], dtype=np.int64)
    nh, far = len(hinge), np.full(len(hinge), 1e3)
    lx, ux, hard = np.zeros((T, nv)), np.zeros((T, nv)), []
    for k, s in enumerate(st):
        lx[k], ux[k], C, lo = reachable(s, delta)
        hard.append((C, lo))

    def cat(xs, w):
        xs = [np.asarray(x, dtype=np.float64).reshape((-1, w) if w else -1) for x in xs]
        return np.ascontiguousarray(np.concatenate(xs)) if xs else np.zeros((0, w) if w else 0)

    def off(ns):
        return np.concatenate([[0], np.cumsum(ns)]).astype(np.int64)

    none = (np.zeros((0, nv)), np.zeros((0, nv)), np.zeros(0), np.zeros(0))
    con = [(s.con_C, s.con_D, s.con_grad, s.con_curv) if s.con_C is not None and len(s.con_C) else none
           for s in st[:-1]]
    return (np.ascontiguousarray(np.stack([s.H for s in st])), np.stack([s.g for s in st]),
            np.ascontiguousarray(lam, dtype=np.float64), np.ascontiguousarray(c, dtype=np.float64), lx, ux, hinge,
            np.array([-far if s.vel_lo is None else s.vel_lo for s in st[:-1]], dtype=np.float64).reshape(T - 1, nh),
            np.array([far if s.vel_hi is None else s.vel_hi for s in st[:-1]], dtype=np.float64).reshape(T - 1, nh),
            off([len(c[2]) for c in con]), *(cat([c[i] for c in con], nv if i < 2 else 0) for i in range(4)),
            off([len(h[1]) for h in hard]), cat([h[0] for h in hard], nv), cat([h[1] for h in hard], 0),
            off([len(s.l_coll) for s in st]), cat([s.C_coll for s in st], nv), cat([s.l_coll for s in st], 0),
            cat([s.w_coll for s in st], 0))


def solve_step(prob: OcpProblem, threads: int = 1) -> OcpResult:
    t0 = time.perf_counter()
    dq, status, iters, zl, zu, _, res = _core.band_qp(
        *_pack(prob.stages, prob.delta, prob.lam, prob.c, prob.hinge_dof), threads)
    note, pred, slope = "", 0.0, 0.0
    if status != 0:
        note = f"qp status {status} iters {iters} res stat {res[0]:.2e} ineq {res[1]:.2e} comp {res[2]:.2e}"
        dq = np.zeros_like(dq)
    else:
        pred = model_decrease(prob, dq)
        lb, ub = np.stack([s.lb for s in prob.stages]), np.stack([s.ub for s in prob.stages])
        slope = float(zl[lb <= -prob.delta].sum() + zu[ub >= prob.delta].sum())
    return OcpResult(dq=dq, status=status, iters=iters, time_s=time.perf_counter() - t0, note=note, pred=pred,
                     slope=slope)


def solve_frame_qp(stage: Stage, delta: float) -> tuple[int, np.ndarray, float]:
    nv = stage.H.shape[0]
    dq, status, _, zl, zu, zh, _ = _core.band_qp(*_pack([stage], delta, np.zeros(nv), np.zeros((1, nv)), []), 1)
    if status != 0:
        return status, np.zeros(nv), 0.0
    net = zl[0] - zu[0]
    lam = max(0.0, float(np.max(np.where(stage.lb > -delta, net, 0.0))),
              float(np.max(np.where(stage.ub < delta, -net, 0.0))), float(zh.max(initial=0.0)))
    return status, dq[0], lam
