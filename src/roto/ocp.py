"""The step QPs: the whole-trajectory QP of the SQP (``solve_step``) and the one-frame QP of the warm start
(``solve_frame_qp``), in the steps dq_k of the frames k = 0..T-1 themselves.

Stage cost 0.5 dq_k' H_k dq_k + g_k' dq_k, plus for 0 < k < T-1 the second difference
  0.5 ||Lam^(1/2) (dq_{k+1} - 2 dq_k + dq_{k-1} + c_k)||^2.
The contact rows (k < T-1) add their Gauss-Newton model in a = con_C dq_k + con_D dq_{k+1},
  -con_grad' a + 0.5 a' diag(con_curv) a.
Box on all dq_k entries: joint range intersected with the trust region. The velocity rows
  lo <= dq_{k+1}[h] - dq_k[h] <= hi on the hinges (hard).
Rows of stage k: hard rows (C dq_k >= l: ground rows, then tendon rows), collision rows (C dq_k >= l, soft L1 with a
weight per row).

The Hessian is block-pentadiagonal in the frames. A primal-dual interior-point method (Mehrotra's
predictor-corrector) factors it frame by frame (``roto._fast.band_qp``, cpp/qp.hpp).
"""
import time
from dataclasses import dataclass

import numpy as np

from . import _fast

ROW_INSET = 0.1      # an unreachable hard row moves to this fraction inside its reachable range


@dataclass
class Stage:
    """Dense pieces of one frame's linearisation (all in the tangent space of that frame)."""

    H: np.ndarray                     # (nv, nv)
    g: np.ndarray                     # (nv,)
    lb: np.ndarray                    # (nv,) lower bound on dq (-inf on the root dofs)
    ub: np.ndarray                    # (nv,) upper bound on dq
    C_ground: np.ndarray               # (nf, nv): C_ground dq >= l_ground (hard)
    l_ground: np.ndarray               # (nf,)
    C_coll: np.ndarray                # (ni, nv): C_coll dq >= l_coll, soft L1 (collision pairs)
    l_coll: np.ndarray                # (ni,)
    w_coll: np.ndarray                # (ni,) L1 weight of each collision row
    vel_lo: np.ndarray | None = None  # (nh,): lo <= dq_{k+1}[h] - dq_k[h] <= hi; None on the last frame
    vel_hi: np.ndarray | None = None  # (nh,)
    con_C: np.ndarray | None = None   # (nc, nv): contact rows a = con_C dq_k + con_D dq_{k+1}, residual r0 - a
    con_D: np.ndarray | None = None   # (nc, nv); stage cost -con_grad' a + 0.5 a' diag(con_curv) a
    con_grad: np.ndarray | None = None   # (nc,)
    con_curv: np.ndarray | None = None   # (nc,); all four None without rows or on the last frame
    C_ten: np.ndarray | None = None   # (nt, nv): C_ten dq >= l_ten (hard), the fixed-tendon ranges; None: no rows
    l_ten: np.ndarray | None = None   # (nt,)

    def hard(self) -> tuple[np.ndarray, np.ndarray]:
        """Hard rows (C, l), C dq >= l: the ground rows, then the tendon rows."""
        if self.C_ten is None or not len(self.C_ten):
            return self.C_ground, self.l_ground
        return np.vstack([self.C_ground, self.C_ten]), np.concatenate([self.l_ground, self.l_ten])

    @property
    def n_hard(self) -> int:
        """Number of hard rows (``hard``)."""
        return len(self.C_ground) + (0 if self.C_ten is None else len(self.C_ten))


def append_ground_rows(st: Stage, C: np.ndarray, lo: np.ndarray) -> int:
    """Append hard ground rows C dq_k >= lo to a stage -> number of rows added."""
    st.C_ground = np.vstack([st.C_ground, C])
    st.l_ground = np.concatenate([st.l_ground, lo])
    return len(lo)


def append_coll_rows(st: Stage, C: np.ndarray, lo: np.ndarray, w: float) -> int:
    """Append collision rows C dq_k >= lo of L1 weight ``w`` to a stage -> number of rows added."""
    st.C_coll = np.vstack([st.C_coll, C])
    st.l_coll = np.concatenate([st.l_coll, lo])
    st.w_coll = np.concatenate([st.w_coll, np.full(len(lo), w)])
    return len(lo)


@dataclass
class OcpProblem:
    """The trajectory step QP: one Stage per frame and the smoothness and trust-region data."""

    stages: list[Stage]
    c: np.ndarray                     # (T, nv) second differences of the current iterate
    lam: np.ndarray                   # (nv,) smoothness weights per dof
    hinge_dof: np.ndarray             # (nh,) dof indices with velocity rows
    delta: float                      # trust region half-width per dof

    @property
    def nv(self) -> int:
        return self.stages[0].H.shape[0]


@dataclass
class OcpResult:
    dq: np.ndarray                    # (T, nv) step; zero when the solve fails
    status: int                       # 0 on success (1: iteration cap, 2: not positive definite, -1: not finite)
    iters: int                        # interior-point iterations
    time_s: float                     # s, wall-clock of solve_step
    note: str                         # status and residuals of a failed solve
    pred: float                       # decrease of the QP objective at dq (``model_decrease``); 0 when the solve fails
    slope: float                      # d pred / d delta: the trust-region box side multipliers summed; 0 on failure


def box(lb: np.ndarray, ub: np.ndarray, delta: float) -> tuple[np.ndarray, np.ndarray]:
    """Step box (lx, ux) of a stage: [-delta, delta] intersected with [lb, ub]; a box entirely beyond delta collapses
    to its bound nearest zero, outside the trust region."""
    lx, ux = np.maximum(lb, -delta), np.minimum(ub, delta)
    bad = lx > ux
    ux = np.where(bad & (lb > 0.0), lx, ux)
    return np.where(bad & (ub < 0.0), ux, lx), ux


def reachable(stage: Stage, delta: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Step box of ``stage`` at the trust region ``delta`` (``box``) and its hard rows C dq >= l (``Stage.hard``), each
    l inside the range the box reaches -> (lx, ux, C, l). A row reaches at most r_max = sum_j max(C_j lx_j, C_j ux_j);
    l > r_max becomes r_max - ROW_INSET (r_max - r_min). The rows of a second-order correction and of a warm-start
    frame need not hold at the zero step; the other rows of a step QP hold there, its ground rows to within 1e-6 m
    (``retarget.config.HARD_TOL``). Rows are checked one by one, so several rows together can still be infeasible
    and the QP then fails."""
    lx, ux = box(stage.lb, stage.ub, delta)
    C, lo = stage.hard()
    a, b = C * lx, C * ux
    r_max, r_min = np.maximum(a, b).sum(axis=1), np.minimum(a, b).sum(axis=1)
    return lx, ux, C, np.where(lo > r_max, r_max - ROW_INSET * (r_max - r_min), lo)


def model_decrease(prob: OcpProblem, dq: np.ndarray) -> float:
    """Decrease m(0) - m(dq) of the QP objective m at the step ``dq`` (T, nv): stage costs, second differences, the
    Gauss-Newton model of the contact rows and the L1 cost of the collision rows. m models the SQP merit locally; the
    SQP stops on this predicted decrease (``retarget.solver.stationarity``)."""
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
    """The arrays of ``_fast.band_qp`` for the stages: ragged rows stacked with offsets, the boxes and hard rows of
    ``reachable``."""
    st, T, nv = stages, len(stages), stages[0].H.shape[0]
    hinge = np.asarray(hinge_dof if any(s.vel_lo is not None for s in st[:-1]) else [], dtype=np.int64)
    nh, far = len(hinge), np.full(len(hinge), 1e3)   # a stage without velocity rows: bounds out of reach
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


def solve_step(prob: OcpProblem) -> OcpResult:
    """The trajectory step QP from a cold start (``_fast.band_qp``, cpp/qp.hpp). A failed solve returns status != 0
    and a zero step, which the SQP rejects."""
    t0 = time.perf_counter()
    dq, status, iters, zl, zu, _, res = _fast.band_qp(*_pack(prob.stages, prob.delta, prob.lam, prob.c, prob.hinge_dof))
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
    """One frame's step QP, cold start -> (status, dq, lam_hard). lam_hard is the largest multiplier (lower minus
    upper on a box side) of a hard row or of a box side that bounds the frame problem (joint range or velocity limit,
    not the trust region); 0 on failure.

    minimise 0.5 dq' H dq + g' dq + sum_i w_i max(l_i - C_i dq, 0) over the collision rows (w = stage.w_coll)
    subject to the box and the hard rows C dq >= l (``reachable``). It reads H, g, lb, ub and the hard and collision
    rows of ``stage``."""
    nv = stage.H.shape[0]
    dq, status, _, zl, zu, zh, _ = _fast.band_qp(*_pack([stage], delta, np.zeros(nv), np.zeros((1, nv)), []))
    if status != 0:
        return status, np.zeros(nv), 0.0
    net = zl[0] - zu[0]
    lam = max(0.0, float(np.max(np.where(stage.lb > -delta, net, 0.0))),
              float(np.max(np.where(stage.ub < delta, -net, 0.0))), float(zh.max(initial=0.0)))
    return status, dq[0], lam
