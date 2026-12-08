"""HPIPM step QPs: the whole-trajectory OCP QP of the SQP (``solve_step``) and the one-frame dense QP of the warm start
(``solve_frame_qp``).

Stages k = 0..N, N = T-1 (one per frame), with v_k = dq_{k+1} - dq_k:
  k = 0   : x_0 = dq_0             (nx nv), u_0 = v_0 (nu nv)
  0<k<N   : x_k = [dq_k; v_{k-1}]  (nx 2nv), u_k = v_k
  k = N   : x_N = dq_N             (nx nv), nu 0
Dynamics  x_{k+1} = [I 0; 0 0] x_k + [I; I] u_k, both truncated to nv rows and nv columns where x has nv entries.
Stage cost 0.5 dq_k' H_k dq_k + g_k' dq_k, plus for 0<k<N the second difference
  0.5 ||Lam^(1/2) (u_k - v_{k-1} + c_k)||^2 written as Q, S, R, q, r.
The contact rows (k<N) add their Gauss-Newton model in a = con_C dq_k + con_D dq_{k+1} = (con_C + con_D) dq_k
  + con_D u_k, -con_grad' a + 0.5 a' diag(con_curv) a, to the Q[:nv,:nv], S[:, :nv], R, q[:nv] and r blocks.
Box on all dq_k entries: joint range intersected with the trust region. Box on the hinge entries of u_k (k<N): the
velocity rows lo <= dq_{k+1}[h] - dq_k[h] <= hi (hard).
General rows at stage k, in this order: hard rows (C dq_k >= l: ground rows, then tendon rows), collision rows
  (C dq_k >= l, soft L1 with a weight per row).

HPIPM, the step boxes and the reachable hard rows run in C++ (``roto._core``: OcpQp, DenseQp, ``box``,
``reachable_rows``; cpp/ocp.cpp), with BLASFEO and HPIPM linked into the module.
"""
import time
from dataclasses import dataclass, field

import numpy as np

from . import _core, _fast

# HPIPM sees the cost (Q, S, R, q, r, slack weights), MU0, TOL_STAT and TOL_COMP times COST_SCALE: the same QP, but
# its weights reach 3e4 (contact curvature) and unscaled HPIPM needs 3x the iterations
COST_SCALE = 1e-4
# HPIPM initial barrier parameter and the stationarity, equality, inequality and complementarity tolerances
MU0 = 1e4
TOL_STAT, TOL_EQ, TOL_INEQ, TOL_COMP = 1e-2, 1e-7, 1e-7, 1e-6
ITER_MAX = 300       # HPIPM iteration cap of one QP
ROW_INSET = 0.1      # an unreachable hard row moves to this fraction inside its reachable range
# HPIPM arguments on top of its "speed" mode, set in this order
SOLVER_ARGS = dict(iter_max=ITER_MAX, tol_stat=TOL_STAT * COST_SCALE, tol_eq=TOL_EQ, tol_ineq=TOL_INEQ,
                   tol_comp=TOL_COMP * COST_SCALE, mu0=MU0 * COST_SCALE)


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
    status: int                       # HPIPM status, 0 on success (-1: a non-finite solution)
    iters: int                        # HPIPM iterations
    time_s: float                     # s, wall-clock of solve_step
    note: str                         # status and residuals of a failed solve
    pred: float                       # decrease of the QP objective at dq (``model_decrease``); 0 when the solve fails
    slope: float                      # d pred / d delta: the trust-region box side multipliers summed; 0 on failure


@dataclass
class HpipmCache:
    """The HPIPM QP of one Solver's last solve (fixed nv and hinge_dof) and the stage dimensions it was built for."""

    dims: list | None = None    # (hard rows, velocity rows, collision rows) per stage
    qp: object = field(default_factory=_core.OcpQp)
    n_build: int = 0            # builds of the QP


def box(lb: np.ndarray, ub: np.ndarray, delta: float) -> tuple[np.ndarray, np.ndarray]:
    """Step box (lx, ux) of a stage: [-delta, delta] intersected with [lb, ub]; a box entirely beyond delta collapses
    to its bound nearest zero, outside the trust region."""
    return _core.box(lb, ub, delta)


def reachable(stage: Stage, delta: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Step box of ``stage`` at the trust region ``delta`` (``box``) and its hard rows C dq >= l (``Stage.hard``), each
    l inside the range the box reaches -> (lx, ux, C, l). A row reaches at most r_max = sum_j max(C_j lx_j, C_j ux_j);
    l > r_max becomes r_max - ROW_INSET (r_max - r_min). The rows of a second-order correction and of a warm-start
    frame need not hold at the zero step; the other rows of a step QP hold there, its ground rows to within 1e-6 m
    (``retarget.config.HARD_TOL``). Rows are checked one by one, so several rows together can still be infeasible
    and the QP then fails."""
    lx, ux = box(stage.lb, stage.ub, delta)
    C, lo = stage.hard()
    return lx, ux, C, _core.reachable_rows(C, lo, lx, ux, ROW_INSET)


def _status(qp, x: np.ndarray) -> tuple[int, int]:
    """(status, iterations) of the last solve of ``qp`` with solution ``x``; status -1 when HPIPM reports 0 but ``x``
    is not finite."""
    status = int(qp.info("status"))
    return (-1 if status == 0 and not np.all(np.isfinite(x)) else status), int(qp.info("iter"))


# ----------------------------------------------------------------------------------------------- trajectory QP

def _ocp_dims(nv: int, dims) -> tuple[list, ...]:
    """Per-stage HPIPM dimensions (nx, nu, nbx, nbu, ng, ns) of a trajectory QP with these stage rows."""
    N = len(dims) - 1
    return ([nv if k in (0, N) else 2 * nv for k in range(N + 1)], [0 if k == N else nv for k in range(N + 1)],
            [nv] * (N + 1), [nvel for _, nvel, _ in dims], [nf + ni for nf, _, ni in dims], [ni for _, _, ni in dims])


def _fill(qp, prob: OcpProblem, dims, full: bool) -> None:
    """Write every stage's QP data into the ``_core.OcpQp`` ``qp`` (``OcpQp.fill_stage``). A stage holds the cost
    blocks Q, S, R, q, r of the module docstring scaled by COST_SCALE (numpy computes the contact-row products here),
    the box and the hard rows of ``reachable`` (made per stage, so one stage's stacked hard rows exist at a time),
    the velocity rows, and the general rows C, lg (hard rows, then collision rows) with slack weights zl, zu. ``full``
    also writes the parts fixed by the stage dimensions: dynamics A, B, masks, box and slack indices (bounds ordered
    [u; x; rows]). HPIPM creates the QP zeroed with every bound mask 1: b = 0, slacks >= 0 without a quadratic
    weight."""
    N = len(prob.stages) - 1
    lam = COST_SCALE * prob.lam
    hinge = np.asarray(prob.hinge_dof, dtype=np.int64)
    for k, (s, (_, nvel, _)) in enumerate(zip(prob.stages, dims)):
        lx, ux, C_hard, l_hard = reachable(s, prob.delta)
        contact = None
        if k < N and s.con_C is not None and len(s.con_C):
            curv, grad = COST_SCALE * s.con_curv, COST_SCALE * s.con_grad
            E = s.con_C + s.con_D
            Ew = E * curv[:, None]
            contact = (E.T @ Ew, s.con_D.T @ Ew, s.con_D.T @ (s.con_D * curv[:, None]), E.T @ grad, s.con_D.T @ grad)
        qp.fill_stage(k, full, COST_SCALE, s.H, s.g, lam, prob.c[k] if 0 < k < N else None, contact, lx, ux,
                      hinge if nvel else None, s.vel_lo, s.vel_hi, C_hard, l_hard, s.C_coll, s.l_coll, s.w_coll)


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


BAND_ARGS = (30.0, 3e-3, 1e-2, 1e-7, 1e-6, 100)   # BandQp: mu0, thr0, tol_stat, tol_ineq, tol_comp, iter_max


def _pack(prob: OcpProblem) -> tuple:
    """The arrays of ``_fast.BandQp.solve`` for ``prob``: ragged rows stacked with offsets."""
    st, T, nv = prob.stages, len(prob.stages), prob.nv
    hinge = np.asarray(prob.hinge_dof if any(s.vel_lo is not None for s in st[:-1]) else [], dtype=np.int64)
    nh, far = len(hinge), np.full(len(hinge), 1e3)   # a stage without velocity rows: bounds out of reach
    lx, ux, hard = np.zeros((T, nv)), np.zeros((T, nv)), []
    for k, s in enumerate(st):
        lx[k], ux[k], C, lo = reachable(s, prob.delta)
        hard.append((C, lo))

    def cat(xs, w):
        xs = [np.asarray(x, dtype=np.float64).reshape((-1, w) if w else -1) for x in xs]
        return np.ascontiguousarray(np.concatenate(xs)) if xs else np.zeros((0, w) if w else 0)

    def off(ns):
        return np.concatenate([[0], np.cumsum(ns)]).astype(np.int64)

    none = (np.zeros((0, nv)), np.zeros((0, nv)), np.zeros(0), np.zeros(0))
    con = [(s.con_C, s.con_D, s.con_grad, s.con_curv) if s.con_C is not None and len(s.con_C) else none
           for s in st[:-1]]
    return (np.ascontiguousarray(np.stack([s.H for s in st])), np.stack([s.g for s in st]), prob.lam,
            np.ascontiguousarray(prob.c), lx, ux, hinge,
            np.array([-far if s.vel_lo is None else s.vel_lo for s in st[:-1]], dtype=np.float64).reshape(T - 1, nh),
            np.array([far if s.vel_hi is None else s.vel_hi for s in st[:-1]], dtype=np.float64).reshape(T - 1, nh),
            off([len(c[2]) for c in con]), *(cat([c[i] for c in con], nv if i < 2 else 0) for i in range(4)),
            off([len(h[1]) for h in hard]), cat([h[0] for h in hard], nv), cat([h[1] for h in hard], 0),
            off([len(s.l_coll) for s in st]), cat([s.C_coll for s in st], nv), cat([s.l_coll for s in st], 0),
            cat([s.w_coll for s in st], 0))


def solve_step(prob: OcpProblem, cache: HpipmCache) -> OcpResult:
    """The trajectory step QP from a cold start (``_fast.BandQp``). A failed solve returns status != 0 and a zero
    step, which the SQP rejects."""
    t0 = time.perf_counter()
    if getattr(cache, "band", None) is None:
        cache.band = _fast.BandQp()
    dq, status, iters, zl, zu, res = cache.band.solve(*_pack(prob), *BAND_ARGS)
    if status == 0 and not np.all(np.isfinite(dq)):
        status = -1
    note, pred, slope = "", 0.0, 0.0
    if status != 0:
        note = f"band qp status {status} iters {iters} res stat {res[0]:.2e} ineq {res[1]:.2e} comp {res[2]:.2e}"
        dq = np.zeros_like(dq)
    else:
        pred = model_decrease(prob, dq)
        lb, ub = np.stack([s.lb for s in prob.stages]), np.stack([s.ub for s in prob.stages])
        slope = float(zl[lb <= -prob.delta].sum() + zu[ub >= prob.delta].sum())
    return OcpResult(dq=dq, status=status, iters=iters, time_s=time.perf_counter() - t0, note=note, pred=pred,
                     slope=slope)


# ----------------------------------------------------------------------------------------------- one-frame QP

@dataclass
class DenseCache:
    """HPIPM dense QPs of the one-frame step QP per (nv, padded hard rows, padded collision rows), and solve counts."""

    objs: dict = field(default_factory=dict)   # (nv, hard rows, collision rows) -> _core.DenseQp
    n_solves: int = 0
    n_failed: int = 0
    iters_total: int = 0


def solve_frame_qp(stage: Stage, delta: float, cache: DenseCache) -> tuple[int, np.ndarray, float]:
    """One frame's step QP with HPIPM's dense interface, cold start -> (status, dq, lam_hard). lam_hard is the largest
    unscaled multiplier (lower minus upper on a box side) of a hard row or of a box side that bounds the frame problem
    (joint range or velocity limit, not the trust region); 0 on failure.

    minimise 0.5 dq' H dq + g' dq + sum_i w_i max(l_i - C_i dq, 0) over the collision rows (w = stage.w_coll)
    subject to the box and the hard rows C dq >= l (``reachable``). It reads H, g, lb, ub and the hard and collision
    rows of ``stage``. Rows are padded to multiples of 16 (hard) and 8 (collision) with always-satisfied zero rows
    (slack weight 1 on the collision padding) so that solver objects of one size are reused.
    """
    nv = stage.H.shape[0]
    lx, ux, C_hard, l_hard = reachable(stage, delta)
    n_hard, n_coll = len(l_hard), len(stage.l_coll)
    nf, ni = (n_hard + 15) // 16 * 16, (n_coll + 7) // 8 * 8
    ng = nf + ni
    key = (nv, nf, ni)
    if key not in cache.objs:
        qp = _core.DenseQp(nv, nv, ng, ni, SOLVER_ARGS)
        qp.set("idxb", np.arange(nv, dtype=np.int32))
        if ng:
            qp.set("ug", np.zeros(ng))
            qp.set("ug_mask", np.zeros(ng))
        if ni:
            idxs_rev = -np.ones(nv + ng, dtype=np.int32)
            idxs_rev[nv + nf:] = np.arange(ni)
            qp.set("idxs_rev", idxs_rev)
        cache.objs[key] = qp
    qp = cache.objs[key]
    qp.set("H", COST_SCALE * stage.H)
    qp.set("g", COST_SCALE * stage.g)
    qp.set("lb", lx)
    qp.set("ub", ux)
    C, lg, z = np.zeros((ng, nv)), np.full(ng, -1.0), np.full(ni, COST_SCALE)
    C[:n_hard], lg[:n_hard] = C_hard, l_hard
    C[nf:nf + n_coll], lg[nf:nf + n_coll] = stage.C_coll, stage.l_coll
    z[:n_coll] = COST_SCALE * stage.w_coll
    if ng:
        qp.set("C", C)
        qp.set("lg", lg)
    if ni:
        qp.set("zl", z)
        qp.set("zu", z)
    qp.solve()
    dq = qp.get("v")
    status, iters = _status(qp, dq)
    lam_hard = 0.0
    if status == 0:
        net = qp.get("lam_lb") - qp.get("lam_ub")
        lam_hard = max(0.0, float(np.max(np.where(stage.lb > -delta, net, 0.0))),
                       float(np.max(np.where(stage.ub < delta, -net, 0.0))))
        if n_hard:
            lam_hard = max(lam_hard, float(np.max(qp.get("lam_lg")[:n_hard])))
        lam_hard /= COST_SCALE
    cache.n_solves += 1
    cache.iters_total += iters
    cache.n_failed += int(status != 0)
    return status, dq, lam_hard
