import time
from dataclasses import asdict, dataclass
from typing import NamedTuple

import mujoco
import numpy as np

from .. import _core, collision, kin, ocp, threads
from . import contacts, mesh, objects, warm
from .config import (
    DELTA_MAX,
    DELTA_MIN,
    FTOL,
    HARD_TOL,
    LINE_SEARCH_ALPHAS,
    RAISE_TOL,
    RATE_FPS,
    SqpConfig,
    next_delta,
    relative_decrease,
)
from .problem import Problem

W_DAMP = 1e-3
GROUND_NEAR = 0.03
COLL_NEAR = 0.05
CLIP_REACH = 10.0
RESTORE_ROUNDS = 20
SHIFT_TOL = 1e-9


@dataclass
class Terms:
    point: float = 0.0
    normal: float = 0.0
    smooth: float = 0.0
    mesh: float = 0.0
    gap: float = 0.0
    ground_sum: float = 0.0
    ground_max: float = 0.0
    limit_sum: float = 0.0
    limit_max: float = 0.0
    tendon_sum: float = 0.0
    tendon_max: float = 0.0
    vel_sum: float = 0.0
    vel_max: float = 0.0
    contact_sum: float = 0.0
    contact_max: float = 0.0
    contact_cost: float = 0.0
    coll_sum: float = 0.0
    coll_max: float = 0.0
    coll_min_dist: float = 0.0
    n_ground_rows: int = 0
    n_coll_rows: int = 0
    frame_coll: np.ndarray | None = None

    @property
    def f(self) -> float:
        return self.point + self.normal + self.smooth + self.mesh + self.gap

    def merit(self, cfg: SqpConfig) -> float:
        return self.f + self.contact_cost + cfg.w_coll * self.coll_sum

    def as_dict(self) -> dict:
        d = {k: (float(v) if not isinstance(v, (int, np.integer)) else int(v))
             for k, v in self.__dict__.items() if not k.startswith("frame_")}
        d["f"] = float(self.f)
        return d


@dataclass
class FrameLin:
    p_s: np.ndarray
    r_s: np.ndarray
    n_s: np.ndarray
    gp: "GroundPairs"
    point: float
    normal: float
    mesh: float = 0.0
    gap: float = 0.0
    dist: np.ndarray | None = None
    grad: np.ndarray | None = None
    hull_d: np.ndarray | None = None
    hull_near: np.ndarray | None = None
    hull_g: np.ndarray | None = None
    bj: tuple | None = None
    H: np.ndarray | None = None
    g: np.ndarray | None = None


class RowIds(NamedTuple):
    sample: np.ndarray
    pair: np.ndarray
    hull: np.ndarray
    covered: np.ndarray


class Trial(NamedTuple):
    step: np.ndarray
    q_step: np.ndarray
    q: np.ndarray
    missed: int
    terms: Terms | None
    merit: float

    @property
    def shift(self) -> float:
        return float(np.linalg.norm(self.q[:, :3] - self.q_step[:, :3], axis=1).max())


class GroundPairs(NamedTuple):
    h: np.ndarray
    s: np.ndarray
    p: np.ndarray
    d: np.ndarray
    g: np.ndarray

    def ids(self, idx: np.ndarray) -> np.ndarray:
        return np.stack([self.s[idx], self.p[idx]], axis=1)

    def find(self, ids: np.ndarray, boxes: int) -> np.ndarray:
        return np.searchsorted(self.s * boxes + self.p, ids[:, 0] * boxes + ids[:, 1])


class FloorSamples:
    def __init__(self, model: mujoco.MjModel, body_names, local_pos: np.ndarray, ground: np.ndarray):
        self.bid = np.array([model.body(n).id for n in body_names], dtype=int)
        self.local = local_pos
        self.ground = ground
        self._bodies = np.unique(self.bid)
        self._radius = np.array([np.linalg.norm(self.local[self.bid == b], axis=1).max() for b in self._bodies])
        self._body_pos = np.searchsorted(self._bodies, self.bid)

    def __len__(self) -> int:
        return len(self.bid)


class Solver:
    def __init__(self, problem: Problem, cfg: SqpConfig):
        self.cfg, self.fps, self.T = cfg, problem.fps, problem.targets.shape[0]
        self.ground = problem.ground
        self.objects = problem.objects
        self.model, box_geom, obj_body, obj_geom = objects.model_with_scene(problem.model_path, self.ground,
                                                                           self.objects)
        self.data = mujoco.MjData(self.model)
        m = self.model
        bad = [m.joint(j).name for j in range(m.njnt)
               if m.jnt_type[j] != (mujoco.mjtJoint.mjJNT_FREE if j == 0 else mujoco.mjtJoint.mjJNT_HINGE)]
        if bad or not m.njnt:
            raise ValueError(f"{problem.model_path}: joint 0 must be free and every later joint a hinge (offending "
                             f"joints: {bad})")
        if m.neq and m.eq_active0.any():
            raise ValueError(f"{problem.model_path}: the solver takes no equality constraints")
        if len(problem.bind_qpos) != m.nq:
            raise ValueError(f"bind_qpos has {len(problem.bind_qpos)} entries, the model has nq = {m.nq}")
        if not (0 <= cfg.contact_full < cfg.contact_zero and cfg.contact_delta > 0):
            raise ValueError(f"the contact rule needs 0 <= contact_full < contact_zero and contact_delta > 0, not "
                             f"{cfg.contact_full}, {cfg.contact_zero}, {cfg.contact_delta}")
        self.bind_qpos = problem.bind_qpos
        self.obj_mocap = m.body_mocapid[obj_body]
        self.obj_pos = np.array([o.pos for o in self.objects]).reshape(len(self.objects), self.T, 3)
        self.obj_quat = np.array([o.quat for o in self.objects]).reshape(len(self.objects), self.T, 4)
        self.nv = m.nv
        _, self.hinge_dof, self.hinge_qpos = kin.hinges(m)
        lo, hi = kin.joint_limits(m)
        self.hinge_lo, self.hinge_hi = lo[self.hinge_dof], hi[self.hinge_dof]
        L, t_lo, t_hi = kin.tendon_rows(m)
        Lh = L[:, self.hinge_dof]
        with np.errstate(invalid="ignore"):
            ends = np.where(Lh != 0.0, Lh * self.hinge_lo, 0.0), np.where(Lh != 0.0, Lh * self.hinge_hi, 0.0)
        low, up = t_lo > np.minimum(*ends).sum(axis=1), t_hi < np.maximum(*ends).sum(axis=1)
        self.ten_A, self.ten_b = np.vstack([L[low], -L[up]]), np.concatenate([t_lo[low], -t_hi[up]])
        self.ten_Ah = self.ten_A[:, self.hinge_dof]
        self.vmax_frame = kin.velocity_limits(m)[self.hinge_dof] / self.fps
        self.body_names = problem.body_names
        self.slot_bid = np.array([m.body(n).id for n in self.body_names], dtype=int)
        self.slot_local, self.slot_nlocal = problem.local_pos, problem.local_normals
        w = cfg.w_point * problem.point_costs
        self.wmask = w > 0
        self.w_slot = w[self.wmask]
        self.sqrtw = np.sqrt(self.w_slot)
        self.nmask = problem.normal_costs > 0
        self.sqrtwn = np.sqrt(cfg.w_normal)
        self.targets, self.normal_targets = problem.targets, problem.normal_targets
        k = self.fps / RATE_FPS
        self.contact = contacts.contact_rows(self.targets, self.ground, self.slot_bid, self.fps, cfg)
        is_obj = np.isin(np.arange(m.nbody), obj_body)
        ends = np.setdiff1d(np.arange(1, m.nbody)[~is_obj[1:]], m.body_parentid)
        rows, gap, self.calm, near = objects.scene_rows(self.targets, self.objects, self.slot_bid, ends, self.fps, cfg)
        if rows is not None:
            self.contact = objects.merge_rows(self.contact, rows)
        self.gap = objects.ground_gap_rows(gap, self.contact.height, self.slot_bid, self.fps, cfg)
        self.sqrtw_t = None if near is None else self.sqrtw * np.sqrt(1.0 - cfg.point_fade * near[:, self.wmask])
        self.mesh = mesh.InteractionMesh(self.targets, self.objects, self.ground, cfg) if cfg.w_mesh > 0 else None
        self.con_w = [np.repeat(k * w, 2) for w in self.contact.weight]
        self.con_delta = cfg.contact_delta / k
        self.con_full = [np.repeat(s >= contacts.COUNT_FADE, 2) for s in self.contact.fade]
        self.n_contact_slot_frames = int((self.contact.height < cfg.contact_zero).sum())
        if cfg.ground_margin < problem.floor_hull_tol:
            raise ValueError(f"ground_margin {cfg.ground_margin} m is under the floor_hull_tol "
                             f"{problem.floor_hull_tol} m of the floor samples: the visual surface can enter a floor")
        self.floor_samples = FloorSamples(m, problem.floor_body_names, problem.floor_local_pos, self.ground)
        if cfg.ground_margin > cfg.coll_margin:
            raise ValueError(f"ground_margin {cfg.ground_margin} m exceeds coll_margin {cfg.coll_margin} m: the "
                             "line-search distance queries stop at coll_margin")
        tree = collision.tree_pairs(kin.load_model(problem.model_path))
        if not len(tree):
            raise ValueError(f"{problem.model_path}: no self-collision pair (tools/build_colliders.py writes the "
                             "collision geoms)")
        bodies = [b for b in range(1, m.nbody) if not is_obj[b] and collision.collision_geoms(m, b)]
        geoms = {b: collision.collision_geoms(m, b) for b in bodies}
        self.margin = collision.rest_clearance(m, collision.CollisionPairs(m, tree), problem.rest_qpos,
                                               cfg.coll_margin)
        op = [(b, i) for i in range(len(obj_body)) for b in bodies] if cfg.obj_collide else []
        if cfg.obj_margin > cfg.coll_margin:
            raise ValueError(f"obj_margin {cfg.obj_margin} m exceeds coll_margin {cfg.coll_margin} m: the "
                             "line-search distance queries stop at coll_margin")
        self.coll = collision.CollisionPairs(
            m, np.vstack([tree, np.array([[b, obj_body[i]] for b, i in op], dtype=int).reshape(-1, 2)]),
            [(geoms[a], geoms[b]) for a, b in tree.tolist()] + [(geoms[b], [int(obj_geom[i])]) for b, i in op])
        self.margin = np.concatenate([self.margin, np.full(len(op), cfg.obj_margin)])
        hp = [(b, j) for j in np.flatnonzero(box_geom >= 0) for b in bodies]
        self.hull = collision.CollisionPairs(m, np.array([[b, m.geom_bodyid[box_geom[j]]] for b, j in hp],
                                                         dtype=int).reshape(-1, 2),
                                             [(collision.collision_geoms(m, b), [int(box_geom[j])]) for b, j in hp])
        self.hull_box = np.array([j for _, j in hp], dtype=int)
        self.robot_geoms = np.flatnonzero((m.geom_bodyid > 0) & ~np.isin(np.arange(m.ngeom), box_geom)
                                          & ~np.isin(np.arange(m.ngeom), obj_geom))
        self.lam = np.concatenate([np.full(3, cfg.w_root_acc), np.full(3, cfg.w_root_rot),
                                   np.full(m.nv - 6, cfg.w_acc)]) * k ** 4
        self.row_ids = [None] * self.T
        self.engine = _core.Engine(self.engine_settings())

    def engine_settings(self) -> dict:
        fs, c, T, K = self.floor_samples, self.contact, self.T, len(self.slot_bid)

        def f(x, *shape):
            return np.ascontiguousarray(np.asarray(x, dtype=np.float64).reshape(shape or np.shape(x)))

        def i(x):
            return np.ascontiguousarray(x, dtype=np.int64)

        gap = []
        for rows in self.gap or ():
            n = [len(r[1]) for r in rows]
            per = [np.concatenate([np.broadcast_to(np.asarray(x, dtype=float), k) for x, k in zip(col, n)] or [[]])
                   for col in ([r[2] for r in rows], [r[3] for r in rows],
                               [r[4] if r[0] < 0 else 0.0 for r in rows])]
            gap.append((i([r[0] for r in rows]), i(np.r_[0, np.cumsum(n)]),
                        i(np.concatenate([r[1] for r in rows] or [[]])), *(f(x) for x in per)))
        mesh_L = [] if self.mesh is None else [(i(L.indptr), i(L.indices), f(L.data)) for L in self.mesh.L]
        constants = dict(DELTA_MAX=DELTA_MAX, DELTA_MIN=DELTA_MIN, FTOL=FTOL, HARD_TOL=HARD_TOL, STEP_TOL=warm.STEP_TOL,
                         RAISE_TOL=RAISE_TOL, WARM_VEL=warm.WARM_VEL, HARD_W=warm.HARD_W, ROW_INSET=ocp.ROW_INSET,
                         CLIP_REACH=CLIP_REACH, SHIFT_TOL=SHIFT_TOL, WARM_ITER=warm.WARM_ITER,
                         RESTORE_ROUNDS=RESTORE_ROUNDS, LINE_SEARCH_ALPHAS=f(LINE_SEARCH_ALPHAS))
        return dict(
            constants=constants, hinge_qpos=i(self.hinge_qpos), hinge_dof=i(self.hinge_dof), hinge_lo=f(self.hinge_lo),
            hinge_hi=f(self.hinge_hi), vmax_frame=f(self.vmax_frame), ten_A=f(self.ten_A, -1, self.nv),
            ten_Ah=f(self.ten_Ah, -1, len(self.hinge_dof)), ten_b=f(self.ten_b), lam=f(self.lam),
            w_coll=float(self.cfg.w_coll), coll_margin=float(self.cfg.coll_margin), distmax=collision.DISTMAX,
            hull_box=i(self.hull_box), robot_geoms=i(self.robot_geoms),
            w_mesh=0.0 if self.mesh is None else float(self.cfg.w_mesh), mesh=mesh_L,
            mesh_sel=i([] if self.mesh is None else self.mesh.sel), gap=gap,
            calm=[(*(f(a) for a in o.hull._faces), f(o.pos, -1, 3), f(o.rot, -1, 9)) for o in self.calm or ()],
            model=self.model._address, T=T, threads=threads(), w_damp=W_DAMP,
            slot_bid=i(self.slot_bid), slot_local=f(self.slot_local), slot_nlocal=f(self.slot_nlocal),
            widx=i(np.flatnonzero(self.wmask)), nidx=i(np.flatnonzero(self.nmask)),
            sqrtw=f(self.sqrtw if self.sqrtw_t is None else self.sqrtw_t, -1, len(self.sqrtw)),
            sqrtwn=float(self.sqrtwn), targets=f(self.targets, T, 3 * K),
            normal_targets=f(self.normal_targets, T, 3 * K),
            fs_bodies=i(fs._bodies), fs_body_pos=i(fs._body_pos), fs_bid=i(fs.bid), fs_radius=f(fs._radius),
            fs_local=f(fs.local), ground=f(self.ground), ground_margin=float(self.cfg.ground_margin),
            ground_near=GROUND_NEAR, hull=self.hull.flat, coll=self.coll.flat, margin=f(self.margin),
            coll_near=COLL_NEAR, obj_mocap=i(self.obj_mocap), obj_pos=f(self.obj_pos, -1, 3),
            obj_quat=f(self.obj_quat, -1, 4), con_slots=[i(x) for x in c.slots],
            con_tangent=[f(x, -1, 3) for x in c.tangent], con_tangent_next=[f(x, -1, 3) for x in c.tangent_next],
            con_disp=[f(x, -1) for x in c.disp], con_w=[f(x) for x in self.con_w],
            con_full=[np.ascontiguousarray(x, dtype=bool) for x in self.con_full], con_delta=float(self.con_delta))

    def frame(self, t: int, qt: np.ndarray, with_jac: bool, coll_cutoff: float = collision.DISTMAX) -> FrameLin:
        p_s, r_s, n_s, h, gs, gp, gd, gg, point, normal, mesh_e, gap_e, hull_d, dist, *lin = self.engine.frame(
            t, np.ascontiguousarray(qt, dtype=np.float64), with_jac, float(coll_cutoff))
        fr = FrameLin(p_s=p_s, r_s=r_s, n_s=n_s, gp=GroundPairs(h, gs, gp, gd, gg), point=point, normal=normal,
                      mesh=mesh_e, gap=gap_e, hull_d=hull_d, dist=dist)
        if with_jac:
            fr.hull_near, fr.hull_g, fr.grad, jacp, jacr, xmat, fr.H, fr.g = lin
            fr.bj = (jacp, jacr, xmat)
        return fr

    def restore_ground(self, q: np.ndarray) -> np.ndarray:
        return self.engine.restore(np.ascontiguousarray(q, dtype=np.float64))

    def clip_hinges(self, qh: np.ndarray) -> np.ndarray:
        return self.engine.clip(np.ascontiguousarray(qh, dtype=np.float64))

    def linearise(self, q: np.ndarray, delta: float) -> Terms:
        return Terms(**self.engine.assemble(np.ascontiguousarray(q, dtype=np.float64), float(delta)))

    def evaluate(self, q: np.ndarray, coll_cutoff: float = collision.DISTMAX) -> Terms:
        return Terms(**self.engine.evaluate(np.ascontiguousarray(q, dtype=np.float64), float(coll_cutoff)))

    def stages(self) -> list[ocp.Stage]:
        out = []
        for t, d in enumerate(self.engine.stages()):
            self.row_ids[t] = RowIds(*(d.pop(k) for k in ("sample", "pair", "hull", "covered")))
            out.append(ocp.Stage(**d))
        return out

    def assemble(self, q: np.ndarray, delta: float) -> tuple[list[ocp.Stage], np.ndarray, Terms]:
        terms = self.linearise(q, delta)
        return self.stages(), self.engine.second_differences(), terms

    def step_qp(self, stages: list[ocp.Stage], c: np.ndarray, delta: float) -> ocp.OcpResult:
        return ocp.solve_step(ocp.OcpProblem(stages=stages, c=c, lam=self.lam, hinge_dof=self.hinge_dof, delta=delta))

    def step(self, delta: float, soc: bool = False) -> ocp.OcpResult:
        t0 = time.perf_counter()
        dq, status, iters, pred, slope, note = self.engine.step_qp(float(delta), soc)
        return ocp.OcpResult(dq=dq, status=status, iters=iters, time_s=time.perf_counter() - t0, note=note, pred=pred,
                             slope=slope)

    def _trial(self, q: np.ndarray, dq: np.ndarray, alpha: float) -> Trial:
        q_step, q_try, missed, terms = self.engine.trial(q, dq, float(alpha))
        terms = None if terms is None else Terms(**terms)
        return Trial(alpha * dq, q_step, q_try, missed, terms, np.inf if terms is None else terms.merit(self.cfg))

    def solve(self) -> tuple[np.ndarray, dict]:
        cfg = self.cfg
        t_start = time.perf_counter()
        q_warm, warm_info = warm.sequential_warm_start(self)
        q = self.restore_ground(q_warm)
        warm_info["shift_max"] = float(np.linalg.norm(q[:, :3] - q_warm[:, :3], axis=1).max())
        delta = DELTA_MAX
        history = []
        t0 = time.perf_counter()
        terms_lin = self.linearise(q, delta)
        t_asm = time.perf_counter() - t0
        terms0 = terms = terms_lin
        reason = "max_iter"
        it = 0
        rel = np.inf

        def raised(trial: Terms) -> np.ndarray:
            return np.flatnonzero(trial.frame_coll > terms.frame_coll + RAISE_TOL)

        while it < cfg.max_iter:
            it += 1
            self.engine.set_threads(threads())
            step = self.step(delta)
            merit = terms_lin.merit(cfg)
            crit = stationarity(step, delta)
            stationary = crit <= FTOL * abs(merit)
            done = stationary and rel <= FTOL
            accepted = None
            t_ls = time.perf_counter()
            n_trials = n_trial_rows = 0
            soc, soc_iters = "", 0
            tr = None
            shift = 0.0
            for alpha in (LINE_SEARCH_ALPHAS if step.status == 0 and not done else ()):
                tr = self._trial(q, step.dq, alpha)
                n_trials += 1
                shift = tr.shift
                if tr.missed:
                    break
                if tr.merit < merit:
                    accepted = (alpha, tr)
                    break
                if alpha < 1.0:
                    continue
                if tr.terms.f + tr.terms.contact_cost >= terms.f + terms.contact_cost:
                    continue
                frames = raised(tr.terms)
                if not len(frames):
                    continue
                self.engine.correct(tr.q_step, tr.step, frames.astype(np.int64))
                corr = self.step(delta, soc=True)
                soc, soc_iters = "R", corr.iters
                if corr.status != 0:
                    continue
                tr_soc = self._trial(q, corr.dq, 1.0)
                n_trials += 1
                if tr_soc.merit < merit:
                    accepted = (1.0, tr_soc)
                    soc, shift = "A", tr_soc.shift
                    break
            missed = tr is not None and tr.missed > 0
            if accepted is None and tr is not None:
                if missed:
                    n_trial_rows += self.engine.add_missed(q)
                if tr.terms is not None:
                    n_trial_rows += self.engine.add_trial_rows(raised(tr.terms).astype(np.int64), tr.q_step, tr.step)
            t_ls = time.perf_counter() - t_ls
            rec = dict(iter=it, delta=delta, qp_status=step.status, qp_iters=step.iters, t_assembly=round(t_asm, 3),
                       t_qp=round(step.time_s, 3), t_linesearch=round(t_ls, 3), n_trials=n_trials,
                       n_trial_rows=n_trial_rows, ground_miss=tr.missed if tr is not None else 0,
                       step_max=float(np.abs(step.dq).max()), shift=shift, soc=soc, soc_qp_iters=soc_iters,
                       merit_before=merit, pred=step.pred, crit=crit, qp_note=step.note,
                       **{f"lin_{k}": v for k, v in terms_lin.as_dict().items()})
            if accepted is None:
                rec.update(alpha=0.0, accepted=False, merit=merit,
                           **{f"terms_{k}": v for k, v in terms.as_dict().items()},
                           **({f"trial_{k}": v for k, v in tr.terms.as_dict().items()}
                              if tr is not None and tr.terms is not None else {}))
                history.append(rec)
                rel = 0.0
                if stationary:
                    reason = "stationary"
                    break
                t_asm = 0.0
                if missed:
                    it -= 1
                    continue
                delta *= 0.5
                if delta < DELTA_MIN:
                    reason = "trust_region_collapsed"
                    break
                continue
            alpha, tr = accepted
            q, terms, m_new = tr.q, tr.terms, tr.merit
            rel = relative_decrease(merit, m_new)
            rec.update(alpha=alpha, accepted=True, merit=m_new, rel_decrease=rel,
                       **{f"terms_{k}": v for k, v in terms.as_dict().items()})
            history.append(rec)
            delta = next_delta(delta, alpha)
            if it >= cfg.max_iter:
                break
            t0 = time.perf_counter()
            terms_lin = self.linearise(q, delta)
            t_asm = time.perf_counter() - t0
        final = self.evaluate(q)
        info = dict(
            iterations=it, reason=reason, time_s=round(time.perf_counter() - t_start, 2), warm_start=warm_info,
            frames=self.T, fps=self.fps,
            time_split=dict(assembly=round(sum(h["t_assembly"] for h in history), 2),
                            qp=round(sum(h["t_qp"] for h in history), 2),
                            line_search=round(sum(h["t_linesearch"] for h in history), 2)),
            initial=terms0.as_dict(), final=final.as_dict(),
            max_violations=dict(ground=final.ground_max, limit=final.limit_max, tendon=final.tendon_max,
                                velocity=final.vel_max, contact=final.contact_max, collision=final.coll_max),
            n_contact_rows=2 * sum(len(k) for k in self.contact.slots),
            n_contact_slot_frames=self.n_contact_slot_frames, n_floor_samples=len(self.floor_samples),
            n_collision_pairs=len(self.coll), n_hull_pairs=len(self.hull_box),
            n_objects=len(self.objects),
            n_gap_rows=0 if self.gap is None else sum(len(r[1]) for rows in self.gap for r in rows),
            seconds=[round(x, 3) for x in self.engine.seconds()],
            qp_iters_total=int(sum(h["qp_iters"] + h["soc_qp_iters"] for h in history)),
            history=history, config=asdict(cfg),
        )
        return q, info


def stationarity(step: ocp.OcpResult, delta: float) -> float:
    if step.status != 0:
        return np.inf
    return min(step.pred + (DELTA_MAX - delta) * step.slope, step.pred * DELTA_MAX / delta)


def solve(problem: Problem, cfg: SqpConfig | None = None) -> tuple[np.ndarray, dict]:
    return Solver(problem, cfg or SqpConfig()).solve()
