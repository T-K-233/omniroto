"""One constrained whole-trajectory SQP per clip, warm-started from the same problem solved frame by frame (warm.py).

The problem over the joint trajectory q_0..q_{T-1}:
  minimise   tracking of the slots (points and normals, slot weights)
           + smoothness (second difference of every dof, hinge / root weights)
           + Huber cost of the ground contact rows, and of the tangential and gap rows on the scene objects
           + w_mesh * Laplacian deformation energy of the interaction mesh (mesh.py)
           + w_coll * L1 of the self-collision rows and of the rows of the colliders against the scene objects
  subject to joint ranges, fixed-tendon ranges, every floor sample and, against a finite ground box, the ground
  collider of every robot body at least ground_margin from the ground, |joint velocity| <= the MJCF velocity limit.
The ground (``Problem.ground``, boxes of ``roto.ground``) is the floor plane z = 0 or the boxes of a terrain (a PARC
clip). Every step QP damps its step dq by 0.5 W_DAMP |dq_t|^2 per frame and holds the exact gradient of the
smoothness, also on the root rotation (``smooth_rotation_gradient``); the merit of the line search is the cost above.
"""
import os
import time
from dataclasses import asdict, dataclass, replace
from typing import NamedTuple

import mujoco
import numpy as np

from .. import _core, _fast, collision, hull, kin, ocp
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

W_DAMP = 1e-3             # step damping 0.5 W_DAMP |dq_t|^2 of every stage of a step QP (docs/formulation.md, Solver)
FRAME_KEEP = 2            # distance queries kept per frame (``Solver.frame_query``): the iterate and the last trial
GROUND_NEAR = 0.03        # m, ground pairs within this of ground_margin can get a row; ground queries measure up to it
COLL_NEAR = 0.05          # m, collision pairs within this of coll_margin at the linearisation point get a row
CLIP_REACH = 10.0         # rad, largest hinge move of ``Solver.clip_hinges`` (a box on unlimited hinges)
RESTORE_ROUNDS = 20       # linearisations of one descent (``Solver.descend``), of which a frame runs up to two
SHIFT_TOL = 1e-9          # m, ``Solver.restore_ground`` stops at a root shift that a linearisation shortens by less
ROOT_ROT = slice(3, 6)    # dofs of the root rotation (joint 0 is free), in the body frame (mj_integratePos)


@dataclass
class Terms:
    """Cost terms and constraint measures of one trajectory."""

    point: float = 0.0            # 0.5 sum over the tracked slots of weight x squared point error (m^2)
    normal: float = 0.0           # 0.5 w_normal sum of squared normal errors
    smooth: float = 0.0           # 0.5 sum of lam c^2, c the second difference
    mesh: float = 0.0             # w_mesh x Laplacian deformation energy of the interaction mesh
    gap: float = 0.0              # Huber cost of the gap rows of the object contact rule (weighted)
    ground_sum: float = 0.0        # m below ground_margin, summed over the samples and frames
    ground_max: float = 0.0        # m below ground_margin, largest
    limit_sum: float = 0.0        # rad outside the joint ranges, summed over the hinges and frames
    limit_max: float = 0.0        # rad outside the joint ranges, largest
    tendon_sum: float = 0.0       # tendon length outside the fixed-tendon ranges, summed over the tendons and frames
    tendon_max: float = 0.0       # tendon length outside the fixed-tendon ranges, largest
    vel_sum: float = 0.0          # rad per frame beyond the velocity limits, summed over the hinges and intervals
    vel_max: float = 0.0          # rad per frame beyond the velocity limits, largest
    contact_sum: float = 0.0      # L1 of the ground contact rows (m), unweighted
    contact_max: float = 0.0      # largest ground contact row residual (m, one axis) of fade >= contacts.COUNT_FADE
    contact_cost: float = 0.0     # Huber cost of the ground contact rows (weighted)
    coll_sum: float = 0.0         # m under the margin of the pair (``Solver.margin``), summed over the pairs and frames
    coll_max: float = 0.0         # m under the margin of the pair, largest
    coll_min_dist: float = 0.0    # smallest pair distance, capped at the query cutoff
    n_ground_rows: int = 0         # ground rows of the assembly (0 in an evaluation)
    n_coll_rows: int = 0          # collision rows of the assembly (0 in an evaluation)
    frame_coll: np.ndarray | None = None    # (T,) collision violation (m) per frame

    @property
    def f(self) -> float:
        """Tracking and smoothness terms (the contact cost enters ``merit``)."""
        return self.point + self.normal + self.smooth + self.mesh + self.gap

    def merit(self, cfg: SqpConfig) -> float:
        """Objective of a trajectory that holds the hard constraints."""
        return self.f + self.contact_cost + cfg.w_coll * self.coll_sum

    def as_dict(self) -> dict:
        d = {k: (float(v) if not isinstance(v, (int, np.integer)) else int(v))
             for k, v in self.__dict__.items() if not k.startswith("frame_")}
        d["f"] = float(self.f)
        return d


@dataclass
class FrameLin:
    """Measures of one frame's pose and, after a linearisation, its Jacobians (``Solver.frame``)."""

    p_s: np.ndarray                   # (K, 3) slot positions
    r_s: np.ndarray                   # (K, 3) their offsets from the body origins
    n_s: np.ndarray                   # (K, 3) slot normals in the world
    gp: "GroundPairs"                 # ground distances of the floor samples (``FloorSamples.heights``)
    point: float                      # 0.5 sum of weighted squared point errors
    normal: float                     # 0.5 sum of weighted squared normal errors
    mesh: float = 0.0                 # w_mesh x Laplacian deformation energy of the frame
    gap: float = 0.0                  # Huber cost of the gap rows of the frame
    dist: np.ndarray | None = None    # (P,) collision pair distances
    grad: np.ndarray | None = None    # (P, nv) collision pair distance gradients
    hull_d: np.ndarray | None = None  # (H,) hull pair distances (``Solver.hull``), capped at the query cutoff
    hull_near: np.ndarray | None = None   # (n,) hull pairs within GROUND_NEAR of ground_margin, after a linearisation
    hull_g: np.ndarray | None = None  # (n, nv) their distance gradients
    bj: kin.BodyJacobians | None = None
    H: np.ndarray | None = None       # (nv, nv) Gauss-Newton Hessian of tracking + W_DAMP I
    g: np.ndarray | None = None       # (nv,) gradient of tracking


class RowIds(NamedTuple):
    """Constraint behind every ground and collision row of an SQP stage, whose ground rows are the sample rows, then the
    hull rows (``Solver.correction_stages`` reads them by position). A warm-start frame stage uses ``covered`` and
    ``hull`` only (``missed_pairs``, ``add_ground_rows``), with no ``pair`` and no entry for its trial rows."""

    sample: np.ndarray   # (nf, 2) floor sample and ground box of each sample row
    pair: np.ndarray     # (ni,) collision pair of each collision row
    hull: np.ndarray     # (nh,) hull pair of each hull row
    covered: np.ndarray  # keys sample * boxes + box, ascending, of the (sample, box) pairs the stage holds a row for or
                         # implies one for over its step box (``FloorSamples.undominated``)


class Trial(NamedTuple):
    """One trial of the line search (``Solver._trial``)."""

    step: np.ndarray       # (T, nv) the step alpha dq from the iterate
    q_step: np.ndarray     # (T, nq) the iterate (+) step
    q: np.ndarray          # (T, nq) q_step with every root shifted clear of the ground (``Solver.restore_ground``)
    missed: dict           # frame -> its missed (sample, box) pairs (n, 2) and hull pairs (``Solver.ground_misses``)
    terms: Terms | None    # of q; None when a frame missed a row
    merit: float           # of q; inf when a frame missed a row

    @property
    def shift(self) -> float:
        """Length of the largest root shift."""
        return float(np.linalg.norm(self.q[:, :3] - self.q_step[:, :3], axis=1).max())


class GroundPairs(NamedTuple):
    """Ground distances of the floor samples in one pose (``FloorSamples.heights``): per sample ``h`` (N,), and the
    pairs (sample ``s``, box ``p``) that can get a ground row, in (sample, box) order, with distance ``d`` and unit
    gradient ``g`` (n, 3)."""

    h: np.ndarray
    s: np.ndarray
    p: np.ndarray
    d: np.ndarray
    g: np.ndarray

    def ids(self, idx: np.ndarray) -> np.ndarray:
        """(n, 2) (sample, box) of the pairs ``idx``."""
        return np.stack([self.s[idx], self.p[idx]], axis=1)

    def find(self, ids: np.ndarray, boxes: int) -> np.ndarray:
        """Positions of the pairs ``ids`` ((n, 2) sample, box; each among the pairs) on a ground of ``boxes`` boxes."""
        return np.searchsorted(self.s * boxes + self.p, ids[:, 0] * boxes + ids[:, 1])


class FloorSamples:
    """Floor samples of a robot against the ground boxes ``ground`` (``roto.ground``): points fixed in its bodies,
    ``bid`` (N,) the body and ``local`` (N, 3) the point in the body frame. The queries run in C++ (``roto._core``,
    cpp/frame.cpp)."""

    def __init__(self, model: mujoco.MjModel, body_names, local_pos: np.ndarray, ground: np.ndarray):
        self.bid = np.array([model.body(n).id for n in body_names], dtype=int)
        self.local = local_pos
        self.ground = ground
        self._bodies = np.unique(self.bid)
        self._radius = np.array([np.linalg.norm(self.local[self.bid == b], axis=1).max() for b in self._bodies])
        self._body_pos = np.searchsorted(self._bodies, self.bid)   # sample -> its body in _bodies

    def __len__(self) -> int:
        return len(self.bid)

    def _args(self, xpos: np.ndarray, xmat: np.ndarray) -> tuple:
        return xpos, xmat, self._bodies, self._radius, self._body_pos, self.bid, self.local, self.ground

    def heights(self, xpos: np.ndarray, xmat: np.ndarray, reach: float, want: np.ndarray | None = None) -> GroundPairs:
        """Ground distances of the floor samples in the pose (xpos, xmat), and the pairs under ``reach`` and those of
        ``want`` ((n, 2) sample, box). A body whose origin is more than its sample radius plus ``reach`` from the ground
        and that holds no sample of ``want`` gives its samples that lower bound."""
        return GroundPairs(*_core.ground_query(*self._args(xpos, xmat), reach, want))

    def undominated(self, bj: kin.BodyJacobians, gp: GroundPairs, idx: np.ndarray, lx: np.ndarray,
                    ux: np.ndarray) -> np.ndarray:
        """Pairs of ``idx`` (ascending) whose row no other pair of the same body, box and face dominates over the step
        box [lx, ux]: over a face of normal s e_k the rows of one body differ by s (r_k + r_k2 u - r_k1 w), r the world
        offset of the sample and (u, w) = (jacr_k1, jacr_k2) dq in a rectangle, so a sample at least as high as another
        at the four corners of the rectangle holds a redundant row (cpp/frame.cpp). A pair over an edge or a corner of
        its box is kept."""
        if len(idx) < 2:
            return idx
        keep = _core.ground_undominated(bj.jacr, bj.xmat, self.bid, self.local, gp.s[idx], gp.p[idx], gp.g[idx], lx,
                                        ux)
        return idx[keep]

    def jacobians(self, bj: kin.BodyJacobians, gp: GroundPairs, idx: np.ndarray) -> np.ndarray:
        """(n, nv) Jacobians of the ground distances of the pairs ``idx`` at the pose of ``bj``: the gradient of the box
        distance times the point Jacobian."""
        b = self.bid[gp.s[idx]]
        return _core.ground_jacobians(bj.jacp, bj.jacr, b, kin.point_offsets(bj.xmat, b, self.local[gp.s[idx]]),
                                      gp.g[idx])


class Solver:
    """The SQP of one ``Problem``: model, slots, targets, contact rows, floor samples, collision pairs."""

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
        # ---- scene objects: mocap bodies posed at every frame (``pose``)
        self.obj_mocap = m.body_mocapid[obj_body]
        self.obj_pos = np.array([o.pos for o in self.objects]).reshape(len(self.objects), self.T, 3)
        self.obj_quat = np.array([o.quat for o in self.objects]).reshape(len(self.objects), self.T, 4)
        # ---- decision coordinates: tangent motions dq (nv); hinges
        self.nv = m.nv
        _, self.hinge_dof, self.hinge_qpos = kin.hinges(m)
        lo, hi = kin.joint_limits(m)
        self.hinge_lo, self.hinge_hi = lo[self.hinge_dof], hi[self.hinge_dof]
        # ---- tendon rows ten_A q >= ten_b: each end of a fixed-tendon range that the joint ranges let the tendon
        # reach (an end beyond the tendon's extreme over the joint ranges never binds and gets no row)
        L, t_lo, t_hi = kin.tendon_rows(m)
        Lh = L[:, self.hinge_dof]
        with np.errstate(invalid="ignore"):   # 0 x inf on an unlimited hinge outside the tendon
            ends = np.where(Lh != 0.0, Lh * self.hinge_lo, 0.0), np.where(Lh != 0.0, Lh * self.hinge_hi, 0.0)
        low, up = t_lo > np.minimum(*ends).sum(axis=1), t_hi < np.maximum(*ends).sum(axis=1)
        self.ten_A, self.ten_b = np.vstack([L[low], -L[up]]), np.concatenate([t_lo[low], -t_hi[up]])
        self.ten_Ah = self.ten_A[:, self.hinge_dof]   # the same on the hinge values
        self.vmax_frame = kin.velocity_limits(m)[self.hinge_dof] / self.fps   # (hinges,) rad per frame
        # ---- slots
        self.body_names = problem.body_names
        self.slot_bid = np.array([m.body(n).id for n in self.body_names], dtype=int)
        self.slot_local, self.slot_nlocal = problem.local_pos, problem.local_normals
        w = cfg.w_point * problem.point_costs
        self.wmask = w > 0
        self.w_slot = w[self.wmask]           # (K',) point weights of the tracked slots
        self.sqrtw = np.sqrt(self.w_slot)
        self.nmask = problem.normal_costs > 0
        self.sqrtwn = np.sqrt(cfg.w_normal)   # sqrt of the flat normal weight
        self.targets, self.normal_targets = problem.targets, problem.normal_targets
        # ---- ground contact rows between consecutive frames; weights depend on the source only, settings at RATE_FPS
        k = self.fps / RATE_FPS
        self.contact = contacts.contact_rows(self.targets, self.ground, self.slot_bid, self.fps, cfg)
        # ---- rows on the scene objects (objects.scene_rows), ground gap rows, interaction mesh
        is_obj = np.isin(np.arange(m.nbody), obj_body)
        ends = np.setdiff1d(np.arange(1, m.nbody)[~is_obj[1:]], m.body_parentid)   # robot bodies without a child
        rows, gap, self.calm, near = objects.scene_rows(self.targets, self.objects, self.slot_bid, ends, self.fps, cfg)
        if rows is not None:
            self.contact = objects.merge_rows(self.contact, rows)
        self.gap = objects.ground_gap_rows(gap, self.contact.height, self.slot_bid, self.fps, cfg)
        self.sqrtw_t = None if near is None else self.sqrtw * np.sqrt(1.0 - cfg.point_fade * near[:, self.wmask])
        self.mesh = mesh.InteractionMesh(self.targets, self.objects, self.ground, cfg) if cfg.w_mesh > 0 else None
        self.con_w = [np.repeat(k * w, 2) for w in self.contact.weight]   # per interval (rows,) slopes
        self.con_delta = cfg.contact_delta / k   # Huber half-width
        self.con_full = [np.repeat(s >= contacts.COUNT_FADE, 2) for s in self.contact.fade]   # counted by contact_max
        self.n_contact_slot_frames = int((self.contact.height < cfg.contact_zero).sum())
        # ---- floor samples: a distance >= ground_margin >= floor_hull_tol to a half-space keeps the visual surface out
        # of it (the hull pairs below cover the finite boxes)
        if cfg.ground_margin < problem.floor_hull_tol:
            raise ValueError(f"ground_margin {cfg.ground_margin} m is under the floor_hull_tol "
                             f"{problem.floor_hull_tol} m of the floor samples: the visual surface can enter a floor")
        self.floor_samples = FloorSamples(m, problem.floor_body_names, problem.floor_local_pos, self.ground)
        if cfg.ground_margin > cfg.coll_margin:
            raise ValueError(f"ground_margin {cfg.ground_margin} m exceeds coll_margin {cfg.coll_margin} m: the "
                             "line-search distance queries stop at coll_margin")
        # ---- self-collision pairs (collision.tree_pairs); margin (P,): the clearance of each pair, coll_margin or less
        # where the robot is built closer (collision.rest_clearance)
        tree = collision.tree_pairs(kin.load_model(problem.model_path))   # the robot's ids hold in the scene model
        if not len(tree):
            raise ValueError(f"{problem.model_path}: no self-collision pair (tools/build_colliders.py writes the "
                             "collision geoms)")
        bodies = [b for b in range(1, m.nbody) if not is_obj[b] and collision.collision_geoms(m, b)]
        geoms = {b: collision.collision_geoms(m, b) for b in bodies}
        self.margin = collision.rest_clearance(m, collision.CollisionPairs(m, tree), problem.rest_qpos,
                                               cfg.coll_margin)
        # ---- object pairs: every robot collider against every object, after the self pairs, clearance obj_margin
        op = [(b, i) for i in range(len(obj_body)) for b in bodies] if cfg.obj_collide else []
        if cfg.obj_margin > cfg.coll_margin:
            raise ValueError(f"obj_margin {cfg.obj_margin} m exceeds coll_margin {cfg.coll_margin} m: the "
                             "line-search distance queries stop at coll_margin")
        self.coll = collision.CollisionPairs(
            m, np.vstack([tree, np.array([[b, obj_body[i]] for b, i in op], dtype=int).reshape(-1, 2)]),
            [(geoms[a], geoms[b]) for a, b in tree.tolist()] + [(geoms[b], [int(obj_geom[i])]) for b, i in op])
        self.margin = np.concatenate([self.margin, np.full(len(op), cfg.obj_margin)])
        # ---- hull pairs: the collider of every robot body (the convex hull of its visual meshes) against every
        # finite ground box, none on the floor plane; a box's edges and corners can enter a hull between its floor
        # samples. hull_box (H,): the box of each pair; robot_geoms: the geoms the root shift moves; shift_jac: the
        # body Jacobians of a root translation, which moves every robot body of a hull pair by itself
        hp = [(b, j) for j in np.flatnonzero(box_geom >= 0) for b in bodies]
        self.hull = collision.CollisionPairs(m, np.array([[b, m.geom_bodyid[box_geom[j]]] for b, j in hp],
                                                         dtype=int).reshape(-1, 2),
                                             [(collision.collision_geoms(m, b), [int(box_geom[j])]) for b, j in hp])
        self.hull_box = np.array([j for _, j in hp], dtype=int)
        self.robot_geoms = np.flatnonzero((m.geom_bodyid > 0) & ~np.isin(np.arange(m.ngeom), box_geom)
                                          & ~np.isin(np.arange(m.ngeom), obj_geom))
        jacp = np.zeros((m.nbody, 3, 3))
        jacp[self.hull.body_pairs[:, 0]] = np.eye(3)
        self.shift_jac = kin.BodyJacobians(jacp, np.zeros_like(jacp), None)
        # ---- smoothness weights lam over every dof, at the rate of the clip
        self.lam = np.concatenate([np.full(3, cfg.w_root_acc), np.full(3, cfg.w_root_rot),
                                   np.full(m.nv - 6, cfg.w_acc)]) * k ** 4
        # ---- iteration state
        self.row_ids = [None] * self.T  # RowIds of the stages of the last assembly, with the rows added since
        self._frame_dist = [[] for _ in range(self.T)]   # per frame: the last FRAME_KEEP (pose bytes, PoseDistances)
        self.engine = _fast.Engine(self.engine_settings())

    def engine_settings(self) -> dict:
        """The fields of ``_fast.Engine``: the constant arrays of the frame evaluation, float64 or int64."""
        fs, c, T, K = self.floor_samples, self.contact, self.T, len(self.slot_bid)

        def f(x, *shape):
            return np.ascontiguousarray(np.asarray(x, dtype=np.float64).reshape(shape or np.shape(x)))

        def i(x):
            return np.ascontiguousarray(x, dtype=np.int64)

        def pairs(cp):
            return {k: np.ascontiguousarray(v, dtype=bool if k == "gp_swap" else np.int64) for k, v in cp.flat.items()}

        gap = []
        for rows in self.gap or ():   # per frame: entry objects, slot offsets, slots and per slot w, target, coef
            n = [len(r[1]) for r in rows]
            per = [np.concatenate([np.broadcast_to(np.asarray(x, dtype=float), k) for x, k in zip(col, n)] or [[]])
                   for col in ([r[2] for r in rows], [r[3] for r in rows],
                               [r[4] if r[0] < 0 else 0.0 for r in rows])]
            gap.append((i([r[0] for r in rows]), i(np.r_[0, np.cumsum(n)]),
                        i(np.concatenate([r[1] for r in rows] or [[]])), *(f(x) for x in per)))
        mesh_L = [] if self.mesh is None else [(i(L.indptr), i(L.indices), f(L.data)) for L in self.mesh.L]
        from . import warm  # its constants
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
            mesh_sel=i([] if self.mesh is None else self.mesh.sel), gap=gap, prune_tol=hull.PRUNE_TOL,
            calm=[(*(f(a) for a in o.hull._faces), f(o.pos, -1, 3), f(o.rot, -1, 9)) for o in self.calm or ()],
            model=self.model._address, T=T, threads=int(os.environ.get("ROTO_THREADS", 16)), w_damp=W_DAMP,
            slot_bid=i(self.slot_bid), slot_local=f(self.slot_local), slot_nlocal=f(self.slot_nlocal),
            widx=i(np.flatnonzero(self.wmask)), nidx=i(np.flatnonzero(self.nmask)),
            sqrtw=f(self.sqrtw if self.sqrtw_t is None else self.sqrtw_t, -1, len(self.sqrtw)),
            sqrtwn=float(self.sqrtwn), targets=f(self.targets, T, 3 * K),
            normal_targets=f(self.normal_targets, T, 3 * K),
            fs_bodies=i(fs._bodies), fs_body_pos=i(fs._body_pos), fs_bid=i(fs.bid), fs_radius=f(fs._radius),
            fs_local=f(fs.local), ground=f(self.ground), ground_margin=float(self.cfg.ground_margin),
            ground_near=GROUND_NEAR, hull=pairs(self.hull), coll=pairs(self.coll), margin=f(self.margin),
            coll_near=COLL_NEAR, obj_mocap=i(self.obj_mocap), obj_pos=f(self.obj_pos, -1, 3),
            obj_quat=f(self.obj_quat, -1, 4), con_slots=[i(x) for x in c.slots],
            con_tangent=[f(x, -1, 3) for x in c.tangent], con_tangent_next=[f(x, -1, 3) for x in c.tangent_next],
            con_disp=[f(x, -1) for x in c.disp], con_w=[f(x) for x in self.con_w],
            con_full=[np.ascontiguousarray(x, dtype=bool) for x in self.con_full], con_delta=float(self.con_delta))

    # ------------------------------------------------------------------------------------- evaluation

    def frame(self, t: int, qt: np.ndarray, with_jac: bool, coll_cutoff: float = collision.DISTMAX) -> FrameLin:
        """Tracking, ground distances of the floor samples and collision pair distances of pose ``qt`` at frame ``t``;
        collision queries stop at ``coll_cutoff``.

        With ``with_jac``: the body and slot point Jacobians, the collision gradients, and the Gauss-Newton Hessian and
        gradient of tracking plus the step damping ``0.5 W_DAMP |dq|^2`` (Hessian W_DAMP I, no gradient).
        """
        m, d, cfg = self.model, self.data, self.cfg
        if self.engine is not None:
            p_s, r_s, n_s, h, gs, gp, gd, gg, point, normal, mesh_e, gap_e, hull_d, dist, *lin = self.engine.frame(
                t, np.ascontiguousarray(qt, dtype=np.float64), with_jac, float(coll_cutoff))
            fr = FrameLin(p_s=p_s, r_s=r_s, n_s=n_s, gp=GroundPairs(h, gs, gp, gd, gg), point=point, normal=normal,
                          mesh=mesh_e, gap=gap_e, hull_d=hull_d, dist=dist)
            if with_jac:
                fr.hull_near, fr.hull_g, fr.grad, jacp, jacr, xmat, fr.H, fr.g = lin
                fr.bj = kin.BodyJacobians(jacp, jacr, xmat)
            return fr
        self.pose(t, qt)
        bj = kin.body_jacobians(m, d) if with_jac else None
        xpos, xmat = d.xpos, d.xmat.reshape(-1, 3, 3)
        p_s, r_s = kin.point_positions(xpos, xmat, self.slot_bid, self.slot_local)
        sqrtw = self.sqrtw if self.sqrtw_t is None else self.sqrtw_t[t]
        res_p = (p_s[self.wmask] - self.targets[t][self.wmask]) * sqrtw[:, None]
        n_s = kin.point_offsets(xmat, self.slot_bid, self.slot_nlocal)
        res_n = (n_s[self.nmask] - self.normal_targets[t][self.nmask]) * self.sqrtwn
        gp = self.floor_samples.heights(xpos, xmat, self.cfg.ground_margin + GROUND_NEAR)
        rec = self.hull.query(m, d, self.cfg.ground_margin + GROUND_NEAR)
        fr = FrameLin(p_s=p_s, r_s=r_s, n_s=n_s, gp=gp, point=0.5 * float(np.sum(res_p * res_p)),
                      normal=0.5 * float(np.sum(res_n * res_n)), hull_d=rec.dist)
        E, gap = None, ()
        if self.mesh is not None:
            e, E = self.mesh.energy(t, p_s[self.mesh.sel] - self.targets[t][self.mesh.sel])
            fr.mesh = cfg.w_mesh * e
        if self.gap is not None:
            fr.gap, gap = objects.gap_cost(self.gap[t], t, p_s, self.calm, self.ground, cfg.contact_delta)
        if not with_jac:
            fr.dist = self.frame_query(t, qt, coll_cutoff).dist
            return fr
        fr.hull_near = np.flatnonzero(rec.dist < self.cfg.ground_margin + GROUND_NEAR)
        fr.hull_g = self.hull.gradients(m, d, bj, rec, fr.hull_near)[1]
        fr.dist, fr.grad = self.coll.gradients(m, d, bj, self.frame_query(t, qt, coll_cutoff))
        nv = self.nv
        J_s = kin.point_jacobians(bj, self.slot_bid, r_s)
        Jw = (J_s[self.wmask] * sqrtw[:, None, None]).reshape(-1, nv)
        H = Jw.T @ Jw + W_DAMP * np.eye(self.nv)
        g = Jw.T @ res_p.ravel()
        if E is not None:   # Gauss-Newton model of the mesh energy: E(dq) = E + L_R J dq
            JE = (self.mesh.L[t] @ J_s[self.mesh.sel].reshape(len(self.mesh.sel), -1)).reshape(-1, nv)
            H += cfg.w_mesh * (JE.T @ JE)
            g += cfg.w_mesh * (JE.T @ E.ravel())
        for ks, n, hg, hc, one in gap:   # Huber model of the gap rows, as the contact rows
            G = np.einsum("kj,kjv->kv", n, J_s[ks])
            G = G.sum(axis=0, keepdims=True) if one else G
            H += G.T @ (G * hc[:, None])
            g += G.T @ hg
        if self.nmask.any():
            Jn = (kin.normal_jacobians(bj, self.slot_bid[self.nmask], n_s[self.nmask]) * self.sqrtwn).reshape(-1, nv)
            H += Jn.T @ Jn
            g += Jn.T @ res_n.ravel()
        fr.bj, fr.H, fr.g = bj, H, g
        return fr

    def trial_rows(self, t: int, q_trial: np.ndarray,
                   step: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Floor and collision rows linearised at a rejected trial pose ``q_trial`` = q (+) ``step`` of frame ``t``
        before its root shift, written in the step from q -> (C_ground, l_ground, C_coll, l_coll, pairs): every pair of
        a floor sample and a ground box, and every hull pair, under ground_margin at the trial gives
        h_trial + J_trial (dq - step) >= ground_margin, every collision pair under its margin m gives
        d_trial + g_trial (dq - step) >= m. They hold what a row linearised at q misses: the curvature of a ground
        distance under rotation, and the other side of a kink of a pair distance."""
        cfg, m, d = self.cfg, self.model, self.data
        self.pose(t, q_trial)
        bj = kin.body_jacobians(m, d)
        gp = self.floor_samples.heights(d.xpos, d.xmat.reshape(-1, 3, 3), cfg.ground_margin + GROUND_NEAR)
        idx = np.flatnonzero(gp.d < cfg.ground_margin)
        rec = self.hull.query(m, d, cfg.ground_margin)
        hd, hg = self.hull.gradients(m, d, bj, rec, np.flatnonzero(rec.dist < cfg.ground_margin))
        Jz = np.vstack([self.floor_samples.jacobians(bj, gp, idx), hg])
        lz = np.concatenate([cfg.ground_margin - gp.d[idx], cfg.ground_margin - hd])
        dist, grad = self.coll.gradients(m, d, bj, self.frame_query(t, q_trial, cfg.coll_margin))
        sel = dist < self.margin
        return (Jz, lz + Jz @ step, grad[sel], self.margin[sel] - dist[sel] + grad[sel] @ step, np.flatnonzero(sel))

    def missed_pairs(self, gp: GroundPairs, hull_d: np.ndarray, r: RowIds) -> tuple[np.ndarray, np.ndarray]:
        """Ground pairs of a pose, of ground distances ``gp`` and hull pair distances ``hull_d``, more than HARD_TOL
        under ground_margin and with no row in the stage of ``r`` -> ((sample, box) pairs (n, 2), hull pairs). A sample
        pair has a row when it is in ``RowIds.covered``, a hull pair when it is in ``RowIds.hull``."""
        low = self.cfg.ground_margin - HARD_TOL
        under = np.flatnonzero(gp.d < low)
        hull = np.flatnonzero(hull_d < low)
        return (gp.ids(under[~np.isin(gp.s[under] * len(self.ground) + gp.p[under], r.covered)]),
                hull[~np.isin(hull, r.hull)])

    def ground_misses(self, q_step: np.ndarray, q_shifted: np.ndarray) -> dict:
        """``missed_pairs`` of a trial pose ``q_step`` in the step QP of each frame that the root shift to
        ``q_shifted`` moved -> {frame: ((sample, box) pairs (n, 2), hull pairs)} over the frames with any."""
        cfg, m, d, out = self.cfg, self.model, self.data, {}
        for t in np.flatnonzero((q_shifted[:, :3] != q_step[:, :3]).any(axis=1)):
            kin.forward(m, d, q_step[t])
            gp = self.floor_samples.heights(d.xpos, d.xmat.reshape(-1, 3, 3), cfg.ground_margin + GROUND_NEAR)
            sample, hull = self.missed_pairs(gp, self.hull.query(m, d, cfg.ground_margin).dist, self.row_ids[t])
            if len(sample) or len(hull):
                out[int(t)] = (sample, hull)
        return out

    def add_ground_rows(self, st: ocp.Stage, r: RowIds, qt: np.ndarray, sample: np.ndarray,
                        hull: np.ndarray) -> RowIds:
        """Join to the stage ``st`` of rows ``r`` the rows of the (sample, box) pairs ``sample`` (n, 2) after its sample
        rows and those of the hull pairs ``hull`` after its hull rows, linearised at its iterate ``qt`` as
        ``ground_rows`` writes them -> the ``RowIds`` of the stage with them."""
        cfg, m, d = self.cfg, self.model, self.data
        kin.forward(m, d, qt)
        bj = kin.body_jacobians(m, d)
        gp = self.floor_samples.heights(d.xpos, d.xmat.reshape(-1, 3, 3), cfg.ground_margin + GROUND_NEAR, sample)
        idx = gp.find(sample, len(self.ground))
        C_s, l_s = self.floor_samples.jacobians(bj, gp, idx), cfg.ground_margin - gp.d[idx]
        hd, C_h = self.hull.gradients(m, d, bj, self.hull.query(m, d, np.inf, pairs=hull), hull)
        nf = len(r.sample)
        st.C_ground = np.vstack([st.C_ground[:nf], C_s, st.C_ground[nf:], C_h])
        st.l_ground = np.concatenate([st.l_ground[:nf], l_s, st.l_ground[nf:], cfg.ground_margin - hd])
        return r._replace(sample=np.vstack([r.sample, sample]), hull=np.concatenate([r.hull, hull]),
                          covered=np.union1d(r.covered, sample[:, 0] * len(self.ground) + sample[:, 1]))

    def pose(self, t: int, qt: np.ndarray) -> None:
        """Pose ``qt`` and the scene objects of frame ``t`` into ``self.data`` (``kin.forward``)."""
        if len(self.obj_mocap):
            self.data.mocap_pos[self.obj_mocap] = self.obj_pos[:, t]
            self.data.mocap_quat[self.obj_mocap] = self.obj_quat[:, t]
        kin.forward(self.model, self.data, qt)

    def frame_query(self, t: int, qt: np.ndarray, cutoff: float,
                    pairs: np.ndarray | None = None) -> collision.PoseDistances:
        """Pair distances (``CollisionPairs.query``) of pose ``qt`` of frame ``t``, which ``self.data`` holds. The last
        FRAME_KEEP queries of the frame are kept: a pose queried before is queried again only for what a higher cutoff
        adds. With ``pairs``, only those pairs are resolved and the result is not kept."""
        key = np.asarray(qt, dtype=np.float64).tobytes()
        kept = self._frame_dist[t]
        known = next((rec for k, rec in kept if k == key), None)
        rec = self.coll.query(self.model, self.data, cutoff, known, pairs)
        if pairs is None:
            keep = rec if known is None or rec.cutoff > known.cutoff else known
            kept[:] = [(key, keep)] + [x for x in kept if x[0] != key][:FRAME_KEEP - 1]
        return rec

    def correction_stages(self, stages: list[ocp.Stage], q_full: np.ndarray, dq: np.ndarray,
                          frames: np.ndarray) -> list[ocp.Stage]:
        """Stages of the second-order correction of the full step ``dq`` to ``q_full`` = q (+) dq, before its root
        shift: every ground and collision row C dq >= l of ``stages`` keeps its matrix and reads
        c(q_full) + C (dq - dq_full) >= 0, with c(q_full) its constraint at the full step: the ground distance of the
        row's floor sample (``FloorSamples.heights``) or hull pair less ground_margin, or the collision pair's distance
        (queried up to coll_margin + COLL_NEAR) less its margin. ``frames`` also get the rows of ``trial_rows`` at the
        full step."""
        cfg, d = self.cfg, self.data
        new = []
        for t, (st, r) in enumerate(zip(stages, self.row_ids)):
            self.pose(t, q_full[t])
            gp = self.floor_samples.heights(d.xpos, d.xmat.reshape(-1, 3, 3), cfg.ground_margin + GROUND_NEAR, r.sample)
            c_ground = gp.d[gp.find(r.sample, len(self.ground))]
            hull = self.hull.query(self.model, d, np.inf, pairs=np.unique(r.hull))
            c_ground = np.concatenate([c_ground, hull.dist[r.hull]])
            near = self.frame_query(t, q_full[t], cfg.coll_margin + COLL_NEAR, np.unique(r.pair))
            c_coll = near.dist[r.pair] - self.margin[r.pair]
            new.append(replace(st, l_ground=st.C_ground @ dq[t] - (c_ground - cfg.ground_margin),
                               l_coll=st.C_coll @ dq[t] - c_coll))
        for t in frames:
            C_f, l_f, C_c, l_c, _ = self.trial_rows(t, q_full[t], dq[t])
            ocp.append_ground_rows(new[t], C_f, l_f)
            ocp.append_coll_rows(new[t], C_c, l_c, self.cfg.w_coll)
        return new

    def restore_ground(self, q: np.ndarray) -> np.ndarray:
        """Poses ``q`` (F, nq) with each root moved by a translation d that puts every floor sample and every collider
        at least ground_margin from every ground box, the shorter of two local least-norm descents; a feasible pose,
        none of them more than HARD_TOL closer, keeps its root. The distance of a sample or a collider to a box is the
        signed distance of a point, or of a convex set, to a convex set, a convex function of d, so the row
        h + g (d' - d) >= ground_margin of a pair linearised at d holds only where the pair clears. The clearing set is
        not convex, so ``descend`` starts twice, from the rows of the pairs near the ground at d = 0 (``shift_rows``)
        and from their lift rows (the box tops), and the shorter shift is kept (the first on a tie; one start when the
        two row sets are equal, as on the floor plane). A distance changes by at most the length of a translation and
        its gradient is a unit vector, so the row of one pair gives the least move that clears it: on the floor plane
        the shift is the lift ground_margin - min_i z_i of a pose whose lowest sample lies more than HARD_TOL under
        ground_margin. The SQP restores every trial and its warm start this way, so every iterate holds every hard
        constraint (a feasible-path SQP; S. J. Wright and M. J. Tenny, SIAM J. Optim. 14(4), 2004): the other hard
        constraints are linear in the hinges and free of the root position."""
        return self.engine.restore(np.ascontiguousarray(q, dtype=np.float64))

    def descend(self, rows: tuple[np.ndarray, np.ndarray, np.ndarray]) -> np.ndarray | None:
        """Root shift of ``restore_ground`` from the rows (G, b, lift) of the pose in ``self.data``, which is in the
        ground, or None. While a pair is under ground_margin - HARD_TOL at d, the pairs near the ground there add their
        rows (``shift_rows``) and d becomes the least translation over every row so far (``least_translation``). At a
        d where every pair clears, the rows linearised there alone give the next d (a convex-concave procedure: d holds
        them, so the next d is no longer), until it is shorter by at most SHIFT_TOL: the shortest such d."""
        d, best = least_translation(*rows), None
        for _ in range(RESTORE_ROUNDS):
            if best is not None and np.linalg.norm(best) - np.linalg.norm(d) <= SHIFT_TOL:
                break
            *new, clear = self.shift_rows(d)
            if clear:
                best, rows = d, new
            else:
                rows = [np.concatenate(x) for x in zip(rows, new)]
            d = least_translation(*rows)
        return best

    def shift_rows(self, shift: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, bool]:
        """Rows of ``restore_ground`` at the pose in ``self.data`` translated by ``shift`` -> (G (n, 3), b (n,), lift
        (n,), whether every pair clears to HARD_TOL); no rows when every pair clears at a zero shift. A pair of a floor
        sample and a box, or a hull pair, under ground_margin + GROUND_NEAR, of distance h and unit gradient g in a
        translation d', gives g d' >= ground_margin - h + g shift, and its lift row d'_z >= lift: its box top plus
        ground_margin less the height of the sample or of the lowest corner of the collider's bounding boxes
        (``mujoco.MjModel.geom_aabb``), in d'."""
        m, d, margin, fs = self.model, self.data, self.cfg.ground_margin, self.floor_samples
        xpos, xmat, reach = d.xpos + shift, d.xmat.reshape(-1, 3, 3), margin + GROUND_NEAR
        gp = fs.heights(xpos, xmat, reach)
        near = np.flatnonzero(gp.d < reach)
        x0 = d.geom_xpos[self.robot_geoms].copy()
        d.geom_xpos[self.robot_geoms] += shift
        rec = self.hull.query(m, d, reach)
        hull = np.flatnonzero(rec.dist < reach)
        h = np.concatenate([gp.d[near], rec.dist[hull]])
        clear = bool(h.min(initial=np.inf) >= margin - HARD_TOL)
        rows = np.zeros((0, 3)), np.zeros(0), np.zeros(0)
        if not clear or shift.any():
            g = np.vstack([gp.g[near], self.hull.gradients(m, d, self.shift_jac, rec, hull)[1]])
            Rz = d.geom_xmat.reshape(-1, 3, 3)[:, 2]
            low = d.geom_xpos[:, 2] + np.sum(Rz * m.geom_aabb[:, :3] - np.abs(Rz) * m.geom_aabb[:, 3:], axis=1)
            z = np.concatenate([kin.point_positions(xpos, xmat, fs.bid[gp.s[near]], fs.local[gp.s[near]])[0][:, 2],
                                [low[self.hull.geom_pairs[p][0]].min() for p in hull]])
            top = self.ground[np.concatenate([gp.p[near], self.hull_box[hull]]), 5]
            rows = g, margin - h + g @ shift, top + margin - z + shift[2]
        d.geom_xpos[self.robot_geoms] = x0
        return *rows, clear

    def ground_rows(self, fr: FrameLin, lx: np.ndarray, ux: np.ndarray) -> tuple[np.ndarray, np.ndarray, RowIds]:
        """Ground rows C dq >= l of the linearised frame ``fr`` over the step box [lx, ux] -> (C, l, ``RowIds`` with no
        collision pair): the pairs of a floor sample and a box within GROUND_NEAR of ground_margin that no other pair
        dominates (``FloorSamples.undominated``), then the hull pairs within GROUND_NEAR, each distance d linearised,
        d + g dq >= ground_margin. A trial that crosses a row the QP lacks gets it (``missed_pairs``)."""
        gp, margin = fr.gp, self.cfg.ground_margin
        near = np.flatnonzero(gp.d < margin + GROUND_NEAR)
        idx = self.floor_samples.undominated(fr.bj, gp, near, lx, ux)
        return (np.vstack([self.floor_samples.jacobians(fr.bj, gp, idx), fr.hull_g]),
                margin - np.concatenate([gp.d[idx], fr.hull_d[fr.hull_near]]),
                RowIds(gp.ids(idx), np.zeros(0, dtype=int), fr.hull_near, gp.s[near] * len(self.ground) + gp.p[near]))

    def hinge_box(self, qh: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(nv,) step bounds (lb, ub) of the joint ranges at hinge values ``qh``; infinite on the root."""
        lb, ub = np.full(self.nv, -np.inf), np.full(self.nv, np.inf)
        lb[self.hinge_dof], ub[self.hinge_dof] = self.hinge_lo - qh, self.hinge_hi - qh
        return lb, ub

    def limit_violation(self, qh: np.ndarray) -> np.ndarray:
        """Joint-range violation of hinge values ``qh`` (..., hinges)."""
        return np.maximum(np.maximum(self.hinge_lo - qh, qh - self.hinge_hi), 0.0)

    def tendon_violation(self, qh: np.ndarray) -> np.ndarray:
        """Fixed-tendon range violation (..., tendon rows) of hinge values ``qh`` (..., hinges)."""
        return np.maximum(self.ten_b - qh @ self.ten_Ah.T, 0.0)

    def tendon_rows(self, qh: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Hard rows (C, l), C dq >= l, of the fixed-tendon ranges at hinge values ``qh``: A dq >= b - A q for the
        tendon rows A q >= b. Tendon lengths are linear in the hinges, so the rows are exact."""
        return self.ten_A, self.ten_b - self.ten_Ah @ qh

    def clip_hinges(self, qh: np.ndarray) -> np.ndarray:
        """Hinge values ``qh`` clipped to the joint ranges. Where the clip leaves a fixed-tendon range, the nearest
        hinge values (least squares) inside the joint and tendon ranges, by one dense QP (``ocp.solve_frame_qp``).
        Raises RuntimeError when the QP fails or its result leaves a tendon range by more than HARD_TOL."""
        qc = np.clip(qh, self.hinge_lo, self.hinge_hi)
        if not self.tendon_violation(qc).any():
            return qc
        C, lo = self.tendon_rows(qc)
        nh = len(qc)
        st = ocp.Stage(H=np.eye(nh), g=qc - qh, lb=self.hinge_lo - qc, ub=self.hinge_hi - qc,
                       C_ground=np.zeros((0, nh)), l_ground=np.zeros(0), C_coll=np.zeros((0, nh)), l_coll=np.zeros(0),
                       w_coll=np.zeros(0), C_ten=C[:, self.hinge_dof], l_ten=lo)
        status, dx, _ = ocp.solve_frame_qp(st, CLIP_REACH)
        if status != 0 or self.tendon_violation(qc + dx).max() > HARD_TOL:
            raise RuntimeError(f"no hinge values inside the joint and tendon ranges (QP status {status})")
        return qc + dx

    def velocity_violation(self, dqh: np.ndarray) -> np.ndarray:
        """Velocity-limit violation of hinge steps ``dqh`` (..., hinges) between consecutive frames."""
        return np.maximum(np.abs(dqh) - self.vmax_frame, 0.0)

    def contact_huber(self, t: int, p_s: np.ndarray,
                      p_prev: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Contact rows of the interval t-1 -> t at the slot positions ``p_prev`` of frame t-1 and ``p_s`` of frame t
        -> (residuals, Huber values, gradients, curvatures): two per contact slot (``contacts.ContactRows``)."""
        r = self.contact.residual(t - 1, p_prev, p_s).ravel()
        return (r, *contacts.huber(r, self.con_w[t - 1], self.con_delta))

    def contact_jacobian(self, t: int, fr: FrameLin, later: bool) -> np.ndarray:
        """(rows, nv) rows of the slot point Jacobians of the linearised frame ``fr``, frame t-1 (``later`` False) or
        t (True), for the contact rows of the interval t-1 -> t: two per contact slot, along its row directions at
        that frame."""
        c = self.contact
        ks, dirs = c.slots[t - 1], (c.tangent_next[t - 1] if later else c.tangent[t - 1])
        return np.einsum("kij,kjv->kiv", dirs, kin.point_jacobians(fr.bj, self.slot_bid[ks], fr.r_s[ks])
                         ).reshape(-1, self.nv)

    def _pass(self, q: np.ndarray, with_jac: bool, delta: float,
              coll_cutoff: float) -> tuple[list[ocp.Stage] | None, np.ndarray, Terms]:
        """Cost terms of ``q`` and, with ``with_jac``, the linearised stages of the step QP. Collision queries stop at
        ``coll_cutoff``."""
        cfg, m, T = self.cfg, self.model, self.T
        terms = Terms(coll_min_dist=coll_cutoff, frame_coll=np.zeros(T))
        stages = [] if with_jac else None
        v = kin.differentiate(m, q[:-1], q[1:])
        c = np.zeros((T, m.nv))
        c[1:-1] = v[1:] - v[:-1]
        terms.smooth = 0.5 * float(np.sum(self.lam * c * c))
        g_rot = smooth_rotation_gradient(q[:, 3:7], c, self.lam) if with_jac else None
        qh = q[:, self.hinge_qpos]
        lim = self.limit_violation(qh)
        terms.limit_sum, terms.limit_max = float(lim.sum()), float(lim.max())
        ten = self.tendon_violation(qh)
        terms.tendon_sum, terms.tendon_max = float(ten.sum()), float(ten.max(initial=0.0))
        dqh = np.diff(qh, axis=0)
        vel = self.velocity_violation(dqh)
        terms.vel_sum, terms.vel_max = float(vel.sum()), float(vel.max(initial=0.0))
        if self.engine is not None:
            return self._engine_pass(q, with_jac, delta, coll_cutoff, terms, c, g_rot, qh, dqh)
        prev_p = prev_fr = None
        margin_near = self.margin + COLL_NEAR   # pairs within this of the linearisation point get a row
        for t in range(T):
            fr = self.frame(t, q[t], with_jac, coll_cutoff=coll_cutoff)
            p_s, gp, dist = fr.p_s, fr.gp, fr.dist
            terms.point += fr.point
            terms.normal += fr.normal
            terms.mesh += fr.mesh
            terms.gap += fr.gap
            # ground contact rows between t-1 and t: p(t) - p(t-1) = d
            n_con = len(self.con_w[t - 1]) if t > 0 else 0
            if n_con:
                r_con, hv, hg, hc = self.contact_huber(t, p_s, prev_p)
                terms.contact_sum += float(np.abs(r_con).sum())
                terms.contact_max = max(terms.contact_max, float(np.abs(r_con[self.con_full[t - 1]]).max(initial=0.0)))
                terms.contact_cost += float(hv.sum())
            prev_p = p_s
            fv = np.maximum(cfg.ground_margin - np.concatenate([gp.h, fr.hull_d]), 0.0)
            terms.ground_sum += float(fv.sum())
            terms.ground_max = max(terms.ground_max, float(fv.max(initial=0.0)))
            cv = np.maximum(self.margin - dist, 0.0)
            cs = float(cv.sum())
            terms.coll_sum += cs
            terms.coll_max = max(terms.coll_max, float(cv.max()))
            terms.coll_min_dist = min(terms.coll_min_dist, float(dist.min()))
            terms.frame_coll[t] = cs
            if not with_jac:
                continue
            # ---- linearisation
            if n_con:
                st_prev = stages[t - 1]
                # Gauss-Newton model of the Huber cost of r(dq) = r_con - (C dq_t + D dq_{t+1})
                st_prev.con_C = -self.contact_jacobian(t, prev_fr, False)
                st_prev.con_D = self.contact_jacobian(t, fr, True)
                st_prev.con_grad, st_prev.con_curv = hg, hc
            prev_fr = fr
            lb, ub = self.hinge_box(qh[t])
            C_ground, l_ground, rows = self.ground_rows(fr, *ocp.box(lb, ub, delta))
            terms.n_ground_rows += len(l_ground)
            active = dist < margin_near
            C_coll, l_coll = fr.grad[active], self.margin[active] - dist[active]
            terms.n_coll_rows += int(active.sum())
            vel_lo, vel_hi = (-self.vmax_frame - dqh[t], self.vmax_frame - dqh[t]) if t < T - 1 else (None, None)
            C_ten, l_ten = self.tendon_rows(qh[t])
            fr.g[ROOT_ROT] += g_rot[t]
            stages.append(ocp.Stage(H=fr.H, g=fr.g, lb=lb, ub=ub, C_ground=C_ground, l_ground=l_ground,
                                    C_coll=C_coll, l_coll=l_coll, w_coll=np.full(len(l_coll), cfg.w_coll),
                                    vel_lo=vel_lo, vel_hi=vel_hi, C_ten=C_ten, l_ten=l_ten))
            self.row_ids[t] = rows._replace(pair=np.flatnonzero(active))
        return stages, c, terms

    def _engine_pass(self, q, with_jac, delta, coll_cutoff, terms, c, g_rot, qh, dqh):
        """``_pass`` from the frames on (``_fast.Engine.pass_``, every core)."""
        T, nv = self.T, self.nv
        lb, ub = np.full((T, nv), -np.inf), np.full((T, nv), np.inf)
        lb[:, self.hinge_dof], ub[:, self.hinge_dof] = self.hinge_lo - qh, self.hinge_hi - qh
        o = self.engine.pass_(np.ascontiguousarray(q, dtype=np.float64), with_jac, float(delta), float(coll_cutoff),
                              lb, ub)
        terms.point, terms.normal = float(o["point"].sum()), float(o["normal"].sum())
        terms.mesh, terms.gap = float(o["mesh"].sum()), float(o["gap"].sum())
        terms.ground_sum, terms.ground_max = float(o["ground_sum"].sum()), float(o["ground_max"].max())
        terms.coll_sum, terms.coll_max = float(o["coll_sum"].sum()), float(o["coll_max"].max())
        terms.coll_min_dist, terms.frame_coll = min(coll_cutoff, float(o["coll_min"].min())), o["coll_sum"]
        terms.contact_sum, terms.contact_cost = float(o["contact_sum"].sum()), float(o["contact_cost"].sum())
        terms.contact_max = float(o["contact_max"].max(initial=0.0))
        if not with_jac:
            return None, c, terms
        H, g = o["H"].reshape(T, nv, nv), o["g"]
        g[:, ROOT_ROT] += g_rot
        go, co, no = o["ground_off"], o["coll_off"], o["con_off"]
        so, ho, vo = o["sample_off"], o["hull_off"], o["covered_off"]
        ten_l = self.ten_b - qh @ self.ten_Ah.T
        stages = []
        for t in range(T):
            con = (None,) * 4 if t == T - 1 or no[t + 1] == no[t] else tuple(
                o[k][no[t]:no[t + 1]] for k in ("con_C", "con_D", "con_grad", "con_curv"))
            vel = (None, None) if t == T - 1 else (-self.vmax_frame - dqh[t], self.vmax_frame - dqh[t])
            stages.append(ocp.Stage(
                H=H[t], g=g[t], lb=lb[t], ub=ub[t], C_ground=o["C_ground"][go[t]:go[t + 1]],
                l_ground=o["l_ground"][go[t]:go[t + 1]], C_coll=o["C_coll"][co[t]:co[t + 1]],
                l_coll=o["l_coll"][co[t]:co[t + 1]], w_coll=np.full(co[t + 1] - co[t], self.cfg.w_coll),
                vel_lo=vel[0], vel_hi=vel[1], con_C=con[0], con_D=con[1], con_grad=con[2], con_curv=con[3],
                C_ten=self.ten_A, l_ten=ten_l[t]))
            self.row_ids[t] = RowIds(o["sample"][so[t]:so[t + 1]], o["pair"][co[t]:co[t + 1]],
                                     o["hull"][ho[t]:ho[t + 1]], o["covered"][vo[t]:vo[t + 1]])
        terms.n_ground_rows, terms.n_coll_rows = int(go[-1]), int(co[-1])
        return stages, c, terms

    def evaluate(self, q: np.ndarray, coll_cutoff: float = collision.DISTMAX) -> Terms:
        """Cost terms and violations of ``q``; a ``coll_cutoff`` of at least coll_margin gives the exact merit."""
        return self._pass(q, False, 0.0, coll_cutoff)[2]

    def assemble(self, q: np.ndarray, delta: float) -> tuple[list[ocp.Stage], np.ndarray, Terms]:
        """Linearised stages at ``q`` -> (stages, second differences c (T, nv), Terms). Pairs beyond the linearisation
        band coll_margin + COLL_NEAR get no row."""
        return self._pass(q, True, delta, self.cfg.coll_margin + COLL_NEAR)

    # ------------------------------------------------------------------------------------------ SQP

    def step_qp(self, stages: list[ocp.Stage], c: np.ndarray, delta: float) -> ocp.OcpResult:
        """Solution of the step QP of ``stages`` with the second differences ``c`` at the trust region ``delta``."""
        prob = ocp.OcpProblem(stages=stages, c=c, lam=self.lam, hinge_dof=self.hinge_dof, delta=delta)
        return ocp.solve_step(prob)

    def _trial(self, q: np.ndarray, dq: np.ndarray, alpha: float) -> Trial:
        """Merit test of the step ``alpha dq`` from ``q``, restored clear of the ground. A trial with a frame of
        ``ground_misses`` gets no merit. Collision queries stop at coll_margin, which gives every pair's exact
        violation."""
        q_step = kin.integrate(self.model, q, dq, alpha)
        q_try = self.restore_ground(q_step)
        missed = self.ground_misses(q_step, q_try)
        if len(missed):
            return Trial(alpha * dq, q_step, q_try, missed, None, np.inf)
        terms_try = self.evaluate(q_try, coll_cutoff=self.cfg.coll_margin)
        return Trial(alpha * dq, q_step, q_try, missed, terms_try, terms_try.merit(self.cfg))

    def solve(self) -> tuple[np.ndarray, dict]:
        """Warm start (``warm.sequential_warm_start``, restored clear of the ground), then the SQP -> (q (T, nq), info).

        An iteration linearises every frame (``assemble``), solves one OCP QP over the trajectory (``step_qp``) and
        runs a backtracking line search on ``Terms.merit`` over LINE_SEARCH_ALPHAS, each trial restored to the ground
        (``restore_ground``). A trial that puts a ground pair under ground_margin before its root shift with no row in
        the QP (``ground_misses``) ends the line search, and the QP is solved again at the same trust region with the
        rows of those pairs (``add_ground_rows``), within the same iteration. A failed full step can get one
        second-order correction (``correction_stages``). A rejected step halves the trust region, and the QP is solved
        again with the collision rows of the shortest trial (``trial_rows``).

        The info ``reason`` names the stop. "stationary": the ``stationarity`` bound is under FTOL times the merit and
        the step is rejected, or untried after a step that lowered the merit by at most that fraction or a rejected
        step. "trust_region_collapsed": a rejection halves the trust region below DELTA_MIN. "max_iter": the
        budget. Every stop returns a trajectory that holds every hard constraint, the ground to within HARD_TOL."""
        cfg = self.cfg
        t_start = time.perf_counter()
        q_warm, warm_info = warm.sequential_warm_start(self)
        q = self.restore_ground(q_warm)
        warm_info["shift_max"] = float(np.linalg.norm(q[:, :3] - q_warm[:, :3], axis=1).max())
        delta = DELTA_MAX
        history = []
        t0 = time.perf_counter()
        stages, c, terms_lin = self.assemble(q, delta)
        t_asm = time.perf_counter() - t0
        terms0 = terms = terms_lin
        reason = "max_iter"
        it = 0
        rel = np.inf   # relative merit decrease of the step that reached q (none at the warm start)

        def raised(trial: Terms) -> np.ndarray:
            # frames whose collision violation the trial raised over the current iterate's ``terms``
            return np.flatnonzero(trial.frame_coll > terms.frame_coll + RAISE_TOL)

        while it < cfg.max_iter:
            it += 1
            step = self.step_qp(stages, c, delta)
            merit = terms_lin.merit(cfg)
            crit = stationarity(step, delta)
            stationary = crit <= FTOL * abs(merit)
            done = stationary and rel <= FTOL   # the model is stationary and the merit stopped falling: no trial
            accepted = None
            t_ls = time.perf_counter()
            n_trials = n_trial_rows = 0
            soc, soc_iters = "", 0   # second-order correction: "" not tried, "R" rejected, "A" accepted
            tr = None                # the last trial of the step
            shift = 0.0              # length of the largest root shift of the last trial
            # a failed QP is a rejected step
            for alpha in (LINE_SEARCH_ALPHAS if step.status == 0 and not done else ()):
                tr = self._trial(q, step.dq, alpha)
                n_trials += 1
                shift = tr.shift
                if len(tr.missed):   # the step crossed a ground row its QP lacked: no shorter trial of it
                    break
                if tr.merit < merit:
                    accepted = (alpha, tr)
                    break
                if alpha < 1.0:
                    continue
                # failed full step: one correction when it lowers the merit without the collision term and raised a
                # frame's collision violation
                if tr.terms.f + tr.terms.contact_cost >= terms.f + terms.contact_cost:
                    continue
                frames = raised(tr.terms)
                if not len(frames):
                    continue
                soc_stages = self.correction_stages(stages, tr.q_step, tr.step, frames)
                corr = self.step_qp(soc_stages, c, delta)
                soc, soc_iters = "R", corr.iters
                if corr.status != 0:
                    continue
                tr_soc = self._trial(q, corr.dq, 1.0)
                n_trials += 1
                if tr_soc.merit < merit:
                    accepted = (1.0, tr_soc)
                    soc, shift = "A", tr_soc.shift
                    break
            missed = tr is not None and len(tr.missed) > 0
            if accepted is None and tr is not None:
                # the ground rows the QP lacked, linearised at q; the collision rows of the shortest trial in the frames
                # whose collision violation it raised
                for t, (sample, hull) in tr.missed.items():
                    self.row_ids[t] = self.add_ground_rows(stages[t], self.row_ids[t], q[t], sample, hull)
                    n_trial_rows += len(sample) + len(hull)
                for t in (raised(tr.terms) if tr.terms is not None else ()):
                    _, _, C_c, l_c, pairs = self.trial_rows(t, tr.q_step[t], tr.step[t])
                    n_trial_rows += ocp.append_coll_rows(stages[t], C_c, l_c, cfg.w_coll)
                    self.row_ids[t] = self.row_ids[t]._replace(pair=np.concatenate([self.row_ids[t].pair, pairs]))
            t_ls = time.perf_counter() - t_ls
            rec = dict(iter=it, delta=delta, qp_status=step.status, qp_iters=step.iters, t_assembly=round(t_asm, 3),
                       t_qp=round(step.time_s, 3), t_linesearch=round(t_ls, 3), n_trials=n_trials,
                       n_trial_rows=n_trial_rows, ground_miss=len(tr.missed) if tr is not None else 0,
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
                if missed:   # the QP is solved again with the new rows, within the same iteration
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
            stages = soc_stages = None   # freed before the new stages exist
            stages, c, terms_lin = self.assemble(q, delta)
            t_asm = time.perf_counter() - t0
        final = self.evaluate(q)   # every collision pair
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
            qp_iters_total=int(sum(h["qp_iters"] + h["soc_qp_iters"] for h in history)),
            history=history, config=asdict(cfg),
        )
        return q, info


def smooth_rotation_gradient(quat: np.ndarray, c: np.ndarray, lam: np.ndarray) -> np.ndarray:
    """(T, 3) exact gradient of the smoothness 0.5 sum_t lam c_t^2 on the root rotation dofs less its model in the step
    QP, from the root quaternions ``quat`` (T, 4) and second differences ``c`` (T, nv, zero at both ends).

    The step QP models c_t = v_t - v_{t-1} as linear in the steps, with Jacobians I, -2I, I (``ocp``). That is exact
    where v_t = q_{t+1} - q_t: on the hinges and the root translation. On the root rotation v_t is the log map of
    R_t^T R_{t+1} (mju_subQuat, ``kin.differentiate``), and the steps R_t Exp(dq_t) move it by A_t dq_{t+1} + B_t dq_t
    to first order, with A_t and B_t its Jacobians (mjd_subQuat). With e_t = lam (c_t - c_{t+1}), the derivative of
    the term in v_t, the gradient at frame s is A_{s-1}^T e_{s-1} + B_s^T e_s, and its model is e_{s-1} - e_s. The
    stage gradients hold the difference; the Hessian keeps the identity blocks (docs/formulation.md, Solver)."""
    e = lam[ROOT_ROT] * (c[:-1, ROOT_ROT] - c[1:, ROOT_ROT])
    A, B = np.zeros((len(e), 9)), np.zeros((len(e), 9))
    for t in range(len(e)):
        mujoco.mjd_subQuat(quat[t + 1], quat[t], A[t], B[t])
    g = np.zeros((len(c), 3))
    g[1:] += np.einsum("tji,tj->ti", A.reshape(-1, 3, 3) - np.eye(3), e)
    g[:-1] += np.einsum("tji,tj->ti", B.reshape(-1, 3, 3) + np.eye(3), e)
    return g


def least_translation(G: np.ndarray, b: np.ndarray, lift: np.ndarray) -> np.ndarray:
    """Least-norm translation d (3,) with G d >= b (``_core.least_norm``, a dual active-set QP). Rows that no d holds
    together (a collider between two opposite block sides, a sample inside two overlapping boxes) give way one by one,
    the one of least ``lift`` first, to their lift rows d_z >= lift, in place: every box has a top (``ground.check``),
    so a lift over the tops clears the ground."""
    while True:
        d, conflict = _core.least_norm(G, b)
        if not len(conflict):
            return d
        i = conflict[np.argmin(lift[conflict])]
        G[i], b[i], lift[i] = (0.0, 0.0, 1.0), lift[i], np.inf


def stationarity(step: ocp.OcpResult, delta: float) -> float:
    """Upper bound of the decrease the step QP predicts at trust region DELTA_MAX, from its solution ``step`` at trust
    region ``delta``; inf when the solve failed.

    The step QP is convex; its objective is the local model of the merit over the linearised hard rows
    (``ocp.model_decrease``). Its predicted decrease ``pred`` = m(0) - m(dq) is a first-order criticality measure: for
    any trust region it is zero exactly at a stationary point. The least value of a convex QP is convex in the trust
    region, so ``pred`` is concave in it, zero at zero, with slope the sum of the multipliers of the trust-region sides
    of the box (``ocp.OcpResult.slope``). The decrease at DELTA_MAX is therefore at most
    min(pred + (DELTA_MAX - delta) slope, pred DELTA_MAX / delta)."""
    if step.status != 0:
        return np.inf
    return min(step.pred + (DELTA_MAX - delta) * step.slope, step.pred * DELTA_MAX / delta)


def solve(problem: Problem, cfg: SqpConfig | None = None) -> tuple[np.ndarray, dict]:
    """Whole-trajectory SQP of one problem -> (q (T, nq) float64, info dict)."""
    return Solver(problem, cfg or SqpConfig()).solve()
