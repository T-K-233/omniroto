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
smoothness, also on the root rotation; the merit of the line search is the cost above. The numerics run in the C++
engine (``roto._core.Engine``, cpp/engine.cpp), which copies the arrays of the solver when the solver is built: a later
change of an array of the ``Solver`` does not reach it.
"""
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

W_DAMP = 1e-3             # step damping 0.5 W_DAMP |dq_t|^2 of every stage of a step QP (docs/formulation.md, Solver)
GROUND_NEAR = 0.03        # m, ground pairs within this of ground_margin can get a row; ground queries measure up to it
COLL_NEAR = 0.05          # m, collision pairs within this of coll_margin at the linearisation point get a row
CLIP_REACH = 10.0         # rad, largest hinge move of ``Solver.clip_hinges`` (a box on unlimited hinges)
RESTORE_ROUNDS = 20       # linearisations of one descent of ``Solver.restore_ground``, of which a frame runs up to two
SHIFT_TOL = 1e-9          # m, ``Solver.restore_ground`` stops at a root shift that a linearisation shortens by less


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
    gp: "GroundPairs"                 # ground distances of the floor samples
    point: float                      # 0.5 sum of weighted squared point errors
    normal: float                     # 0.5 sum of weighted squared normal errors
    mesh: float = 0.0                 # w_mesh x Laplacian deformation energy of the frame
    gap: float = 0.0                  # Huber cost of the gap rows of the frame
    dist: np.ndarray | None = None    # (P,) collision pair distances
    grad: np.ndarray | None = None    # (P, nv) collision pair distance gradients
    hull_d: np.ndarray | None = None  # (H,) hull pair distances (``Solver.hull``), capped at the query cutoff
    hull_near: np.ndarray | None = None   # (n,) hull pairs within GROUND_NEAR of ground_margin, after a linearisation
    hull_g: np.ndarray | None = None  # (n, nv) their distance gradients
    bj: tuple | None = None           # body-origin Jacobians jacp, jacr (nbody, 3, nv) and orientations (nbody, 3, 3)
    H: np.ndarray | None = None       # (nv, nv) Gauss-Newton Hessian of tracking + W_DAMP I
    g: np.ndarray | None = None       # (nv,) gradient of tracking


class RowIds(NamedTuple):
    """Constraint behind every ground and collision row of an SQP stage, whose ground rows are the sample rows, then the
    hull rows (``Solver.stages``)."""

    sample: np.ndarray   # (nf, 2) floor sample and ground box of each sample row
    pair: np.ndarray     # (ni,) collision pair of each collision row
    hull: np.ndarray     # (nh,) hull pair of each hull row
    covered: np.ndarray  # keys sample * boxes + box, ascending, of the (sample, box) pairs the stage holds a row for or
                         # implies one for over its step box (a row that another row of its body dominates there)


class Trial(NamedTuple):
    """One trial of the line search (``Solver._trial``)."""

    step: np.ndarray       # (T, nv) the step alpha dq from the iterate
    q_step: np.ndarray     # (T, nq) the iterate (+) step
    q: np.ndarray          # (T, nq) q_step with every root shifted clear of the ground (``Solver.restore_ground``)
    missed: int            # frames with a ground pair that the step put under ground_margin without a row in the QP
    terms: Terms | None    # of q; None when a frame missed a row
    merit: float           # of q; inf when a frame missed a row

    @property
    def shift(self) -> float:
        """Length of the largest root shift."""
        return float(np.linalg.norm(self.q[:, :3] - self.q_step[:, :3], axis=1).max())


class GroundPairs(NamedTuple):
    """Ground distances of the floor samples in one pose: per sample ``h`` (N,), and the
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
    ``bid`` (N,) the body and ``local`` (N, 3) the point in the body frame. The engine measures them (cpp/engine.cpp,
    ``ground_query``): a body whose origin is more than its sample radius plus the reach from the ground gives its
    samples that lower bound."""

    def __init__(self, model: mujoco.MjModel, body_names, local_pos: np.ndarray, ground: np.ndarray):
        self.bid = np.array([model.body(n).id for n in body_names], dtype=int)
        self.local = local_pos
        self.ground = ground
        self._bodies = np.unique(self.bid)
        self._radius = np.array([np.linalg.norm(self.local[self.bid == b], axis=1).max() for b in self._bodies])
        self._body_pos = np.searchsorted(self._bodies, self.bid)   # sample -> its body in _bodies

    def __len__(self) -> int:
        return len(self.bid)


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
        # ---- smoothness weights lam over every dof, at the rate of the clip
        self.lam = np.concatenate([np.full(3, cfg.w_root_acc), np.full(3, cfg.w_root_rot),
                                   np.full(m.nv - 6, cfg.w_acc)]) * k ** 4
        # ---- iteration state
        self.row_ids = [None] * self.T  # RowIds of the stages of the last assembly, with the rows added since
        self.engine = _core.Engine(self.engine_settings())

    def engine_settings(self) -> dict:
        """The fields of ``_core.Engine``: the constant arrays of the frame evaluation, float64 or int64."""
        fs, c, T, K = self.floor_samples, self.contact, self.T, len(self.slot_bid)

        def f(x, *shape):
            return np.ascontiguousarray(np.asarray(x, dtype=np.float64).reshape(shape or np.shape(x)))

        def i(x):
            return np.ascontiguousarray(x, dtype=np.int64)

        gap = []
        for rows in self.gap or ():   # per frame: entry objects, slot offsets, slots and per slot w, target, coef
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

    # ------------------------------------------------------------------------------------- evaluation

    def frame(self, t: int, qt: np.ndarray, with_jac: bool, coll_cutoff: float = collision.DISTMAX) -> FrameLin:
        """Tracking, ground distances of the floor samples and collision pair distances of pose ``qt`` at frame ``t``;
        collision queries stop at ``coll_cutoff``.

        With ``with_jac``: the body and slot point Jacobians, the collision gradients, and the Gauss-Newton Hessian and
        gradient of tracking plus the step damping ``0.5 W_DAMP |dq|^2`` (Hessian W_DAMP I, no gradient).
        """
        p_s, r_s, n_s, h, gs, gp, gd, gg, point, normal, mesh_e, gap_e, hull_d, dist, *lin = self.engine.frame(
            t, np.ascontiguousarray(qt, dtype=np.float64), with_jac, float(coll_cutoff))
        fr = FrameLin(p_s=p_s, r_s=r_s, n_s=n_s, gp=GroundPairs(h, gs, gp, gd, gg), point=point, normal=normal,
                      mesh=mesh_e, gap=gap_e, hull_d=hull_d, dist=dist)
        if with_jac:
            fr.hull_near, fr.hull_g, fr.grad, jacp, jacr, xmat, fr.H, fr.g = lin
            fr.bj = (jacp, jacr, xmat)
        return fr

    def restore_ground(self, q: np.ndarray) -> np.ndarray:
        """Poses ``q`` (F, nq) with each root moved by a translation d that puts every floor sample and every collider
        at least ground_margin from every ground box, the shorter of two local least-norm descents; a feasible pose,
        none of them more than HARD_TOL closer, keeps its root. The distance of a sample or a collider to a box is the
        signed distance of a point, or of a convex set, to a convex set, a convex function of d, so the row
        h + g (d' - d) >= ground_margin of a pair linearised at d holds only where the pair clears. The clearing set is
        not convex, so the descent starts twice, from the rows of the pairs near the ground at d = 0
        and from their lift rows (the box tops), and the shorter shift is kept (the first on a tie; one start when the
        two row sets are equal, as on the floor plane). A distance changes by at most the length of a translation and
        its gradient is a unit vector, so the row of one pair gives the least move that clears it: on the floor plane
        the shift is the lift ground_margin - min_i z_i of a pose whose lowest sample lies more than HARD_TOL under
        ground_margin. The SQP restores every trial and its warm start this way, so every iterate holds every hard
        constraint (a feasible-path SQP; S. J. Wright and M. J. Tenny, SIAM J. Optim. 14(4), 2004): the other hard
        constraints are linear in the hinges and free of the root position."""
        return self.engine.restore(np.ascontiguousarray(q, dtype=np.float64))

    def clip_hinges(self, qh: np.ndarray) -> np.ndarray:
        """Hinge values ``qh`` clipped to the joint ranges. Where the clip leaves a fixed-tendon range, the nearest
        hinge values (least squares) inside the joint and tendon ranges, by one dense QP. Raises RuntimeError when the
        QP fails or its result leaves a tendon range by more than HARD_TOL."""
        return self.engine.clip(np.ascontiguousarray(qh, dtype=np.float64))

    def linearise(self, q: np.ndarray, delta: float) -> Terms:
        """Cost terms of ``q``; the engine keeps the linearised stages of the step QP at the trust region ``delta``
        (``step``, ``stages``). Pairs beyond the linearisation band coll_margin + COLL_NEAR get no row."""
        return Terms(**self.engine.assemble(np.ascontiguousarray(q, dtype=np.float64), float(delta)))

    def evaluate(self, q: np.ndarray, coll_cutoff: float = collision.DISTMAX) -> Terms:
        """Cost terms and violations of ``q``; a ``coll_cutoff`` of at least coll_margin gives the exact merit."""
        return Terms(**self.engine.evaluate(np.ascontiguousarray(q, dtype=np.float64), float(coll_cutoff)))

    def stages(self) -> list[ocp.Stage]:
        """The stages of the last ``linearise`` with the rows added since, as ``ocp.Stage``; ``row_ids`` gets their
        ``RowIds``."""
        out = []
        for t, d in enumerate(self.engine.stages()):
            self.row_ids[t] = RowIds(*(d.pop(k) for k in ("sample", "pair", "hull", "covered")))
            out.append(ocp.Stage(**d))
        return out

    def assemble(self, q: np.ndarray, delta: float) -> tuple[list[ocp.Stage], np.ndarray, Terms]:
        """``linearise`` -> (``stages``, second differences c (T, nv), Terms)."""
        terms = self.linearise(q, delta)
        return self.stages(), self.engine.second_differences(), terms

    # ------------------------------------------------------------------------------------------ SQP

    def step_qp(self, stages: list[ocp.Stage], c: np.ndarray, delta: float) -> ocp.OcpResult:
        """Solution of the step QP of ``stages`` with the second differences ``c`` at the trust region ``delta``."""
        return ocp.solve_step(ocp.OcpProblem(stages=stages, c=c, lam=self.lam, hinge_dof=self.hinge_dof, delta=delta))

    def step(self, delta: float, soc: bool = False) -> ocp.OcpResult:
        """Solution of the step QP of the engine's stages at the trust region ``delta``; ``soc``: of the stages of its
        second-order correction (``Engine.correct``)."""
        t0 = time.perf_counter()
        dq, status, iters, pred, slope, note = self.engine.step_qp(float(delta), soc)
        return ocp.OcpResult(dq=dq, status=status, iters=iters, time_s=time.perf_counter() - t0, note=note, pred=pred,
                             slope=slope)

    def _trial(self, q: np.ndarray, dq: np.ndarray, alpha: float) -> Trial:
        """Merit test of the step ``alpha dq`` from ``q``, restored clear of the ground. A trial with a frame that
        puts a ground pair under ground_margin before its root shift with no row in the QP gets no merit. Collision
        queries stop at coll_margin, which gives every pair's exact violation."""
        q_step, q_try, missed, terms = self.engine.trial(q, dq, float(alpha))
        terms = None if terms is None else Terms(**terms)
        return Trial(alpha * dq, q_step, q_try, missed, terms, np.inf if terms is None else terms.merit(self.cfg))

    def solve(self) -> tuple[np.ndarray, dict]:
        """Warm start (``warm.sequential_warm_start``, restored clear of the ground), then the SQP -> (q (T, nq), info).

        An iteration linearises every frame (``assemble``), solves one OCP QP over the trajectory (``step_qp``) and
        runs a backtracking line search on ``Terms.merit`` over LINE_SEARCH_ALPHAS, each trial restored to the ground
        (``restore_ground``). A trial that puts a ground pair under ground_margin before its root shift with no row in
        the QP ends the line search, and the QP is solved again at the same trust region with the rows of those pairs
        (``Engine.add_missed``), within the same iteration. A failed full step can get one second-order correction
        (``Engine.correct``). A rejected step halves the trust region, and the QP is solved again with the collision
        rows of the shortest trial (``Engine.add_trial_rows``).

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
        terms_lin = self.linearise(q, delta)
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
            self.engine.set_threads(threads())   # a driver may have raised them (``roto.threads``)
            step = self.step(delta)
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
                if tr.missed:   # the step crossed a ground row its QP lacked: no shorter trial of it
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
                # the ground rows the QP lacked, linearised at q; the collision rows of the shortest trial in the frames
                # whose collision violation it raised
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
            terms_lin = self.linearise(q, delta)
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
            seconds=[round(x, 3) for x in self.engine.seconds()],
            qp_iters_total=int(sum(h["qp_iters"] + h["soc_qp_iters"] for h in history)),
            history=history, config=asdict(cfg),
        )
        return q, info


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
