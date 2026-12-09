"""Quality measures of a solved clip: the ``qa`` record of the summary line and of the output info (``clip_qa``).

pen_max_mm, selfcol_frac, selfcol_max_mm, slip_cms, jerk_p99, root_acc_p99 and limit_viol_max_deg are roto's own
measures (docs/output.md). A metric without samples records NaN (``_or_nan``).
"""
import mujoco
import numpy as np
from scipy.spatial import ConvexHull, QhullError

from ..collision import tree_pairs
from ..ground import FLOOR, distance, normal
from ..kin import hinges, joint_limits, per_model, point_positions, tendon_rows, velocity_limits, visual_meshes
from .config import SqpConfig
from .contacts import COUNT_FADE, ContactRows, contact_rows, fade
from .problem import Source

SELFCOL_DEPTH = 0.005   # m, a self-collision penetration deeper than this counts in selfcol_frac
STANCE_TOE = 0.015      # m, a source foot in stance has its toe joint within this of its clip minimum
STANCE_HEEL = 0.03      # m, and its heel joint within this of its clip minimum
SOLE_PCT = 15.0         # %, share of a foot mesh's vertices, lowest in qpos0, that form its sole
VEL_CAP_TOL = 1e-3      # a hinge step of at least (1 - VEL_CAP_TOL) * velocity limit / fps is a cap hit
GROUND_BAND = 0.005     # m, a robot hull point at most this from the ground rests on it
BALL_SLACK = 1e-9       # m, slack of the ball bounds that select the geoms a frame measures (their rounding)
FLAG_GROUND_MM = 0.1    # mm, a ground_mm above this raises the ground flag: a tenth of the default ground_margin
FLAG_PEN_MM = 1.0       # mm, a pen_max_mm above this raises the ground flag
FLAG_COLL_MM = 1.0      # mm, a collision_mm above this raises the collision flag: a tenth of the default coll_margin


@per_model
def hull_points(model: mujoco.MjModel) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(geom id (P,), body id (P,), point in the geom frame (P, 3)) of the convex-hull vertices of every visual
    mesh; every vertex of a mesh without volume (flat or straight)."""
    geoms, pts = [], []
    for g, v in visual_meshes(model):
        try:
            v = v[ConvexHull(v).vertices]
        except QhullError:   # the vertices span no volume
            pass
        geoms.append(np.full(len(v), g))
        pts.append(v)
    geom = np.concatenate(geoms)
    return geom, model.geom_bodyid[geom], np.concatenate(pts)


def _robot_tracks(model: mujoco.MjModel, qpos: np.ndarray, foot_bodies: np.ndarray, slot_bid: np.ndarray,
                  slot_local: np.ndarray, ground: np.ndarray):
    """Per frame: the least visual-point height (T,) (distance to the boxes ``ground``), the sole centroid of each of
    ``foot_bodies`` (T, F, 3), the deepest self-collision penetration (T,), the slot world positions (T, K, 3), and
    the hull points that rest on the ground, at most GROUND_BAND from it: (indices, world positions, ground normals);
    then the body of every hull point (P,)."""
    data = mujoco.MjData(model)
    mujoco.mj_kinematics(model, data)   # qpos0, for the sole selection
    meshes = visual_meshes(model)
    p_geom, p_body, p_local = hull_points(model)
    soles = []
    for body in foot_bodies:
        best = None
        for g, v in meshes:
            if model.geom_bodyid[g] == model.body(body).id:
                z = v @ data.geom_xmat[g].reshape(3, 3)[2] + data.geom_xpos[g][2]
                sel = v[z <= np.percentile(z, SOLE_PCT)]
                if best is None or len(sel) > len(best[1]):
                    best = (g, sel)
        if best is None:
            raise ValueError(f"foot body {body} has no visual mesh")
        soles.append(best)
    # the ball of the hull points of each geom: a frame measures only the geoms that can hold its lowest point or a
    # resting one (the ground distance changes by at most the distance between two points)
    geoms, first, count = np.unique(p_geom, return_index=True, return_counts=True)
    centre = np.array([p_local[i:i + n].mean(axis=0) for i, n in zip(first, count)])
    radius = np.array([np.linalg.norm(p_local[i:i + n] - c, axis=1).max() for i, n, c in zip(first, count, centre)])
    counted = np.zeros((model.nbody, model.nbody), dtype=bool)
    a, b = tree_pairs(model).T
    counted[a, b] = counted[b, a] = True
    T = len(qpos)
    low, foot_cen, depth = np.empty(T), np.empty((T, len(soles), 3)), np.zeros(T)
    slot_pos, near = np.empty((T, len(slot_bid), 3)), []
    for t in range(T):
        data.qpos[:] = qpos[t]
        mujoco.mj_kinematics(model, data)
        mujoco.mj_collision(model, data)
        gx, gm = data.geom_xpos, data.geom_xmat
        gm3 = gm.reshape(-1, 3, 3)
        dc = distance(ground, point_positions(gx, gm3, geoms, centre)[0])
        sel = np.flatnonzero(np.repeat(dc - radius <= max(GROUND_BAND, (dc + radius).min()) + BALL_SLACK, count))
        p = point_positions(gx, gm3, p_geom[sel], p_local[sel])[0]
        h = distance(ground, p)
        low[t] = h.min()
        keep = np.flatnonzero(h <= GROUND_BAND)
        near.append((sel[keep], p[keep], normal(ground, p[keep])))
        for f, (g, v) in enumerate(soles):
            foot_cen[t, f] = (v @ gm[g].reshape(3, 3).T + gx[g]).mean(axis=0)
        slot_pos[t] = point_positions(data.xpos, data.xmat.reshape(-1, 3, 3), slot_bid, slot_local)[0]
        for i in range(data.ncon):
            c = data.contact[i]
            if c.dist < 0.0 and counted[model.geom_bodyid[c.geom1], model.geom_bodyid[c.geom2]]:
                depth[t] = max(depth[t], -float(c.dist))
    return low, foot_cen, depth, slot_pos, near, p_body


def _or_nan(stat, x, *args) -> float:
    """``stat(x, *args)`` as a float; NaN for an empty ``x`` (no source stance step, a clip under 4 frames for jerk or
    3 for root acceleration, a model without hinges, a contact metric without contact steps)."""
    return float(stat(x, *args)) if np.size(x) else float("nan")


def contact_disagreement(robot_slots: np.ndarray, rows: ContactRows, fps: float) -> dict:
    """contact_disagree_cms_med, contact_disagree_cms_p95 and contact_steps of the (T, K, 3) robot slot positions on
    the contact rows ``rows`` of the solve: fidelity to the source contacts.

    A slot-step counts when the fade of its rows is at least COUNT_FADE. Its error is the norm of its two row residuals
    (``ContactRows.residual``) times fps, cm/s; the record holds the median, p95 and count. Rolling, pivoting and
    sliding of the source cost nothing when the robot slot moves with it; on a body that the speed gate holds planted,
    the error is the speed of the robot slot along the ground."""
    err = np.concatenate([np.zeros(0)] + [
        np.linalg.norm(rows.residual(t, robot_slots[t], robot_slots[t + 1])[f >= COUNT_FADE], axis=1)
        for t, f in enumerate(rows.fade)]) * fps * 100
    return dict(contact_disagree_cms_med=_or_nan(np.median, err),
                contact_disagree_cms_p95=_or_nan(np.percentile, err, 95), contact_steps=int(err.size))


def _slip(prev: tuple, cur: tuple, point_body: np.ndarray, fps: float) -> list[float]:
    """Slip speeds (cm/s) of one step t -> t+1, one per body with points in contact at t and t+1: the median over those
    points of their displacement along the surface (normal part at t removed) times fps. ``prev`` and ``cur`` hold
    (sorted point indices, positions, surface normals) of the contact points at t and t+1, ``point_body`` the body of
    every point. Material points of a rolling contact barely move; those of a sliding one move."""
    common, ja, jb = np.intersect1d(prev[0], cur[0], assume_unique=True, return_indices=True)
    dv, nv = cur[1][jb] - prev[1][ja], prev[2][ja]
    v = np.linalg.norm(dv - (dv * nv).sum(axis=1, keepdims=True) * nv, axis=1) * fps * 100
    body = point_body[common]
    return [float(np.median(v[body == k])) for k in np.unique(body)]


def trajectory_metrics(model: mujoco.MjModel, qpos: np.ndarray, fps: float, toe: np.ndarray, heel: np.ndarray,
                       slots: dict, targets: np.ndarray, ground: np.ndarray = FLOOR,
                       cfg: SqpConfig = SqpConfig()) -> dict:
    """Trajectory and contact metrics of the (T, nq) ``qpos`` at ``fps`` on the ground boxes ``ground``
    (``roto.ground``). The source stance comes from the (T, 2, 3) toe and heel joint positions (left, right; z up;
    (T, 0, 3): no stance), the robot soles from the ``slots`` foot_body_names, and the robot slots (``slots``
    body_names, local_pos) are compared with the contact rows (``contacts.contact_rows`` under the contact settings of
    ``cfg``) of the (T, K, 3) source points ``targets`` in the frame of ``ground``. Heights are distances to ``ground``.

    - pen_max_mm: depth inside the ground of the deepest visual-mesh vertex (``hull_points``), max over frames; on the
      floor plane, the depth below z = 0 of the lowest vertex.
    - selfcol_max_mm: deepest MuJoCo contact penetration between the collision geoms of a ``collision.tree_pairs``
      body pair, max over frames; selfcol_frac: fraction of frames where it exceeds SELFCOL_DEPTH.
    - slip_cms: horizontal speed of the robot sole centroid between consecutive source stance frames, mean per foot,
      mean over feet. A source foot is in stance when the height of its toe joint is within STANCE_TOE and that of its
      heel joint within STANCE_HEEL of their clip minima. The sole is the lowest SOLE_PCT % in qpos0 of the vertices
      of the foot's visual mesh with the most such vertices.
    - jerk_p99: p99 of the absolute third finite difference of the hinge angles, rad/s^3, pooled over joints.
    - root_acc_p99: p99 of the norm of the second finite difference of the root position, m/s^2.
    - limit_viol_max_deg: largest excursion of a hinge outside its MJCF range.
    - contact_disagree_cms_med, contact_disagree_cms_p95, contact_steps: ``contact_disagreement``.
    - hover_mm_med, hover_mm_p95, contact_slot_frames: height of the robot slot less that of its source slot (the gap
      the robot adds) at every slot-frame whose source slot has a fade of at least COUNT_FADE, mm: median, p95, count.
    - ground_slip_cms_mean, ground_slip_cms_p95, ground_contact_steps: the per-(body, step) slip speeds (``_slip``) of
      the hull points (``hull_points``) at most GROUND_BAND from the ground at t and t+1, cm/s: the speed along the
      ground of the robot surface where it rests on the ground; needs no source.
    """
    qpos = np.asarray(qpos, dtype=np.float64)
    slot_bid = np.array([model.body(str(n)).id for n in slots["body_names"]], dtype=int)
    low, foot_cen, depth, robot_slots, near, point_body = _robot_tracks(
        model, qpos, slots["foot_body_names"], slot_bid, np.asarray(slots["local_pos"], dtype=np.float64), ground)
    toe_h, heel_h = distance(ground, toe), distance(ground, heel)
    stance = (toe_h - toe_h.min(axis=0) < STANCE_TOE) & (heel_h - heel_h.min(axis=0) < STANCE_HEEL)
    rows = contact_rows(targets, ground, slot_bid, fps, cfg)
    in_contact = fade(rows.height, cfg.contact_full, cfg.contact_zero) >= COUNT_FADE
    hover = (distance(ground, robot_slots) - rows.height)[in_contact] * 1000
    means = []
    for f in range(stance.shape[1]):   # source feet, in the order of the robot feet
        both = stance[1:, f] & stance[:-1, f]
        step = np.linalg.norm(np.diff(foot_cen[:, f, :2], axis=0), axis=1)
        if both.any():
            means.append(step[both].mean() * fps)
    _, dofs, qadr = hinges(model)
    qj = qpos[:, qadr]
    jerk = np.abs(np.diff(np.diff(np.diff(qj, axis=0) * fps, axis=0) * fps, axis=0) * fps).ravel()
    root = qpos[:, :3]
    root_acc = np.linalg.norm((root[2:] - 2 * root[1:-1] + root[:-2]) * fps * fps, axis=1)
    lo, hi = (b[dofs] for b in joint_limits(model))
    viol = np.maximum(np.maximum(lo - qj, qj - hi), 0.0)
    ground_slip = [s for a, b in zip(near[:-1], near[1:]) for s in _slip(a, b, point_body, fps)]
    return dict(pen_max_mm=float(np.maximum(0.0, -low).max() * 1000),
                selfcol_frac=float((depth > SELFCOL_DEPTH).mean()),
                selfcol_max_mm=float(depth.max() * 1000), slip_cms=_or_nan(np.mean, means) * 100,
                jerk_p99=_or_nan(np.percentile, jerk, 99), root_acc_p99=_or_nan(np.percentile, root_acc, 99),
                limit_viol_max_deg=float(np.degrees(_or_nan(np.max, viol))),
                **contact_disagreement(robot_slots, rows, fps),
                hover_mm_med=_or_nan(np.median, hover), hover_mm_p95=_or_nan(np.percentile, hover, 95),
                contact_slot_frames=int(hover.size), ground_slip_cms_mean=_or_nan(np.mean, ground_slip),
                ground_slip_cms_p95=_or_nan(np.percentile, ground_slip, 95), ground_contact_steps=len(ground_slip))


def clip_qa(q: np.ndarray, info: dict, src: Source, model: mujoco.MjModel, slots: dict,
            ground: np.ndarray = FLOOR) -> dict:
    """QA record of a solution ``q`` with its ``info`` (the solver info with the reader fields), the source ``src``,
    the robot slot fields ``slots`` and the ground ``ground`` (``Problem.ground``): the measures below, the
    ``trajectory_metrics`` on that ground under the settings of the solve (info["config"]) and the ``flags``
    (``qa_flags``).

    - ground_mm, collision_mm: largest ground and collision violation; coll_min_dist_mm: closest pair distance.
    - vel_cap_hits: hinge steps of at least 1 - VEL_CAP_TOL times the MJCF velocity limit / fps; vel_cap_joints: the
      joints that hit it.
    - tendon_viol_max: largest excursion of a limited fixed tendon's length outside its MJCF range, in the tendon's
      length unit (``kin.tendon_rows``), max over frames; 0 without limited tendons.
    - source_floor: the floor estimate of the reader (info "source_floor", ``datasets.soma.estimate_floor``); None
      without one.
    """
    fps = info["fps"]
    joints, dofs, qadr = hinges(model)
    dq = np.abs(np.diff(q[:, qadr], axis=0))
    cap = dq >= (1.0 - VEL_CAP_TOL) * velocity_limits(model)[dofs] / fps
    names = [model.joint(int(j)).name for j in joints]
    L, t_lo, t_hi = tendon_rows(model)
    s = q[:, qadr] @ L[:, dofs].T
    t_viol = np.maximum(np.maximum(t_lo - s, s - t_hi), 0.0)
    mv = info["max_violations"]
    out = dict(ground_mm=1e3 * mv["ground"], collision_mm=1e3 * mv["collision"],
               coll_min_dist_mm=1e3 * info["final"]["coll_min_dist"], vel_cap_hits=int(cap.sum()),
               vel_cap_joints=sorted(names[j] for j in np.flatnonzero(cap.any(axis=0))),
               tendon_viol_max=float(t_viol.max(initial=0.0)), source_floor=info.get("source_floor"),
               **trajectory_metrics(model, q, fps, src.toe, src.heel, slots, src.targets, ground,
                                    SqpConfig(**info["config"])))
    out["flags"] = qa_flags(out, info["reason"])
    return out


def qa_flags(rec: dict, reason: str) -> list[str]:
    """Flags of a QA record ``rec`` of a solve that stopped for ``reason`` (solver info ``reason``): ground when
    ground_mm > FLAG_GROUND_MM or pen_max_mm > FLAG_PEN_MM, collision when collision_mm > FLAG_COLL_MM or
    selfcol_max_mm exceeds SELFCOL_DEPTH, vel_cap when vel_cap_hits > 0, source_floor when the source floor note is not
    "ok", stop when the solve stopped before its stationarity test held (``reason`` other than "stationary")."""
    return [f for f, bad in (("ground", rec["ground_mm"] > FLAG_GROUND_MM or rec["pen_max_mm"] > FLAG_PEN_MM),
                             ("collision", rec["collision_mm"] > FLAG_COLL_MM
                              or rec["selfcol_max_mm"] > 1e3 * SELFCOL_DEPTH),
                             ("vel_cap", rec["vel_cap_hits"] > 0),
                             ("source_floor", rec["source_floor"] is not None and rec["source_floor"]["note"] != "ok"),
                             ("stop", reason != "stationary"))
            if bad]
