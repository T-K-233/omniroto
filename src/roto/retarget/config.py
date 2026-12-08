"""Settings of the retargeting problem (``SqpConfig``) and the step rules that the SQP (solver.py) and the warm start
(warm.py) share."""
from dataclasses import dataclass


@dataclass
class SqpConfig:
    """Weights, margins and iteration budget of the retargeting problem; one setting serves every robot. The per-frame
    settings w_acc, w_root_acc, w_root_rot, w_contact and contact_delta hold at RATE_FPS, scaled to the clip rate.

    Attributes:
        w_point: Tracking. Multiplies the slot ``point_costs``.
        w_normal: Tracking. Flat weight on the normal of every slot with ``normal_costs`` > 0.
        w_acc: Smoothness of every hinge: second difference per frame, rad^-2 frame^2.
        w_root_acc: Smoothness of the root translation, m^-2 frame^2.
        w_root_rot: Smoothness of the root rotation (local angular increment), rad^-2 frame^2.
        ground_margin: Hard rows, m. The floor samples (ground_margin >= their ``floor_hull_tol``) and, against a finite
            ground box, the colliders keep a distance >= ground_margin to the ground, so the visual surface stays out
            of the ground.
        contact_full: Contact rule (contacts.py), m. Source distance to the ground at and below which the fade is 1.
        contact_zero: Contact rule, m. Source distance to the ground from which the fade is 0 (no contact row).
        contact_speed: Contact rule, m/s. A body whose contact slots have a fade-weighted mean speed (the mean of
            the slot speeds) of at most this gets zero displacement targets.
        w_contact: Contact rule. Huber slope per metre of residual.
        contact_delta: Contact rule, m per frame. Huber quadratic half-width.
        coll_margin: Collision, m, >= ground_margin. Clearance of every self-collision pair (less where the robot is
            built closer, ``collision.rest_clearance``) and cutoff of the line-search distance queries.
        w_coll: Collision. L1 weight per metre of clearance violation, on the self pairs (``collision.tree_pairs``).
        max_iter: Iteration budget of the SQP.
        stance: "soft": every ground contact row at ``w_contact``. "hard": the rows of a planted body (zero
            displacement targets) at ``w_stance``, an exact penalty that holds them as the collision term holds a pair.
        w_stance: Contact rule. Huber slope per metre of the planted rows under ``stance`` "hard".
        obj_collide: Objects. Every robot collider keeps ``obj_margin`` to every scene object (L1, ``w_coll``).
        obj_margin: Objects, m. Clearance of a robot collider to an object.
        w_obj_contact: Object contact rule (objects.py). Huber slope per metre of the tangential rows in the frame of
            the object; 0: no rows.
        w_obj_gap: Object contact rule. Huber slope per metre of the gap rows (the distance of a slot to an object,
            along the contact normal); 0: no rows.
        obj_smooth: Object contact rule, frames at 30 fps. The rows take their targets from the object poses and the
            source distances after a Gaussian filter of this standard deviation over time (``objects.smoothed``): the
            noise of a tracked object pose does not reach the arms. The non-penetration rows keep the given poses.
            0: no filter.
        obj_jerk: Object contact rule, m/s^3. The rows of a slot weigh 1 / (1 + (j / obj_jerk)^2), j the jerk of the
            point of the object under the slot (``objects.steadiness``): a row does not pull the robot along a jump of
            a tracked object pose. 0: the rows keep their weight.
        w_ground_gap: Huber slope per metre of the ground gap rows: the slots of a body in ground contact (the fade of
            the contact rule) keep the mean height of their source slots over the ground, one row per body and frame.
            0: no rows, the rule of roto 0.1.0, which has no contact row along the ground normal.
        obj_snap: Object contact rule. The gap rows bring a body that the source holds within ``obj_contact_full`` of
            an object onto it (``objects.gap_rows``); False: they keep the source distance.
        obj_contact_full: Object contact rule, m. Source distance to an object at and below which the fade is 1.
        obj_contact_zero: Object contact rule, m. Source distance to an object from which the fade is 0.
        w_mesh: Interaction mesh (mesh.py). Weight of the Laplacian deformation energy; 0: no mesh.
        mesh_slots: Interaction mesh. Robot slots among its vertices (farthest-point sample); 0: every slot.
        mesh_obj_samples: Interaction mesh. Surface samples of each object among its vertices.
        mesh_ground: Interaction mesh. Floor lattice points under the source among its vertices.
        point_fade: Tracking. Share of the point weight that a slot loses at an object (1 at ``obj_contact_zero``
            from it, 0 from MESH_FAR on): the interaction mesh takes over what the absolute target gives up.
    """

    w_point: float = 1.0
    w_normal: float = 0.5
    w_acc: float = 10.0
    w_root_acc: float = 3e3
    w_root_rot: float = 3e2
    ground_margin: float = 0.001
    contact_full: float = 0.01
    contact_zero: float = 0.03
    contact_speed: float = 0.02
    w_contact: float = 100.0
    contact_delta: float = 0.003
    coll_margin: float = 0.01
    w_coll: float = 1e4
    max_iter: int = 30
    stance: str = "soft"
    w_stance: float = 1e4
    obj_collide: bool = True
    obj_margin: float = 0.002
    w_obj_contact: float = 100.0
    w_obj_gap: float = 100.0
    obj_snap: bool = True
    obj_jerk: float = 150.0
    obj_smooth: float = 1.5
    w_ground_gap: float = 0.0
    obj_contact_full: float = 0.04
    obj_contact_zero: float = 0.08
    w_mesh: float = 0.0
    mesh_slots: int = 96
    mesh_obj_samples: int = 64
    mesh_ground: bool = True
    point_fade: float = 0.0


DELTA_MIN, DELTA_MAX = 1e-3, 0.3   # per-dof box trust region (rad, or m for root translation); starts at DELTA_MAX
LINE_SEARCH_ALPHAS = (1.0, 0.5, 0.25)    # step fractions tried in order; the first that lowers the merit is accepted
FTOL = 1e-4                         # relative merit accuracy of the SQP stop and of a warm-start frame
RAISE_TOL = 1e-9                    # m, a trial raises a ground or collision violation by more than this
HARD_TOL = 1e-6                     # m or rad: a pose whose hard violations are at most this is feasible
RATE_FPS = 30.0                     # rate of the per-frame settings; at fps, k = fps / RATE_FPS scales the smoothness
                                    # weights by k^4, w_contact by k, contact_delta by 1/k: same physics at every rate


def relative_decrease(merit: float, new: float) -> float:
    """Relative merit decrease of an accepted step."""
    return (merit - new) / max(abs(merit), 1e-12)


def next_delta(delta: float, alpha: float) -> float:
    """Trust region after an accepted step of length alpha."""
    return min(delta * 2.0, DELTA_MAX) if alpha >= 1.0 else max(delta * 0.5, DELTA_MIN)
