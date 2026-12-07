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
