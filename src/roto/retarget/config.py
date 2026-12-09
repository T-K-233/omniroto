from dataclasses import dataclass


@dataclass
class SqpConfig:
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


DELTA_MIN, DELTA_MAX = 1e-3, 0.3
LINE_SEARCH_ALPHAS = (1.0, 0.5, 0.25)
FTOL = 1e-4
RAISE_TOL = 1e-9
HARD_TOL = 1e-6
RATE_FPS = 30.0


def relative_decrease(merit: float, new: float) -> float:
    return (merit - new) / max(abs(merit), 1e-12)


def next_delta(delta: float, alpha: float) -> float:
    return min(delta * 2.0, DELTA_MAX) if alpha >= 1.0 else max(delta * 0.5, DELTA_MIN)
