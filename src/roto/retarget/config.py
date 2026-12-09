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
