from dataclasses import dataclass

from ..retarget.config import SqpConfig

STANCES = ("soft", "hard")


@dataclass
class OmniConfig(SqpConfig):
    stance: str = "soft"
    w_stance: float = 1e4
    obj_collide: bool = True
    obj_margin: float = 0.002
    w_obj_contact: float = 100.0
    w_obj_gap: float = 100.0
    obj_snap: bool = True
    obj_jerk: float = 150.0
    obj_smooth: float = 1.5
    w_ground_gap: float = 100.0
    obj_contact_full: float = 0.04
    obj_contact_zero: float = 0.08
    w_mesh: float = 100.0
    mesh_slots: int = 96
    mesh_obj_samples: int = 64
    mesh_ground: bool = True
    point_fade: float = 0.0

    def __post_init__(self):
        if self.stance not in STANCES:
            raise ValueError(f"stance is {self.stance!r}, expected 'soft' or 'hard'")
        if self.obj_margin > self.coll_margin:
            raise ValueError(f"obj_margin {self.obj_margin} m exceeds coll_margin {self.coll_margin} m: the "
                             "line-search distance queries stop at coll_margin")
