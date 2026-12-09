from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np

from .. import kin
from ..ground import FLOOR
from ..ground import check as check_ground

REPO_ROOT = Path(__file__).resolve().parents[3]
ASSET_DIR = REPO_ROOT / "assets" / "a3_ultra_t3d0"
ROBOTS = ("a3_ultra_t3d0", "unitree_g1")
CHECKOUT_HINT = "roto runs from its source checkout, installed with uv sync"
SLOTS_FILE = "retarget_slots.npz"
SOMA_FILE = "soma_targets.npz"
PARC_FILE = "parc_targets.npz"
BINDING_SLOT_FIELDS = ("slot_ids", "body_names", "local_pos", "local_normals", "point_costs", "normal_costs",
                       "part_ids", "part_names", "bind_world_pos", "bind_world_normals")
SLOT_FIELDS = ("body_names", "local_pos", "local_normals", "point_costs", "normal_costs", "floor_body_names",
               "floor_local_pos", "floor_hull_tol")


@dataclass
class Source:
    fps: float
    targets: np.ndarray
    normal_targets: np.ndarray
    toe: np.ndarray
    heel: np.ndarray


@dataclass
class Problem:
    model_path: str
    fps: float
    body_names: np.ndarray
    local_pos: np.ndarray
    local_normals: np.ndarray
    point_costs: np.ndarray
    normal_costs: np.ndarray
    targets: np.ndarray
    normal_targets: np.ndarray
    bind_qpos: np.ndarray
    floor_body_names: np.ndarray
    floor_local_pos: np.ndarray
    floor_hull_tol: float
    rest_qpos: np.ndarray
    ground: np.ndarray
    objects: tuple = ()

    def __post_init__(self):
        self.fps, self.floor_hull_tol = float(self.fps), float(self.floor_hull_tol)
        if not (np.isfinite(self.fps) and self.fps > 0):
            raise ValueError(f"fps is {self.fps}, expected a finite value > 0")
        for name in ("body_names", "floor_body_names"):
            setattr(self, name, np.asarray(getattr(self, name)).astype(str))
        for name in ("local_pos", "local_normals", "point_costs", "normal_costs", "targets", "normal_targets",
                     "bind_qpos", "floor_local_pos"):
            setattr(self, name, np.asarray(getattr(self, name), dtype=np.float64))
        K, T = len(self.body_names), len(self.targets)
        if not T:
            raise ValueError("targets hold no frame")
        for name, shape in (("local_pos", (K, 3)), ("local_normals", (K, 3)), ("point_costs", (K,)),
                            ("normal_costs", (K,)), ("targets", (T, K, 3)), ("normal_targets", (T, K, 3)),
                            ("floor_local_pos", (len(self.floor_body_names), 3))):
            if getattr(self, name).shape != shape:
                raise ValueError(f"{name} has shape {getattr(self, name).shape}, expected {shape}")
        for name in ("local_pos", "local_normals", "point_costs", "normal_costs", "targets", "normal_targets",
                     "bind_qpos", "floor_local_pos"):
            if not np.isfinite(getattr(self, name)).all():
                raise ValueError(f"{name} holds non-finite values")
        if (self.point_costs < 0).any() or (self.normal_costs < 0).any():
            raise ValueError("point_costs and normal_costs are >= 0 (0: not tracked)")
        self.ground = check_ground(self.ground)
        self.objects = tuple(self.objects)
        for o in self.objects:
            if len(o.pos) != T or len(o.quat) != T:
                raise ValueError(f"object {o.name} has {len(o.pos)} poses for {T} frames")


@dataclass
class Robot:
    asset_dir: Path
    model_path: str
    slots: dict[str, np.ndarray]
    soma: dict[str, np.ndarray]
    bind_qpos: np.ndarray
    rest_qpos: np.ndarray
    parc: dict[str, np.ndarray] | None


def load_fields(path: str | Path) -> dict[str, np.ndarray]:
    with np.load(path) as z:
        return {k: z[k] for k in z.files if not k.startswith("doc__")}


def bind_qpos(model: mujoco.MjModel, slots) -> np.ndarray:
    q = np.array(model.qpos0, dtype=float)
    q[:3], q[3:7] = slots["bind_root_pos"], slots["bind_root_quat"]
    for name, value in zip(slots["bind_joint_names"], slots["bind_joint_qpos"]):
        q[model.jnt_qposadr[model.joint(str(name)).id]] = value
    return q


def robot_dir(robot: str | Path) -> Path:
    return REPO_ROOT / "assets" / robot if robot in ROBOTS else Path(robot)


def load_robot(robot: str | Path = ASSET_DIR) -> Robot:
    asset_dir = robot_dir(robot)
    if not asset_dir.is_dir():
        if robot in ROBOTS:
            raise ValueError(f"{asset_dir}: not found ({CHECKOUT_HINT})")
        raise ValueError(f"{robot}: no robot name ({', '.join(ROBOTS)}) and no asset directory")
    slots = load_fields(asset_dir / SLOTS_FILE)
    src = load_fields(asset_dir / SOMA_FILE)
    if not np.array_equal(slots["slot_ids"], src["slot_ids"]):
        raise ValueError(f"slot_ids of {SLOTS_FILE} and {SOMA_FILE} differ")
    model_path = str(asset_dir / str(slots["model_file"]))
    model = kin.load_model(model_path)
    bind = bind_qpos(model, slots)
    parc = load_fields(asset_dir / PARC_FILE) if (asset_dir / PARC_FILE).is_file() else None
    return Robot(asset_dir=asset_dir, model_path=model_path, slots=slots, soma=src, bind_qpos=bind,
                 rest_qpos=np.vstack([model.qpos0[None], bind[None]]), parc=parc)


def problem_from_source(src: Source, robot: Robot, ground: np.ndarray = FLOOR, objects: tuple = ()) -> Problem:
    return Problem(model_path=robot.model_path, fps=src.fps, targets=src.targets, normal_targets=src.normal_targets,
                   bind_qpos=robot.bind_qpos, rest_qpos=robot.rest_qpos, ground=ground, objects=objects,
                   **{name: robot.slots[name] for name in SLOT_FIELDS})
