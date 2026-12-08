"""Data of one retargeting problem and its construction from the source targets of a clip.

A slot is a point on the robot surface, fixed in one robot body, that tracks one point on the source surface.
``Problem`` holds everything the solver reads. ``Robot`` holds the assets of one robot directory: the MJCF (joint
ranges and velocity limits included), retarget_slots.npz (slots, bind pose, floor samples), soma_targets.npz (the
slots on the SOMA mesh) and parc_targets.npz (PARC binding). ``Source`` is the source side of a clip
(``Clip.source``): ``roto.datasets.soma.source_from_bvh`` for a BONES-SEED SOMA BVH clip, ``ParcClip.source`` of
``roto.datasets.parc.parc_clip`` for a PARC clip on its terrain.
"""
from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np

from .. import kin
from ..ground import FLOOR
from ..ground import check as check_ground

REPO_ROOT = Path(__file__).resolve().parents[3]
ASSET_DIR = REPO_ROOT / "assets" / "a3_ultra_t3d0"
#: The robot names: directories under REPO_ROOT/assets (``load_robot``).
ROBOTS = ("a3_ultra_t3d0", "unitree_g1")
CHECKOUT_HINT = "roto runs from its source checkout, installed with uv sync"
SLOTS_FILE = "retarget_slots.npz"
SOMA_FILE = "soma_targets.npz"
PARC_FILE = "parc_targets.npz"
# robot slot fields of a source's own binding (parc_targets.npz); they replace those of retarget_slots.npz
# (``Clip.slots``)
BINDING_SLOT_FIELDS = ("slot_ids", "body_names", "local_pos", "local_normals", "point_costs", "normal_costs",
                       "part_ids", "part_names", "bind_world_pos", "bind_world_normals")
# fields of retarget_slots.npz that a Problem holds under the same name
SLOT_FIELDS = ("body_names", "local_pos", "local_normals", "point_costs", "normal_costs", "floor_body_names",
               "floor_local_pos", "floor_hull_tol")


@dataclass
class Source:
    """Source side of one clip, as every dataset reader returns it. K slots, T frames.

    Attributes:
        fps: Frame rate.
        targets: (T, K, 3) slot points, retarget frame, m.
        normal_targets: (T, K, 3) unit slot normals.
        toe: (T, 2, 3) left and right toe joint (SOMA ToeBase), retarget frame, m; (T, 0, 3) when the source has none.
        heel: (T, 2, 3) left and right ankle joint (SOMA Foot), retarget frame, m; (T, 0, 3) when the source has none.
    """

    fps: float
    targets: np.ndarray
    normal_targets: np.ndarray
    toe: np.ndarray
    heel: np.ndarray


@dataclass
class Problem:
    """One clip on one robot: everything the solver reads. K slots, T frames, N floor samples; metres, world frame z
    up.

    Attributes:
        model_path: MJCF of the robot. Its free root joint gives qpos[0:3], the position, and qpos[3:7], the
            quaternion w, x, y, z.
        fps: Frame rate of the targets and of the solution.
        body_names: (K,) robot body of each slot.
        local_pos: (K, 3) slot point in its body frame.
        local_normals: (K, 3) unit slot normal in its body frame.
        point_costs: (K,) point tracking weight of each slot; 0: not tracked.
        normal_costs: (K,) a slot with normal_costs > 0 tracks its normal, at the weight ``SqpConfig.w_normal``.
        targets: (T, K, 3) source position of every slot, in the frame of the ground.
        normal_targets: (T, K, 3) source unit normal of every slot.
        bind_qpos: (nq,) pose whose slots match the source rest shape (``warm.aligned_bind_pose``).
        floor_body_names: (N,) robot body of each floor sample (hard ground rows).
        floor_local_pos: (N, 3) floor sample in its body frame.
        floor_hull_tol: m, a body's visual surface lies at most this outside the hull of its floor samples.
        rest_qpos: (R, nq) poses the robot is built in (``Robot.rest_qpos``).
        ground: (P, 6) boxes of the static ground (``roto.ground``): ``roto.ground.FLOOR``, the floor plane z = 0, or
            the boxes of a terrain.
        objects: Scene objects (``roto.retarget.objects.SceneObject``), each with its pose at every frame; none by
            default.
    """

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
    """Assets of one robot directory (``load_robot``).

    Attributes:
        asset_dir: Directory of the MJCF, retarget_slots.npz and soma_targets.npz.
        model_path: MJCF file: ``model_file`` of retarget_slots.npz inside ``asset_dir``.
        slots: Fields of retarget_slots.npz.
        soma: Fields of soma_targets.npz: the slot faces of the SOMA mesh and their weights, the robot T-pose normals
            and the robot height (``roto.datasets.soma.bound_rig`` adds the SOMA rig).
        bind_qpos: (nq,) bind pose of retarget_slots.npz on the model's qpos0.
        rest_qpos: (R, nq) poses the robot is built in: qpos0 and the bind pose.
        parc: Fields of parc_targets.npz, the robot's slots bound to PARC's character (tools/bind_robot.py), or None.
    """

    asset_dir: Path
    model_path: str
    slots: dict[str, np.ndarray]
    soma: dict[str, np.ndarray]
    bind_qpos: np.ndarray
    rest_qpos: np.ndarray
    parc: dict[str, np.ndarray] | None


def load_fields(path: str | Path) -> dict[str, np.ndarray]:
    """Fields of an asset npz without its doc__ entries."""
    with np.load(path) as z:
        return {k: z[k] for k in z.files if not k.startswith("doc__")}


def bind_qpos(model: mujoco.MjModel, slots) -> np.ndarray:
    """(nq,) bind pose of the retarget_slots fields ``slots`` on the model's qpos0."""
    q = np.array(model.qpos0, dtype=float)
    q[:3], q[3:7] = slots["bind_root_pos"], slots["bind_root_quat"]
    for name, value in zip(slots["bind_joint_names"], slots["bind_joint_qpos"]):
        q[model.jnt_qposadr[model.joint(str(name)).id]] = value
    return q


def robot_dir(robot: str | Path) -> Path:
    """Asset directory of ``robot``: REPO_ROOT/assets/<name> for a name in ``ROBOTS``, else the path ``robot``.

    Only a str is a name: ``Path("unitree_g1")`` and ``"./unitree_g1"`` are paths relative to the working directory.
    """
    return REPO_ROOT / "assets" / robot if robot in ROBOTS else Path(robot)


def load_robot(robot: str | Path = ASSET_DIR) -> Robot:
    """The Robot of a name in ``ROBOTS`` or of an asset directory (``robot_dir``).

    The default is ``a3_ultra_t3d0``, the A3 Ultra T3.0 with closed fists. A value that is neither a name nor a
    directory raises ValueError, which lists the names. So does a name whose directory is missing, an install outside
    the source checkout.
    """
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
    """The Problem of the source ``src`` on ``robot`` on the ground ``ground`` (``Problem.ground``) with the scene
    objects ``objects`` (``Problem.objects``)."""
    return Problem(model_path=robot.model_path, fps=src.fps, targets=src.targets, normal_targets=src.normal_targets,
                   bind_qpos=robot.bind_qpos, rest_qpos=robot.rest_qpos, ground=ground, objects=objects,
                   **{name: robot.slots[name] for name in SLOT_FIELDS})
