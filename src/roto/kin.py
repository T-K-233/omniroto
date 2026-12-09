import hashlib
import os
import tempfile
import xml.etree.ElementTree as ET
from collections import OrderedDict
from functools import lru_cache, wraps
from pathlib import Path

import mujoco
import numpy as np

from . import _core

VELOCITY_LIMIT_PREFIX = "velocity_limit/"
PER_MODEL_KEEP = 8


def per_model(fn):
    memo: OrderedDict = OrderedDict()

    def freeze(v):
        if isinstance(v, np.ndarray):
            v.setflags(write=False)
        elif isinstance(v, tuple):
            for a in v:
                freeze(a)
        return v

    @wraps(fn)
    def table(model):
        hit = memo.get(id(model))
        if hit is None or hit[0] is not model:
            hit = memo[id(model)] = (model, freeze(fn(model)))
            while len(memo) > PER_MODEL_KEEP:
                memo.popitem(last=False)
        memo.move_to_end(id(model))
        return hit[1]
    return table


def model_files(xml_path: str | Path) -> list[Path]:
    root, xmls, dirs, todo = Path(xml_path).parent, [], {"."}, [Path(xml_path)]
    while todo:
        p = todo.pop()
        if p in xmls:
            continue
        xmls.append(p)
        for el in ET.parse(p).iter():
            if el.tag == "include" and el.get("file"):
                todo.append(root / el.get("file"))
            if el.tag == "compiler":
                dirs.update(el.get(k) for k in ("meshdir", "texturedir", "assetdir") if el.get(k))
    files = set(xmls)
    for p in xmls:
        for el in ET.parse(p).iter():
            f = el.get("file")
            if f is None or el.tag == "include":
                continue
            found = {root / d / f for d in dirs if (root / d / f).is_file()}
            if not found:
                raise FileNotFoundError(f"{p}: {el.tag} file {f} not found")
            files |= found
    return sorted(files, key=lambda q: os.path.relpath(q, root))


def compile_model(xml_path: str | Path) -> mujoco.MjModel:
    return mujoco.MjSpec.from_file(str(xml_path)).compile()


def model_key(xml_path: str | Path) -> str:
    root, h = Path(xml_path).parent, hashlib.sha256(mujoco.mj_versionString().encode())
    h.update(b"\0compile_model: MjSpec compile")
    for p in model_files(xml_path):
        h.update(f"\0{os.path.relpath(p, root)}\0".encode())
        h.update(p.read_bytes())
    return h.hexdigest()


@lru_cache(maxsize=8)
def load_model(xml_path: str) -> mujoco.MjModel:
    try:
        path = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache") / "roto" / f"{model_key(xml_path)}.mjb"
    except (OSError, ET.ParseError):
        return compile_model(xml_path)
    if path.is_file():
        try:
            return mujoco.MjModel.from_binary_path(str(path))
        except Exception:
            pass
    model = compile_model(xml_path)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
        os.close(fd)
        try:
            mujoco.mj_saveModel(model, tmp, None)
            os.replace(tmp, path)
        finally:
            if os.path.exists(tmp):
                os.unlink(tmp)
    except (OSError, ValueError):
        pass
    return model


def hinges(model: mujoco.MjModel) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    joints = np.array([j for j in range(model.njnt) if model.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE], dtype=int)
    return joints, model.jnt_dofadr[joints], model.jnt_qposadr[joints]


def mesh_vertices(model: mujoco.MjModel, g: int) -> np.ndarray:
    mid = int(model.geom_dataid[g])
    adr, num = model.mesh_vertadr[mid], model.mesh_vertnum[mid]
    return np.asarray(model.mesh_vert[adr:adr + num], dtype=np.float64)


def is_collision_geom(model: mujoco.MjModel, g: int) -> bool:
    return bool(model.geom_contype[g] or model.geom_conaffinity[g])


def visual_meshes(model: mujoco.MjModel) -> list[tuple[int, np.ndarray]]:
    return [(g, mesh_vertices(model, g)) for g in range(model.ngeom)
            if model.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH and not is_collision_geom(model, g)]


def joint_limits(model: mujoco.MjModel) -> tuple[np.ndarray, np.ndarray]:
    lo, hi = np.full(model.nv, -np.inf), np.full(model.nv, np.inf)
    joints, dof, _ = hinges(model)
    limited = model.jnt_limited[joints] != 0
    lo[dof[limited]], hi[dof[limited]] = model.jnt_range[joints[limited]].T
    return lo, hi


def tendon_rows(model: mujoco.MjModel) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    ids = np.flatnonzero(model.tendon_limited)
    L = np.zeros((len(ids), model.nv))
    for i, t in enumerate(ids):
        for w in range(model.tendon_adr[t], model.tendon_adr[t] + model.tendon_num[t]):
            j = model.wrap_objid[w]
            if model.wrap_type[w] != mujoco.mjtWrap.mjWRAP_JOINT or model.jnt_type[j] != mujoco.mjtJoint.mjJNT_HINGE:
                raise ValueError(f"tendon {model.tendon(int(t)).name} is limited and wraps more than hinges")
            L[i, model.jnt_dofadr[j]] += model.wrap_prm[w]
    return L, model.tendon_range[ids, 0].copy(), model.tendon_range[ids, 1].copy()


def velocity_limits(model: mujoco.MjModel) -> np.ndarray:
    v = np.full(model.nv, np.inf)
    joints, dof, _ = hinges(model)
    for j, adr in zip(joints, dof):
        name = f"{VELOCITY_LIMIT_PREFIX}{model.joint(int(j)).name}"
        try:
            v[adr] = model.numeric(name).data[0]
        except KeyError:
            raise ValueError(f"the model has no custom numeric {name} (tools/write_urdf_limits.py writes them from "
                             "the URDF)") from None
    return v


def forward(model: mujoco.MjModel, data: mujoco.MjData, q: np.ndarray) -> None:
    data.qpos[:] = q
    mujoco.mj_kinematics(model, data)
    mujoco.mj_comPos(model, data)


def point_offsets(xmat: np.ndarray, body_ids: np.ndarray, local_pos: np.ndarray) -> np.ndarray:
    return _core.point_offsets(xmat, body_ids, local_pos)


def point_positions(xpos: np.ndarray, xmat: np.ndarray, body_ids: np.ndarray,
                    local_pos: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    r = point_offsets(xmat, body_ids, local_pos)
    return xpos[body_ids] + r, r


def integrate(model: mujoco.MjModel, q: np.ndarray, dq: np.ndarray, alpha: float = 1.0) -> np.ndarray:
    out = np.array(q, dtype=np.float64, copy=True)
    for t in range(out.shape[0]):
        mujoco.mj_integratePos(model, out[t], np.ascontiguousarray(dq[t], dtype=np.float64), float(alpha))
    return out


def differentiate(model: mujoco.MjModel, q_a: np.ndarray, q_b: np.ndarray) -> np.ndarray:
    T = q_a.shape[0]
    out = np.zeros((T, model.nv))
    for t in range(T):
        mujoco.mj_differentiatePos(model, out[t], 1.0, np.ascontiguousarray(q_a[t], dtype=np.float64),
                                   np.ascontiguousarray(q_b[t], dtype=np.float64))
    return out
