"""Model and kinematic helpers: MJCF loading, hinge ranges, fixed-tendon rows, velocity limits, mesh geoms, forward
kinematics, body-fixed points, body, point and normal Jacobians, tangent-space integration.

dq lives in MuJoCo's tangent space (nv entries, free-joint rotation as the body-frame angular increment), so
mj_integratePos and mj_differentiatePos round-trip. The Jacobians and point helpers run in C++ (cpp/frame.cpp).
"""
import hashlib
import os
import tempfile
import xml.etree.ElementTree as ET
from functools import lru_cache
from pathlib import Path
from typing import NamedTuple

import mujoco
import numpy as np

from . import _core

VELOCITY_LIMIT_PREFIX = "velocity_limit/"   # MJCF custom numeric <prefix><joint>: the velocity limit of a hinge (rad/s)


def model_files(xml_path: str | Path) -> list[Path]:
    """The MJCF and every file it names through its includes, in a fixed order. A ``file`` attribute counts in every
    folder MuJoCo may resolve it against (model folder, meshdir, texturedir, assetdir) where it exists; one found in
    none raises FileNotFoundError."""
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
    """The MJCF at ``xml_path`` compiled by MuJoCo."""
    return mujoco.MjSpec.from_file(str(xml_path)).compile()


def model_key(xml_path: str | Path) -> str:
    """Cache file name of ``load_model``: sha256 of the MuJoCo version, a ``compile_model`` tag, and the relative path
    and bytes of every ``model_files`` entry."""
    root, h = Path(xml_path).parent, hashlib.sha256(mujoco.mj_versionString().encode())
    h.update(b"\0compile_model: MjSpec compile")
    for p in model_files(xml_path):
        h.update(f"\0{os.path.relpath(p, root)}\0".encode())
        h.update(p.read_bytes())
    return h.hexdigest()


@lru_cache(maxsize=8)
def load_model(xml_path: str) -> mujoco.MjModel:
    """The MJCF at ``xml_path`` (``compile_model``), loaded once per process and cached as <model_key>.mjb in
    $XDG_CACHE_HOME/roto (or ~/.cache/roto). A missing or unreadable cache file, or an MJCF whose files cannot all be
    read, compiles from the XML. The .mjb holds the compiled model field for field."""
    try:
        path = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache") / "roto" / f"{model_key(xml_path)}.mjb"
    except (OSError, ET.ParseError):
        return compile_model(xml_path)
    if path.is_file():
        try:
            return mujoco.MjModel.from_binary_path(str(path))
        except Exception:   # damaged cache file: recompile
            pass
    model = compile_model(xml_path)
    try:   # write a temp file, then rename: readers see the old file or the new one
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
        os.close(fd)
        try:
            mujoco.mj_saveModel(model, tmp, None)
            os.replace(tmp, path)
        finally:
            if os.path.exists(tmp):
                os.unlink(tmp)
    except (OSError, ValueError):   # read-only or full cache folder: no cache file
        pass
    return model


def hinges(model: mujoco.MjModel) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(joint ids, dof addresses, qpos addresses) of the hinge joints, in joint order."""
    joints = np.array([j for j in range(model.njnt) if model.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE], dtype=int)
    return joints, model.jnt_dofadr[joints], model.jnt_qposadr[joints]


def mesh_vertices(model: mujoco.MjModel, g: int) -> np.ndarray:
    """(n, 3) float64 vertices of the mesh geom ``g`` in its geom frame."""
    mid = int(model.geom_dataid[g])
    adr, num = model.mesh_vertadr[mid], model.mesh_vertnum[mid]
    return np.asarray(model.mesh_vert[adr:adr + num], dtype=np.float64)


def is_collision_geom(model: mujoco.MjModel, g: int) -> bool:
    """Whether geom ``g`` collides: a nonzero contype or conaffinity."""
    return bool(model.geom_contype[g] or model.geom_conaffinity[g])


def visual_meshes(model: mujoco.MjModel) -> list[tuple[int, np.ndarray]]:
    """(geom id, vertices in the geom frame) of every visual mesh geom."""
    return [(g, mesh_vertices(model, g)) for g in range(model.ngeom)
            if model.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH and not is_collision_geom(model, g)]


def joint_limits(model: mujoco.MjModel) -> tuple[np.ndarray, np.ndarray]:
    """Per-dof (lo, hi): the MJCF range of every limited hinge, infinite elsewhere."""
    lo, hi = np.full(model.nv, -np.inf), np.full(model.nv, np.inf)
    joints, dof, _ = hinges(model)
    limited = model.jnt_limited[joints] != 0
    lo[dof[limited]], hi[dof[limited]] = model.jnt_range[joints[limited]].T
    return lo, hi


def tendon_rows(model: mujoco.MjModel) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(L (n, nv), lo (n,), hi (n,)) of the n limited fixed tendons: tendon i has the length L_i q = sum_k coef_k q_k
    over its hinges (L_i on their dofs) and the MJCF range [lo_i, hi_i]. A limited tendon that wraps anything but a
    hinge raises ValueError."""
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
    """Per-dof speed limit (rad/s): the MJCF custom numeric ``velocity_limit/<joint>`` of every hinge, infinite
    elsewhere. A hinge without one raises ValueError."""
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


class BodyJacobians(NamedTuple):
    """Body-origin Jacobians ``jacp``, ``jacr`` (nbody, 3, nv) and orientations ``xmat`` (nbody, 3, 3) of one pose."""

    jacp: np.ndarray
    jacr: np.ndarray
    xmat: np.ndarray


def body_jacobians(model: mujoco.MjModel, data: mujoco.MjData) -> BodyJacobians:
    """mj_jacBody of every body at the pose of ``data``; call after ``forward``."""
    jacp, jacr = _core.body_jacobians(model._address, data._address)
    return BodyJacobians(jacp, jacr, data.xmat.reshape(model.nbody, 3, 3).copy())


def forward(model: mujoco.MjModel, data: mujoco.MjData, q: np.ndarray) -> None:
    """Pose ``q`` into ``data`` with the kinematics that positions and Jacobians need."""
    data.qpos[:] = q
    mujoco.mj_kinematics(model, data)
    mujoco.mj_comPos(model, data)


def point_offsets(xmat: np.ndarray, body_ids: np.ndarray, local_pos: np.ndarray) -> np.ndarray:
    """World-frame offsets r = R_b p_local of body-fixed points (or body-fixed directions in world axes), (N, 3)."""
    return _core.point_offsets(xmat, body_ids, local_pos)


def point_positions(xpos: np.ndarray, xmat: np.ndarray, body_ids: np.ndarray,
                    local_pos: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """World positions of body-fixed points and their offsets from the body origins, (N, 3) each."""
    r = point_offsets(xmat, body_ids, local_pos)
    return xpos[body_ids] + r, r


def point_jacobians(bj: BodyJacobians, body_ids: np.ndarray, r: np.ndarray) -> np.ndarray:
    """(N, 3, nv): J_p = jacp_b - [r]x jacr_b, r the world offset from the body origin."""
    return _core.point_jacobians(bj.jacp, bj.jacr, body_ids, r, False)


def normal_jacobians(bj: BodyJacobians, body_ids: np.ndarray, n_world: np.ndarray) -> np.ndarray:
    """(N, 3, nv): J_n = -[n]x jacr_b for a body-fixed unit normal."""
    return _core.point_jacobians(bj.jacr, bj.jacr, body_ids, n_world, True)


def integrate(model: mujoco.MjModel, q: np.ndarray, dq: np.ndarray, alpha: float = 1.0) -> np.ndarray:
    """q_t (+) alpha dq_t for every frame (mj_integratePos, dq in the tangent space)."""
    out = np.array(q, dtype=np.float64, copy=True)
    for t in range(out.shape[0]):
        mujoco.mj_integratePos(model, out[t], np.ascontiguousarray(dq[t], dtype=np.float64), float(alpha))
    return out


def differentiate(model: mujoco.MjModel, q_a: np.ndarray, q_b: np.ndarray) -> np.ndarray:
    """Tangent vectors v_t with q_b_t = q_a_t (+) v_t, (T, nv)."""
    T = q_a.shape[0]
    out = np.zeros((T, model.nv))
    for t in range(T):
        mujoco.mj_differentiatePos(model, out[t], 1.0, np.ascontiguousarray(q_a[t], dtype=np.float64),
                                   np.ascontiguousarray(q_b[t], dtype=np.float64))
    return out
