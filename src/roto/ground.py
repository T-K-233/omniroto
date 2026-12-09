import mujoco
import numpy as np

from . import _core, kin

FLOOR = np.array([[-np.inf, -np.inf, -np.inf, np.inf, np.inf, 0.0]])
BODY_NAME = "ground"


def check(ground) -> np.ndarray:
    g = np.ascontiguousarray(ground, dtype=np.float64)
    if g.ndim != 2 or g.shape[1] != 6 or not len(g) or np.isnan(g).any() or (g[:, :3] >= g[:, 3:]).any():
        raise ValueError(f"the ground is (P >= 1, 6) boxes lo x, y, z, hi x, y, z with lo < hi, not shape {g.shape}")
    n_finite = np.isfinite(g).sum(axis=1)
    if not (np.isin(n_finite, (1, 6)) & np.isfinite(g[:, 5])).all():
        raise ValueError("every ground box is finite or a floor, the half-space z <= c: every box has a top, so a lift "
                         "over the tops clears the ground")
    return g


def model_with_boxes(model_path: str, ground: np.ndarray, extend=None) -> tuple[mujoco.MjModel, np.ndarray]:
    finite = np.flatnonzero(np.isfinite(ground).all(axis=1))
    geom = np.full(len(ground), -1)
    if not len(finite) and extend is None:
        return kin.load_model(str(model_path)), geom
    spec = mujoco.MjSpec.from_file(str(model_path))
    body = spec.worldbody.add_body(name=BODY_NAME) if len(finite) else None
    for i in finite:
        lo, hi = ground[i, :3], ground[i, 3:]
        body.add_geom(name=f"{BODY_NAME}_{i}", type=mujoco.mjtGeom.mjGEOM_BOX, size=(hi - lo) / 2, pos=(hi + lo) / 2,
                      contype=0, conaffinity=0, group=3)
    if extend is not None:
        extend(spec)
    model = spec.compile()
    geom[finite] = [model.geom(f"{BODY_NAME}_{i}").id for i in finite]
    return model, geom


def distance(ground: np.ndarray, x: np.ndarray) -> np.ndarray:
    d = _core.ground_distance(ground, np.ascontiguousarray(x, dtype=np.float64).reshape(-1, 3))[0]
    return d.reshape(np.shape(x)[:-1])


def normal(ground: np.ndarray, x: np.ndarray) -> np.ndarray:
    g = _core.ground_distance(ground, np.ascontiguousarray(x, dtype=np.float64).reshape(-1, 3))[1]
    return g.reshape(np.shape(x))


def boxes_of_corners(corners) -> np.ndarray:
    c = np.asarray(corners, dtype=np.float64)
    return np.concatenate([c.min(axis=1), c.max(axis=1)], axis=1)
