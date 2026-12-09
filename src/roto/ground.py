"""The static ground of a clip: boxes with axis-aligned faces, (P, 6) rows lo x, y, z, hi x, y, z in metres. A box is
finite or a floor, the half-space z <= c (its one finite bound is its top), so every box has a top and a lift over the
tops clears the ground. ``FLOOR`` is the floor plane z = 0, the half-space z <= 0; a PARC terrain is its columns,
finite boxes (``roto.datasets.parc``). The distance of a point to the ground is the least
signed distance to the boxes, negative inside one; the rules of the ground are those of docs/formulation.md, Ground.
``distance`` and ``normal`` run in C++ (``roto._core``, cpp/module.cpp).
"""
import mujoco
import numpy as np

from . import _core, kin

FLOOR = np.array([[-np.inf, -np.inf, -np.inf, np.inf, np.inf, 0.0]])
BODY_NAME = "ground"   # the static body of the finite boxes in the solver model (``model_with_boxes``)


def check(ground) -> np.ndarray:
    """``ground`` as a C-contiguous (P, 6) float64 array; ValueError for no box, a NaN, a box with lo >= hi or a box
    that is neither finite nor a floor (a box with no top: a wall, a ceiling)."""
    g = np.ascontiguousarray(ground, dtype=np.float64)
    if g.ndim != 2 or g.shape[1] != 6 or not len(g) or np.isnan(g).any() or (g[:, :3] >= g[:, 3:]).any():
        raise ValueError(f"the ground is (P >= 1, 6) boxes lo x, y, z, hi x, y, z with lo < hi, not shape {g.shape}")
    n_finite = np.isfinite(g).sum(axis=1)
    if not (np.isin(n_finite, (1, 6)) & np.isfinite(g[:, 5])).all():
        raise ValueError("every ground box is finite or a floor, the half-space z <= c: every box has a top, so a lift "
                         "over the tops clears the ground")
    return g


def model_with_boxes(model_path: str, ground: np.ndarray, extend=None) -> tuple[mujoco.MjModel, np.ndarray]:
    """The robot model with one static body BODY_NAME, last in the tree, holding a box geom per finite box of
    ``ground`` -> (model, (P,) geom id of each box, -1 for a half-space). The geoms take part in no MuJoCo contact
    (contype and conaffinity 0); robot body and geom ids are those of the robot model. Without a finite box, the
    robot model itself (``kin.load_model``). ``extend`` (a function of the MjSpec) adds to the model before it is
    compiled, after the ground body."""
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
    """Signed distance (...) of the points ``x`` (..., 3) to the boxes ``ground``: the least over the boxes."""
    d = _core.ground_distance(ground, np.ascontiguousarray(x, dtype=np.float64).reshape(-1, 3))[0]
    return d.reshape(np.shape(x)[:-1])


def normal(ground: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Unit ground normal (..., 3) at the points ``x`` (..., 3): the gradient of ``distance`` from the nearest box (the
    first on a tie), the outward normal of its nearest face inside the box or over a face, the direction from its
    nearest point over an edge or a corner. The floor plane gives e_z everywhere."""
    g = _core.ground_distance(ground, np.ascontiguousarray(x, dtype=np.float64).reshape(-1, 3))[1]
    return g.reshape(np.shape(x))


def boxes_of_corners(corners) -> np.ndarray:
    """(P, 6) boxes of axis-aligned boxes given by their corner points, (P, m, 3)."""
    c = np.asarray(corners, dtype=np.float64)
    return np.concatenate([c.min(axis=1), c.max(axis=1)], axis=1)
