import numpy as np
from scipy.spatial import ConvexHull

from . import _core, threads


class Hull:
    def __init__(self, vertices: np.ndarray):
        h = ConvexHull(np.asarray(vertices, dtype=np.float64))
        self.nrm, self.off = h.equations[:, :3], h.equations[:, 3]
        self.tri = h.points[h.simplices]
        self.vertices = h.points[h.vertices]
        self._faces = tuple(np.ascontiguousarray(a) for a in (self.nrm, self.off, self.tri))

    def signed_distance(self, x: np.ndarray, far: float = np.inf) -> tuple[np.ndarray, np.ndarray]:
        return _core.hull_distance(np.ascontiguousarray(x, dtype=np.float64), float(far), *self._faces, threads())


def closest_on_triangles(p: np.ndarray, a: np.ndarray, b: np.ndarray, c: np.ndarray) -> np.ndarray:
    ab, ac = b - a, c - a
    ap, bp, cp = p - a, p - b, p - c
    dot = lambda u, v: (u * v).sum(axis=-1)  # noqa: E731
    d1, d2, d3, d4, d5, d6 = dot(ab, ap), dot(ac, ap), dot(ab, bp), dot(ac, bp), dot(ab, cp), dot(ac, cp)
    va, vb, vc = d3 * d6 - d5 * d4, d5 * d2 - d1 * d6, d1 * d4 - d3 * d2
    with np.errstate(divide="ignore", invalid="ignore"):
        den = va + vb + vc
        out = a + ab * (vb / den)[..., None] + ac * (vc / den)[..., None]
        w = (d4 - d3) / ((d4 - d3) + (d5 - d6))
        out = np.where(((va <= 0) & (d4 - d3 >= 0) & (d5 - d6 >= 0))[..., None], b + (c - b) * w[..., None], out)
        out = np.where(((vb <= 0) & (d2 >= 0) & (d6 <= 0))[..., None], a + ac * (d2 / (d2 - d6))[..., None], out)
        out = np.where(((d6 >= 0) & (d5 <= d6))[..., None], np.broadcast_to(c, out.shape), out)
        out = np.where(((vc <= 0) & (d1 >= 0) & (d3 <= 0))[..., None], a + ab * (d1 / (d1 - d3))[..., None], out)
        out = np.where(((d3 >= 0) & (d4 <= d3))[..., None], np.broadcast_to(b, out.shape), out)
        out = np.where(((d1 <= 0) & (d2 <= 0))[..., None], np.broadcast_to(a, out.shape), out)
    return out
