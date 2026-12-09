"""The convex hull of a vertex set and its exact signed distance (``Hull``), and the closest points of triangles
(``closest_on_triangles``); the collider and hand-hull tools build on them (tools/build_colliders.py,
tools/build_hand_hull.py). ``Hull.signed_distance`` runs in C++ (cpp/hull.hpp).
"""
import numpy as np
from scipy.spatial import ConvexHull

from . import _fast, threads


class Hull:
    """The convex hull of a vertex set: face planes (unit outward normals ``nrm`` (F, 3), offsets ``off`` (F,), a point
    x is inside when every nrm x + off <= 0), triangles ``tri`` (F, 3, 3) and hull vertices ``vertices``."""

    def __init__(self, vertices: np.ndarray):
        h = ConvexHull(np.asarray(vertices, dtype=np.float64))
        self.nrm, self.off = h.equations[:, :3], h.equations[:, 3]
        self.tri = h.points[h.simplices]
        self.vertices = h.points[h.vertices]
        self._faces = tuple(np.ascontiguousarray(a) for a in (self.nrm, self.off, self.tri))

    def signed_distance(self, x: np.ndarray, far: float = np.inf) -> tuple[np.ndarray, np.ndarray]:
        """Signed distance (n,) of the points ``x`` (n, 3) to the hull surface, negative inside, and the outward unit
        normal (n, 3) of the nearest surface point. A point whose largest face-plane value is at least ``far`` gets that
        value (a lower bound of its distance) and that plane's normal.

        Inside the hull the distance is the largest plane value. An outside point is measured against the triangles
        (``closest_on_triangles``) that a tree of bounding boxes over them cannot rule out; ties go to the lowest
        index. A point on the surface keeps its face plane's normal."""
        return _fast.hull_distance(np.ascontiguousarray(x, dtype=np.float64), float(far), *self._faces, threads())


def closest_on_triangles(p: np.ndarray, a: np.ndarray, b: np.ndarray, c: np.ndarray) -> np.ndarray:
    """Closest points of the triangles (a, b, c) to the points ``p`` (broadcast shapes (..., 3)): the Voronoi-region
    test of C. Ericson, Real-Time Collision Detection (2005), sec. 5.1.5."""
    ab, ac = b - a, c - a
    ap, bp, cp = p - a, p - b, p - c
    dot = lambda u, v: (u * v).sum(axis=-1)  # noqa: E731
    d1, d2, d3, d4, d5, d6 = dot(ab, ap), dot(ac, ap), dot(ab, bp), dot(ac, bp), dot(ab, cp), dot(ac, cp)
    va, vb, vc = d3 * d6 - d5 * d4, d5 * d2 - d1 * d6, d1 * d4 - d3 * d2
    with np.errstate(divide="ignore", invalid="ignore"):
        den = va + vb + vc
        out = a + ab * (vb / den)[..., None] + ac * (vc / den)[..., None]                                   # face
        w = (d4 - d3) / ((d4 - d3) + (d5 - d6))
        # edge bc
        out = np.where(((va <= 0) & (d4 - d3 >= 0) & (d5 - d6 >= 0))[..., None], b + (c - b) * w[..., None], out)
        # edge ac
        out = np.where(((vb <= 0) & (d2 >= 0) & (d6 <= 0))[..., None], a + ac * (d2 / (d2 - d6))[..., None], out)
        # vertex c
        out = np.where(((d6 >= 0) & (d5 <= d6))[..., None], np.broadcast_to(c, out.shape), out)
        # edge ab
        out = np.where(((vc <= 0) & (d1 >= 0) & (d3 <= 0))[..., None], a + ab * (d1 / (d1 - d3))[..., None], out)
        # vertex b
        out = np.where(((d3 >= 0) & (d4 <= d3))[..., None], np.broadcast_to(b, out.shape), out)
        # vertex a
        out = np.where(((d1 <= 0) & (d2 <= 0))[..., None], np.broadcast_to(a, out.shape), out)
    return out
