"""Interaction mesh of a clip (``InteractionMesh``): the Laplacian deformation energy of OmniRetarget (Yang et al.,
arXiv 2509.26633) and of the interaction mesh of Ho, Komura and Tai (SIGGRAPH 2010), as one more least-squares term of
the trajectory problem.

The vertices of the mesh of a frame are robot slots (their source points on the human side), surface samples of every
scene object at its pose of that frame and lattice points of the floor under the source. A Delaunay tetrahedralisation
of the source vertices gives each vertex its neighbours N(i), and its Laplacian coordinate is

    L(p_i) = p_i - sum_{j in N(i)} p_j / |N(i)|        (uniform weights).

The energy is 0.5 w_mesh sum_i |L(p_i^robot) - L(p_i^source)|^2 over every vertex. The object and floor vertices are
the same points on both sides (the scene is scaled with the human), so the energy is 0.5 w_mesh |L_R (p - p^source)|^2
in the positions p of the robot slots alone, with L_R the columns of the Laplacian matrix on the slots: a slot beside
an object vertex is held to it, and slots with only slots around them keep their arrangement and are free to move
together. The term adds nothing across frames, so the step QP keeps one stage per frame.
"""
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from scipy import sparse
from scipy.spatial import Delaunay, QhullError

from .. import threads
from .config import SqpConfig

LATTICE = 0.2         # m, spacing of the floor lattice
LATTICE_REACH = 0.5   # m, lattice points within this of the horizontal centre of the source slots are vertices
EDGES = np.array([[0, 1], [0, 2], [0, 3], [1, 2], [1, 3], [2, 3]])


def farthest_points(x: np.ndarray, n: int) -> np.ndarray:
    """Indices, ascending, of ``n`` points of ``x`` (K, 3) by farthest-point sampling from the point nearest the
    centroid; every index when n is 0 or at least K."""
    if n <= 0 or n >= len(x):
        return np.arange(len(x))
    pick = [int(np.linalg.norm(x - x.mean(axis=0), axis=1).argmin())]
    d = np.linalg.norm(x - x[pick[0]], axis=1)
    for _ in range(n - 1):
        pick.append(int(d.argmax()))
        d = np.minimum(d, np.linalg.norm(x - x[pick[-1]], axis=1))
    return np.sort(np.array(pick))


def laplacian(points: np.ndarray, m: int | None = None) -> sparse.csr_matrix:
    """The first ``m`` columns (default: all) of the (n, n) matrix I - D^-1 A of the Delaunay tetrahedralisation of
    ``points`` (n, 3): A its edges, D the vertex degrees. A vertex without an edge has a zero row."""
    try:
        tets = Delaunay(points).simplices
    except QhullError:
        tets = Delaunay(points, qhull_options="QJ").simplices
    n = len(points)
    e = tets[:, EDGES].reshape(-1, 2)
    A = np.zeros((n, n))
    A[e[:, 0], e[:, 1]] = A[e[:, 1], e[:, 0]] = 1.0
    deg = A.sum(axis=1)
    L = A * -np.divide(1.0, deg, out=np.zeros(n), where=deg > 0)[:, None]
    L[np.arange(n), np.arange(n)] = deg > 0
    return sparse.csr_matrix(L[:, :m])


class InteractionMesh:
    """The interaction meshes of a clip: ``sel`` (M,) the slots among the vertices and per frame ``L[t]`` (n_t, M),
    the slot columns of the Laplacian matrix of that frame (``laplacian``), sparse."""

    def __init__(self, targets: np.ndarray, objects: tuple, ground: np.ndarray, cfg: SqpConfig):
        self.sel = farthest_points(targets[0], cfg.mesh_slots)
        M = len(self.sel)
        samples = [o.samples(cfg.mesh_obj_samples) for o in objects]
        rots = [o.rot for o in objects]
        floors = ground[np.isinf(ground[:, 0]), 5] if cfg.mesh_ground else np.zeros(0)

        def frame(t: int) -> tuple[sparse.csr_matrix, int]:
            src = targets[t, self.sel]
            fixed = [s @ R[t].T + o.pos[t] for s, R, o in zip(samples, rots, objects)]
            if len(floors):
                c = src[:, :2].mean(axis=0)
                i = np.arange(np.floor((c[0] - LATTICE_REACH) / LATTICE), np.ceil((c[0] + LATTICE_REACH) / LATTICE) + 1)
                j = np.arange(np.floor((c[1] - LATTICE_REACH) / LATTICE), np.ceil((c[1] + LATTICE_REACH) / LATTICE) + 1)
                g = np.stack(np.meshgrid(i, j, indexing="ij"), axis=-1).reshape(-1, 2) * LATTICE
                g = g[np.linalg.norm(g - c, axis=1) <= LATTICE_REACH]
                fixed.append(np.column_stack([g, np.full(len(g), floors.max())]))
            pts = np.vstack([src, *fixed])
            return laplacian(pts, M), len(pts) - M

        with ThreadPoolExecutor(threads()) as pool:   # qhull runs without the interpreter lock
            self.L, self.n_fixed = map(list, zip(*pool.map(frame, range(len(targets)))))

    def energy(self, t: int, delta: np.ndarray) -> tuple[float, np.ndarray]:
        """(0.5 |E|^2, E (n_t, 3)) of frame t at the slot errors ``delta`` (M, 3), robot less source: E = L_R delta."""
        E = self.L[t] @ delta
        return 0.5 * float(np.sum(E * E)), E
