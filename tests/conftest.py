"""Shared helpers of the tests."""
import numpy as np


def box_mesh(lo, hi) -> tuple[np.ndarray, np.ndarray]:
    """Vertices (8, 3) and outward-wound triangles (12, 3) of the axis-aligned box [lo, hi]; triangles 2 k and 2 k + 1
    form face k."""
    V = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])], dtype=float)
    F = np.array([[0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5], [0, 4, 5], [0, 5, 1],
                  [2, 3, 7], [2, 7, 6], [0, 2, 6], [0, 6, 4], [1, 5, 7], [1, 7, 3]])
    return V, F


def box_distance(x: np.ndarray, lo, hi) -> tuple[np.ndarray, np.ndarray]:
    """Exact signed distance (n,) and outward normal (n, 3) of the points x (n, 3) to the axis-aligned box [lo, hi]."""
    c, h = (np.asarray(lo) + hi) / 2, (np.asarray(hi) - lo) / 2
    y = x - c
    a = np.abs(y) - h
    out = np.linalg.norm(np.maximum(a, 0.0), axis=1)
    inside = a.max(axis=1)
    n_out = (y - np.clip(y, -h, h)) / np.maximum(out, 1e-300)[:, None]
    k = a.argmax(axis=1)
    n_in = np.zeros_like(y)
    n_in[np.arange(len(y)), k] = np.sign(y[np.arange(len(y)), k])
    return np.where(inside > 0, out, inside), np.where(inside[:, None] > 0, n_out, n_in)


def dense_gradient(prob) -> np.ndarray:
    """Gradient at the zero step over z = [dq_0; ...; dq_N] of the step QP cost of ``prob`` (stage costs, second
    differences and contact model): the linear term of the dense reference of tests/test_ocp.py."""
    T, nv = len(prob.stages), prob.nv
    g = np.array([st.g for st in prob.stages], dtype=float)
    for k in range(1, T - 1):
        w = prob.lam * prob.c[k]
        g[k + 1] += w
        g[k] -= 2 * w
        g[k - 1] += w
    for t, st in enumerate(prob.stages[:-1]):
        if st.con_C is not None:
            g[t] -= st.con_C.T @ st.con_grad
            g[t + 1] -= st.con_D.T @ st.con_grad
    return g.reshape(T * nv)
