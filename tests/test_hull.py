"""The convex hull distance of hull.py: the signed distance of a box against its exact value, and the nearest point
on a random hull against dense samples of its surface."""
import numpy as np

import conftest
from roto.hull import Hull, closest_on_triangles

HALF = np.array([0.12, 0.10, 0.08])   # m, half sizes of the test box
CUBE = conftest.box_mesh(-HALF, HALF)[0]   # (8, 3) corners of the test box


def test_hull_signed_distance_of_a_box():
    rng = np.random.default_rng(0)
    x = rng.uniform(-0.3, 0.3, (4000, 3))
    d, n = Hull(CUBE).signed_distance(x)
    d_ref, n_ref = conftest.box_distance(x, -HALF, HALF)
    assert np.abs(d - d_ref).max() < 1e-12
    assert np.abs(n - n_ref).max() < 1e-9
    # beyond ``far`` the face-plane lower bound stands in
    dl, _ = Hull(CUBE).signed_distance(x, far=0.05)
    assert np.all(dl <= d_ref + 1e-12) and np.array_equal(dl[d_ref < 0.05], d[d_ref < 0.05])


def test_closest_point_on_a_random_hull_beats_every_surface_sample():
    rng = np.random.default_rng(1)
    v = rng.normal(size=(40, 3)) * [0.2, 0.1, 0.15]
    h = Hull(v)
    x = rng.normal(size=(300, 3)) * 0.4
    d, n = h.signed_distance(x)
    # dense samples of the hull triangles
    w = rng.dirichlet(np.ones(3), size=(len(h.tri), 400))
    samples = np.einsum("fsk,fkx->fsx", w, h.tri).reshape(-1, 3)
    brute = np.linalg.norm(x[:, None] - samples[None], axis=2).min(axis=1)
    out = d > 0
    assert out.sum() > 100
    assert np.all(d[out] <= brute[out] + 1e-12) and np.all(brute[out] - d[out] < 0.01)
    # the nearest point lies on the surface along the normal
    near = x[out] - d[out, None] * n[out]
    assert np.abs(h.signed_distance(near)[0]).max() < 1e-9
    # the closest point of one triangle to its own vertices and centroid is the point itself
    t = h.tri[0]
    pts = np.vstack([t, t.mean(axis=0)])
    assert np.abs(closest_on_triangles(pts, t[0], t[1], t[2]) - pts).max() < 1e-12
