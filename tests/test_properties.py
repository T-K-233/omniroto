"""Properties of the object and interaction-mesh code over random inputs (fixed seeds). Each one states an invariant
that a change of this code once broke, or that the solver relies on without checking it."""
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from roto import ground
from roto.retarget import SqpConfig, contacts, mesh, objects

CFG = SqpConfig()
SEEDS = range(8)


def _hull(rng, T=1, pos=None, quat=None):
    pts = rng.normal(size=(rng.integers(4, 300), 3)) * rng.uniform(0.05, 0.3, size=3)
    pos = np.zeros((T, 3)) if pos is None else pos
    quat = np.tile([1.0, 0, 0, 0], (T, 1)) if quat is None else quat
    return objects.SceneObject("o", pts, pos, quat)


def _motion(rng, T, speed=0.5, turn=1.0):
    """A smooth rigid motion: (T, 3) positions and (T, 4) quaternions w, x, y, z."""
    t = np.linspace(0.0, 1.0, T)[:, None]
    pos = rng.normal(size=3) + speed * t * rng.normal(size=3) + 0.1 * np.sin(3 * t) * rng.normal(size=3)
    rot = Rotation.from_rotvec(turn * t * rng.normal(size=3)) * Rotation.random(random_state=int(rng.integers(1 << 30)))
    return pos, rot.as_quat()[:, [3, 0, 1, 2]], rot


@pytest.mark.parametrize("seed", SEEDS)
def test_hull_faces_point_outward_and_hold_every_point(seed):
    rng = np.random.default_rng(seed)
    o = _hull(rng)
    tri = o.vertices[o.faces]
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    assert ((tri.mean(axis=1) - o.vertices.mean(axis=0)) * n).sum(axis=1).min() > 0.0      # outward winding
    assert o.signed_distance(o.points)[0].max() <= 1e-9                                      # no input point outside
    assert np.abs(o.signed_distance(o.samples(200, seed))[0]).max() < 1e-9                   # samples on the surface


@pytest.mark.parametrize("seed", SEEDS)
def test_signed_distance_is_a_distance(seed):
    rng = np.random.default_rng(seed)
    o = _hull(rng)
    x, y = rng.normal(size=(400, 3)) * 0.4, rng.normal(size=(400, 3)) * 0.4
    dx, nx = o.signed_distance(x)
    dy = o.signed_distance(y)[0]
    assert np.all(np.abs(dx - dy) <= np.linalg.norm(x - y, axis=1) + 1e-12)                  # 1-Lipschitz
    assert np.allclose(np.linalg.norm(nx, axis=1), 1.0)
    out = dx > 1e-6
    foot = x[out] - dx[out, None] * nx[out]                                                  # the nearest hull point
    assert np.abs(o.signed_distance(foot)[0]).max() < 1e-9
    surf = o.samples(4000, seed)                                                             # no sample is nearer
    assert np.all(np.linalg.norm(x[out, None] - surf[None], axis=2).min(axis=1) >= dx[out] - 1e-9)
    # a value under the reach is exact, a value from the reach on is a lower bound of the distance
    reach = 0.15
    dr = o.signed_distance(x, reach)[0]
    assert np.allclose(dr[dr < reach], dx[dr < reach]) and np.all(dr[dr >= reach] <= dx[dr >= reach] + 1e-12)
    # the gradient is the derivative of the distance outside the hull
    for a in range(3):
        e = np.zeros(3)
        e[a] = 1e-6
        fd = (o.signed_distance(x + e)[0] - o.signed_distance(x - e)[0]) / 2e-6
        assert np.abs(fd[dx > 1e-3] - nx[dx > 1e-3, a]).max() < 1e-4


@pytest.mark.parametrize("seed", SEEDS)
def test_tangential_rows_vanish_on_any_source_that_rides_or_slides_on_a_moving_object(seed):
    rng = np.random.default_rng(seed)
    T, K = 9, 12
    pos, quat, rot = _motion(rng, T)
    o = _hull(rng, T, pos, quat)
    local = o.samples(K, seed) * (1.0 + rng.uniform(0.0, 0.1, size=(K, 1)))                   # near the surface
    slide = rng.normal(size=(1, K, 3)) * (np.arange(K) % 2)[None, :, None]                    # every other slot slides
    local = local[None] + 0.004 * np.arange(T)[:, None, None] * slide
    tg = np.stack([rot[t].apply(local[t]) + pos[t] for t in range(T)])
    body = np.arange(K) % 3
    rows = objects.contact_rows(objects.SourceDistances(tg, (o,), np.inf), (o,), body, 30.0, SqpConfig(obj_jerk=0.0))
    fields = [getattr(rows, k) for k in contacts.ContactRows._fields[1:]]
    for t in range(T - 1):
        n = len(rows.slots[t])
        assert all(len(f[t]) == n for f in fields)                                 # every field, every interval
        r = rows.disp[t] - (np.einsum("kij,kj->ki", rows.tangent_next[t], tg[t + 1, rows.slots[t]])
                            - np.einsum("kij,kj->ki", rows.tangent[t], tg[t, rows.slots[t]]))
        r[rows.planted[t]] = 0.0   # a planted body takes zero targets: its source moved under the speed gate
        assert np.abs(r).max(initial=0.0) < 1e-10
        assert np.abs(np.einsum("kij,kij->ki", rows.tangent[t], rows.tangent[t]) - 1.0).max(initial=0.0) < 1e-12
    merged = objects.merge_rows(rows, rows)
    assert all(len(getattr(merged, k)[0]) == 2 * len(rows.slots[0]) for k in contacts.ContactRows._fields[1:])


@pytest.mark.parametrize("seed", SEEDS)
def test_gap_rows_bound_the_weight_of_a_body_and_keep_clear_of_the_margin(seed):
    rng = np.random.default_rng(seed)
    T, K = 6, 60
    o = _hull(rng, T)
    tg = np.tile(o.samples(K, seed) * (1.0 + rng.uniform(0.0, 0.6, size=(K, 1))), (T, 1, 1))
    tg += 0.01 * rng.normal(size=tg.shape)
    body = rng.integers(0, 5, size=K)
    src = objects.SourceDistances(tg, (o,), np.inf)
    steady = objects.steadiness(src, (o,), 30.0, CFG)
    for cfg, sigma in ((CFG, 0.0), (CFG, 1.5), (SqpConfig(obj_snap=False), 0.0)):
        for t, rows in enumerate(objects.gap_rows(src, body, np.array([0, 1]), cfg, steady, sigma)):
            for i, ks, w, target in rows:
                assert np.all(w > 0.0) and np.all(target >= cfg.obj_margin + objects.SNAP_CLEAR - 1e-15)
                for b in np.unique(body[ks]):
                    assert w[body[ks] == b].sum() <= cfg.w_obj_gap * (1.0 + 1e-12)           # whatever its slot count


@pytest.mark.parametrize("seed", SEEDS)
def test_steadiness_is_a_weight_and_does_not_depend_on_the_world_frame(seed):
    rng = np.random.default_rng(seed)
    T, K = 14, 10
    pos, quat, rot = _motion(rng, T)
    o = _hull(rng, T, pos, quat)
    tg = np.stack([rot[t].apply(o.samples(K, seed)) + pos[t] for t in range(T)])
    g = objects.steadiness(objects.SourceDistances(tg, (o,), np.inf), (o,), 30.0, CFG)[0]
    assert g.shape == (T, K) and np.all(g > 0.0) and np.all(g <= 1.0)
    A, b = Rotation.random(random_state=seed), rng.normal(size=3)                             # another world frame
    o2 = objects.SceneObject("o", o.points, A.apply(pos) + b, (A * rot).as_quat()[:, [3, 0, 1, 2]])
    g2 = objects.steadiness(objects.SourceDistances(A.apply(tg.reshape(-1, 3)).reshape(tg.shape) + b, (o2,), np.inf),
                            (o2,), 30.0, CFG)[0]
    assert np.allclose(g, g2, atol=1e-9)
    still = objects.SceneObject("o", o.points, np.tile(pos[:1], (T, 1)), np.tile(quat[:1], (T, 1)))
    assert np.allclose(objects.steadiness(objects.SourceDistances(tg, (still,), np.inf), (still,), 30.0, CFG)[0], 1.0)


@pytest.mark.parametrize("seed", SEEDS)
def test_smoothed_poses_are_rotations_and_ignore_the_sign_of_a_quaternion(seed):
    rng = np.random.default_rng(seed)
    T = 20
    pos, quat, _ = _motion(rng, T, turn=3.0)
    o = _hull(rng, T, pos, quat)
    s = objects.smoothed(o, 1.5)
    assert np.allclose(np.linalg.norm(s.quat, axis=1), 1.0) and s is not o and np.allclose(o.quat, quat, atol=1e-15)
    flipped = objects.SceneObject("o", o.points, pos, quat * rng.choice([-1.0, 1.0], size=(T, 1)))
    assert np.allclose(objects.smoothed(flipped, 1.5).rot, s.rot, atol=1e-12)                 # q and -q: one rotation
    assert (Rotation.from_matrix(s.rot).inv() * Rotation.from_matrix(o.rot)).magnitude().max() < 0.5
    still = objects.SceneObject("o", o.points, np.tile(pos[:1], (T, 1)), np.tile(quat[:1], (T, 1)))
    assert np.allclose(objects.smoothed(still, 3.0).rot, still.rot) and objects.smoothed(o, 0.0) is o


@pytest.mark.parametrize("seed", SEEDS)
def test_ground_gap_rows_average_source_heights_of_frames_in_contact_only(seed):
    rng = np.random.default_rng(seed)
    T, K = 30, 9
    body = np.arange(K) % 3
    height = np.abs(rng.normal(size=(T, K))) * 0.02
    height[:rng.integers(1, 8), body == 0] = 0.2          # body 0 starts in the air
    height[rng.integers(10, 15):rng.integers(16, 22), body == 1] = 0.2                       # body 1 steps
    for cfg in (SqpConfig(w_ground_gap=50.0), SqpConfig(w_ground_gap=50.0, obj_smooth=0.0)):
        gap = objects.ground_gap_rows(None, height, body, 30.0, cfg)
        f = contacts.fade(height, cfg.contact_full, cfg.contact_zero)
        for t in range(T):
            assert sorted(body[r[1][0]] for r in gap[t]) == np.unique(body[f[t] > 0]).tolist()    # one row per body
            for i, ks, w, target, coef in gap[t]:
                on = (f > 0) & (body == body[ks[0]])
                assert i == -1 and np.isclose(coef.sum(), 1.0) and np.all(coef > 0) and 0 < w <= cfg.w_ground_gap
                assert height[on].min() - 1e-12 <= target <= height[on].max() + 1e-12        # no height out of contact
    assert objects.ground_gap_rows(None, height, body, 30.0, CFG) is None                    # off by default
    cost, lin = objects.gap_cost(gap[T - 1], T - 1, np.zeros((K, 3)), (), ground.FLOOR, CFG.contact_delta)
    assert cost >= 0.0 and all(one and np.allclose(n[:, :2], 0.0) for _, n, _, _, one in lin)


@pytest.mark.parametrize("seed", SEEDS)
def test_mesh_energy_is_zero_on_the_source_and_blind_to_a_shift_only_without_fixed_vertices(seed):
    rng = np.random.default_rng(seed)
    T, K = 2, 50
    tg = rng.uniform(-0.3, 0.3, size=(T, K, 3)) + [0, 0, 1.0]
    L = mesh.laplacian(tg[0])
    assert np.abs(L @ np.ones(K)).max() < 1e-12 and np.allclose(L.diagonal(), 1.0)          # rows sum to zero
    assert np.allclose(mesh.farthest_points(tg[0], 0), np.arange(K)) and len(set(mesh.farthest_points(tg[0], 20))) == 20
    o = _hull(rng, T, np.tile([0.6, 0.0, 1.0], (T, 1)))
    shift = np.tile(rng.normal(size=3) * 0.05, (20, 1))
    free = mesh.InteractionMesh(tg, (), ground.FLOOR, SqpConfig(mesh_slots=20, mesh_ground=False))
    held = mesh.InteractionMesh(tg, (o,), ground.FLOOR, SqpConfig(mesh_slots=20))
    for t in range(T):
        assert free.energy(t, np.zeros((20, 3)))[0] == 0.0 and held.energy(t, np.zeros((20, 3)))[0] == 0.0
        assert free.energy(t, shift)[0] < 1e-20 < held.energy(t, shift)[0]
        d = rng.normal(size=(20, 3)) * 0.01                                                  # the energy is quadratic
        assert np.isclose(held.energy(t, 2.0 * d)[0], 4.0 * held.energy(t, d)[0])


@pytest.mark.parametrize("seed", SEEDS)
def test_object_rows_on_a_resting_object_are_the_ground_rows_of_its_surface(seed):
    rng = np.random.default_rng(seed)
    T, K = 5, 8
    box = np.array([[x, y, z] for x in (-1.0, 1.0) for y in (-1.0, 1.0) for z in (-0.5, 0.0)])  # top face at z = 0
    o = objects.SceneObject("slab", box, np.zeros((T, 3)), np.tile([1.0, 0, 0, 0], (T, 1)))
    tg = np.concatenate([rng.uniform(-0.5, 0.5, size=(T, K, 2)), rng.uniform(0.0, 0.02, size=(T, K, 1))], axis=2)
    body = np.arange(K) % 2
    cfg = SqpConfig(obj_contact_full=CFG.contact_full, obj_contact_zero=CFG.contact_zero, obj_jerk=0.0,
                    w_obj_contact=CFG.w_contact)
    a = objects.contact_rows(objects.SourceDistances(tg, (o,), np.inf), (o,), body, 30.0, cfg)
    b = contacts.contact_rows(tg, ground.FLOOR, body, 30.0, cfg)
    for t in range(T - 1):
        assert np.array_equal(a.slots[t], b.slots[t]) and np.allclose(a.fade[t], b.fade[t])
        assert np.array_equal(a.planted[t], b.planted[t]) and np.allclose(a.weight[t], b.weight[t])
        # the same displacement along the surface, whatever pair of tangents spans it
        da = np.einsum("kij,ki->kj", a.tangent[t], a.disp[t])
        db = np.einsum("kij,ki->kj", b.tangent[t], b.disp[t])
        assert np.allclose(da, db, atol=1e-12)
