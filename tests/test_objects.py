"""Scene objects (objects.py) and the interaction mesh (mesh.py): the hull distance, the object contact rows, the gap
rows and the Laplacian matrix."""
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from roto import ground
from roto.retarget import SqpConfig, mesh, objects

CFG = SqpConfig()   # obj_contact_full 4 cm, obj_contact_zero 8 cm, obj_margin 2 mm
BOX = np.array([[x, y, z] for x in (-0.2, 0.2) for y in (-0.1, 0.1) for z in (-0.05, 0.05)])


def _box(T, pos=None, quat=None):
    pos = np.zeros((T, 3)) if pos is None else pos
    quat = np.tile([1.0, 0, 0, 0], (T, 1)) if quat is None else quat
    return objects.SceneObject("box", BOX, pos, quat)


def test_signed_distance_of_a_box():
    o = _box(1)
    x = np.array([[0.0, 0, 0], [0.3, 0, 0], [0.3, 0.2, 0], [0.3, 0.2, 0.15], [0.0, 0.0, 0.04]])
    d, n = o.signed_distance(x)
    assert np.allclose(d, [-0.05, 0.1, 0.1 * np.sqrt(2), 0.1 * np.sqrt(3), -0.01])
    assert np.allclose(n[1], [1, 0, 0]) and np.allclose(n[2], np.array([1, 1, 0]) / np.sqrt(2))
    assert np.allclose(n[4], [0, 0, 1])
    # the gradient is the derivative of the distance, outside the hull
    rng = np.random.default_rng(0)
    p = rng.uniform(-0.5, 0.5, size=(200, 3))
    d, n = o.signed_distance(p)
    out = d > 1e-3
    for a in range(3):
        e = np.zeros(3)
        e[a] = 1e-6
        fd = (o.signed_distance(p + e)[0] - o.signed_distance(p - e)[0]) / 2e-6
        assert np.allclose(fd[out], n[out, a], atol=1e-5)
    # a point at or past the reach reads a lower bound of its distance
    far = o.signed_distance(np.array([[1.0, 1.0, 1.0]]), reach=0.3)[0]
    assert 0.3 <= far[0] <= o.signed_distance(np.array([[1.0, 1.0, 1.0]]))[0][0]


def test_hull_of_a_dense_mesh_keeps_the_box():
    rng = np.random.default_rng(1)
    pts = np.vstack([BOX, rng.uniform(-1, 1, size=(2000, 3)) * [0.2, 0.1, 0.05]])
    o = objects.SceneObject("dense", pts, np.zeros((1, 3)), np.array([[1.0, 0, 0, 0]]))
    assert np.allclose(o.vertices.min(axis=0), [-0.2, -0.1, -0.05])
    assert np.allclose(o.vertices.max(axis=0), [0.2, 0.1, 0.05])
    s = o.samples(500)
    assert np.abs(o.signed_distance(s)[0]).max() < 1e-9


def test_object_contact_rows_vanish_on_the_source_and_pin_a_held_object():
    T = 5
    rot = Rotation.from_rotvec(np.outer(np.linspace(0.0, 0.4, T), [0.0, 0.0, 1.0]))
    pos = np.column_stack([np.linspace(0.0, 0.3, T), np.zeros(T), np.full(T, 1.0)])
    o = _box(T, pos, rot.as_quat()[:, [3, 0, 1, 2]])
    # slots 0, 1 (body 3) ride on the object; slot 2 (body 4) slides along its top; slot 3 (body 4) is far away
    local = np.array([[0.21, 0.0, 0.0], [0.0, 0.11, 0.0], [0.0, 0.0, 0.06], [0.0, 0.0, 0.5]])
    tg = np.stack([rot[t].apply(local) + pos[t] for t in range(T)])
    tg[:, 2] += np.stack([rot[t].apply([0.02 * t, 0.0, 0.0]) for t in range(T)])
    body = np.array([3, 3, 4, 4])
    src = objects.SourceDistances(tg, (o,), np.inf)
    assert np.allclose(src.h[0][:, :3], [0.01, 0.01, 0.01]) and np.allclose(src.h[0][:, 3], 0.45)
    rows = objects.contact_rows(src, (o,), body, 30.0, SqpConfig(obj_jerk=0.0))
    for t in range(T - 1):
        assert rows.slots[t].tolist() == [0, 1, 2]
        assert rows.planted[t].tolist() == [True, True, False]
        assert np.allclose(rows.weight[t], CFG.w_obj_contact)
        # the residual of the source itself: zero, for the held slots and for the sliding slot
        r = rows.disp[t] - (np.einsum("kij,kj->ki", rows.tangent_next[t], tg[t + 1, rows.slots[t]])
                            - np.einsum("kij,kj->ki", rows.tangent[t], tg[t, rows.slots[t]]))
        assert np.abs(r).max() < 1e-12
    # a robot hand that lets the object slide 1 cm along x of the object has that residual
    moved = tg.copy()
    moved[1:, 0] += np.stack([rot[t].apply([0.0, 0.01, 0.0]) for t in range(1, T)])
    r = rows.disp[0] - (np.einsum("kij,kj->ki", rows.tangent_next[0], moved[1, rows.slots[0]])
                        - np.einsum("kij,kj->ki", rows.tangent[0], moved[0, rows.slots[0]]))
    assert np.isclose(np.linalg.norm(r[0]), 0.01) and np.abs(r[1:]).max() < 1e-12


def test_gap_rows_snap_the_end_bodies_and_share_the_weight():
    T = 2
    o = _box(T)
    # body 5 (an end body): slots 1 cm and 3 cm off the +x face; body 6: forty slots 2 cm over the top; one slot far
    tg = np.zeros((T, 43, 3))
    tg[:, 0], tg[:, 1] = [0.21, 0, 0], [0.23, 0.05, 0]
    tg[:, 2:42] = np.column_stack([np.linspace(-0.1, 0.1, 40), np.zeros(40), np.full(40, 0.07)])
    tg[:, 42] = [0.0, 0.0, 1.0]
    body = np.r_[5, 5, np.full(40, 6), 6]
    src = objects.SourceDistances(tg, (o,), np.inf)
    floor = CFG.obj_margin + objects.SNAP_CLEAR
    (i, ks, w, target), = objects.gap_rows(src, body, np.array([5]), CFG)[0]
    assert i == 0 and ks.tolist() == list(range(42))
    assert np.allclose(target[:2], [floor, floor + 0.02])   # the hand snaps on, its slots keep their offsets
    assert np.allclose(target[2:], 0.02)                    # the other body keeps its source distance
    # a body weighs w_obj_gap whatever its slot count
    assert np.allclose(w[:2], 0.5 * CFG.w_obj_gap) and np.isclose(w[2:].sum(), CFG.w_obj_gap)
    (_, _, _, plain), = objects.gap_rows(src, body, np.array([5]), SqpConfig(obj_snap=False))[0]
    assert np.allclose(plain[:2], [0.01, 0.03])


def test_laplacian_rows_and_the_rigid_motion_of_the_mesh():
    rng = np.random.default_rng(2)
    p = rng.normal(size=(30, 3))
    L = mesh.laplacian(p)
    assert np.allclose(L @ np.ones(30), 0.0) and np.allclose(L.diagonal(), 1.0)
    assert np.allclose(L @ (p + [0.3, -0.2, 0.1]), L @ p)   # a translation leaves the Laplacian coordinates


def test_interaction_mesh_energy_is_zero_on_the_source_and_sees_the_object():
    T = 3
    rng = np.random.default_rng(3)
    tg = np.tile(rng.uniform(-0.3, 0.3, size=(40, 3)) + [0, 0, 1.0], (T, 1, 1))
    o = _box(T, np.tile([0.5, 0.0, 1.0], (T, 1)))
    cfg = SqpConfig(mesh_slots=16, mesh_obj_samples=20)
    im = mesh.InteractionMesh(tg, (o,), ground.FLOOR, cfg)
    assert len(im.sel) == 16 and all(L.shape[1] == 16 for L in im.L) and all(n > 20 for n in im.n_fixed)
    assert im.energy(0, np.zeros((16, 3)))[0] == 0.0
    # moving every slot by one vector is no rigid motion of the mesh: the object and the floor stay
    shift = np.tile([0.05, 0.0, 0.0], (16, 1))
    assert im.energy(0, shift)[0] > 1e-5
    free = mesh.InteractionMesh(tg, (), ground.FLOOR, SqpConfig(mesh_slots=16, mesh_ground=False))
    assert free.energy(0, shift)[0] < 1e-20 and free.n_fixed[0] == 0


def test_stance_value_is_checked():
    from roto.retarget import contacts
    with pytest.raises(ValueError):
        contacts.contact_rows(np.zeros((3, 2, 3)), ground.FLOOR, np.array([1, 1]), 30.0, SqpConfig(stance="rigid"))


def test_a_jump_of_the_object_pose_lowers_the_row_weights():
    T = 12
    pos = np.column_stack([np.linspace(0.0, 0.3, T), np.zeros(T), np.full(T, 1.0)])   # carried at 0.8 m/s
    tg = (pos[:, None] + [[0.21, 0.0, 0.0]])
    src = objects.SourceDistances(tg, (_box(T, pos),), np.inf)
    assert np.allclose(objects.steadiness(src, (_box(T, pos),), 30.0, CFG)[0], 1.0)
    jump = pos.copy()
    jump[6] += [0.0, 0.03, 0.0]   # one frame 3 cm off: a tracking jump
    o = _box(T, jump)
    g = objects.steadiness(objects.SourceDistances(tg, (o,), np.inf), (o,), 30.0, CFG)[0][:, 0]
    assert g[3:9].max() < 0.05 and np.allclose(g[:2], 1.0) and np.allclose(g[-1:], 1.0)
    assert np.allclose(objects.steadiness(src, (o,), 30.0, SqpConfig(obj_jerk=0.0))[0], 1.0)


def test_ground_gap_rows_hold_a_stance_foot_down(tmp_path):
    import conftest
    from roto.retarget import solve
    prob = conftest.fixture_problem(tmp_path, conftest.robot())
    q, info = solve(prob, SqpConfig(max_iter=2, w_ground_gap=100.0))
    assert info["n_gap_rows"] > 0 and np.isfinite(q).all() and info["final"]["gap"] >= 0.0
    assert solve(prob, SqpConfig(max_iter=2))[1]["n_gap_rows"] == 0
