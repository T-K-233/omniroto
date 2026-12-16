import mujoco
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from roto import ground
from roto.omni import OmniConfig, mesh, objects

CFG = OmniConfig()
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
    rng = np.random.default_rng(0)
    p = rng.uniform(-0.5, 0.5, size=(200, 3))
    d, n = o.signed_distance(p)
    out = d > 1e-3
    for a in range(3):
        e = np.zeros(3)
        e[a] = 1e-6
        fd = (o.signed_distance(p + e)[0] - o.signed_distance(p - e)[0]) / 2e-6
        assert np.allclose(fd[out], n[out, a], atol=1e-5)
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
    local = np.array([[0.21, 0.0, 0.0], [0.0, 0.11, 0.0], [0.0, 0.0, 0.06], [0.0, 0.0, 0.5]])
    tg = np.stack([rot[t].apply(local) + pos[t] for t in range(T)])
    tg[:, 2] += np.stack([rot[t].apply([0.02 * t, 0.0, 0.0]) for t in range(T)])
    body = np.array([3, 3, 4, 4])
    src = objects.SourceDistances(tg, (o,), np.inf)
    assert np.allclose(src.h[0][:, :3], [0.01, 0.01, 0.01]) and np.allclose(src.h[0][:, 3], 0.45)
    rows = objects.contact_rows(src, (o,), body, 30.0, OmniConfig(obj_jerk=0.0))
    for t in range(T - 1):
        assert rows.slots[t].tolist() == [0, 1, 2]
        assert rows.planted[t].tolist() == [True, True, False]
        assert np.allclose(rows.weight[t], CFG.w_obj_contact)
        r = rows.disp[t] - (np.einsum("kij,kj->ki", rows.tangent_next[t], tg[t + 1, rows.slots[t]])
                            - np.einsum("kij,kj->ki", rows.tangent[t], tg[t, rows.slots[t]]))
        assert np.abs(r).max() < 1e-12
    moved = tg.copy()
    moved[1:, 0] += np.stack([rot[t].apply([0.0, 0.01, 0.0]) for t in range(1, T)])
    r = rows.disp[0] - (np.einsum("kij,kj->ki", rows.tangent_next[0], moved[1, rows.slots[0]])
                        - np.einsum("kij,kj->ki", rows.tangent[0], moved[0, rows.slots[0]]))
    assert np.isclose(np.linalg.norm(r[0]), 0.01) and np.abs(r[1:]).max() < 1e-12


def test_gap_rows_snap_the_end_bodies_and_share_the_weight():
    T = 2
    o = _box(T)
    tg = np.zeros((T, 43, 3))
    tg[:, 0], tg[:, 1] = [0.21, 0, 0], [0.23, 0.05, 0]
    tg[:, 2:42] = np.column_stack([np.linspace(-0.1, 0.1, 40), np.zeros(40), np.full(40, 0.07)])
    tg[:, 42] = [0.0, 0.0, 1.0]
    body = np.r_[5, 5, np.full(40, 6), 6]
    src = objects.SourceDistances(tg, (o,), np.inf)
    floor = CFG.obj_margin + objects.SNAP_CLEAR
    (i, ks, w, target), = objects.gap_rows(src, body, np.array([5]), CFG)[0]
    assert i == 0 and ks.tolist() == list(range(42))
    assert np.allclose(target[:2], [floor, floor + 0.02])
    assert np.allclose(target[2:], 0.02)
    assert np.allclose(w[:2], 0.5 * CFG.w_obj_gap) and np.isclose(w[2:].sum(), CFG.w_obj_gap)
    (_, _, _, plain), = objects.gap_rows(src, body, np.array([5]), OmniConfig(obj_snap=False))[0]
    assert np.allclose(plain[:2], [0.01, 0.03])


def test_a_body_with_fixed_children_is_an_end_body():
    model = mujoco.MjModel.from_xml_string("""
        <mujoco><worldbody><body name="root"><freejoint/><geom size=".1"/>
          <body name="arm"><joint/><geom size=".1"/>
            <body name="hand"><joint/><geom size=".1"/><body name="tool"><geom size=".1"/></body></body>
          </body>
        </body></worldbody></mujoco>""")
    assert [model.body(b).name for b in objects.end_bodies(model)] == ["hand"]


def test_a_holding_body_touches_the_nearest_object_it_holds():
    T, gap = 3, np.array([0.08, 0.20, 0.30])
    tg = np.zeros((T, 2, 3))
    tg[:, 0, 0], tg[:, 1, 0] = 0.2 + gap, 0.25 + gap
    near, far = _box(T), _box(T, np.tile([-0.05, 0.0, 0.0], (T, 1)))
    near.holds = far.holds = {5: np.ones(T)}
    src = objects.SourceDistances(tg, (near, far), np.inf)
    objects.hold(src, (near, far), np.array([5, 5]), CFG, 0.0)
    floor = CFG.obj_margin + objects.SNAP_CLEAR
    assert np.allclose(src.h[0][0], [floor, floor + 0.05]) and np.allclose(src.h[0][2], [0.30, 0.35])
    assert floor < src.h[0][1, 0] < 0.20
    assert np.allclose(src.h[1], gap[:, None] + [0.05, 0.10])


def test_laplacian_rows_and_the_rigid_motion_of_the_mesh():
    rng = np.random.default_rng(2)
    p = rng.normal(size=(30, 3))
    L = mesh.laplacian(p)
    assert np.allclose(L @ np.ones(30), 0.0) and np.allclose(L.diagonal(), 1.0)
    assert np.allclose(L @ (p + [0.3, -0.2, 0.1]), L @ p)


def test_interaction_mesh_energy_is_zero_on_the_source_and_sees_the_object():
    T = 3
    rng = np.random.default_rng(3)
    tg = np.tile(rng.uniform(-0.3, 0.3, size=(40, 3)) + [0, 0, 1.0], (T, 1, 1))
    o = _box(T, np.tile([0.5, 0.0, 1.0], (T, 1)))
    cfg = OmniConfig(mesh_slots=16, mesh_obj_samples=20)
    im = mesh.InteractionMesh(tg, (o,), ground.FLOOR, cfg)
    assert len(im.sel) == 16 and all(L.shape[1] == 16 for L in im.L) and all(n > 20 for n in im.n_fixed)
    assert im.energy(0, np.zeros((16, 3)))[0] == 0.0
    shift = np.tile([0.05, 0.0, 0.0], (16, 1))
    assert im.energy(0, shift)[0] > 1e-5
    free = mesh.InteractionMesh(tg, (), ground.FLOOR, OmniConfig(mesh_slots=16, mesh_ground=False))
    assert free.energy(0, shift)[0] < 1e-20 and free.n_fixed[0] == 0


def test_stance_and_object_margin_are_checked():
    with pytest.raises(ValueError, match="stance"):
        OmniConfig(stance="rigid")
    with pytest.raises(ValueError, match="obj_margin"):
        OmniConfig(obj_margin=0.02)


def test_a_jump_of_the_object_pose_lowers_the_row_weights():
    T = 12
    pos = np.column_stack([np.linspace(0.0, 0.3, T), np.zeros(T), np.full(T, 1.0)])
    tg = (pos[:, None] + [[0.21, 0.0, 0.0]])
    src = objects.SourceDistances(tg, (_box(T, pos),), np.inf)
    assert np.allclose(objects.steadiness(src, (_box(T, pos),), 30.0, CFG)[0], 1.0)
    jump = pos.copy()
    jump[6] += [0.0, 0.03, 0.0]
    o = _box(T, jump)
    g = objects.steadiness(objects.SourceDistances(tg, (o,), np.inf), (o,), 30.0, CFG)[0][:, 0]
    assert g[3:9].max() < 0.05 and np.allclose(g[:2], 1.0) and np.allclose(g[-1:], 1.0)
    assert np.allclose(objects.steadiness(src, (o,), 30.0, OmniConfig(obj_jerk=0.0))[0], 1.0)


def test_ground_gap_rows_hold_a_stance_foot_down(tmp_path):
    import conftest
    from roto import omni
    prob = conftest.fixture_problem(tmp_path, conftest.robot())
    q, info = omni.solve(prob, OmniConfig(max_iter=2, w_mesh=0.0))
    assert info["n_gap_rows"] > 0 and np.isfinite(q).all() and info["final"]["gap"] >= 0.0
    assert omni.solve(prob, OmniConfig(max_iter=2, w_mesh=0.0, w_ground_gap=0.0))[1]["n_gap_rows"] == 0
