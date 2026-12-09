import numpy as np
import pytest

from roto import ground
from roto.retarget import SqpConfig, contacts

CFG = SqpConfig()


def _rows(tg, body, boxes=ground.FLOOR):
    return contacts.contact_rows(tg, boxes, body, 30.0, CFG)[1:5]


def test_contact_rows_copy_slide_and_pin_noise():
    T = 6
    tg = np.zeros((T, 4, 3))
    tg[:, 0:2, :2] = np.random.default_rng(0).uniform(-1.5e-4, 1.5e-4, size=(T, 2, 2))
    tg[:, 2, 0] = np.arange(T) * 0.001
    tg[:, 3, 2] = 0.1
    body = np.array([7, 7, 9, 9])
    rows = contacts.contact_rows(tg, ground.FLOOR, body, 30.0, CFG)
    assert np.array_equal(rows.height, tg[..., 2])
    slots, tan, disp, wts = rows[1:5]
    assert len(slots) == len(tan) == len(disp) == len(wts) == T - 1
    for t in range(T - 1):
        assert slots[t].tolist() == [0, 1, 2]
        assert np.all(wts[t] == 1.0)
        assert np.array_equal(tan[t], np.broadcast_to(np.eye(3)[:2], (3, 2, 3)))
        assert np.all(disp[t][:2] == 0.0)
        assert np.allclose(disp[t][2], [0.001, 0.0])
    tg[4:, 2, 2] = 0.05
    slots = _rows(tg, body)[0]
    assert slots[2].tolist() == [0, 1, 2] and slots[3].tolist() == [0, 1] and slots[4].tolist() == [0, 1]
    tg2 = np.zeros((3, 1, 3))
    tg2[:, 0, 2] = [0.015, 0.005, 0.0]
    slots, tan, disp, wts = _rows(tg2, np.array([1]))
    assert np.allclose(wts[0], [0.84375]) and np.allclose(wts[1], [1.0])
    assert tan[0].shape == (1, 2, 3) and disp[0].shape == (1, 2)
    assert _rows(tg2[:1], np.array([1])) == ([], [], [], [])


def test_a_slot_sliding_down_a_block_side_gets_a_vertical_row_and_none_along_the_face_normal():
    block = np.array([[0.0, -1.0, -1.0, 1.0, 1.0, 0.5]])
    T = 5
    tg = np.zeros((T, 1, 3))
    tg[:, 0] = np.stack([-0.007 + 0.0005 * np.arange(T), 0.002 * np.arange(T), 0.4 - 0.01 * np.arange(T)], axis=1)
    slots, tan, disp, wts = _rows(tg, np.array([1]), block)
    for t in range(T - 1):
        assert slots[t].tolist() == [0] and wts[t][0] == 1.0
        rows = tan[t][0]
        assert np.allclose(rows @ [1.0, 0.0, 0.0], 0.0)
        assert np.allclose(np.abs(rows), [[0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
        assert np.allclose(np.abs(disp[t][0]), [0.002, 0.01])


def test_tangents_are_orthonormal_and_span_the_plane_normal_to_the_ground():
    n = np.random.default_rng(3).normal(size=(500, 3))
    n /= np.linalg.norm(n, axis=1, keepdims=True)
    n = np.concatenate([n, np.eye(3), -np.eye(3)])
    t = contacts.tangents(n)
    assert np.allclose(np.einsum("kij,klj->kil", t, t), np.eye(2), atol=1e-12)
    assert np.allclose(np.einsum("kij,kj->ki", t, n), 0.0, atol=1e-12)
    assert np.allclose(np.cross(t[:, 0], t[:, 1]), n, atol=1e-12)


def test_fade_gate_ignores_faded_slots():
    T = 3
    tg = np.zeros((T, 3, 3))
    tg[:, 0, 2] = tg[:, 1, 2] = 0.005
    tg[:, 2, 0] = np.arange(T) * 0.03
    for h3, moves in ((0.005, True), (0.0299, False)):
        tg[:, 2, 2] = h3
        slots, _, disp, wts = _rows(tg, np.zeros(3, dtype=int))
        for t in range(T - 1):
            assert slots[t].tolist() == [0, 1, 2]
            assert np.allclose(wts[t], contacts.fade([0.005, 0.005, h3], 0.01, 0.03))
            assert (np.abs(disp[t]).max() > 0) == moves


def test_the_speed_gate_copies_a_turn_on_the_spot():
    T, fps = 5, 30.0
    rest = np.array([[0.05, 0.02, 0.0], [0.05, -0.02, 0.0], [-0.05, 0.02, 0.0], [-0.05, -0.02, 0.0]])
    a = np.radians(60.0) / fps * np.arange(T)
    c, s = np.cos(a)[:, None], np.sin(a)[:, None]
    tg = np.zeros((T, 4, 3))
    tg[..., 0], tg[..., 1] = c * rest[:, 0] - s * rest[:, 1], s * rest[:, 0] + c * rest[:, 1]
    d = _rows(tg, np.zeros(4, dtype=int))[2]
    for t in range(T - 1):
        step = tg[t + 1, :, :2] - tg[t, :, :2]
        assert np.linalg.norm(step.mean(axis=0)) < 1e-12 and np.linalg.norm(step, axis=1).min() * fps > 0.05
        assert np.array_equal(d[t], step)


def test_fade():
    assert np.allclose(contacts.fade(np.array([-0.01, 0.0, 0.01, 0.02, 0.03, 0.05]), 0.01, 0.03), [1, 1, 1, 0.5, 0, 0])
    assert np.all(np.diff(contacts.fade(np.linspace(0.0, 0.04, 401), 0.01, 0.03)) <= 1e-15)


@pytest.mark.parametrize("r0", [0.0013, -0.0041, 0.012, -0.03])
def test_huber_gradient_matches_finite_differences(r0):
    w, delta, h = np.array([1e3]), 0.005, 1e-7
    val, grad, curv = contacts.huber(np.array([r0]), w, delta)
    vp = contacts.huber(np.array([r0 + h]), w, delta)[0]
    vm = contacts.huber(np.array([r0 - h]), w, delta)[0]
    assert abs((vp - vm)[0] / (2 * h) - grad[0]) <= 1e-6 * max(1.0, abs(grad[0]))
    inside = abs(r0) <= delta
    assert np.isclose(val[0], w * r0 * r0 / (2 * delta) if inside else w * (abs(r0) - delta / 2), rtol=1e-12)
    fd2 = (vp[0] - 2 * val[0] + vm[0]) / (h * h)
    if inside:
        assert np.isclose(fd2, w / delta, rtol=1e-3) and np.isclose(curv[0], w / delta)
    else:
        assert abs(fd2) < 1e-3 * w / delta and np.isclose(curv[0], w / abs(r0))


def test_huber_model_majorises_and_is_continuous():
    w, delta = np.array([1e3]), 0.005
    s = np.linspace(-0.05, 0.05, 2001)
    for r0 in (-0.02, -0.006, -0.002, 0.0, 0.003, 0.009):
        v0, g0, c0 = contacts.huber(np.array([r0]), w, delta)
        assert np.all(v0 + g0 * s + 0.5 * c0 * s * s >= contacts.huber(r0 + s, np.full_like(s, w[0]), delta)[0] - 1e-9)
    for side in (delta, -delta):
        a = contacts.huber(np.array([side - np.sign(side) * 1e-12]), w, delta)
        b = contacts.huber(np.array([side + np.sign(side) * 1e-12]), w, delta)
        for x, y in zip(a, b):
            assert np.isclose(x[0], y[0], rtol=1e-6)
