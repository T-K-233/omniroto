"""The contact rule (contacts.py): contact rows, their tangent directions, height fade and speed gate, and the Huber
function with its quadratic model."""
import numpy as np
import pytest

from roto import ground
from roto.retarget import SqpConfig, contacts

CFG = SqpConfig()   # contact_full 1 cm, contact_zero 3 cm, contact_speed 2 cm/s


def _rows(tg, body, boxes=ground.FLOOR):
    """(slots, tangent, disp, fade) of the contact rows of the (T, K, 3) targets ``tg`` at 30 fps."""
    return contacts.contact_rows(tg, boxes, body, 30.0, CFG)[1:5]


def test_contact_rows_copy_slide_and_pin_noise():
    T = 6
    # slots 0, 1 on body 7 planted with position noise of at most 0.15 mm per axis (each slot at most 1.3 cm/s, under
    # the 2 cm/s gate); slot 2 on body 9 slides 1 mm/frame (3 cm/s, over the gate); slot 3 on body 9 airborne
    tg = np.zeros((T, 4, 3))
    tg[:, 0:2, :2] = np.random.default_rng(0).uniform(-1.5e-4, 1.5e-4, size=(T, 2, 2))
    tg[:, 2, 0] = np.arange(T) * 0.001
    tg[:, 3, 2] = 0.1
    body = np.array([7, 7, 9, 9])
    rows = contacts.contact_rows(tg, ground.FLOOR, body, 30.0, CFG)
    assert np.array_equal(rows.height, tg[..., 2])   # the floor plane: the height of the source slot, to the bit
    slots, tan, disp, wts = rows[1:5]
    assert len(slots) == len(tan) == len(disp) == len(wts) == T - 1
    for t in range(T - 1):
        assert slots[t].tolist() == [0, 1, 2]
        assert np.all(wts[t] == 1.0)
        assert np.array_equal(tan[t], np.broadcast_to(np.eye(3)[:2], (3, 2, 3)))   # floor plane: x and y rows
        assert np.all(disp[t][:2] == 0.0)                       # planted body: noise zeroed
        assert np.allclose(disp[t][2], [0.001, 0.0])            # sliding body: horizontal source displacement copied
    # a slot leaving contact at t+1 has no row over that interval
    tg[4:, 2, 2] = 0.05
    slots = _rows(tg, body)[0]
    assert slots[2].tolist() == [0, 1, 2] and slots[3].tolist() == [0, 1] and slots[4].tolist() == [0, 1]
    # a slot within the fade band: the higher of the two source heights sets its weight
    tg2 = np.zeros((3, 1, 3))
    tg2[:, 0, 2] = [0.015, 0.005, 0.0]
    slots, tan, disp, wts = _rows(tg2, np.array([1]))
    assert np.allclose(wts[0], [0.84375]) and np.allclose(wts[1], [1.0])
    assert tan[0].shape == (1, 2, 3) and disp[0].shape == (1, 2)
    # one frame: no intervals
    assert _rows(tg2[:1], np.array([1])) == ([], [], [], [])


def test_a_slot_sliding_down_a_block_side_gets_a_vertical_row_and_none_along_the_face_normal():
    """A source slot 5 mm off the -x side of a block slides 1 cm per frame down and 2 mm per frame along the side and
    0.5 mm per frame toward the face: its rows lie in the side (one vertical, one horizontal along it), none along the
    face normal, and they copy the vertical and along-side displacement."""
    block = np.array([[0.0, -1.0, -1.0, 1.0, 1.0, 0.5]])
    T = 5
    tg = np.zeros((T, 1, 3))
    tg[:, 0] = np.stack([-0.007 + 0.0005 * np.arange(T), 0.002 * np.arange(T), 0.4 - 0.01 * np.arange(T)], axis=1)
    slots, tan, disp, wts = _rows(tg, np.array([1]), block)
    for t in range(T - 1):
        assert slots[t].tolist() == [0] and wts[t][0] == 1.0
        rows = tan[t][0]
        assert np.allclose(rows @ [1.0, 0.0, 0.0], 0.0)                      # no row along the face normal
        assert np.allclose(np.abs(rows), [[0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])  # along the side, and vertical
        assert np.allclose(np.abs(disp[t][0]), [0.002, 0.01])                  # copied along the side and down


def test_tangents_are_orthonormal_and_span_the_plane_normal_to_the_ground():
    n = np.random.default_rng(3).normal(size=(500, 3))
    n /= np.linalg.norm(n, axis=1, keepdims=True)
    n = np.concatenate([n, np.eye(3), -np.eye(3)])
    t = contacts.tangents(n)
    assert np.allclose(np.einsum("kij,klj->kil", t, t), np.eye(2), atol=1e-12)
    assert np.allclose(np.einsum("kij,kj->ki", t, n), 0.0, atol=1e-12)
    assert np.allclose(np.cross(t[:, 0], t[:, 1]), n, atol=1e-12)


def test_fade_gate_ignores_faded_slots():
    # one body, three slots: two planted at 5 mm, one moving fast (0.9 m/s) at height h3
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
            # full weight: body mean speed 0.3 m/s, the displacement is copied; faded (weight ~1e-4): the planted
            # slots govern and the gate zeroes the body
            assert (np.abs(disp[t]).max() > 0) == moves


def test_the_speed_gate_copies_a_turn_on_the_spot():
    """One body, four slots on a 10 cm x 4 cm patch on the ground, turning about the patch centroid at 60 deg/s: the
    slots move at 5.6 cm/s, over the 2 cm/s gate, with a zero mean displacement; every slot copies its own."""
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
    # second derivative: w / delta inside, 0 outside; the model curvature is w / delta inside, w / |r0| outside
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

