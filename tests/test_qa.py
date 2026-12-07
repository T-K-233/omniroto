"""qa.py on synthetic trajectories of two box feet, on the floor plane and on a block; hull points and flags."""
import mujoco
import numpy as np
import pytest

from roto import kin
from roto.retarget import SqpConfig, qa

FPS = 30.0
T = 31
BOX = [(x, y, z) for x in (-0.1, 0.1) for y in (-0.04, 0.04) for z in (0.0, 0.05)]
FEET_XML = f"""
<mujoco>
  <asset><mesh name="box" vertex="{' '.join(f'{x} {y} {z}' for x, y, z in BOX)}"/></asset>
  <worldbody>
    <body name="left_foot"><freejoint/><geom type="mesh" mesh="box" contype="0" conaffinity="0"/></body>
    <body name="right_foot" pos="0 -0.3 0"><freejoint/><geom type="mesh" mesh="box" contype="0" conaffinity="0"/></body>
  </worldbody>
</mujoco>
"""
# four sole slots and one top slot on the left foot
SLOTS = dict(foot_body_names=np.array(["left_foot", "right_foot"]), body_names=np.array(["left_foot"] * 5),
             local_pos=np.array([[-0.08, -0.03, 0.0], [-0.08, 0.03, 0.0], [0.08, -0.03, 0.0], [0.08, 0.03, 0.0],
                                 [0.0, 0.0, 0.05]]))


@pytest.fixture(scope="module")
def model():
    return mujoco.MjModel.from_xml_string(FEET_XML)


def _qpos(left_pos, left_quat=None):
    """(T, 14) qpos: the left foot at ``left_pos`` (T, 3) with ``left_quat`` (T, 4 wxyz), the right foot planted."""
    q = np.zeros((T, 14))
    q[:, 0:3] = left_pos
    q[:, 3:7] = [1.0, 0.0, 0.0, 0.0] if left_quat is None else left_quat
    q[:, 7:10] = [0.0, -0.3, 0.0]
    q[:, 10] = 1.0
    return q


def _slots(model, q):
    """(T, K, 3) world positions of the SLOTS in the poses ``q``: the slot points of a source that moves as ``q``."""
    data = mujoco.MjData(model)
    bid = np.array([model.body(str(n)).id for n in SLOTS["body_names"]])
    out = np.empty((len(q), len(bid), 3))
    for t in range(len(q)):
        kin.forward(model, data, q[t])
        out[t] = kin.point_positions(data.xpos, data.xmat.reshape(-1, 3, 3), bid, SLOTS["local_pos"])[0]
    return out


def _metrics(model, robot_q, source_q):
    return qa.trajectory_metrics(model, robot_q, FPS, np.zeros((T, 2, 3)), np.zeros((T, 2, 3)), SLOTS,
                                 _slots(model, source_q))


def _slide(z=0.0):
    """(T, 3) positions sliding along +x at 0.5 m/s at height ``z``."""
    pos = np.zeros((T, 3))
    pos[:, 0] = 0.5 * np.arange(T) / FPS
    pos[:, 2] = z
    return pos


def test_planted_slot_stays(model):
    q = _qpos(np.zeros((T, 3)))
    m = _metrics(model, q, q)
    assert m["contact_steps"] == 4 * (T - 1)   # the four sole slots, the top slot is 5 cm up
    assert m["contact_disagree_cms_med"] < 1e-9 and m["contact_disagree_cms_p95"] < 1e-9
    assert m["ground_contact_steps"] == 2 * (T - 1) and m["ground_slip_cms_p95"] < 1e-9
    assert m["contact_slot_frames"] == 4 * T and m["hover_mm_p95"] < 1e-9


def test_sliding_source_copied_by_the_robot_on_the_floor_and_on_a_block(model):
    """On the top of a block 0.3 m high every contact metric equals its value on the floor plane, since heights are
    distances to the ground."""
    q = _qpos(_slide())
    m = _metrics(model, q, q)
    assert m["contact_disagree_cms_p95"] < 1e-6
    # sole centroids and (body, step) speeds: the left foot 50 cm/s, the planted right foot 0
    assert m["slip_cms"] == pytest.approx(25.0, abs=1e-6) and m["ground_slip_cms_mean"] == pytest.approx(25.0, abs=1e-6)
    assert m["ground_slip_cms_p95"] == pytest.approx(50.0, abs=1e-6)
    up = q.copy()
    up[:, [2, 9]] += 0.3
    joints = np.tile([0.0, 0.0, 0.3], (T, 2, 1))
    block = np.array([[-5.0, -5.0, -1.0, 5.0, 5.0, 0.3]])
    on_block = qa.trajectory_metrics(model, up, FPS, joints, joints, SLOTS, _slots(model, up), block)
    for k in ("slip_cms", "contact_disagree_cms_med", "contact_disagree_cms_p95", "hover_mm_med", "hover_mm_p95",
              "ground_slip_cms_mean", "ground_slip_cms_p95", "pen_max_mm"):
        assert on_block[k] == pytest.approx(m[k], abs=1e-6), k
    for k in ("contact_steps", "contact_slot_frames", "ground_contact_steps"):
        assert on_block[k] == m[k] > 0, k


def test_rolling_foot(model):
    phi = np.radians(np.arange(T) * 1.0)   # the foot rolls over its toe edge (x = +0.1), the heel rises
    pos = np.stack([0.1 - 0.1 * np.cos(phi), np.zeros(T), 0.1 * np.sin(phi)], axis=1)
    quat = np.stack([np.cos(phi / 2), np.zeros(T), np.sin(phi / 2), np.zeros(T)], axis=1)
    q = _qpos(pos, quat)
    m = _metrics(model, q, q)
    # the toe slots turn about the edge at about 1 cm/s, under the speed gate: copied, they move a planted foot
    assert m["contact_steps"] > 0 and 0.0 < m["contact_disagree_cms_p95"] < 100 * SqpConfig().contact_speed
    assert m["ground_contact_steps"] > T and m["ground_slip_cms_mean"] < 0.1 and m["ground_slip_cms_p95"] < 0.1


def test_robot_slides_under_a_planted_source(model):
    m = _metrics(model, _qpos(_slide()), _qpos(np.zeros((T, 3))))
    assert m["contact_disagree_cms_med"] == pytest.approx(50.0, abs=1e-6)
    assert m["ground_slip_cms_mean"] == pytest.approx(25.0, abs=1e-6) and m["ground_slip_cms_p95"] > 49.0


def test_a_robot_floating_above_the_ground_has_no_ground_contact(model):
    # the feet 8 mm above z = 0, beyond GROUND_BAND; the hover is 0 over a source as high and 8 mm over one on z = 0
    q = _qpos(_slide(z=0.008))
    q[:, 9] = 0.008
    m = _metrics(model, q, q)
    assert m["ground_contact_steps"] == 0 and np.isnan(m["ground_slip_cms_mean"]) and m["hover_mm_p95"] < 1e-9
    assert _metrics(model, q, _qpos(_slide()))["hover_mm_med"] == pytest.approx(8.0)


def test_metrics_without_samples_are_nan(model):
    # two frames: no second difference of the root; the feet have no hinges: no jerk and no joint range
    q = _qpos(_slide())
    m = qa.trajectory_metrics(model, q[:2], FPS, np.zeros((2, 2, 3)), np.zeros((2, 2, 3)), SLOTS, _slots(model, q[:2]))
    assert np.isnan(m["root_acc_p99"]) and np.isnan(m["jerk_p99"]) and np.isnan(m["limit_viol_max_deg"])
    m = qa.trajectory_metrics(model, q[:3], FPS, np.zeros((3, 2, 3)), np.zeros((3, 2, 3)), SLOTS, _slots(model, q[:3]))
    assert m["root_acc_p99"] == pytest.approx(0.0, abs=1e-9)


def test_hull_points_of_a_flat_mesh():
    # a 3 x 3 vertex plate in z = 0 spans no volume: every vertex is a hull point; the box keeps its 8 corners
    plate = [(x, y, 0.0) for x in (0.0, 0.05, 0.1) for y in (0.0, 0.05, 0.1)]
    faces = [(0, 1, 4), (0, 4, 3), (1, 2, 5), (1, 5, 4), (3, 4, 7), (3, 7, 6), (4, 5, 8), (4, 8, 7)]
    xml = f"""
<mujoco>
  <asset>
    <mesh name="box" vertex="{' '.join(f'{x} {y} {z}' for x, y, z in BOX)}"/>
    <mesh name="plate" inertia="shell" vertex="{' '.join(f'{x} {y} {z}' for x, y, z in plate)}"
          face="{' '.join(f'{a} {b} {c}' for a, b, c in faces)}"/>
  </asset>
  <worldbody>
    <body name="foot"><freejoint/><geom type="mesh" mesh="box" contype="0" conaffinity="0"/>
      <geom type="mesh" mesh="plate" contype="0" conaffinity="0" density="0"/></body>
  </worldbody>
</mujoco>
"""
    geom, _, _ = qa.hull_points(mujoco.MjModel.from_xml_string(xml))
    assert np.bincount(geom).tolist() == [8, 9]


def test_flags_name_every_failed_measure():
    """Each flag has its own measure: ground (ground_mm over FLAG_GROUND_MM or pen_max_mm over FLAG_PEN_MM), collision
    (collision_mm over FLAG_COLL_MM or selfcol_max_mm over SELFCOL_DEPTH), vel_cap, source_floor, stop."""
    ok = dict(ground_mm=0.0, pen_max_mm=0.0, collision_mm=0.0, selfcol_max_mm=0.0, vel_cap_hits=0,
              source_floor={"note": "ok"})
    assert qa.qa_flags(ok, "stationary") == []
    assert qa.qa_flags({**ok, "pen_max_mm": qa.FLAG_PEN_MM, "collision_mm": qa.FLAG_COLL_MM}, "stationary") == []
    assert qa.qa_flags({**ok, "ground_mm": 0.2, "selfcol_max_mm": 36.0, "vel_cap_hits": 3},
                       "stationary") == ["ground", "collision", "vel_cap"]
    assert qa.qa_flags({**ok, "pen_max_mm": 2.0, "source_floor": {"note": "low"}}, "stationary") == ["ground",
                                                                                                    "source_floor"]
    assert qa.qa_flags({**ok, "collision_mm": 1.5}, "max_iter") == ["collision", "stop"]


def test_pen_max_mm_is_the_depth_inside_the_ground(model):
    """pen_max_mm: the left foot 3 mm below z = 0 on the floor plane, and 3 mm into the top of a block of the ground
    with the right foot beside the block."""
    zeros = np.zeros((T, 2, 3))
    q = _qpos(np.tile([0.0, 0.0, -0.003], (T, 1)))
    assert qa.trajectory_metrics(model, q, FPS, zeros, zeros, SLOTS, _slots(model, q))["pen_max_mm"] == \
        pytest.approx(3.0, abs=1e-9)
    block = np.array([[-1.0, -0.2, -1.0, 1.0, 0.2, 0.1]])
    q = _qpos(np.tile([0.0, 0.0, 0.097], (T, 1)))
    m = qa.trajectory_metrics(model, q, FPS, zeros, zeros, SLOTS, _slots(model, q), block)
    assert m["pen_max_mm"] == pytest.approx(3.0, abs=1e-9)
