import itertools

import mujoco
import numpy as np
import pytest

import conftest
from roto import collision, kin
from roto.retarget import SqpConfig, load_robot, solve
from roto.retarget.solver import COLL_NEAR

TRAP_CLIP = "dusting"
MARGIN = SqpConfig().coll_margin

GEOMS = {
    "sphere": 'type="sphere" size="0.03"',
    "cylinder": 'type="cylinder" size="0.02 0.04"',
    "box": 'type="box" size="0.02 0.03 0.04"',
    "mesh": 'type="mesh" mesh="m"',
}
MESH = ('<asset><mesh name="m" vertex="-.02 -.03 -.04  .02 -.03 -.04  -.02 .03 -.04  .02 .03 -.04'
        '  -.02 -.03 .04  .02 -.03 .04  -.02 .03 .04  .02 .03 .04  0 0 .06"/></asset>')


def _two_bodies(ga: str, gb: str) -> mujoco.MjModel:
    return mujoco.MjModel.from_xml_string(f"""<mujoco>{MESH}<worldbody>
      <body name="a"><freejoint/><geom {GEOMS[ga]}/></body>
      <body name="b" pos="0.2 0 0"><freejoint/><geom {GEOMS[gb]}/></body>
    </worldbody></mujoco>""")


def _fd_gradient(cp, model, data, q, i):
    def dist(qq):
        kin.forward(model, data, qq)
        return cp.distances(model, data)[i]
    return conftest.central_difference(model, q, dist)


def _cos(a, b):
    return float(a @ b) / max(np.linalg.norm(a) * np.linalg.norm(b), 1e-12)


def _evaluate(cp, model, data, cutoff=collision.DISTMAX):
    rec = cp.query(model, data, cutoff)
    return rec.dist, rec.grad


@pytest.mark.parametrize("ga,gb", list(itertools.product(GEOMS, GEOMS)))
def test_gradient_sign_for_every_type_pair_and_order(ga, gb):
    model = _two_bodies(ga, gb)
    data = mujoco.MjData(model)
    cp = collision.CollisionPairs(model, body_pairs=[[model.body("a").id, model.body("b").id]])
    rng = np.random.default_rng(7)
    checked = {"apart": 0, "penetrating": 0}
    for _ in range(200):
        q = np.array(model.qpos0)
        for k in (3, 10):
            u = rng.normal(size=4)
            q[k:k + 4] = u / np.linalg.norm(u)
        v = rng.normal(size=3)
        q[0:3], q[7:10] = 0.0, rng.uniform(0.03, 0.12) * v / np.linalg.norm(v)
        kin.forward(model, data, q)
        dist, grad = _evaluate(cp, model, data)
        d0 = float(dist[0])
        kind = "apart" if 0.003 < d0 < collision.DISTMAX else "penetrating" if -0.008 < d0 < -0.002 else None
        if kind is None or checked[kind] >= 6:
            continue
        cos = _cos(_fd_gradient(cp, model, data, q, 0), grad[0])
        assert cos > (0.99 if kind == "apart" else 0.8), (ga, gb, kind, d0, cos)
        checked[kind] += 1
        if min(checked.values()) >= 6:
            break
    assert checked["apart"] >= 3 and checked["penetrating"] >= 3, checked


def test_one_step_pass_through_is_seen_by_the_margin_cutoff():
    model = _two_bodies("box", "cylinder")
    data = mujoco.MjData(model)
    cp = collision.CollisionPairs(model, body_pairs=[[model.body("a").id, model.body("b").id]])
    q0 = np.array(model.qpos0)
    q0[7:10] = [0.12, 0.0, 0.0]
    kin.forward(model, data, q0)
    dist0, _ = _evaluate(cp, model, data)
    assert dist0[0] > MARGIN + COLL_NEAR
    q1 = q0.copy()
    q1[7] = 0.01
    kin.forward(model, data, q1)
    full, cut = cp.distances(model, data), cp.distances(model, data, cutoff=MARGIN)
    assert full[0] < -0.02
    assert np.isclose(cut[0], full[0], atol=1e-9)


def test_collision_pairs_follow_the_harness_rule(model):
    cp = collision.CollisionPairs(model)
    assert len(cp) == 352
    names = {tuple(sorted(model.body(int(i)).name for i in p)) for p in cp.body_pairs}
    assert tuple(sorted(("left_wrist_yaw_Link", "left_hip_pitch_Link"))) in names
    assert tuple(sorted(("left_wrist_yaw_Link", "torso_Link"))) in names
    assert tuple(sorted(("left_knee_Link", "left_hip_yaw_Link"))) not in names
    assert tuple(sorted(("left_knee_Link", "left_hip_roll_Link"))) not in names
    data = mujoco.MjData(model)
    kin.forward(model, data, model.qpos0)
    dist, grad = _evaluate(cp, model, data)
    assert dist.shape == (len(cp),) and grad.shape == (len(cp), model.nv)
    assert (dist > 0).all()
    assert (grad[dist >= collision.DISTMAX] == 0).all()


def _housing_model(gap: float) -> mujoco.MjModel:
    inertial = '<inertial pos="0 0 0" mass="0.1" diaginertia="1e-3 1e-3 1e-3"/>'

    def chain(names: str, axes: str, geom: str) -> str:
        body = f'<body name="{names[-1]}">{geom}</body>'
        for n, ax in zip(names[-2::-1], axes[::-1]):
            body = f'<body name="{n}">{inertial}<joint type="hinge" axis="{ax}"/>{body}</body>'
        return body

    hinge = '<joint type="hinge" axis="0 0 1"/>'
    d = chain("bcd", ["1 0 0", "0 1 0"], f'{inertial}{hinge}<geom type="sphere" size="0.02"/>')
    e = chain("fge", ["1 0 0", "0 1 0"], f'{inertial}{hinge}<geom type="sphere" size="0.02" pos="0.3 0 0"/>')
    return mujoco.MjModel.from_xml_string(f"""<mujoco><worldbody><body name="a"><freejoint/>
      <geom type="box" size="0.05 0.05 0.01" pos="0 0 {-0.03 - gap}"/>{d}{e}</body></worldbody></mujoco>""")


def test_tree_pairs_leave_out_a_joint_housing():
    for gap, housed in ((0.0005, True), (0.01, False)):
        m = _housing_model(gap)
        names = {(m.body(int(a)).name, m.body(int(b)).name) for a, b in collision.tree_pairs(m)}
        assert (("a", "d") not in names) is housed
        assert ("a", "e") in names


def test_collision_gradient_matches_finite_difference(model):
    rng = np.random.default_rng(1)
    cp = collision.CollisionPairs(model)
    data = mujoco.MjData(model)
    mesh = int(mujoco.mjtGeom.mjGEOM_MESH)
    need = min(2, sum({int(model.geom_type[ga[0]]), int(model.geom_type[gb[0]])} != {mesh} for ga, gb in cp.geom_pairs))
    checked = with_primitive = 0
    for _ in range(6):
        q = conftest.random_pose(model, rng, 0.8)
        kin.forward(model, data, q)
        dist, grad = _evaluate(cp, model, data)
        for i in np.flatnonzero((dist > 1e-3) & (dist < collision.DISTMAX)):
            fd = _fd_gradient(cp, model, data, q, i)
            rel = np.linalg.norm(fd - grad[i]) / max(np.linalg.norm(grad[i]), 1e-9)
            assert _cos(fd, grad[i]) > 0.99 and rel < 5e-2, (cp.body_pairs[i], dist[i], rel)
            ga, gb = cp.geom_pairs[i]
            with_primitive += {int(model.geom_type[ga[0]]), int(model.geom_type[gb[0]])} != {mesh}
            checked += 1
            if checked >= 16 and with_primitive >= need:
                return
    pytest.fail(f"{checked} pairs checked, {with_primitive} with a primitive geom")


def test_evaluate_on_a_pair_subset_equals_the_full_rows(model):
    cp = collision.CollisionPairs(model)
    data = mujoco.MjData(model)
    rng = np.random.default_rng(5)
    for _ in range(4):
        q = conftest.random_pose(model, rng, 1.2)
        kin.forward(model, data, q)
        dist, grad = _evaluate(cp, model, data, MARGIN)
        pairs = rng.permutation(len(cp))[:40]
        pairs[1] = pairs[0]
        sub = collision.CollisionPairs(model, cp.body_pairs[pairs], [cp.geom_pairs[i] for i in pairs])
        d_sub, g_sub = _evaluate(sub, model, data, MARGIN)
        assert np.array_equal(d_sub, dist[pairs]) and np.array_equal(g_sub, grad[pairs])


def test_margin_cutoff_gives_the_exact_violation(model):
    cp = collision.CollisionPairs(model)
    data = mujoco.MjData(model)
    rng = np.random.default_rng(3)
    n_viol = 0
    for _ in range(8):
        q = conftest.random_pose(model, rng, 1.2)
        kin.forward(model, data, q)
        full = np.maximum(MARGIN - cp.distances(model, data), 0.0)
        cut = np.maximum(MARGIN - cp.distances(model, data, cutoff=MARGIN), 0.0)
        assert np.abs(full - cut).max() < 1e-7
        n_viol += int((full > 0).sum())
    assert n_viol > 0


def posed(model: mujoco.MjModel, root, **hinges) -> np.ndarray:
    q = np.array(model.qpos0)
    q[:3] = root
    for name, value in hinges.items():
        q[model.jnt_qposadr[model.joint(name).id]] = value
    return q


FEET_POSE = dict(root=(-0.02, 0.01, 1.01), left_hip_pitch_joint=-0.4, left_knee_joint=0.8)


def test_two_feet_near_the_world_origin_read_at_least_their_box_gap(model):
    cp = collision.CollisionPairs(model)
    data = mujoco.MjData(model)
    kin.forward(model, data, posed(model, **FEET_POSE))
    names = [tuple(sorted(model.body(int(b)).name for b in p)) for p in cp.body_pairs]
    i = names.index(("left_ankle_roll_Link", "right_ankle_roll_Link"))
    for cutoff in (MARGIN, collision.DISTMAX, 1.0):
        assert cp.distances(model, data, cutoff)[i] >= min(cutoff, 0.1)


ZERO_POSE = dict(root=(-0.04, 0.09, 0.62), left_hip_roll_joint=-0.5, left_hip_pitch_joint=-0.8, left_knee_joint=1.18)


def test_two_geoms_near_the_world_origin_read_their_distance():
    g1 = kin.load_model(load_robot("unitree_g1").model_path)
    cp = collision.CollisionPairs(g1)
    data = mujoco.MjData(g1)
    kin.forward(g1, data, posed(g1, **ZERO_POSE))
    names = [tuple(sorted(g1.body(int(b)).name for b in p)) for p in cp.body_pairs]
    i = names.index(("left_ankle_roll_link", "right_knee_link"))
    (a,), (b,) = (collision.collision_geoms(g1, g1.body(n).id) for n in ("left_ankle_roll_link", "right_knee_link"))
    fromto = np.zeros(6)
    assert 0.0099 < mujoco.mj_geomDistance(g1, data, a, b, 0.06, fromto) < 0.0101
    assert 0.0099 < np.linalg.norm(fromto[3:] - fromto[:3]) < 0.0101
    for cutoff in (0.0101, COLL_NEAR, collision.DISTMAX):
        assert 0.0099 < cp.distances(g1, data, cutoff)[i] < 0.0101


def test_accepted_iterates_hide_no_collision():
    _, info = solve(conftest.clip_problem(TRAP_CLIP), SqpConfig(max_iter=10, contact_delta=0.002))
    h = info["history"]
    pairs = [(a, b) for a, b in zip(h[:-1], h[1:]) if a["accepted"]]
    assert len(pairs) >= 2
    for a, b in pairs:
        assert abs(a["terms_coll_sum"] - b["lin_coll_sum"]) < 1e-6, (a["iter"], a["terms_coll_sum"], b["lin_coll_sum"])
    assert info["final"]["coll_min_dist"] > -0.005


def test_a_pair_distance_is_the_least_of_its_geom_pairs(model):
    cp = collision.CollisionPairs(model)
    gp = [(i, g1, g2) for i, (ga, gb) in enumerate(cp.geom_pairs) for g1 in ga for g2 in gb]
    single = collision.CollisionPairs(model, cp.body_pairs[[i for i, _, _ in gp]], [([g1], [g2]) for _, g1, g2 in gp])
    owner = np.array([i for i, _, _ in gp])
    data = mujoco.MjData(model)
    rng = np.random.default_rng(9)
    for _ in range(6):
        q = conftest.random_pose(model, rng, 1.2)
        kin.forward(model, data, q)
        for cut in (MARGIN, 0.06):
            least = np.full(len(cp), cut)
            np.minimum.at(least, owner, single.distances(model, data, cut))
            assert np.array_equal(cp.distances(model, data, cut), least)


def test_a_geom_query_under_its_cutoff_does_not_depend_on_the_cutoff(model):
    cp = collision.CollisionPairs(model)
    data = mujoco.MjData(model)
    rng = np.random.default_rng(13)
    ft, ref = np.zeros(6), np.zeros(6)
    n = 0
    for _ in range(8):
        q = conftest.random_pose(model, rng, 1.2)
        kin.forward(model, data, q)
        for ga, gb in cp.geom_pairs:
            for g1, g2 in itertools.product(ga, gb):
                if model.geom_type[g1] > model.geom_type[g2]:
                    g1, g2 = g2, g1
                d = mujoco.mj_geomDistance(model, data, g1, g2, collision.DISTMAX, ref)
                if not d < collision.DISTMAX:
                    continue
                for cut in (max(d, 0.0) + 1e-8, max(d, 0.0) + 1e-4, 0.5 * (max(d, 0.0) + collision.DISTMAX)):
                    assert (mujoco.mj_geomDistance(model, data, g1, g2, cut, ft) == d
                            and np.array_equal(ft, ref)), (g1, g2, d, cut)
                if d > 1e-4:
                    assert mujoco.mj_geomDistance(model, data, g1, g2, d - 1e-4, ft) >= d - 1e-4
                n += 1
    assert n > 300


def test_the_a3_keeps_the_coll_margin_on_every_pair(model):
    robot = load_robot()
    assert len(robot.rest_qpos) == 2 and np.array_equal(robot.rest_qpos[0], model.qpos0)
    assert np.array_equal(robot.rest_qpos[1], robot.bind_qpos)
    assert np.all(collision.rest_clearance(model, collision.CollisionPairs(model), robot.rest_qpos, MARGIN) == MARGIN)
