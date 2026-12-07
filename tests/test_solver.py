"""The trajectory problem (solver.py): the ground rows and the root shift, the step QP and its merit, the stop rule
and the fixture solve."""
from dataclasses import replace

import mujoco
import numpy as np
import pytest
from scipy.spatial import ConvexHull

import conftest
from roto import _core, collision, ground, kin, ocp
from roto.datasets.soma import problem_from_bvh
from roto.retarget import Solver, Source, SqpConfig, load_robot, problem_from_source, solve, warm
from roto.retarget.config import DELTA_MAX, FTOL, HARD_TOL, RATE_FPS
from roto.retarget.solver import GROUND_NEAR, W_DAMP, FloorSamples, smooth_rotation_gradient, stationarity

CLIP = "crawl"         # roles of conftest.CLIPS (docs/development.md, Tests)
SHORT_CLIP = "jump"    # 54 frames
TURN_CLIP = "pirouette"   # 125 frames, the pelvis turns by up to 0.35 rad per frame


def samples_on(model, ground_boxes) -> FloorSamples:
    s = conftest.robot().slots
    return FloorSamples(model, s["floor_body_names"], s["floor_local_pos"], ground_boxes)


@pytest.fixture(scope="module")
def floor_samples(model):
    return samples_on(model, ground.FLOOR)


def posed(model, seed: int, spread: float = 0.5):
    """(data, xpos, xmat) of a random pose."""
    data = mujoco.MjData(model)
    kin.forward(model, data, conftest.random_pose(model, np.random.default_rng(seed), spread, turn=True))
    return data, data.xpos, data.xmat.reshape(-1, 3, 3)


def sample_points(sv: Solver, qt: np.ndarray) -> np.ndarray:
    """(N, 3) world positions of the floor samples of ``sv`` in pose ``qt``, which ``sv.data`` then holds."""
    kin.forward(sv.model, sv.data, qt)
    fs = sv.floor_samples
    return kin.point_positions(sv.data.xpos, sv.data.xmat.reshape(-1, 3, 3), fs.bid, fs.local)[0]


def test_floor_samples_bound_the_lowest_visual_vertex(model, floor_samples):
    """In random poses the lowest visual vertex of every body is at most floor_hull_tol below its lowest floor sample,
    the hand hulls included."""
    ids, local = floor_samples.bid, floor_samples.local
    assert ({"left_wrist_yaw_Link", "right_wrist_yaw_Link", "left_ankle_roll_Link"}
            <= {model.body(int(b)).name for b in ids})
    tol = float(conftest.robot().slots["floor_hull_tol"])
    data = mujoco.MjData(model)
    rng = np.random.default_rng(2)
    for _ in range(5):
        kin.forward(model, data, conftest.random_pose(model, rng, 1.0, turn=True))
        z = kin.point_positions(data.xpos, data.xmat.reshape(-1, 3, 3), ids, local)[0][:, 2]
        low = np.full(model.nbody, np.inf)
        for g, v in kin.visual_meshes(model):
            b = model.geom_bodyid[g]
            low[b] = min(low[b], float((v @ data.geom_xmat[g].reshape(3, 3)[2]).min() + data.geom_xpos[g][2]))
        for b in np.unique(ids):
            assert low[b] >= z[ids == b].min() - tol - 1e-9, model.body(int(b)).name


def test_box_distance_is_the_signed_distance():
    """ground.distance: outside a box the distance to its nearest point, inside minus the depth to its nearest face;
    over two boxes the least distance. On the floor plane the distance of a point is its height, to the bit."""
    box = np.array([[0.0, 0.0, 0.0, 1.0, 2.0, 0.5]])
    x = np.random.default_rng(1).uniform([-1.0, -1.0, -1.0], [2.0, 3.0, 1.5], size=(400, 3))
    d = ground.distance(box, x)
    lo, hi = box[0, :3], box[0, 3:]
    near = np.clip(x, lo, hi)
    out = np.any((x < lo) | (x > hi), axis=1)
    assert np.allclose(d[out], np.linalg.norm(x - near, axis=1)[out], atol=1e-12)
    assert np.allclose(d[~out], -np.minimum(x - lo, hi - x).min(axis=1)[~out], atol=1e-12)
    two = np.vstack([box, [[3.0, 0.0, 0.0, 4.0, 1.0, 1.0]]])
    assert np.array_equal(ground.distance(two, x), np.minimum(d, ground.distance(two[1:], x)))
    assert np.array_equal(ground.distance(ground.FLOOR, x), x[:, 2])


def test_ground_normal_is_the_gradient_of_the_distance():
    """ground.normal: the unit gradient of ground.distance where it is smooth (central differences), from the nearest
    box over two boxes (the first on a tie); e_z on the floor plane, to the bit."""
    box = np.array([[0.0, 0.0, 0.0, 1.0, 2.0, 0.5]])
    x = np.random.default_rng(4).uniform([-1.0, -1.0, -1.0], [2.0, 3.0, 1.5], size=(400, 3))
    n, h = ground.normal(box, x), 1e-6
    fd = np.stack([(ground.distance(box, x + h * e) - ground.distance(box, x - h * e)) / (2 * h) for e in np.eye(3)],
                  axis=1)
    smooth = np.abs(np.linalg.norm(fd, axis=1) - 1.0) < 1e-6   # off the medial planes inside the box
    assert smooth.mean() > 0.95 and np.allclose(n[smooth], fd[smooth], atol=1e-6)
    assert np.allclose(np.linalg.norm(n, axis=1), 1.0, atol=1e-12)
    two = np.vstack([box, [[3.0, 0.0, 0.0, 4.0, 1.0, 1.0]]])
    first = (ground.distance(box, x) <= ground.distance(two[1:], x))[:, None]
    assert np.array_equal(ground.normal(two, x), np.where(first, n, ground.normal(two[1:], x)))
    assert np.array_equal(ground.normal(ground.FLOOR, x), np.broadcast_to([0.0, 0.0, 1.0], x.shape))


def test_every_ground_box_has_a_top():
    """ground.check takes finite boxes and floors (z <= c) and refuses a wall (x <= 0) and a ceiling (z >= 1)."""
    boxes = np.vstack([ground.FLOOR, [[0.0, 0.0, -1.0, 1.0, 1.0, 0.5]]])
    assert np.array_equal(ground.check(boxes), boxes)
    for box in ([-np.inf, -np.inf, -np.inf, 0.0, np.inf, np.inf], [-np.inf, -np.inf, 1.0, np.inf, np.inf, np.inf]):
        with pytest.raises(ValueError, match="every box has a top"):
            ground.check([box])


def test_ground_rows_on_the_floor_plane_are_the_height_rows(model, floor_samples):
    """On the floor plane every distance is the sample height z, every gradient +z, every row the z row of the point
    Jacobian (jacp_z + r_y jacr_x) - r_x jacr_y, and the lift max(0, ground_margin - min z), to the bit."""
    data, xpos, xmat = posed(model, 0)
    ids, local = floor_samples.bid, floor_samples.local
    z = kin.point_positions(xpos, xmat, ids, local)[0][:, 2]
    gp = floor_samples.heights(xpos, xmat, 10.0)   # every body within reach
    every = np.arange(len(ids))
    assert np.array_equal(gp.h, z) and np.array_equal(gp.d, z) and np.array_equal(gp.s, every) and not gp.p.any()
    assert np.array_equal(gp.g, np.tile([0.0, 0.0, 1.0], (len(ids), 1)))
    bj = kin.body_jacobians(model, data)
    r = kin.point_offsets(bj.xmat, ids, local)
    jp, jr = bj.jacp[ids], bj.jacr[ids]
    z_rows = (jp[:, 2] + r[:, 1:2] * jr[:, 0]) - r[:, 0:1] * jr[:, 1]
    assert np.array_equal(floor_samples.jacobians(bj, gp, every), z_rows)
    for margin in (float(z.min()) - 0.01, float(z.min()) + 0.02):
        d, conflict = _core.least_norm(gp.g, margin - gp.d)
        assert np.array_equal(d, [0.0, 0.0, max(0.0, margin - float(z.min()))]) and not len(conflict)


@pytest.mark.parametrize("face", ["floor", "side"])
def test_ground_jacobian_matches_finite_difference(model, face):
    """The row of a pair is the derivative of its box distance: on the floor plane, on the side face of a box and over
    an edge."""
    data, xpos, xmat = posed(model, 3)
    fs0 = samples_on(model, ground.FLOOR)
    pts = kin.point_positions(xpos, xmat, fs0.bid, fs0.local)[0]
    boxes = (ground.FLOOR if face == "floor"
             else np.array([[-10.0, -10.0, -10.0, pts[:, 0].min() - 0.05, pts[:, 1].mean(), pts[:, 2].mean()]]))
    fs = samples_on(model, boxes)
    gp = fs.heights(xpos, xmat, 100.0)
    pick = np.random.default_rng(0).choice(len(gp.d), 30, replace=False)
    bj = kin.body_jacobians(model, data)
    J = fs.jacobians(bj, gp, pick)
    q = data.qpos.copy()

    def dist(qq):
        kin.forward(model, data, qq)
        p = kin.point_positions(data.xpos, data.xmat.reshape(-1, 3, 3), fs.bid[gp.s[pick]], fs.local[gp.s[pick]])[0]
        return conftest.box_distance(p, boxes[0, :3], boxes[0, 3:])[0] if face == "side" else p[:, 2]

    assert np.abs(conftest.central_difference(model, q, dist) - J).max() < 1e-5


@pytest.mark.parametrize("face", ["floor", "side"])
def test_undominated_sample_rows_keep_the_lowest_row_of_every_step_in_the_box(model, face):
    """Over random steps in the step box, the lowest linearised distance of the kept pairs equals that of all pairs of
    a body and face: the dropped rows are redundant (on the floor plane and on the +x face of a box)."""
    rng = np.random.default_rng(4)
    data, xpos, xmat = posed(model, 4, 0.3)
    fs0 = samples_on(model, ground.FLOOR)
    pts = kin.point_positions(xpos, xmat, fs0.bid, fs0.local)[0]
    boxes = (ground.FLOOR if face == "floor"
             else np.array([[-10.0, -10.0, -10.0, pts[:, 0].min() - 0.05, 10.0, 10.0]]))
    fs = samples_on(model, boxes)
    gp = fs.heights(xpos, xmat, 100.0)
    assert np.all(gp.g[:, 2 if face == "floor" else 0] == 1.0)
    bj = kin.body_jacobians(model, data)
    idx = np.flatnonzero(gp.d < np.quantile(gp.d, 0.5))
    jz = fs.jacobians(bj, gp, idx)
    ids = fs.bid[gp.s[idx]]
    for delta in (0.3, 0.05, 0.01):
        lx, ux = np.full(model.nv, -delta), np.full(model.nv, delta)
        kept = fs.undominated(bj, gp, idx, lx, ux)
        assert 0 < len(kept) <= len(idx) and np.all(np.isin(kept, idx))
        sel = np.isin(idx, kept)
        dq = rng.uniform(lx, ux, size=(2000, model.nv))
        dq[:8] = np.where(rng.random((8, model.nv)) < 0.5, lx, ux)   # box corners
        height = gp.d[idx][None, :] + dq @ jz.T                       # (steps, pairs)
        for b in np.unique(ids):
            on = ids == b
            assert np.allclose(height[:, on].min(axis=1), height[:, on & sel].min(axis=1), atol=1e-12)
        if delta == 0.01:
            assert len(kept) < 0.5 * len(idx)


def test_ground_distances_are_exact_near_the_ground_and_for_wanted_pairs(model, floor_samples):
    """``FloorSamples.heights`` gives the exact distance of every sample of a body within reach of the ground or with a
    sample of a wanted pair, and a lower bound for every other sample; a wanted pair is a pair at any distance."""
    ids, local = floor_samples.bid, floor_samples.local
    _, xpos, xmat = posed(model, 5)
    z_true = kin.point_positions(xpos, xmat, ids, local)[0][:, 2]
    reach, top = float(np.median(z_true)), int(np.argmax(z_true))
    for want in (None, np.array([[top, 0]])):
        gp = floor_samples.heights(xpos, xmat, reach, want)
        assert np.all(gp.h <= z_true + 1e-12)
        on = np.isin(ids, ids[z_true < reach]) | ((ids == ids[top]) & (want is not None))
        assert np.allclose(gp.h[on], z_true[on], atol=1e-12)
        assert np.any(gp.h[~on] < z_true[~on] - 1e-6)
        k = np.flatnonzero(gp.s == top)
        assert len(k) == (want is not None)
    assert np.allclose(gp.d[k], z_true[top], atol=1e-12)


def test_a_step_keeps_every_floor_sample_out_of_its_boxes(tmp_path):
    """The fixture clip's first 10 frames on a ground of two boxes, the floor and a 12 cm step under half of the feet:
    the warm start and the solve keep every floor sample and every collider ground_margin from both boxes, and
    restore_ground lifts a pose sunk into the step clear of it."""
    robot = load_robot()
    p = conftest.fixture_problem(tmp_path, robot)
    p = replace(p, targets=p.targets[:10], normal_targets=p.normal_targets[:10])
    feet = np.isin(p.body_names, robot.slots["foot_body_names"])
    edge = float(np.median(p.targets[0, feet, 0]))
    step = np.array([[-50.0, -50.0, -1.0, 50.0, 50.0, 0.0], [edge, -50.0, -1.0, 50.0, 50.0, 0.12]])
    sv = Solver(replace(p, ground=step), SqpConfig(max_iter=3))
    q0 = sv.restore_ground(warm.sequential_warm_start(sv)[0])   # the first iterate of the solve
    q, info = sv.solve()

    assert len(sv.hull_box) == 2 * len({int(b) for b, _ in sv.hull.body_pairs})

    def clearance(qq):
        pts = sample_points(sv, qq)
        hull = sv.hull.query(sv.model, sv.data, 0.1).dist.min()   # the colliders against the boxes
        return min(min(conftest.box_distance(pts, b[:3], b[3:])[0].min() for b in step), hull)

    for qq in (q0, q):
        assert min(clearance(x) for x in qq) >= sv.cfg.ground_margin - HARD_TOL
    assert info["max_violations"]["ground"] <= HARD_TOL
    sunk = q.copy()
    sunk[:, 2] -= 0.1
    assert all(-1e-9 < clearance(x) - sv.cfg.ground_margin < 1e-8 for x in sv.restore_ground(sunk))   # the least lift


def bind_points(tmp_path):
    """(problem of the first 2 fixture frames, bind pose, (n, 3) its floor samples and collider mesh vertices)."""
    p = conftest.fixture_problem(tmp_path, load_robot())
    p = replace(p, targets=p.targets[:2], normal_targets=p.normal_targets[:2])
    m = kin.load_model(p.model_path)
    d = mujoco.MjData(m)
    kin.forward(m, d, p.bind_qpos)
    fs = samples_on(m, ground.FLOOR)
    return p, p.bind_qpos.copy(), np.vstack(
        [kin.point_positions(d.xpos, d.xmat.reshape(-1, 3, 3), fs.bid, fs.local)[0]]
        + [kin.mesh_vertices(m, g) @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g]
           for g in range(m.ngeom) if kin.is_collision_geom(m, g)])


def restored_clearance(p, q, boxes) -> tuple[np.ndarray, float]:
    """restore_ground of pose ``q`` on the ground ``boxes`` -> (root move, least distance of a floor sample or a
    collider to a box)."""
    sv = Solver(replace(p, ground=boxes), SqpConfig())
    r = sv.restore_ground(q[None])[0]
    assert np.array_equal(r[3:], q[3:])
    pts = sample_points(sv, r)
    return r[:3] - q[:3], min(min(conftest.box_distance(pts, b[:3], b[3:])[0].min() for b in boxes),
                              sv.hull.query(sv.model, sv.data, 0.1).dist.min())


def test_a_limb_in_the_side_of_a_wall_shifts_the_root_sideways(tmp_path):
    """The bind pose 1 cm above a floor box with a 3 m wall 5 mm into its frontmost point: restore_ground moves the
    root back along -x, out of the wall by at most 3 cm, not over it, and clears every sample and collider."""
    p, q, pts = bind_points(tmp_path)
    top, x0 = pts[:, 2].min() - 0.01, pts[:, 0].max() - 0.005
    boxes = np.array([[-50.0, -50.0, top - 1.0, 50.0, 50.0, top], [x0, -50.0, top - 1.0, x0 + 0.2, 50.0, top + 3.0]])
    move, low = restored_clearance(p, q, boxes)
    assert np.abs(move[1:]).max() < 1e-6 and -0.03 < move[0] < -0.005 and low >= SqpConfig().ground_margin - HARD_TOL


def test_a_point_over_a_box_corner_moves_out_along_its_diagonal(tmp_path):
    """A box whose corner c lies e (1, 1, -1) beyond the point P of the bind pose farthest along v = (1, 1, -1) / sqrt 3
    (floor samples and collider vertices), e sqrt 3 = 0.7 ground_margin: P lies over the corner at e sqrt 3, and the
    plane through P normal to v parts the robot from the box. A distance moves by at most the length of a move, so the
    least move that clears is (ground_margin - e sqrt 3) along -v; restore_ground returns it. Every other row holds
    there, as e sqrt 3 >= ground_margin / 2."""
    p, q, pts = bind_points(tmp_path)
    margin, v = SqpConfig().ground_margin, np.array([1.0, 1.0, -1.0]) / np.sqrt(3.0)
    c = pts[np.argmax(pts @ v)] + 0.7 * margin * v
    move, low = restored_clearance(p, q, np.concatenate([c - [0.0, 0.0, 0.3], c + [0.3, 0.3, 0.0]])[None])
    assert np.allclose(move, -0.3 * margin * v, rtol=0.0, atol=1e-7) and low >= margin - HARD_TOL


def test_a_point_in_the_corner_of_a_floor_and_a_wall_moves_out_diagonally(tmp_path):
    """The bind pose 5 mm into a floor box and 5 mm into a 3 m wall, 1 m thick, at its frontmost point: restore_ground
    moves the root back and up by 5 mm + ground_margin each and clears every sample and collider. A move along one
    axis clears only past a box, 10 times as far at least: up over the wall, forward through it, or back, sideways or
    down off the floor box."""
    p, q, pts = bind_points(tmp_path)
    margin, low, front = SqpConfig().ground_margin, pts[:, 2].min(), pts[:, 0].max()
    floor = np.array([-10.0, -10.0, low - 1.0, 10.0, 10.0, low + 0.005])
    wall = np.array([front - 0.005, -10.0, low - 1.0, front + 0.995, 10.0, low + 3.0])
    move, clear = restored_clearance(p, q, np.array([floor, wall]))
    assert np.allclose(move, [-0.005 - margin, 0.0, 0.005 + margin], rtol=0.0, atol=1e-6) and clear >= margin - HARD_TOL
    single = min(wall[5] - pts[:, 2].max(), wall[3] - front, pts[:, 0].min() - floor[0], floor[4] - pts[:, 1].max(),
                 pts[:, 1].min() - floor[1], low - floor[2])
    assert 10.0 * np.linalg.norm(move) < single


def test_a_body_between_two_block_sides_lifts_over_a_block(tmp_path):
    """The bind pose 5 mm into two 30 cm blocks at its front and back points under their tops: no translation clears
    both block sides, so restore_ground lifts the robot over a block top and clears every sample and collider."""
    p, q, pts = bind_points(tmp_path)
    low = pts[:, 2].min()
    front, back = pts[pts[:, 2] < low + 0.3, 0].max(), pts[pts[:, 2] < low + 0.3, 0].min()
    blocks = np.array([[front - 0.005, -10.0, low - 1.0, front + 1.0, 10.0, low + 0.3],
                       [back - 1.0, -10.0, low - 1.0, back + 0.005, 10.0, low + 0.3]])
    move, clear = restored_clearance(p, q, blocks)
    assert move[2] > 0.2 and clear >= SqpConfig().ground_margin - HARD_TOL


def test_a_box_corner_cannot_enter_the_waist_roll_hull(tmp_path):
    """The waist roll is in no self-collision pair. A box corner 0.5 mm inside a face of its collider, the hull of its
    visual meshes, in the bind pose, more than 5 mm from its floor samples, gets the hull row of the waist roll: that
    pair is closer than ground_margin, and restore_ground moves the robot until it keeps ground_margin."""
    p = conftest.fixture_problem(tmp_path, load_robot())
    p = replace(p, targets=p.targets[:2], normal_targets=p.normal_targets[:2])
    m = kin.load_model(p.model_path)
    d = mujoco.MjData(m)
    q = p.bind_qpos.copy()
    kin.forward(m, d, q)
    b = m.body("waist_roll_Link").id
    (g,) = collision.collision_geoms(m, b)
    V = kin.mesh_vertices(m, g) @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g]
    h = ConvexHull(V)
    tri = V[h.simplices]
    area = np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
    k = int(np.argmax(area * np.abs(h.equations[:, :3]).min(axis=1)))   # a large face facing no world axis
    n = h.equations[k, :3]
    corner = tri[k].mean(axis=0) - 0.0005 * n
    far = corner + 0.005 * np.sign(n)
    box = np.concatenate([np.minimum(corner, far), np.maximum(corner, far)])
    fs = samples_on(m, ground.FLOOR)
    own = fs.bid == b
    pts = kin.point_positions(d.xpos, d.xmat.reshape(-1, 3, 3), fs.bid[own], fs.local[own])[0]
    assert conftest.box_distance(pts, box[:3], box[3:])[0].min() > 0.005   # the corner lies between the samples
    sv = Solver(replace(p, ground=box[None]), SqpConfig())
    pair = int(np.flatnonzero(sv.hull.body_pairs[:, 0] == b)[0])

    def waist(qq):
        kin.forward(sv.model, sv.data, qq)
        return sv.hull.query(sv.model, sv.data, 0.1).dist[pair]

    assert waist(q) < 0.0
    assert waist(sv.restore_ground(q[None])[0]) >= sv.cfg.ground_margin - 1e-9


def test_a_step_into_a_wall_beyond_its_rows_gets_them_and_no_shift(tmp_path, monkeypatch):
    """Three frames of the fixture clip whose targets lie 15 cm ahead (+x) of their warm start, with a wall 10 cm
    ahead of its frontmost floor sample, beyond the rows of the first step QP (GROUND_NEAR): the full step crosses
    the wall, its frames are ground misses, and the line search ends with the rows of the crossed pairs, linearised at
    the iterate, added at the same trust region within the same iteration. The step solved with them stops at the wall
    to first order: its root shift is second order, and no accepted trial crosses a row its QP lacked."""
    robot = load_robot()
    p = conftest.fixture_problem(tmp_path, robot)
    p = replace(p, targets=p.targets[:3], normal_targets=p.normal_targets[:3])
    floor = np.array([[-50.0, -50.0, -1.0, 50.0, 50.0, 0.0]])
    sv0 = Solver(replace(p, ground=floor), SqpConfig())
    q0 = sv0.restore_ground(warm.sequential_warm_start(sv0)[0])
    front = max(float(sample_points(sv0, x)[:, 0].max()) for x in q0)
    wall = front + 0.1
    assert wall - front > sv0.cfg.ground_margin + GROUND_NEAR
    boxes = np.vstack([floor, [[wall, -50.0, -1.0, wall + 1.0, 50.0, 3.0]]])
    ahead = p.targets.copy()
    ahead[..., 0] += 0.15
    sv = Solver(replace(p, targets=ahead, ground=boxes), SqpConfig(max_iter=4))
    monkeypatch.setattr(warm, "sequential_warm_start", lambda solver: (q0.copy(), {}))
    q, info = sv.solve()
    first, second = info["history"][:2]
    assert not first["accepted"] and first["ground_miss"] > 0 and first["n_trial_rows"] > 0
    assert first["shift"] > 0.03 and second["delta"] == first["delta"] and second["iter"] == first["iter"] == 1
    assert second["accepted"] and second["alpha"] == 1.0 and second["shift"] < 1e-3
    assert info["iterations"] == len({h["iter"] for h in info["history"]}) <= 4
    assert all(h["ground_miss"] == 0 for h in info["history"] if h["accepted"])
    assert info["max_violations"]["ground"] <= HARD_TOL


@pytest.fixture(scope="module")
def clip():
    """Solver of CLIP (ROTO_CLIPS, ROTO_BVH)."""
    return Solver(conftest.clip_problem(CLIP), SqpConfig())


@pytest.fixture(scope="module")
def q_warm(clip):
    """The warm start of CLIP, the test pose."""
    return warm.sequential_warm_start(clip)[0]


def test_merit_directional_derivative_matches_the_model(clip, q_warm):
    q = q_warm
    stages, c, _ = clip.assemble(q, DELTA_MAX)
    prob = ocp.OcpProblem(stages=stages, c=c, lam=clip.lam, hinge_dof=clip.hinge_dof, delta=DELTA_MAX)
    step = ocp.solve_step(prob, ocp.HpipmCache())
    assert step.status == 0
    dq = step.dq
    # model: the linear term of the QP cost along dq, and its contact part alone
    model_all = float(conftest.dense_gradient(prob) @ dq.ravel())
    model_con = -sum(float(st.con_grad @ (st.con_C @ dq[t] + st.con_D @ dq[t + 1]))
                     for t, st in enumerate(stages[:-1]) if st.con_C is not None and len(st.con_C))
    eps = 1e-4
    tp, tm = clip.evaluate(kin.integrate(clip.model, q, dq, eps)), clip.evaluate(kin.integrate(clip.model, q, dq, -eps))
    fd_con = (tp.contact_cost - tm.contact_cost) / (2 * eps)
    fd_all = ((tp.f + tp.contact_cost) - (tm.f + tm.contact_cost)) / (2 * eps)
    assert abs(fd_con - model_con) <= 1e-3 * abs(model_con)
    assert abs(fd_all - model_all) <= 1e-3 * abs(model_all)


def test_contact_weights_do_not_depend_on_the_linearisation(clip, q_warm):
    """The merit is one function of q: assemble and evaluate give the same contact cost at any q."""
    q1 = q_warm.copy()
    q1[:, 2] += 0.02                                  # lift the root 2 cm: robot heights change, weights must not
    for q in (q_warm, q1):
        assert np.isclose(clip.assemble(q, DELTA_MAX)[2].contact_cost, clip.evaluate(q).contact_cost, rtol=1e-12)


def test_collision_rows_carry_w_coll(clip, q_warm):
    """The collision rows of the step QP and the merit's collision violation carry the one L1 weight w_coll."""
    q = q_warm
    stages, _, terms = clip.assemble(q, DELTA_MAX)
    assert sum(len(r.pair) for r in clip.row_ids)
    assert np.all(np.concatenate([st.w_coll for st in stages]) == clip.cfg.w_coll)
    viol = 1e-3
    assert np.isclose(replace(terms, coll_sum=viol).merit(clip.cfg) - replace(terms, coll_sum=0.0).merit(clip.cfg),
                      clip.cfg.w_coll * viol, rtol=1e-9)


def test_restore_ground_raises_each_root_to_its_lowest_sample_and_changes_nothing_else(clip, q_warm):
    """On the floor plane restore_ground moves only the root height of frames with a sample more than HARD_TOL under
    ground_margin, to put the lowest sample at ground_margin; pair distances are unchanged and a restored trajectory is
    a fixed point (to rounding)."""
    m, d = clip.model, clip.data
    q = q_warm.copy()
    rng = np.random.default_rng(7)
    q[:, 7:] += rng.uniform(-0.2, 0.2, q[:, 7:].shape)
    q[::2, 2] -= 0.05
    r = clip.restore_ground(q)
    assert np.array_equal(np.delete(r, 2, axis=1), np.delete(q, 2, axis=1))

    def lowest(qt):
        return float(sample_points(clip, qt)[:, 2].min())

    low = np.array([lowest(x) for x in q])
    low_r = np.array([lowest(x) for x in r])
    under = low < clip.cfg.ground_margin - HARD_TOL
    assert under.sum() >= len(q) // 2
    assert np.allclose(low_r[under], clip.cfg.ground_margin, atol=1e-12) and np.array_equal(r[~under], q[~under])
    for t in np.flatnonzero(under)[:3]:
        kin.forward(m, d, q[t])
        d0 = clip.coll.distances(m, d, clip.cfg.coll_margin + 0.05)
        kin.forward(m, d, r[t])
        assert np.allclose(clip.coll.distances(m, d, clip.cfg.coll_margin + 0.05), d0, atol=1e-9)
    assert np.abs(clip.restore_ground(r) - r).max() <= 1e-15


def test_every_iterate_is_feasible_and_the_merit_is_the_objective():
    """The warm start and every accepted iterate hold the floor, joint ranges and velocity bounds; the line search
    compares the objective (tracking, smoothness, contact and collision terms); on the crawl some accepted
    steps are restored clear of the ground."""
    cfg = SqpConfig(max_iter=6)
    _, info = solve(conftest.clip_problem(CLIP), cfg)
    hist = info["history"]
    for h in hist:
        lin = h["lin_f"] + h["lin_contact_cost"] + cfg.w_coll * h["lin_coll_sum"]
        assert np.isclose(h["merit_before"], lin, rtol=1e-12)
        if h["accepted"]:
            assert h["terms_ground_max"] <= HARD_TOL and h["terms_limit_max"] <= 1e-9 and h["terms_vel_max"] <= 1e-9
    assert max(info["initial"]["ground_max"], info["initial"]["limit_max"], info["initial"]["vel_max"]) <= HARD_TOL
    assert (info["max_violations"]["ground"] <= HARD_TOL and info["max_violations"]["limit"] <= 1e-9
            and info["max_violations"]["velocity"] <= 1e-9)
    assert any(h["accepted"] and h["shift"] > 1e-6 for h in hist)


def test_the_step_qp_is_positive_definite_on_a_dof_no_cost_pins_down(tmp_path, model):
    """Without the tracking of the slots on the left wrist_yaw link, no cost term of the fixture clip curves its hinge
    at the bind pose: in every stage Hessian that dof holds the step damping W_DAMP alone, so every stage Hessian is
    singular less the damping and has smallest eigenvalue W_DAMP with it. The step QP solves, and with the zero second
    difference and gradient of that dof its step there is zero."""
    problem = conftest.fixture_problem(tmp_path, conftest.robot())
    wrist = model.body("left_wrist_yaw_Link").id
    free = np.array([_in_subtree(model, model.body(str(n)).id, wrist) for n in problem.body_names])
    assert free.any()
    solver = Solver(replace(problem, point_costs=np.where(free, 0.0, problem.point_costs),
                            normal_costs=np.where(free, 0.0, problem.normal_costs)), SqpConfig())
    j = int(model.jnt_dofadr[model.body_jntadr[wrist] + model.body_jntnum[wrist] - 1])   # the link's last hinge
    q = solver.restore_ground(np.tile(solver.bind_qpos, (solver.T, 1)))
    stages, c, _ = solver.assemble(q, DELTA_MAX)
    for st in stages:
        e = np.zeros(solver.nv)
        e[j] = W_DAMP
        assert np.array_equal(st.H[j], e) and st.g[j] == 0.0
        assert np.linalg.eigvalsh(st.H - W_DAMP * np.eye(solver.nv))[0] < 1e-12
        assert np.linalg.eigvalsh(st.H)[0] >= W_DAMP * (1.0 - 1e-6)
    step = solver.step_qp(stages, c, DELTA_MAX)
    assert step.status == 0 and np.all(c[:, j] == 0.0) and np.abs(step.dq[:, j]).max() < 1e-9


def _in_subtree(model: mujoco.MjModel, b: int, root: int) -> bool:
    """True when body ``b`` is body ``root`` or below it."""
    while b and b != root:
        b = int(model.body_parentid[b])
    return b == root


def test_two_warm_starts_in_one_basin_give_one_solution(tmp_path, monkeypatch):
    """The SQP stops at a stationary point of the cost, a function of q alone: the fixture clip solved from its warm
    start and from that warm start with every hinge displaced by a constant 0.1 rad (clipped to the joint ranges)
    stops at one stationary point, to the accuracy of the stop rule: the costs agree within FTOL and the poses within
    0.01 rad."""
    problem = conftest.fixture_problem(tmp_path, conftest.robot())
    cfg = SqpConfig(max_iter=200)
    q_a, info_a = solve(problem, cfg)
    warm_start = warm.sequential_warm_start

    def displaced(solver):
        q, info = warm_start(solver)
        hq = solver.hinge_qpos
        shift = 0.1 * np.where(np.arange(len(hq)) % 2, 1.0, -1.0)
        q[:, hq] = np.clip(q[:, hq] + shift, solver.hinge_lo, solver.hinge_hi)
        return q, info

    monkeypatch.setattr(warm, "sequential_warm_start", displaced)
    q_b, info_b = solve(problem, cfg)
    assert info_a["reason"] == info_b["reason"] == "stationary"
    assert info_b["initial"]["f"] > 1.5 * info_a["initial"]["f"]

    def merit(info):
        return info["final"]["f"] + info["final"]["contact_cost"] + cfg.w_coll * info["final"]["coll_sum"]

    assert abs(merit(info_a) - merit(info_b)) <= FTOL * merit(info_a)
    assert np.abs(q_a - q_b).max() < 1e-2


@pytest.mark.parametrize("rows", [4, 8])
def test_a_clip_of_one_or_two_frames_solves(tmp_path, model, rows):
    """The first 4 or 8 BVH rows of the fixture clip: 1 or 2 output frames and a feasible solution."""
    lines = conftest.write_fixture_bvh(tmp_path / "full.bvh").read_text().splitlines()
    m = lines.index("MOTION")
    lines[m + 1] = f"Frames: {rows}"
    (tmp_path / "short.bvh").write_text("\n".join(lines[:m + 3 + rows]) + "\n")
    q, info = solve(problem_from_bvh(tmp_path / "short.bvh", conftest.robot(), conftest.RIG))
    assert q.shape == (rows // 4, model.nq) and info["frames"] == rows // 4 and np.isfinite(q).all()
    mv = info["max_violations"]
    assert mv["ground"] <= HARD_TOL and mv["limit"] <= 1e-9 and mv["velocity"] <= 1e-9


def test_the_sqp_stops_at_a_stationary_point():
    """With a budget the clip does not reach, the SQP stops at the first iterate whose step QP bounds the relative
    decrease predicted at DELTA_MAX under FTOL and whose last step lowered the merit by at most FTOL (relative; a
    rejected step by nothing), and returns it without trying its step. A full accepted step well inside its trust
    region realises its predicted decrease within a factor 1.25."""
    _, info = solve(conftest.clip_problem(SHORT_CLIP), SqpConfig(max_iter=200))
    hist = info["history"]
    assert info["reason"] == "stationary"

    def decrease(h):
        return h["rel_decrease"] if h["accepted"] else 0.0

    def stops(k):   # iteration k ends the SQP: its QP certifies q, and the merit stopped falling at q
        h = hist[k]
        reached = np.inf if k == 0 else decrease(hist[k - 1])
        return h["crit"] <= FTOL * abs(h["merit_before"]) and (reached <= FTOL or not h["accepted"])

    assert [k for k in range(len(hist)) if stops(k)] == [len(hist) - 1]
    last = hist[-1]
    assert not last["accepted"] and last["merit"] == last["merit_before"]   # the certified iterate is returned
    assert last["n_trials"] == 0 or decrease(hist[-2]) > FTOL               # tried only after a larger decrease
    assert last["pred"] <= last["crit"] * (1.0 + 1e-12)                     # crit >= pred up to rounding
    full = [h for h in hist
            if h["accepted"] and h["alpha"] == 1.0 and h["soc"] == "" and h["step_max"] < 0.5 * h["delta"]]
    assert full and all(0.8 < (h["merit_before"] - h["merit"]) / h["pred"] < 1.25 for h in full)


def test_the_step_qp_holds_the_exact_smoothness_gradient():
    """TURN_CLIP, a pirouette, solved: at the returned q, over the 20 frames around its fastest turn of the root, the
    gradient of the step QP's model of the smoothness (the stage gradients less tracking, and the second differences)
    equals the central difference of the smoothness 0.5 sum lam c^2 along every dof. The identity model alone misses it
    on the root rotation by more than 1 %."""
    sv = Solver(conftest.clip_problem(TURN_CLIP), SqpConfig())
    q, _ = sv.solve()
    m, T, nv = sv.model, sv.T, sv.nv
    v = kin.differentiate(m, q[:-1], q[1:])
    fast = int(np.argmax(np.linalg.norm(v[:, 3:6], axis=1)))
    assert np.linalg.norm(v[fast, 3:6]) > 0.2   # rad per frame
    frames = np.arange(max(fast - 10, 0), min(fast + 10, T))
    stages, c, _ = sv.assemble(q, DELTA_MAX)
    smooth = [replace(st, g=st.g - sv.frame(t, q[t], True).g, con_C=None) for t, st in enumerate(stages)]
    prob = ocp.OcpProblem(stages=smooth, c=c, lam=sv.lam, hinge_dof=sv.hinge_dof, delta=DELTA_MAX)
    model = conftest.dense_gradient(prob).reshape(T, nv)[frames]

    def cost(qq):
        vv = kin.differentiate(m, qq[:-1], qq[1:])
        return 0.5 * float(np.sum(sv.lam * (vv[1:] - vv[:-1]) ** 2))

    eps, fd = 1e-6, np.zeros((len(frames), nv))
    for i, t in enumerate(frames):
        for j in range(nv):
            e = np.zeros((T, nv))
            e[t, j] = eps
            fd[i, j] = (cost(kin.integrate(m, q, e)) - cost(kin.integrate(m, q, -e))) / (2 * eps)
    assert np.abs(model - fd).max() <= 1e-6 * np.abs(fd).max()
    identity = model[:, 3:6] - smooth_rotation_gradient(q[:, 3:7], c, sv.lam)[frames]
    assert np.abs(identity - fd[:, 3:6]).max() > 1e-2 * np.abs(fd[:, 3:6]).max()


def test_stationarity_bounds_the_decrease_predicted_at_the_largest_trust_region(clip, q_warm):
    """At the crawl's warm start, a QP at a smaller trust region bounds the predicted decrease at DELTA_MAX from above,
    and the QP at DELTA_MAX gives its own predicted decrease."""
    q = q_warm
    stages, c, _ = clip.assemble(q, DELTA_MAX)
    full = clip.step_qp(stages, c, DELTA_MAX)
    assert full.status == 0 and stationarity(full, DELTA_MAX) == pytest.approx(full.pred, rel=1e-12)
    for delta in (DELTA_MAX / 4, DELTA_MAX / 32):
        small = clip.step_qp(stages, c, delta)
        assert small.status == 0 and small.pred < full.pred <= stationarity(small, delta) * (1.0 + 1e-6)


def test_correction_rows_are_exact_at_the_full_step(clip, q_warm):
    """correction_stages writes every ground and collision row as c(q (+) d) + C (dq - d) >= 0: a zero step returns the
    assembled bounds, and the shift of a step d is the row's second-order error, so it shrinks four times when d
    halves (the median row; a row at a distance kink shrinks less)."""
    q = q_warm
    stages, c, _ = clip.assemble(q, DELTA_MAX)
    assert all(len(st.l_ground) == len(r.sample) and len(st.l_coll) == len(r.pair)
               for st, r in zip(stages, clip.row_ids))
    assert len(np.concatenate([r.sample for r in clip.row_ids])) and len(np.concatenate([r.pair for r in clip.row_ids]))
    zero = clip.correction_stages(stages, q, np.zeros((len(q), clip.nv)), [])
    for st, st0 in zip(stages, zero):
        assert np.allclose(st0.l_ground, st.l_ground, atol=1e-9) and np.allclose(st0.l_coll, st.l_coll, atol=1e-9)
    step = clip.step_qp(stages, c, DELTA_MAX)
    assert step.status == 0
    shift = []
    for eps in (1e-2, 5e-3):
        d = eps * step.dq / np.abs(step.dq).max()
        new = clip.correction_stages(stages, kin.integrate(clip.model, q, d, 1.0), d, [])
        shift.append([np.concatenate([a.l_ground - b.l_ground for a, b in zip(new, stages)]),
                      np.concatenate([a.l_coll - b.l_coll for a, b in zip(new, stages)])])
    for big, small in zip(*shift):
        on = np.abs(big) > 1e-9
        assert on.sum() > 10 and 3.9 < np.median(big[on] / small[on]) < 4.1


def test_fixture_solve_matches_its_reference(tmp_path):
    """The fixture clip on the A3 after 3 SQP iterations equals fixed_finger_qpos of tests/data/soma_ref.npz within
    1e-6; the reference holds AMD Zen 4 bits, and another CPU can differ in the last bits (docs/installation.md)."""
    ref = np.load(conftest.FIXTURE_NPZ)
    q, info = solve(conftest.fixture_problem(tmp_path, load_robot()), SqpConfig(max_iter=3))
    assert info["iterations"] == int(ref["fixed_finger_iterations"])
    err = np.abs(q - ref["fixed_finger_qpos"]).max()
    assert err < 1e-6, err


def test_smoothness_and_contact_weigh_one_physical_motion_at_every_rate():
    """At twice RATE_FPS the smoothness weights are 2^4 times, the contact slopes 2 times and the contact half-width
    half those at RATE_FPS."""
    robot = load_robot()
    K = len(robot.slots["slot_ids"])
    still = dict(targets=np.zeros((3, K, 3)), normal_targets=np.tile([0.0, 0.0, 1.0], (3, K, 1)),
                 toe=np.zeros((3, 0, 3)), heel=np.zeros((3, 0, 3)))   # three frames on the floor, normals +z
    sv = {fps: Solver(problem_from_source(Source(fps=fps, **still), robot, ground=ground.FLOOR), SqpConfig())
          for fps in (RATE_FPS, 2.0 * RATE_FPS)}
    slow, fast = sv[RATE_FPS], sv[2.0 * RATE_FPS]
    assert np.allclose(fast.lam, 16.0 * slow.lam, rtol=1e-12, atol=0.0)
    assert len(slow.con_w[0]) == 2 * K and np.array_equal(fast.con_w[0], 2.0 * slow.con_w[0])
    assert fast.con_delta == 0.5 * slow.con_delta == 0.5 * SqpConfig().contact_delta
