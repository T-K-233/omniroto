"""The PARC source (parc.py), its terrain and the solve of a terrain clip: the original and with-terrain file layouts,
the character's forward kinematics, terrain boxes, supports and inpainted terrain of a synthetic step-up motion, the
terrain source of an original (copy with the same motion, or inpainted), each robot's PARC binding and its source,
time scaling, the terrain as the ground of a problem, ``roto parc`` and ``roto run_parc``, and, with ROTO_PARC, the
clip set and the inpainted wall of a climbing original.
"""
import json
import pickle
from dataclasses import replace
from pathlib import Path

import mujoco
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

import conftest
from conftest import PARC, robot
from roto import cli, ground, kin
from roto.datasets import parc, timing
from roto.datasets.soma import bound_rig, source_from_bvh
from roto.retarget import Solver, SqpConfig, load_robot, problem_from_source
from roto.retarget.config import HARD_TOL

SOLE = -(0.421546 + 0.40987 + 0.0225 + 0.0275)             # m, the soles below the root in the zero pose
PARC_ROBOTS = ("unitree_g1", "a3_ultra_t3d0")              # the robots with a PARC binding (parc_targets.npz)
TESSELLATION = 2.5e-3                                       # m, largest gap of the geom tessellation of bind_robot.py


def frames_of(motion: parc.ParcMotion) -> np.ndarray:
    """The frames (T, 34) of an original file holding ``motion`` (the inverse of ``read_original``)."""
    cols, rot = [motion.root_pos, Rotation.from_quat(motion.root_rot).as_rotvec()], motion.joint_rot
    for j, ((name, _, _), k) in enumerate(zip(parc.CHAR_BODIES[1:], parc.CHAR_DOFS)):
        r = Rotation.from_quat(rot[:, j]).as_rotvec()
        if k == 3:
            cols.append(r)
        elif k == 1:
            cols.append(r @ np.array(parc.CHAR_HINGE_AXIS[name])[:, None])
    return np.concatenate(cols, axis=1)


def random_motion(T: int, seed: int) -> parc.ParcMotion:
    """A motion of random joint rotations that respects the hinges and the fixed hands."""
    rng = np.random.default_rng(seed)
    rot = []
    for (name, _, _), k in zip(parc.CHAR_BODIES[1:], parc.CHAR_DOFS):
        if k == 3:
            rot.append(Rotation.from_rotvec(rng.normal(0, 0.5, (T, 3))).as_quat())
        elif k == 1:
            rot.append(Rotation.from_rotvec(rng.uniform(-1, 1, (T, 1)) * parc.CHAR_HINGE_AXIS[name]).as_quat())
        else:
            rot.append(np.tile([0.0, 0.0, 0.0, 1.0], (T, 1)))
    return parc.ParcMotion(root_pos=rng.normal(size=(T, 3)), root_rot=Rotation.random(T, random_state=seed).as_quat(),
                           joint_rot=np.stack(rot, axis=1), fps=30.0)


def step_up(T_stand=20, T_move=24, height=0.6, dist=2.0) -> parc.ParcMotion:
    """The zero pose standing on the ground at x = 0, gliding to x = dist over an arc that rises to ``height`` + 0.1
    in the first third and lands at ``height``, standing there."""
    s = np.linspace(0.0, 1.0, T_move)
    arc = np.where(s < 1 / 3, 3 * s * (height + 0.1), np.where(s < 0.9, height + 0.1, height + (1 - s)))
    x = np.concatenate([np.zeros(T_stand), dist * s, np.full(T_stand, dist)])
    z = np.concatenate([np.zeros(T_stand), arc, np.full(T_stand, height)]) - SOLE
    T = len(x)
    return parc.ParcMotion(root_pos=np.stack([x, np.zeros(T), z], axis=1), root_rot=np.tile([0.0, 0, 0, 1], (T, 1)),
                           joint_rot=np.tile([0.0, 0, 0, 1], (T, len(parc.CHAR_BODIES) - 1, 1)), fps=30.0)


def write_original(path: Path, motion: parc.ParcMotion):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump({"frames": frames_of(motion), "fps": int(motion.fps), "loop_mode": 0}, f)


def write_with_terrain(path: Path, motion: parc.ParcMotion, hf: np.ndarray):
    path.parent.mkdir(parents=True, exist_ok=True)
    m = dict(root_pos=motion.root_pos, root_rot=motion.root_rot, joint_rot=motion.joint_rot, fps=motion.fps)
    t = dict(hf=hf, min_point=np.array([-1.0, -1.0]), dx=0.4)
    with open(path, "wb") as f:
        pickle.dump({"motion_data": pickle.dumps(m), "terrain_data": pickle.dumps(t), "misc_data": pickle.dumps({})}, f)


def test_read_original_takes_the_frames_layout(tmp_path):
    m = random_motion(7, 0)
    write_original(tmp_path / "a.pkl", m)
    r = parc.read_original(tmp_path / "a.pkl")
    assert r.hf is None and r.fps == 30.0 and np.array_equal(r.root_pos, m.root_pos)
    assert np.abs(parc.body_poses(r)[1] - parc.body_poses(m)[1]).max() < 1e-12
    with open(tmp_path / "b.pkl", "wb") as f:
        pickle.dump({"frames": np.zeros((3, 30)), "fps": 30}, f)
    with pytest.raises(ValueError):
        parc.read_original(tmp_path / "b.pkl")


def test_read_parc_takes_the_motion_and_the_terrain(tmp_path):
    m, hf = random_motion(5, 1), np.arange(6.0).reshape(2, 3)
    write_with_terrain(tmp_path / "a.pkl", m, hf)
    r = parc.read_parc(tmp_path / "a.pkl")
    assert np.array_equal(r.hf, hf) and np.array_equal(r.min_point, [-1.0, -1.0]) and r.dx == 0.4
    assert np.array_equal(r.joint_rot, m.joint_rot) and r.fps == 30.0
    write_original(tmp_path / "b.pkl", m)
    with pytest.raises(ValueError):
        parc.read_parc(tmp_path / "b.pkl")


def test_zero_pose_bodies_sit_at_their_offsets():
    m = step_up(1, 1, 0.0, 0.0)
    R, p = parc.body_poses(m)
    assert np.allclose(R, np.eye(3))
    expect = np.zeros((len(parc.CHAR_BODIES), 3))
    for j, (_, parent, off) in enumerate(parc.CHAR_BODIES[1:], start=1):
        expect[j] = expect[parent] + off
    assert np.allclose(p[0], expect + m.root_pos[0])
    pts, body = parc.character_points(m)
    assert abs(pts[0, :, 2].min() - (m.root_pos[0, 2] + SOLE)) < 1e-12   # the soles are the lowest samples
    assert set(body.tolist()) == set(range(len(parc.CHAR_BODIES)))


def test_terrain_boxes_cover_every_node_at_its_height():
    """Each node's column is the union of the boxes: a point 1 mm above a node centre lies 1 mm outside, one 1 mm
    below lies inside; equal neighbours share one box, and every box reaches ``depth`` below the lowest node."""
    hf = np.array([[0.0, 0.0, 0.6], [0.0, 0.6, 0.6], [0.2, 0.2, 0.2]])
    mp, dx, depth = np.array([1.0, -2.0]), 0.4, 1.0
    boxes = parc.terrain_boxes(hf, mp, dx, depth)
    assert len(boxes) == 5 and all(b.shape == (8, 3) for b in boxes)
    assert all(np.isclose(b[:, 2].min(), -depth) for b in boxes)
    i, j = np.indices(hf.shape).reshape(2, -1)
    xy = mp + np.stack([i, j], axis=1) * dx
    G = ground.boxes_of_corners(boxes)
    for dz, sign in ((1e-3, 1.0), (-1e-3, -1.0)):
        d = ground.distance(G, np.column_stack([xy, hf.ravel() + dz]))
        assert np.allclose(d, sign * 1e-3, atol=1e-12)


def test_supports_of_the_step_up_are_the_standing_feet():
    m = step_up()
    pts, _ = parc.character_points(m)
    low, sup = parc.supports(m, pts)
    standing = np.r_[1:19, 45:63]                      # standing frames (the speed is a central difference)
    assert sup[standing, :2].all() and not sup[20:44, :2].any() and not sup[:, 2:].any()
    assert np.allclose(low[1:19, :2, 2], 0.0) and np.allclose(low[45:63, :2, 2], 0.6)


def test_inpainted_step_up_holds_both_stances_and_keeps_out_of_the_motion():
    m = step_up()
    hf, mp, dx = parc.inpaint_terrain(m)
    assert dx == parc.DX
    pts, _ = parc.character_points(m)

    def height(xy):
        i, j = np.rint((np.asarray(xy) - mp) / dx).astype(int)
        return hf[i, j]

    assert height([0.0, 0.0]) == 0.0 and abs(height([2.0, 0.0]) - 0.6) < 1e-9
    assert set(np.unique(hf).round(6)) == {0.0, 0.6}
    ij = np.rint((pts[..., :2].reshape(-1, 2) - mp) / dx).astype(int)
    assert (pts[..., 2].ravel() >= hf[ij[:, 0], ij[:, 1]] - parc.SINK - 1e-12).all()   # no node above the motion
    # the face between the levels lies between the two stances' feet
    xs = mp[0] + np.arange(hf.shape[0]) * dx
    raised = xs[(hf > 0).any(axis=1)]
    assert 0.1 < raised.min() - dx / 2 < 1.9


def test_load_motion_takes_the_terrain_of_a_copy_with_the_same_motion(tmp_path):
    m = step_up()
    orig = tmp_path / parc.ORIGINAL_DIR / "cat" / "clip.pkl"
    write_original(orig, m)
    hf = np.zeros((4, 4))
    hf[2:, :] = 0.6
    write_with_terrain(parc.copy_path(orig), m, hf)
    motion, source = parc.load_motion(orig)
    assert source == "copy" and np.array_equal(motion.hf, hf)
    moved = parc.ParcMotion(m.root_pos + [0.0, 0.0, 0.01], m.root_rot, m.joint_rot, m.fps)
    write_with_terrain(parc.copy_path(orig), moved, hf)
    motion, source = parc.load_motion(orig)
    assert source == "inpainted" and abs(motion.hf.max() - 0.6) < 1e-9
    motion, source = parc.load_motion(parc.copy_path(orig))
    assert source == "file" and np.array_equal(motion.hf, hf)


def test_an_original_outside_the_release_layout_has_no_copy(tmp_path, monkeypatch):
    """A path that is not <release>/initial/<category>/<name> has no copy, so its original is inpainted."""
    for path in ("clip.pkl", "cat/clip.pkl", "/tmp/clip.pkl", "release/other/cat/clip.pkl"):
        assert parc.copy_path(path) is None
    assert parc.copy_path("initial/cat/clip.pkl") == Path("initial_aug/cat/clip.pkl")
    monkeypatch.chdir(tmp_path)
    write_original(Path("clip.pkl"), step_up())
    motion, source = parc.load_motion("clip.pkl")
    assert source == "inpainted" and abs(motion.hf.max() - 0.6) < 1e-9


@pytest.mark.skipif(not PARC.is_dir(), reason="PARC release absent (set ROTO_PARC)")
def test_clip_set_and_terrain_of_a_climbing_original():
    clips = parc.original_clips(PARC)
    cats = [c.parent.name for c in clips]
    assert len(clips) == 139 and "misc_mdm" not in cats and not any(c.stem.endswith("_flipped") for c in clips)
    motion, source = parc.load_motion(PARC / "initial" / "running" / "dm_beyond_running_000.pkl")
    assert source == "copy"
    motion, source = parc.load_motion(PARC / "initial" / "climbing" / "climbing_up_down_terrain_002_opt.pkl")
    assert source == "inpainted" and abs(motion.hf.max() - 2.0) < parc.LEVEL_TOL   # the wall top where hands rest


def geom_distance(x: np.ndarray, kind: str, par) -> np.ndarray:
    """Signed distance (N,) of the points ``x`` (N, 3) to one geom of parc.CHAR_GEOMS, in its body frame."""
    par = np.asarray(par, dtype=np.float64)
    if kind == "sphere":
        return np.linalg.norm(x - par[:3], axis=1) - par[3]
    if kind == "capsule":
        a, e = par[:3], par[3:6]
        t = np.clip((x - a) @ (e - a) / ((e - a) @ (e - a)), 0.0, 1.0)
        return np.linalg.norm(x - a - t[:, None] * (e - a), axis=1) - par[6]
    d = np.abs(x - par[:3]) - par[3:]
    return np.linalg.norm(np.maximum(d, 0.0), axis=1) + np.minimum(d.max(axis=1), 0.0)


@pytest.mark.parametrize("name", PARC_ROBOTS)
def test_parc_binding_puts_every_slot_on_its_character_body(name):
    """parc_targets.npz (tools/bind_robot.py): every slot's segment is the character body it rides (UMR's character
    schema has one segment per body); its zero-pose point lies within TESSELLATION of a geom surface of that body;
    its robot point and normal are its body-frame point and unit normal at the bind pose; the scale is the robot
    height over the character height (z extents of the robot's visual meshes at the bind pose and of the character's
    zero pose)."""
    rob = load_robot(name)
    b = rob.parc
    assert np.array_equal(b["part_names"][b["part_ids"]], b["character_body_names"])
    for body in set(b["character_body_names"].tolist()):
        x = b["character_local_pos"][b["character_body_names"] == body]
        d = np.min([np.abs(geom_distance(x, k, p)) for n, k, p in parc.CHAR_GEOMS if n == body], axis=0)
        assert d.max() < TESSELLATION, body
    m = kin.load_model(rob.model_path)
    d = mujoco.MjData(m)
    kin.forward(m, d, rob.bind_qpos)
    bid = np.array([m.body(str(n)).id for n in b["body_names"]])
    R = d.xmat[bid].reshape(-1, 3, 3)
    assert np.allclose(np.einsum("kab,kb->ka", R, b["local_pos"]) + d.xpos[bid], b["bind_world_pos"], atol=1e-9)
    assert np.allclose(np.einsum("kab,kb->ka", R, b["local_normals"]), b["bind_world_normals"], atol=1e-9)
    assert np.allclose(np.linalg.norm(b["bind_world_normals"], axis=1), 1.0)
    z = np.concatenate([(v @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g])[:, 2] for g, v in kin.visual_meshes(m)
                        if m.geom_bodyid[g] != 0])
    assert float(b["height_scale"]) == pytest.approx(np.ptp(z) / np.ptp(parc._ZERO_POINTS[:, 2]), rel=0.02)


def test_a_robot_without_a_parc_binding_has_no_parc_source():
    with pytest.raises(ValueError, match="parc_targets.npz"):
        parc.parc_clip("clip.pkl", replace(load_robot("unitree_g1"), parc=None))


def test_character_source_rides_on_the_bodies():
    """A slot target is its bound point under its character body's pose times the scale, at the times of the time
    scaling; a slot normal is its robot bind normal turned with that body."""
    b, m, s = robot().parc, random_motion(9, 3), 0.8
    src = parc.character_source(m, b, s)
    body = np.array([parc._BODY_NAMES.index(str(n)) for n in b["character_body_names"]])
    R, p = timing.resample(*parc.body_poses(m), timing.source_frames(9, m.fps, s))
    assert len(src.targets) == int(np.floor(8 * np.sqrt(s))) + 1 and src.fps == timing.OUTPUT_FPS
    assert np.allclose(src.targets, s * (np.einsum("tkab,kb->tka", R[:, body], b["character_local_pos"]) + p[:, body]))
    assert np.allclose(src.normal_targets, np.einsum("tkab,kb->tka", R[:, body], b["bind_world_normals"]))


def fixture_terrain_clip(src) -> parc.ParcClip:
    """A ParcClip of the source ``src`` on one block of terrain whose top is the lowest source slot, scale 1."""
    frames = len(src.targets)
    lo, hi = src.targets[..., :2].reshape(-1, 2).min(axis=0), src.targets[..., :2].reshape(-1, 2).max(axis=0)
    dx = 0.4
    mp = lo - dx
    hf = np.full(tuple(np.ceil((hi - mp) / dx).astype(int) + 2), float(src.targets[..., 2].min()))
    boxes = np.array(parc.terrain_boxes(hf, mp, dx, parc.TERRAIN_DEPTH))
    motion = parc.ParcMotion(np.zeros((frames, 3)), np.tile([0.0, 0, 0, 1], (frames, 1)),
                             np.tile([0.0, 0, 0, 1], (frames, 14, 1)), src.fps, hf, mp, dx)
    return parc.ParcClip(source=src, terrain=boxes, scale=1.0, depth_max=0.0, motion=motion,
                         terrain_source="inpainted")


def test_a_terrain_is_the_ground_of_its_problem(tmp_path):
    """The terrain boxes as the ground of the first 6 fixture frames: the targets unshifted, the floor samples and
    colliders against the boxes, and the ground contact rows of the slots on the terrain."""
    src = source_from_bvh(str(conftest.write_fixture_bvh(tmp_path / "fixture.bvh")), bound_rig(robot(), conftest.RIG))
    clip = fixture_terrain_clip(replace(src, **{k: getattr(src, k)[:6] for k in ("targets", "normal_targets", "toe",
                                                                                 "heel")}))
    sv = Solver(problem_from_source(clip.source, robot(), ground=clip.ground), SqpConfig())
    assert np.array_equal(sv.targets, clip.source.targets) and np.array_equal(sv.ground, clip.ground)
    assert len(sv.floor_samples) > 0 and len(sv.hull_box) > 0
    assert sum(len(k) for k in sv.contact.slots) > 0 and sv.n_contact_slot_frames > 0


def test_roto_parc_writes_the_terrain(tmp_path, monkeypatch, model):
    """``roto parc`` on the character standing on a block for 8 frames: a solve on the terrain, the scaled terrain in
    the output, the terrain source in info, and a QA record with no terrain penetration, no source floor and the
    contact metrics measured on the block."""
    clip = fixture_terrain_clip(parc.character_source(step_up(4, 0, 0.0, 0.0), robot().parc, 1.0))
    monkeypatch.setattr(parc, "parc_clip", lambda path, rob: clip)
    (tmp_path / "clip.pkl").write_bytes(b"")
    cli.main(["parc", str(tmp_path / "clip.pkl"), str(tmp_path / "out.npz")])
    z = np.load(tmp_path / "out.npz")
    m = clip.motion
    assert z["qpos"].shape == (8, model.nq) and float(z["fps"]) == 30.0 and str(z["stem"]) == "clip"
    assert np.array_equal(z["terrain_hf"], m.hf) and np.array_equal(z["terrain_min_point"], m.min_point)
    assert float(z["terrain_dx"]) == m.dx and np.array_equal(z["terrain_boxes"], clip.terrain)
    assert str(z["terrain_source"]) == "inpainted" and float(z["scale"]) == 1.0
    info = json.loads(str(z["info"]))
    assert "source_floor" not in info and info["n_floor_samples"] > 0
    assert info["terrain_source"] == "inpainted"
    assert info["max_violations"]["ground"] <= HARD_TOL
    qa = info["qa"]
    assert qa["source_floor"] is None and qa["pen_max_mm"] == 0.0
    assert np.isfinite(qa["slip_cms"]) and qa["contact_steps"] > 0 and np.isfinite(qa["hover_mm_p95"])
    assert "source_floor" not in qa["flags"] and "ground" not in qa["flags"]


def test_run_parc_skips_done_clips_and_records_a_failed_one(tmp_path, capsys):
    """``roto run_parc`` on two originals, a mirrored and a generated clip: the done clip is skipped; the other, whose
    frames have 30 columns, fails with a summary line (no frames: its file cannot be read) and keeps its log."""
    release, out = tmp_path / "release", tmp_path / "out"
    for rel in ("cat/a.pkl", "cat/b.pkl", "cat/a_flipped.pkl", "misc_mdm/c.pkl"):
        write_original(release / parc.ORIGINAL_DIR / rel, step_up(2, 2))
    with open(release / parc.ORIGINAL_DIR / "cat" / "a.pkl", "wb") as f:
        pickle.dump({"frames": np.zeros((6, 30)), "fps": 30}, f)
    (out / "cat").mkdir(parents=True)
    (out / "cat" / "b.npz").write_bytes(b"")
    assert cli.main(["run_parc", "--release", str(release), "--out", str(out), "--workers", "2"]) == 1
    assert capsys.readouterr().out.startswith("2 clips, 1 done already, 1 to run (0 frames), 2 workers")
    rows = [json.loads(s) for s in (out / "summary.jsonl").read_text().splitlines()]
    assert [(r["stem"], r["status"], r["returncode"], r["frames"]) for r in rows] == [("cat__a", "error", 1, 0)]
    assert "expected (T, 34)" in (out / "logs" / "cat__a.log").read_text()
    assert sorted(p.name for p in (out / "cat").iterdir()) == ["b.npz"]
