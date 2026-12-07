"""soma.py on the synthetic fixture clip of tools/build_fixture_clip.py (tests/data/soma_ref.npz), its floor estimate
on synthetic feet and the rig file of prepare."""
from dataclasses import replace

import numpy as np
import pytest

import conftest
from roto.datasets import soma

FEET = ("left_foot", "right_foot")


def _two_feet(z0, T=120, lift=0.08, fps=30.0):
    """Targets (T, 4, 3) of two feet (two slots each) walking: alternating lifts above a floor at z0."""
    names = np.array([FEET[0]] * 2 + [FEET[1]] * 2)
    phase = np.sin(2 * np.pi * np.arange(T) / fps)
    left_lift, right_lift = np.clip(phase, 0, None) * lift, np.clip(-phase, 0, None) * lift
    tg = np.zeros((T, 4, 3))
    tg[:, 0, 2], tg[:, 1, 2] = z0 + left_lift, z0 + 0.004 + left_lift
    tg[:, 2, 2], tg[:, 3, 2] = z0 + right_lift, z0 + 0.004 + right_lift
    tg[:, 0:2, 0] = (np.cumsum(left_lift > 0.01) * 0.01)[:, None]
    tg[:, 2:4, 0] = (np.cumsum(right_lift > 0.01) * 0.01)[:, None]
    tg[:, 0:2, 1], tg[:, 2:4, 1] = 0.1, -0.1
    return tg, names


def test_floor_estimate_recovers_offset():
    tg, names = _two_feet(z0=-0.012)
    est = soma.estimate_floor(tg, names, FEET)
    assert abs(est["z0"] + 0.012) < 1e-3
    assert abs(est["z_left"] + 0.012) < 1e-3 and abs(est["z_right"] + 0.012) < 1e-3
    assert est["n_stance_frames"] > 0 and est["note"] == "ok"


def test_floor_estimate_lifted_foot_falls_back():
    tg, names = _two_feet(z0=-0.02)
    tg[:, 2:4, 2] += 0.25  # right foot never rests
    est = soma.estimate_floor(tg, names, FEET)
    assert abs(est["z0"] + 0.02) < 1e-3
    assert abs(est["z_right"] - est["z0"]) < 1e-9
    assert "right foot never rests" in est["note"]


def test_floor_estimate_clamps():
    est = soma.estimate_floor(*_two_feet(z0=-0.3), FEET)
    assert est["z0"] == pytest.approx(-soma.CLAMP)
    assert "clamped" in est["note"]


def test_floor_estimate_both_feet_lifted_uses_the_prior():
    tg, names = _two_feet(z0=-0.017)
    tg[..., 2] += 0.1
    other = np.zeros((len(tg), 1, 3))
    other[..., 2] = -0.017
    est = soma.estimate_floor(np.concatenate([tg, other], axis=1), np.append(names, "pelvis"), FEET)
    assert est["z0"] == est["z_left"] == est["z_right"] == soma.PRIOR_Z0
    assert est["n_stance_frames"] == 0
    assert "both feet lifted" in est["note"]


def test_prepare_writes_the_rig_to_the_path_given(tmp_path, monkeypatch):
    """prepare writes the rig to the path it is given, a name without .npz too; a failed write leaves no file."""
    bones, out = tmp_path / "bones", tmp_path / "out"
    (bones / soma.SHAPE_FILE).parent.mkdir(parents=True)
    np.savez(bones / soma.SHAPE_FILE, **{k: np.zeros(n) for k, n in soma.MHR_SIZES.items()})
    faces = np.arange(6).reshape(2, 3)
    monkeypatch.setattr(soma, "build_rig", lambda shape, soma_x: {"faces": faces})
    assert soma.prepare(bones, "soma_x", out / "rig") == out / "rig"
    with np.load(out / "rig") as z:
        assert z.files == ["faces"] and np.array_equal(z["faces"], faces)

    class Unpicklable:
        def __reduce__(self):
            raise RuntimeError("not picklable")

    monkeypatch.setattr(soma, "build_rig", lambda shape, soma_x: {"faces": np.array([Unpicklable()], dtype=object)})
    with pytest.raises(RuntimeError, match="not picklable"):
        soma.prepare(bones, "soma_x", out / "rig2")
    assert [p.name for p in out.iterdir()] == ["rig"]


@pytest.fixture(scope="module")
def ref(tmp_path_factory):
    path = conftest.write_fixture_bvh(tmp_path_factory.mktemp("bvh") / "clip.bvh")
    z = dict(np.load(conftest.FIXTURE_NPZ))
    return z, soma.source_from_bvh(path, soma.bound_rig(conftest.robot(), conftest.RIG))


def test_the_tool_writes_the_fixture_clip(ref):
    """tools/build_fixture_clip.py writes the BVH of soma_ref.npz character for character."""
    z, _ = ref
    assert conftest.load_tool("build_fixture_clip").bvh_text(soma.load_rig(conftest.RIG)) == str(z["bvh"])


def test_the_bind_pose_skins_to_the_rest_mesh():
    """Linear blend skinning at the bind pose (bind_quaternions and rest local translations) returns the rest
    vertices."""
    s = soma.bound_rig(conftest.robot(), conftest.RIG)
    B, P = conftest.load_tool("build_fixture_clip").bind_pose(s)
    G = np.tile(np.eye(4), (1, len(B), 1, 1))
    G[0, :, :3, :3], G[0, :, :3, 3] = B, P
    assert np.abs(soma.skin(soma.skinning_rig(G, s), s)[0] - s["rest_vertices"]).max() < 1e-5


def test_a_rig_field_in_the_binding_gives_way_to_the_rig():
    robot = conftest.robot()
    stale = replace(robot, soma={**robot.soma, "public_joint_names": np.array(["Hips"]), "faces": np.zeros((1, 3))})
    s, ref = soma.bound_rig(stale, conftest.RIG), soma.bound_rig(robot, conftest.RIG)
    assert s.keys() == ref.keys() and all(np.array_equal(s[k], ref[k]) for k in ref)


def test_targets_match_the_reference(ref):
    z, src = ref
    assert np.array_equal(conftest.robot().soma["slot_ids"], z["slot_ids"])
    assert src.fps == 30.0
    assert src.targets.shape == src.normal_targets.shape == z["targets"].shape == (
        conftest.fixture_frames(conftest.robot()), 426, 3)
    for name in ("targets", "normal_targets", "toe", "heel"):
        assert np.abs(getattr(src, name) - z[name]).max() < 1e-6, name
    assert np.allclose(np.linalg.norm(src.normal_targets, axis=-1), 1.0)


def test_feet_tracks(ref):
    """Both feet stand flat at the start and the end, and each lifts once for its step, the left foot first (a planted
    toe dips at most 20 um between BVH frames, where the joint rotations are interpolated); the heel stays above the
    toe, and the left foot on +y (x forward, z up)."""
    _, src = ref
    T = len(src.targets)
    assert src.toe.shape == src.heel.shape == (T, 2, 3)
    lift = src.toe[:, :, 2] - src.toe[0, :, 2]
    assert np.abs(lift[-1]).max() < 1e-6 and np.all(lift.max(axis=0) > 0.04) and np.all(lift > -2e-5)
    assert lift[:, 0].argmax() < lift[:, 1].argmax()
    assert np.all(src.toe[-1, :, 0] - src.toe[0, :, 0] > 0.2)          # one step forward
    assert np.all(src.heel[:, :, 2] > src.toe[:, :, 2])
    assert np.all(src.toe[:, 0, 1] > src.toe[:, 1, 1])
