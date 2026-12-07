"""The time rule of every source (roto.datasets.timing): the resampling at the scaled durations, and a SOMA BVH clip
in flight that gives floor((T - 1) sqrt(s)) + 1 frames and falls at g on each robot."""
import io

import numpy as np
import pytest

import conftest
from roto.datasets import soma, timing
from roto.retarget import load_robot
from roto.retarget.problem import ROBOTS

G = 9.81   # m/s^2


def test_resample_plays_the_clip_with_its_durations_scaled():
    """A body moving and turning at a constant rate per frame keeps its path, at that rate divided by r = sqrt(s) per
    frame, over floor((T - 1) r) + 1 frames that start at the clip's first pose."""
    T, r, v, w = 31, 0.88, np.array([0.01, -0.02, 0.005]), 0.03
    t = np.arange(T, dtype=float)
    rot = np.zeros((T, 1, 3, 3))
    rot[:, 0, 0, 0] = rot[:, 0, 1, 1] = np.cos(w * t)
    rot[:, 0, 0, 1], rot[:, 0, 1, 0], rot[:, 0, 2, 2] = -np.sin(w * t), np.sin(w * t), 1.0
    out_rot, out_pos = timing.resample(rot, t[:, None, None] * v, timing.source_frames(T, timing.OUTPUT_FPS, r * r))
    n = int(np.floor((T - 1) * r)) + 1
    assert out_pos.shape == (n, 1, 3) and out_rot.shape == (n, 1, 3, 3)
    assert np.allclose(np.diff(out_pos[:, 0], axis=0), v / r)
    assert np.allclose(np.arctan2(out_rot[:, 0, 1, 0], out_rot[:, 0, 0, 0]), w * np.arange(n) / r)


def flight_bvh(path, n: int, v0: float):
    """The first pose of the fixture clip held for ``n`` rows at 120 fps while the Hips fly up at ``v0`` m/s and fall
    at G."""
    lines = str(np.load(conftest.FIXTURE_NPZ)["bvh"]).splitlines()
    names, _, _, channels, _, _ = soma.read_bvh_header(io.StringIO("\n".join(lines)))
    hips = names.index("Hips")
    col = sum(map(len, channels[:hips])) + channels[hips].index("Yposition")
    k = next(i for i, line in enumerate(lines) if line.startswith("Frame Time:"))
    rows = np.tile(np.array(lines[k + 1].split(), dtype=float), (n, 1))
    t = np.arange(n) / 120.0
    rows[:, col] += 100.0 * (v0 * t - G * t ** 2 / 2)   # cm, SOMA y up
    motion = [" ".join(f"{x:.6f}" for x in row) for row in rows]
    path.write_text("\n".join(lines[:k - 1] + [f"Frames: {n}", lines[k]] + motion) + "\n")
    return path


@pytest.mark.parametrize("name", ROBOTS)
def test_a_bvh_clip_in_flight_falls_at_g(tmp_path, name):
    """A SOMA BVH clip of T frames at 30 fps (4 (T - 1) + 1 rows at 120 fps) gives floor((T - 1) sqrt(s)) + 1 frames
    at 30 fps. In flight the robot's ankle rises at sqrt(s) times the human speed and falls at G."""
    T, v0 = 41, 4.0
    rig = soma.bound_rig(load_robot(name), conftest.RIG)
    s = float(rig["smpl_scale"])
    src = soma.source_from_bvh(flight_bvh(tmp_path / "flight.bvh", 4 * (T - 1) + 1, v0), rig)
    assert src.fps == timing.OUTPUT_FPS and len(src.targets) == int(np.floor((T - 1) * np.sqrt(s))) + 1
    acc, speed, _ = np.polyfit(np.arange(len(src.heel)) / src.fps, src.heel[:, 0, 2], 2)
    assert 2 * acc == pytest.approx(-G, rel=2e-3) and speed == pytest.approx(np.sqrt(s) * v0, rel=2e-3)
