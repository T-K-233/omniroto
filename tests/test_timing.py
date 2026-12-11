import io

import numpy as np
import pytest

import conftest
from roto.datasets import soma, timing
from roto.retarget import load_robot
from roto.retarget.problem import ROBOTS

G = 9.81


def test_resample_plays_the_clip_with_its_durations_scaled():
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
    lines = str(np.load(conftest.FIXTURE_NPZ)["bvh"]).splitlines()
    names, _, _, channels, _, _ = soma.read_bvh_header(io.StringIO("\n".join(lines)))
    hips = names.index("Hips")
    col = sum(map(len, channels[:hips])) + channels[hips].index("Yposition")
    k = next(i for i, line in enumerate(lines) if line.startswith("Frame Time:"))
    rows = np.tile(np.array(lines[k + 1].split(), dtype=float), (n, 1))
    t = np.arange(n) / 120.0
    rows[:, col] += 100.0 * (v0 * t - G * t ** 2 / 2)
    motion = [" ".join(f"{x:.6f}" for x in row) for row in rows]
    path.write_text("\n".join(lines[:k - 1] + [f"Frames: {n}", lines[k]] + motion) + "\n")
    return path


@pytest.mark.parametrize("fps", (timing.OUTPUT_FPS, 50.0))
@pytest.mark.parametrize("name", ROBOTS)
def test_a_bvh_clip_in_flight_falls_at_g(tmp_path, name, fps):
    T, v0 = 41, 4.0
    rig = soma.bound_rig(load_robot(name), conftest.RIG)
    s = float(rig["smpl_scale"])
    src = soma.source_from_bvh(flight_bvh(tmp_path / "flight.bvh", 4 * (T - 1) + 1, v0), rig, fps)
    assert src.fps == fps and len(src.targets) == int(np.floor((T - 1) / 30 * fps * np.sqrt(s) + 1e-9)) + 1
    acc, speed, _ = np.polyfit(np.arange(len(src.heel)) / src.fps, src.heel[:, 0, 2], 2)
    assert 2 * acc == pytest.approx(-G, rel=2e-3) and speed == pytest.approx(np.sqrt(s) * v0, rel=2e-3)
