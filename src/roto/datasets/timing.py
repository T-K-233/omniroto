"""The time rule of every source: a robot at the scale s (robot length over human length) plays a clip with its
durations times sqrt(s), dynamic similarity at a constant Froude number. Lengths scale by s and durations by sqrt(s),
so speeds scale by sqrt(s), joint angular speeds by 1 / sqrt(s), and accelerations stay: a flight phase falls at g on
the robot as on the human.

Output frame k at OUTPUT_FPS is the source at time k / (OUTPUT_FPS sqrt(s)) (``source_frames``): a clip of T frames
at OUTPUT_FPS becomes floor((T - 1) sqrt(s)) + 1 frames, a clip of duration D floor(D OUTPUT_FPS sqrt(s)) + 1 frames.
A reader interpolates its rotations and positions at those times (``resample``) and computes everything else from
them.
"""
import numpy as np
from scipy.spatial.transform import Rotation, Slerp

OUTPUT_FPS = 30.0   # frame rate of every output


def source_frames(n: int, fps: float, scale: float) -> np.ndarray:
    """The source frame, fractional, of every output frame of a clip of ``n`` frames at ``fps`` on a robot at the
    scale ``scale``: k / r for k = 0 .. floor((n - 1) r), r = sqrt(scale) OUTPUT_FPS / fps output frames per source
    frame."""
    r = np.sqrt(scale) * (OUTPUT_FPS / fps)
    return np.minimum(np.arange(int(np.floor((n - 1) * r + 1e-9)) + 1) / r, n - 1)


def resample(rot: np.ndarray, pos: np.ndarray, tau: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Rotations (T, B, 3, 3) by slerp and positions (T, ..., 3) linearly at the fractional frames ``tau`` in
    [0, T - 1]."""
    T, shape = len(rot), (len(tau),) + (1,) * (pos.ndim - 1)
    i = np.minimum(np.floor(tau).astype(int), T - 2) if T > 1 else np.zeros(len(tau), dtype=int)
    w = (tau - i).reshape(shape) if T > 1 else np.zeros(shape)
    out_pos = pos[i] * (1.0 - w) + pos[np.minimum(i + 1, T - 1)] * w
    out_rot = np.empty((len(tau),) + rot.shape[1:])
    for b in range(rot.shape[1]):
        out_rot[:, b] = (Slerp(np.arange(T), Rotation.from_matrix(rot[:, b]))(tau).as_matrix() if T > 1
                         else rot[np.zeros(len(tau), dtype=int), b])
    return out_rot, out_pos
