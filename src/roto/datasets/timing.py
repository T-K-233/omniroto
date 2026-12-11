import numpy as np
from scipy.spatial.transform import Rotation, Slerp

OUTPUT_FPS = 30.0


def source_frames(n: int, fps: float, scale: float, out_fps: float = OUTPUT_FPS) -> np.ndarray:
    r = np.sqrt(scale) * (out_fps / fps)
    return np.minimum(np.arange(int(np.floor((n - 1) * r + 1e-9)) + 1) / r, n - 1)


def resample(rot: np.ndarray, pos: np.ndarray, tau: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    T, shape = len(rot), (len(tau),) + (1,) * (pos.ndim - 1)
    i = np.minimum(np.floor(tau).astype(int), T - 2) if T > 1 else np.zeros(len(tau), dtype=int)
    w = (tau - i).reshape(shape) if T > 1 else np.zeros(shape)
    out_pos = pos[i] * (1.0 - w) + pos[np.minimum(i + 1, T - 1)] * w
    out_rot = np.empty((len(tau),) + rot.shape[1:])
    for b in range(rot.shape[1]):
        out_rot[:, b] = (Slerp(np.arange(T), Rotation.from_matrix(rot[:, b]))(tau).as_matrix() if T > 1
                         else rot[np.zeros(len(tau), dtype=int), b])
    return out_rot, out_pos
