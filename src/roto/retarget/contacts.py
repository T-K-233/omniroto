from typing import NamedTuple

import numpy as np

from .. import _core
from ..ground import distance, normal
from .config import SqpConfig

COUNT_FADE = 0.5


def fade(h, full: float, zero: float) -> np.ndarray:
    x = np.clip((np.asarray(h, dtype=float) - full) / (zero - full), 0.0, 1.0)
    return 1.0 - x * x * (3.0 - 2.0 * x)


def huber(r, w, delta: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    r, w = np.ascontiguousarray(r, dtype=np.float64), np.ascontiguousarray(w, dtype=np.float64)
    return _core.huber(r, w, float(delta))


def tangents(normal: np.ndarray) -> np.ndarray:
    a = np.argmin(np.abs(normal), axis=-1)
    t1 = np.eye(3)[a] - np.take_along_axis(normal, a[..., None], axis=-1) * normal
    t1 /= np.linalg.norm(t1, axis=-1, keepdims=True)
    return np.stack([t1, np.cross(normal, t1)], axis=-2)


class ContactRows(NamedTuple):
    height: np.ndarray
    slots: list[np.ndarray]
    tangent: list[np.ndarray]
    disp: list[np.ndarray]
    fade: list[np.ndarray]
    tangent_next: list[np.ndarray]
    planted: list[np.ndarray]
    weight: list[np.ndarray]

    def residual(self, t: int, p: np.ndarray, p_next: np.ndarray) -> np.ndarray:
        k = self.slots[t]
        return self.disp[t] - (np.einsum("kij,kj->ki", self.tangent_next[t], p_next[k])
                               - np.einsum("kij,kj->ki", self.tangent[t], p[k]))


def contact_rows(targets: np.ndarray, ground: np.ndarray, slot_body: np.ndarray, fps: float,
                 cfg: SqpConfig) -> ContactRows:
    height = distance(ground, targets)
    up = normal(ground, 0.5 * (targets[:-1] + targets[1:]))
    fades = fade(height, cfg.contact_full, cfg.contact_zero)
    on = fades > 0.0
    both = on[:-1] & on[1:]
    step = np.diff(targets, axis=0)
    if cfg.stance not in ("soft", "hard"):
        raise ValueError(f"stance is {cfg.stance!r}, expected 'soft' or 'hard'")
    rows = ContactRows(height, [], [], [], [], [], [], [])
    for t in range(len(both)):
        ks = np.flatnonzero(both[t])
        d = step[t, ks]
        wk = np.minimum(fades[t, ks], fades[t + 1, ks])
        bk = slot_body[ks]
        planted = np.zeros(len(ks), dtype=bool)
        for b in np.unique(bk):
            sel = bk == b
            ws = wk[sel]
            if ws @ np.linalg.norm(d[sel], axis=1) / ws.sum() * fps <= cfg.contact_speed:
                d[sel], planted[sel] = 0.0, True
        tk = tangents(up[t, ks])
        rows.slots.append(ks)
        rows.tangent.append(tk)
        rows.tangent_next.append(tk)
        rows.disp.append(np.einsum("kij,kj->ki", tk, d))
        rows.fade.append(wk)
        rows.planted.append(planted)
        rows.weight.append(wk * np.where(planted & (cfg.stance == "hard"), cfg.w_stance, cfg.w_contact))
    return rows
