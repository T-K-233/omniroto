"""The ground contact rule, the same for every slot of every body.

A slot near the ground copies the displacement of its source slot between two frames along the two tangents of the
ground at the source slot (``tangents``), at a weight that fades with the distance of the source slot to the ground
(``fade``). Every contact row costs a Huber function of its residual (``huber``). The solver and the QA record (qa.py)
read the same rows (``contact_rows``).
"""
from typing import NamedTuple

import numpy as np

from .. import _core
from ..ground import distance, normal
from .config import SqpConfig

COUNT_FADE = 0.5     # a contact row of at least this fade counts in the contact measures (the solver's contact_max,
                     # the QA contact metrics): a source distance of at most 2 cm under the default settings


def fade(h, full: float, zero: float) -> np.ndarray:
    """Height fade s(h): 1 for h <= full, 0 for h >= zero, cubic smoothstep in between."""
    x = np.clip((np.asarray(h, dtype=float) - full) / (zero - full), 0.0, 1.0)
    return 1.0 - x * x * (3.0 - 2.0 * x)


def huber(r, w, delta: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per-row Huber cost of residuals ``r`` with slope ``w`` -> (value, gradient, model curvature).

    value  rho(r) = w r^2 / (2 delta) for |r| <= delta, w (|r| - delta / 2) outside;
    grad   rho'(r) = w r / delta inside, w sign(r) outside;
    curv   w / delta inside, w / |r| outside, so rho(r0) + rho'(r0) s + curv s^2 / 2 majorises rho around r0 (the
           iteratively reweighted least-squares bound).
    r and w are 1-D of equal length; computed in C++ (``_core.huber``).
    """
    r, w = np.ascontiguousarray(r, dtype=np.float64), np.ascontiguousarray(w, dtype=np.float64)
    return _core.huber(r, w, float(delta))


def tangents(normal: np.ndarray) -> np.ndarray:
    """(..., 2, 3) orthonormal tangents t1, t2 of the unit ground normals ``normal`` (..., 3): t1 the world axis least
    aligned with the normal (the first on a tie) less its normal part, normalised, and t2 = normal x t1. A face normal
    +-e_k gives the other two world axes (up to sign); the floor plane normal e_z gives e_x and e_y exactly."""
    a = np.argmin(np.abs(normal), axis=-1)
    t1 = np.eye(3)[a] - np.take_along_axis(normal, a[..., None], axis=-1) * normal
    t1 /= np.linalg.norm(t1, axis=-1, keepdims=True)
    return np.stack([t1, np.cross(normal, t1)], axis=-2)


class ContactRows(NamedTuple):
    """The contact rows of a clip (``contact_rows``; ``objects.contact_rows`` for the rows on scene objects): the
    (T, K) distance ``height`` of every source slot to the ground and, per interval t -> t+1, the slots in contact at
    t and t+1 (n,), their row directions at t (n, 2, 3), their displacement targets along them (n, 2), their fades
    (n,), their row directions at t+1 (those at t on the static ground), whether the speed gate holds their body
    planted (n,) and their Huber slopes per metre at RATE_FPS (n,). A row reads
    disp - (tangent_next p_{t+1} - tangent p_t)."""

    height: np.ndarray
    slots: list[np.ndarray]
    tangent: list[np.ndarray]
    disp: list[np.ndarray]
    fade: list[np.ndarray]
    tangent_next: list[np.ndarray]
    planted: list[np.ndarray]
    weight: list[np.ndarray]

    def residual(self, t: int, p: np.ndarray, p_next: np.ndarray) -> np.ndarray:
        """(n, 2) residuals of the rows of interval t -> t+1 at the (K, 3) robot slot positions ``p`` of frame t and
        ``p_next`` of frame t+1: the displacement target less the robot slot displacement along each row."""
        k = self.slots[t]
        return self.disp[t] - (np.einsum("kij,kj->ki", self.tangent_next[t], p_next[k])
                               - np.einsum("kij,kj->ki", self.tangent[t], p[k]))


def contact_rows(targets: np.ndarray, ground: np.ndarray, slot_body: np.ndarray, fps: float,
                 cfg: SqpConfig) -> ContactRows:
    """The contact rows of the (T, K, 3) targets on the ground boxes ``ground`` (``roto.ground``); ``slot_body`` (K,)
    is the body id of every slot.

    A slot within ``cfg.contact_zero`` of the ground at t and t+1 gives two rows over t -> t+1, along the tangents of
    the ground at the midpoint of its two source positions (``tangents`` of ``roto.ground.normal``), at the fade of the
    larger of its two distances (``fade`` from ``cfg.contact_full`` to ``cfg.contact_zero``). The robot slot copies the
    displacement of the source slot in that plane, so a planted slot stays and a sliding or pivoting one moves with the
    source. A body whose contact slots move at most ``cfg.contact_speed`` (m/s, the fade-weighted mean of their slot
    speeds, each the norm of the 3-D displacement times ``fps``) gets zero targets, which removes capture noise from
    planted contacts; a foot that turns about a point of its contact patch counts as moving (docs/formulation.md,
    Ground). A row weighs ``cfg.w_contact`` times its fade; under ``cfg.stance`` "hard" the rows of a planted body
    weigh ``cfg.w_stance`` times their fade.
    """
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
