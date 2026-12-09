from pathlib import Path

import mujoco
import numpy as np

from ..retarget import clip as core_clip
from ..retarget.solver import Solver, f64, i64
from . import mesh, objects
from .config import OmniConfig
from .problem import ObjectProblem


class OmniSolver(Solver):
    cfg: OmniConfig

    def __init__(self, problem: ObjectProblem, cfg: OmniConfig):
        self.objects = tuple(getattr(problem, "objects", ()))
        super().__init__(problem, cfg)

    def scene_model(self, problem: ObjectProblem) -> tuple[mujoco.MjModel, np.ndarray, np.ndarray, np.ndarray]:
        model, box_geom, obj_body, obj_geom = objects.model_with_scene(problem.model_path, self.ground, self.objects)
        n = len(self.objects)
        self.obj_mocap = model.body_mocapid[obj_body]
        self.obj_pos = np.array([o.pos for o in self.objects]).reshape(n, self.T, 3)
        self.obj_quat = np.array([o.quat for o in self.objects]).reshape(n, self.T, 4)
        return model, box_geom, obj_body, obj_geom

    def scene_rows(self) -> None:
        m, cfg, c = self.model, self.cfg, self.contact
        if cfg.stance == "hard":
            self.contact = c._replace(weight=[f * np.where(p, cfg.w_stance, cfg.w_contact)
                                              for f, p in zip(c.fade, c.planted)])
        is_obj = np.isin(np.arange(m.nbody), self.scene_body)
        ends = np.setdiff1d(np.arange(1, m.nbody)[~is_obj[1:]], m.body_parentid)
        rows, gap, self.calm, near = objects.scene_rows(self.targets, self.objects, self.slot_bid, ends, self.fps, cfg)
        if rows is not None:
            self.contact = objects.merge_rows(self.contact, rows)
        self.gap = objects.ground_gap_rows(gap, self.contact.height, self.slot_bid, self.fps, cfg)
        self.sqrtw_t = None if near is None else self.sqrtw * np.sqrt(1.0 - cfg.point_fade * near[:, self.wmask])
        self.mesh = mesh.InteractionMesh(self.targets, self.objects, self.ground, cfg) if cfg.w_mesh > 0 else None

    def scene_pairs(self, bodies: list[int], geoms: dict) -> list[tuple]:
        if not self.cfg.obj_collide:
            return []
        return [(b, int(ob), geoms[b], [int(og)], self.cfg.obj_margin)
                for ob, og in zip(self.scene_body, self.scene_geom) for b in bodies]

    def scene_settings(self) -> dict:
        gap = []
        for rows in self.gap or ():
            n = [len(r[1]) for r in rows]
            per = [np.concatenate([np.broadcast_to(np.asarray(x, dtype=float), k) for x, k in zip(col, n)] or [[]])
                   for col in ([r[2] for r in rows], [r[3] for r in rows],
                               [r[4] if r[0] < 0 else 0.0 for r in rows])]
            gap.append((i64([r[0] for r in rows]), i64(np.r_[0, np.cumsum(n)]),
                        i64(np.concatenate([r[1] for r in rows] or [[]])), *(f64(x) for x in per)))
        out = dict(gap=gap, calm=[(*(f64(a) for a in o.hull._faces), f64(o.pos, -1, 3), f64(o.rot, -1, 9))
                                  for o in self.calm or ()],
                   obj_mocap=i64(self.obj_mocap), obj_pos=f64(self.obj_pos, -1, 3), obj_quat=f64(self.obj_quat, -1, 4))
        if self.mesh is not None:
            out.update(w_mesh=float(self.cfg.w_mesh), mesh_sel=i64(self.mesh.sel),
                       mesh=[(i64(L.indptr), i64(L.indices), f64(L.data)) for L in self.mesh.L])
        if self.sqrtw_t is not None:
            out.update(sqrtw=f64(self.sqrtw_t, -1, len(self.sqrtw)))
        return out

    def solve(self) -> tuple[np.ndarray, dict]:
        q, info = super().solve()
        info.update(n_objects=len(self.objects),
                    n_gap_rows=0 if self.gap is None else sum(len(r[1]) for rows in self.gap for r in rows))
        return q, info


def solve(problem: ObjectProblem, cfg: OmniConfig | None = None) -> tuple[np.ndarray, dict]:
    return OmniSolver(problem, cfg or OmniConfig()).solve()


def solve_clip(clip: core_clip.Clip, robot, out: str | Path, stem: str | None = None, t0: float | None = None,
               cfg: OmniConfig | None = None) -> dict:
    return core_clip.solve_clip(clip, robot, out, stem, t0, cfg or OmniConfig(), solver=solve)
