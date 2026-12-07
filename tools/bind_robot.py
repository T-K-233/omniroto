#!/usr/bin/env python3
"""Bind the slots of a robot to the SOMA rest skin or to PARC's character with UMR's correspondence.

    bind_robot.py ASSET_DIR RIG.npz [--seed SEED]
    bind_robot.py ASSET_DIR HUMANOID.xml [--seed SEED]

ASSET_DIR/retarget_slots.npz (tools/build_retarget_slots.py) names the MJCF (``model_file``), the hand-set rest pose
(``bind_root_*``, ``bind_joint_names``, ``bind_joint_qpos``) and the point-cloud centre body (``center_body``).
RIG.npz is a SOMA rig of ``roto prepare`` (``roto.datasets.soma.build_rig``); its T-pose skin ``template_vertices``
and ``faces`` and its public joints ``template_joints`` are in UMR's SMPL frame (x left, y up, z forward), Spine1 at
the origin. The tool runs UMR's chain (UMR commit d1cdaed, scripts/ named below):

1. Dataset (humanoid_retarget_pipeline.py:698-887): NUM_POINTS area-uniform surface points of the skin and of the
   robot's visual meshes at the rest pose in the centre-body frame; the robot points lie on its exterior surface
   (build_correspondence_ae_dataset.py:346-538).
2. Correspondence (train_correspondence_template_residual_ae.py): the template-residual autoencoder of the skin
   template, trained on both point clouds, each normalised by its own height, with UMR's G1 and A3 settings
   (humanoid_retarget_defaults.json "correspondence.train") and seed SEED (default UMR's 0). Slot i is point i of
   each reconstruction. Training runs on the CPU with TRAIN_THREADS threads and deterministic algorithms, so one seed
   gives the same bytes on every run.
3. Slots (retarget_smpl_to_humanoid_surface_vector.py, retarget_body_segment_surface.py): each skin slot snaps to its
   nearest skin point and takes the segment of the skeleton joint nearest that point (``joint_segment``, UMR's SOMA
   labels); SEGMENT_TABLE picks ``sample_slots`` slots per segment (seed SLOT_SEED) and gives their point and normal
   costs; each robot slot snaps to its nearest point of the exterior faces of the robot's visual meshes at the rest
   pose (the exterior test of step 1 without the views in the plane of a face) and takes that face's normal.

Output: the slot fields of ASSET_DIR/retarget_slots.npz (``slot_ids`` ... ``bind_world_normals``) and the whole of
ASSET_DIR/soma_targets.npz: the binding (each slot's skin face and barycentric weights, the faces that share its edge
or vertex, the robot T-pose normals and ``robot_height``) and the axis change ``soma_to_retarget``.
It holds no part of the rig.

HUMANOID.xml is PARC's character, the MimicKit humanoid data/assets/humanoid.xml of the PARC repository
(github.com/mshoe/PARC); the character is its bodies, and the geoms of its world body (the floor, whose material the
file does not define) are dropped. The tool runs UMR's character chain (``bind_parc``) with the same dataset, training
and robot side and writes ASSET_DIR/parc_targets.npz: the robot slot fields (``slot_ids`` ... ``bind_world_normals``),
each slot's character body ``character_body_names`` and zero-pose body-frame point ``character_local_pos``, and
``height_scale``, the robot height over the character height.

Needs torch, trimesh with Embree (embreex) and mujoco, the versions of tools/bind_requirements.txt.
"""
import argparse
import random
from pathlib import Path

import mujoco
import numpy as np
import torch
import trimesh
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree
from torch import nn
from torch.utils.data import DataLoader, Dataset

NUM_POINTS = 4096       # points per template
OVERSAMPLE = 8          # surface candidates per point
SKIN_SEED = 1000        # the first human template of humanoid_retarget_pipeline.py:781 (seed 0 + 1000)
ROBOT_SEED = 9000       # humanoid_retarget_pipeline.py:831
EPOCHS, BATCH, LR, MIN_LR, WEIGHT_DECAY = 500, 2, 1e-3, 1e-5, 1e-4
REPULSION, REPULSION_K, REPULSION_RADIUS = 0.002, 8, 0.035
EDGE, EDGE_K, NOISE, JITTER = 0.4, 32, 0.002, 0.05
LATENT, HIDDEN = 1024, 512
TRAIN_THREADS = 16      # CPU threads of the training; the result depends on this count
NEAREST_VERTEX_K = 24   # candidate faces: those of the 24 nearest mesh vertices
SLOT_SEED = 0
TIE_BARY = 1e-6        # a barycentric weight under this puts a skin slot on an edge or vertex of its face
# a view at an absolute cosine under this to a face normal runs in the plane of the face; such a ray can slide along
# the seam between two shells onto an inner face (the shells of the G1 foot meet at z = -28.5 mm)
GRAZING_COS = 1e-3
CENTER_TO_SOMA = [1, 2, 0]   # SOMA axes (x, y, z) = centre-body axes (y, z, x)
# robot root frame (x, y, z) = SMPL frame (z, x, y) (retarget_smpl_to_humanoid_surface_vector.py:105)
SMPL_TO_ROBOT = np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32)
# UMR BODY_SEGMENT_SURFACE_COST_CONFIG_19 (retarget_body_segment_surface.py:161-183), in part-id order 1..19:
# (sample_slots, point_cost, normal_cost)
SEGMENT_TABLE = {
    "rightHand": (15, 10.0, 1.0), "rightUpLeg": (25, 10.0, 5.0), "leftArm": (15, 10.0, 5.0),
    "head": (20, 1.0, 1.0), "leftLeg": (20, 10.0, 5.0), "leftFoot": (30, 10.0, 1.0), "torso": (50, 20.0, 5.0),
    "rightFoot": (30, 10.0, 1.0), "rightArm": (15, 10.0, 5.0), "leftHand": (15, 10.0, 1.0),
    "rightLeg": (20, 10.0, 5.0), "leftForeArm": (8, 10.0, 5.0), "rightForeArm": (8, 10.0, 5.0),
    "leftUpLeg": (25, 10.0, 5.0), "hips": (40, 20.0, 0.0), "leftShoulder": (30, 0.0, 0.5),
    "rightShoulder": (30, 0.0, 0.5), "leftUpperArm": (30, 0.0, 0.1), "rightUpperArm": (30, 0.0, 0.1),
}
PART_ID = {name: i + 1 for i, name in enumerate(SEGMENT_TABLE)}
# UMR's character schema mimickit_humanoid_body_v1, one segment per body of the MimicKit humanoid (PARC's character;
# retarget_body_segment_surface_character.py:6-31), with the cost_config of
# humanoid_retarget_defaults_humanoid_character.json:77-96 that its character pipeline loads
# (humanoid_retarget_pipeline_character.py:36, 68-75)
CHARACTER_TABLE = {
    "pelvis": (24, 10.0, 0.0), "torso": (42, 10.0, 5.0), "head": (16, 10.0, 1.0),
    "left_upper_arm": (12, 10.0, 5.0), "left_lower_arm": (12, 10.0, 5.0), "left_hand": (8, 10.0, 1.0),
    "right_upper_arm": (12, 10.0, 5.0), "right_lower_arm": (12, 10.0, 5.0), "right_hand": (8, 10.0, 1.0),
    "left_thigh": (20, 1.0, 5.0), "left_shin": (15, 1.0, 5.0), "left_foot": (20, 50.0, 0.0),
    "right_thigh": (20, 1.0, 5.0), "right_shin": (15, 1.0, 5.0), "right_foot": (20, 50.0, 0.0),
}
PARC_FILE = "parc_targets.npz"


# ---- 1. dataset (build_correspondence_ae_dataset.py) ----

def farthest_point_sampling(points: np.ndarray, n: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    sel = np.empty(n, dtype=np.int32)
    sel[0] = int(rng.integers(len(points)))
    d = points - points[sel[0]]
    min_d2 = np.einsum("ij,ij->i", d, d)
    for i in range(1, n):
        sel[i] = int(np.argmax(min_d2))
        d = points - points[sel[i]]
        min_d2 = np.minimum(min_d2, np.einsum("ij,ij->i", d, d))
    return sel


def exterior_faces(vertices: np.ndarray, faces: np.ndarray, face_ids: np.ndarray, min_cos: float = -1.0) -> np.ndarray:
    """Mask of ``face_ids`` seen first from at least two of the 26 outside view directions (:490-538). A view counts
    only where the absolute cosine between it and the face normal exceeds ``min_cos``."""
    mesh = trimesh.Trimesh(vertices=vertices, faces=faces.astype(np.int64), process=False)
    from trimesh.ray.ray_pyembree import RayMeshIntersector
    hit = RayMeshIntersector(mesh)
    out = max(2.0 * float(np.linalg.norm(vertices.max(0) - vertices.min(0))), 1.0)
    uniq, inverse = np.unique(face_ids, return_inverse=True)
    tri = np.asarray(vertices, dtype=np.float64)[faces[uniq]]
    centers = vertices[faces[uniq]].mean(axis=1)
    fn = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    fn /= np.maximum(np.linalg.norm(fn, axis=1, keepdims=True), 1e-30)
    counts = np.zeros(len(uniq), dtype=np.int32)
    dirs = [np.array([x, y, z]) / np.linalg.norm([x, y, z]) for x in (-1.0, 0.0, 1.0) for y in (-1.0, 0.0, 1.0)
            for z in (-1.0, 0.0, 1.0) if (x, y, z) != (0.0, 0.0, 0.0)]
    for v in dirs:
        for s in range(0, len(uniq), 4096):
            e = min(s + 4096, len(uniq))
            ray = np.repeat(-v[None], e - s, axis=0)
            first = hit.intersects_first(centers[s:e] + v * out + ray * 1e-4, ray) == uniq[s:e]
            counts[s:e] += first & (np.abs(fn[s:e] @ v) > min_cos)
    return (counts >= 2)[inverse]


def sample_surface(vertices: np.ndarray, faces: np.ndarray, seed: int, exterior: bool) -> tuple[np.ndarray, np.ndarray]:
    """NUM_POINTS farthest-point samples of area-uniform surface candidates and their faces (:346-416)."""
    vertices = np.asarray(vertices, dtype=np.float64)
    tri = vertices[faces]
    fn = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    area = 0.5 * np.linalg.norm(fn, axis=1)
    valid = np.flatnonzero(area > 1e-12).astype(np.int32)
    rng = np.random.default_rng(seed)
    picked = rng.choice(len(valid), size=NUM_POINTS * OVERSAMPLE * (12 if exterior else 1), replace=True,
                        p=area[valid] / area[valid].sum())
    t = tri[valid][picked]
    r1, r2 = np.sqrt(rng.random(len(t))), rng.random(len(t))
    pts = (1.0 - r1)[:, None] * t[:, 0] + (r1 * (1.0 - r2))[:, None] * t[:, 1] + (r1 * r2)[:, None] * t[:, 2]
    fid = valid[picked]
    if exterior:
        keep = exterior_faces(vertices, faces, fid)
        if keep.sum() < NUM_POINTS:
            raise SystemExit(f"exterior filter kept {keep.sum()} candidates, fewer than {NUM_POINTS}")
        pts, fid = pts[keep], fid[keep]
    k = farthest_point_sampling(pts, NUM_POINTS, seed)
    return pts[k].astype(np.float32), fid[k].astype(np.int32)


def visual_geoms(model: mujoco.MjModel) -> np.ndarray:
    """UMR's "auto" surface geoms (mujoco_geom_surface.py:21-74): non-colliding mesh geoms off group 3, else every
    mesh geom, else (a model without meshes) every sphere, capsule, ellipsoid, cylinder and box; none on the world."""
    ids = np.flatnonzero((model.geom_type == mujoco.mjtGeom.mjGEOM_MESH) & (model.geom_bodyid != 0))
    vis = ids[(model.geom_contype[ids] == 0) & (model.geom_conaffinity[ids] == 0) & (model.geom_group[ids] != 3)]
    if ids.size:
        return (vis if vis.size else ids).astype(np.int32)
    prim = [mujoco.mjtGeom.mjGEOM_SPHERE, mujoco.mjtGeom.mjGEOM_CAPSULE, mujoco.mjtGeom.mjGEOM_ELLIPSOID,
            mujoco.mjtGeom.mjGEOM_CYLINDER, mujoco.mjtGeom.mjGEOM_BOX]
    return np.flatnonzero(np.isin(model.geom_type, prim) & (model.geom_bodyid != 0)).astype(np.int32)


def _rings(radius, z, n):
    a = np.linspace(0.0, 2.0 * np.pi, n, endpoint=False)
    return np.stack([radius * np.cos(a), radius * np.sin(a), np.full_like(a, z)], axis=1)


def _connect(rings, n):
    f = []
    for r in range(rings - 1):
        for c in range(n):
            j = (c + 1) % n
            f += [[r * n + c, (r + 1) * n + c, (r + 1) * n + j], [r * n + c, (r + 1) * n + j, r * n + j]]
    return np.asarray(f, dtype=np.int32)


def geom_mesh(model: mujoco.MjModel, g: int) -> tuple[np.ndarray, np.ndarray]:
    """(vertices, faces) of geom ``g`` in its frame: its mesh, or UMR's tessellation of a primitive
    (mujoco_geom_surface.py:79-199: sphere 24 around and 13 rings, capsule 24 around and 8 rings per cap, box 12
    triangles)."""
    t, size = model.geom_type[g], np.asarray(model.geom_size[g], dtype=np.float64)
    if t == mujoco.mjtGeom.mjGEOM_MESH:
        m = model.geom_dataid[g]
        return (model.mesh_vert[model.mesh_vertadr[m]: model.mesh_vertadr[m] + model.mesh_vertnum[m]],
                model.mesh_face[model.mesh_faceadr[m]: model.mesh_faceadr[m] + model.mesh_facenum[m]])
    if t in (mujoco.mjtGeom.mjGEOM_SPHERE, mujoco.mjtGeom.mjGEOM_ELLIPSOID):
        th = -0.5 * np.pi + np.pi * np.arange(13) / 12
        v = np.concatenate([_rings(np.cos(a), np.sin(a), 24) for a in th])
        v *= size[0] if t == mujoco.mjtGeom.mjGEOM_SPHERE else size[:3]
        return v.astype(np.float32), _connect(13, 24)
    if t == mujoco.mjtGeom.mjGEOM_CAPSULE:
        r, h = size[0], size[1]
        rings = [_rings(r * np.cos(a), -h + r * np.sin(a), 24) for a in -0.5 * np.pi + 0.5 * np.pi * np.arange(9) / 8]
        rings.append(_rings(r, h, 24))
        rings += [_rings(r * np.cos(a), h + r * np.sin(a), 24) for a in 0.5 * np.pi * np.arange(1, 9) / 8]
        return np.concatenate(rings).astype(np.float32), _connect(len(rings), 24)
    if t == mujoco.mjtGeom.mjGEOM_BOX:
        v = np.array([[-1, -1, -1], [1, -1, -1], [1, 1, -1], [-1, 1, -1], [-1, -1, 1], [1, -1, 1], [1, 1, 1],
                      [-1, 1, 1]], dtype=np.float64) * size[:3]
        f = [[0, 2, 1], [0, 3, 2], [4, 5, 6], [4, 6, 7], [0, 1, 5], [0, 5, 4], [1, 2, 6], [1, 6, 5], [2, 3, 7],
             [2, 7, 6], [3, 0, 4], [3, 4, 7]]
        return v.astype(np.float32), np.asarray(f, dtype=np.int32)
    raise SystemExit(f"geom {g}: no surface for geom type {t}")


def rest_data(model: mujoco.MjModel, slots) -> mujoco.MjData:
    """Model data at the hand-set rest pose of retarget_slots.npz."""
    data = mujoco.MjData(model)
    mujoco.mj_resetData(model, data)
    if model.jnt_type[0] == mujoco.mjtJoint.mjJNT_FREE:
        data.qpos[:3], data.qpos[3:7] = slots["bind_root_pos"], slots["bind_root_quat"]
    for name, q in zip(slots["bind_joint_names"], slots["bind_joint_qpos"]):
        data.qpos[model.jnt_qposadr[model.joint(str(name)).id]] = q
    mujoco.mj_forward(model, data)
    return data


def robot_mesh(model: mujoco.MjModel, data: mujoco.MjData, center: str):
    """(vertices (float32, centre-body frame), faces, geom of each face) of the visual meshes
    (retarget_smpl_to_humanoid_surface_vector.py:627-654)."""
    c = model.body(center).id
    cpos, crot = data.xpos[c], data.xmat[c].reshape(3, 3)
    verts, faces, fgeom, off = [], [], [], 0
    for g in visual_geoms(model):
        v, f = geom_mesh(model, g)
        w = v.astype(np.float64) @ data.geom_xmat[g].reshape(3, 3).T + data.geom_xpos[g]
        verts.append(((w - cpos) @ crot).astype(np.float32))
        faces.append(f + off)
        fgeom.append(np.full(len(f), g, dtype=np.int32))
        off += len(v)
    return np.concatenate(verts), np.concatenate(faces).astype(np.int32), np.concatenate(fgeom), cpos, crot


def mesh_height(v: np.ndarray) -> float:
    """y-extent, or the largest extent when y is under 0.6 of it (train_correspondence_...:46-53)."""
    ext = v.max(0) - v.min(0)
    return float(ext.max()) if ext[1] < 0.6 * ext.max() else float(ext[1])


# ---- 2. correspondence (train_correspondence_template_residual_ae.py) ----

class TemplateResidualAE(nn.Module):
    def __init__(self, template: np.ndarray):
        super().__init__()
        self.register_buffer("template_points", torch.as_tensor(template, dtype=torch.float32))
        self.n = n = len(template)
        self.encoder = nn.Sequential(
            nn.Conv1d(3, 64, 1), nn.BatchNorm1d(64), nn.ReLU(inplace=True),
            nn.Conv1d(64, 128, 1), nn.BatchNorm1d(128), nn.ReLU(inplace=True),
            nn.Conv1d(128, 512, 1), nn.BatchNorm1d(512), nn.ReLU(inplace=True),
            nn.Conv1d(512, LATENT, 1))
        self.decoder = nn.Sequential(nn.Linear(LATENT, HIDDEN), nn.ReLU(inplace=True), nn.Linear(HIDDEN, HIDDEN),
                                     nn.ReLU(inplace=True), nn.Linear(HIDDEN, n * 3))
        nn.init.zeros_(self.decoder[-1].weight)
        nn.init.zeros_(self.decoder[-1].bias)

    def forward(self, pts):
        latent = self.encoder(pts.transpose(1, 2)).max(dim=-1).values
        res = self.decoder(latent).reshape(pts.shape[0], self.n, 3)
        return self.template_points.unsqueeze(0) + res, res


class Jittered(Dataset):
    """A normalised point cloud as the target, and as the source turned about z by up to JITTER rad, with Gaussian
    noise NOISE, in random order (train_correspondence_...:217-241)."""

    def __init__(self, points: np.ndarray):
        self.points = points

    def __len__(self):
        return len(self.points)

    def __getitem__(self, i):
        a = random.uniform(-JITTER, JITTER)
        rot = np.array([[np.cos(a), -np.sin(a), 0.0], [np.sin(a), np.cos(a), 0.0], [0.0, 0.0, 1.0]], np.float32)
        s = self.points[i] @ rot.T + np.random.randn(*self.points[i].shape).astype(np.float32) * NOISE
        return torch.from_numpy(s[np.random.permutation(len(s))]), torch.from_numpy(self.points[i].copy())


def geodesic_edges(points, vertices, faces, face_ids, k, chunk=128):
    """Each template point's k nearest template points by mesh-graph distance (:320-388)."""
    nv, n = len(vertices), len(points)
    e = np.unique(np.sort(np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]), axis=1), axis=0)
    ew = np.linalg.norm(vertices[e[:, 0]] - vertices[e[:, 1]], axis=1)
    nodes = nv + np.arange(n, dtype=np.int32)
    rows_s = np.repeat(nodes[:, None], 3, axis=1).reshape(-1)
    cols_s = faces[face_ids].reshape(-1)
    ws = np.linalg.norm(np.repeat(points[:, None], 3, axis=1).reshape(-1, 3) - vertices[cols_s], axis=1)
    rows = np.concatenate([e[:, 0], e[:, 1], rows_s, cols_s])
    cols = np.concatenate([e[:, 1], e[:, 0], cols_s, rows_s])
    w = np.concatenate([ew, ew, ws, ws])
    graph = coo_matrix((w.astype(np.float32), (rows.astype(np.int32), cols.astype(np.int32))),
                       shape=(nv + n, nv + n)).tocsr()
    edges = []
    for s in range(0, n, chunk):
        t = min(s + chunk, n)
        d = np.asarray(dijkstra(graph, directed=False, indices=nodes[s:t])[:, nv:], dtype=np.float32)
        d[np.arange(t - s), np.arange(s, t)] = np.inf
        near = np.argpartition(d, kth=k - 1, axis=1)[:, :k]
        edges.append(np.stack([np.repeat(np.arange(s, t)[:, None], k, axis=1).reshape(-1), near.reshape(-1)], 1))
    return np.concatenate(edges).astype(np.int64)


def train(points: np.ndarray, meshes: list, seed: int, sort=(1, 2, 0)) -> np.ndarray:
    """Reconstructions (2, NUM_POINTS, 3) in metres of the source (template, index 0) and robot point clouds. The
    template points are sorted by the axes ``sort``, first axis first (UMR template_sort)."""
    torch.set_num_threads(TRAIN_THREADS)
    torch.use_deterministic_algorithms(True)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    scales = np.array([mesh_height(v) for v, _, _ in meshes], dtype=np.float32)[:, None, None]
    norm = (points / scales).astype(np.float32)
    order = np.lexsort(tuple(norm[0][:, a] for a in reversed(sort))).astype(np.int32)
    template = norm[0][order]
    v0, f0, fid0 = meshes[0]
    edges = torch.from_numpy(geodesic_edges(points[0][order], v0, f0, fid0[order], EDGE_K))
    model = TemplateResidualAE(template)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS, eta_min=MIN_LR)
    eye = torch.eye(NUM_POINTS, dtype=torch.bool).unsqueeze(0)
    loader = DataLoader(Jittered(norm), batch_size=BATCH, shuffle=True)
    for epoch in range(1, EPOCHS + 1):
        model.train()
        src, tgt = next(iter(loader))   # one batch holds both samples
        recon, res = model(src)
        d = torch.cdist(recon, tgt) ** 2
        chamfer = d.min(dim=2).values.mean() + d.min(dim=1).values.mean()
        d2 = (torch.cdist(recon, recon) ** 2).masked_fill(eye, float("inf"))
        repulsion = torch.exp(-torch.topk(d2, REPULSION_K, dim=-1, largest=False).values / REPULSION_RADIUS ** 2).mean()
        smooth = ((res[:, edges[:, 0]] - res[:, edges[:, 1]]) ** 2).sum(-1).mean()
        loss = chamfer + REPULSION * repulsion + EDGE * smooth
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        if epoch == 1 or epoch % 100 == 0:
            print(f"epoch {epoch}: loss {loss.item():.6f} chamfer {chamfer.item():.6f}", flush=True)
    model.eval()
    with torch.no_grad():
        recon, _ = model(torch.from_numpy(norm))
    return recon.numpy() * scales


# ---- 3. slots ----

def closest_on_mesh(points, vertices, faces):
    """(face ids, barycentric weights, closest points, unit face normals) of each point's nearest mesh point among the
    faces of its NEAREST_VERTEX_K nearest vertices (smpl_surface_retarget_common.py:711-778)."""
    v2f = [[] for _ in range(len(vertices))]
    for fi, f in enumerate(faces):
        for v in f:
            v2f[int(v)].append(fi)
    _, near = cKDTree(vertices).query(points, k=NEAREST_VERTEX_K)
    n = len(points)
    fid, bary = np.empty(n, np.int32), np.empty((n, 3), np.float32)
    cp, cn = np.empty((n, 3), np.float32), np.empty((n, 3), np.float32)
    for i, p in enumerate(points):
        cand = set()   # UMR's set, in its iteration order: it settles ties between faces at one distance
        for v in near[i]:
            cand.update(v2f[int(v)])
        cand = np.fromiter(cand, dtype=np.int32)
        tri = vertices[faces[cand]]
        c = trimesh.triangles.closest_point(tri, np.repeat(p[None], len(tri), axis=0))
        b = int(np.argmin(((c - p) ** 2).sum(1)))
        t = vertices[faces[cand[b]]]
        fid[i], cp[i] = cand[b], c[b]
        bary[i] = barycentric(c[b], t)
        nrm = np.cross(t[1] - t[0], t[2] - t[0])
        cn[i] = nrm / max(float(np.linalg.norm(nrm)), 1e-12)
    return fid, bary, cp, cn


def snap_exterior(points, vertices, faces):
    """(face ids into ``faces``, closest points, unit face normals) of each point's nearest point on the exterior
    faces of the mesh: ``exterior_faces`` without the views that lie in the plane of a face (GRAZING_COS)."""
    ext = np.flatnonzero(exterior_faces(vertices, faces, np.arange(len(faces)), GRAZING_COS))
    used, local = np.unique(faces[ext], return_inverse=True)
    fid, _, cp, cn = closest_on_mesh(points, vertices[used], local.reshape(-1, 3).astype(np.int32))
    return ext[fid], cp, cn


def barycentric(p, t):
    """Barycentric weights of p in triangle t, clipped to [0, 1], normalised (smpl_surface_retarget_common.py:762)."""
    v0, v1, v2 = t[1] - t[0], t[2] - t[0], p - t[0]
    d00, d01, d11 = float(v0 @ v0), float(v0 @ v1), float(v1 @ v1)
    d20, d21 = float(v2 @ v0), float(v2 @ v1)
    den = d00 * d11 - d01 * d01
    if abs(den) < 1e-12:
        return np.array([1.0, 0.0, 0.0], dtype=np.float32)
    v, w = (d11 * d20 - d01 * d21) / den, (d00 * d21 - d01 * d20) / den
    out = np.clip(np.array([1.0 - v - w, v, w], dtype=np.float32), 0.0, 1.0)
    return out / max(float(out.sum()), 1e-12)


def joint_segment(name: str) -> str:
    """Segment of a skeleton joint by its name (retarget_body_segment_surface.py:863-885)."""
    n = name.lower()
    side = "left" if n.startswith("left") else "right" if n.startswith("right") else ""
    if side:
        for token, seg in (("hand", "Hand"), ("forearm", "ForeArm"), ("shoulder", "Shoulder"), ("arm", "UpperArm"),
                           ("shin", "Leg"), ("foot", "Foot"), ("toe", "Foot"), ("leg", "UpLeg")):
            if token in n:
                return side + seg
    if any(t in n for t in ("head", "neck", "jaw", "eye")):
        return "head"
    return "hips" if n in {"root", "hips", "pelvis"} else "torso"


def select_slots(part, table=SEGMENT_TABLE):
    """``sample_slots`` slots per segment of ``table``, drawn in part-id order (retarget_body_segment_surface.py:
    936-954, retarget_body_segment_surface_character.py:190-208)."""
    rng = np.random.default_rng(SLOT_SEED)
    out = []
    for i, (count, _, _) in enumerate(table.values()):
        cand = np.flatnonzero(part == i + 1).astype(np.int32)
        if cand.size and count:
            out.append(cand if count >= len(cand) else np.sort(rng.choice(cand, size=count, replace=False)))
    return np.unique(np.concatenate(out)).astype(np.int32)


def soma_fields(F, face_ids, bary, n_center, robot_height) -> dict:
    """The fields of soma_targets.npz but ``slot_ids`` for slots on faces ``face_ids`` of the skin faces ``F`` at
    weights ``bary``: each slot's face, the faces that share the edge or vertex of a slot on one (``normal_slot``), nR,
    the slot's robot normal ``n_center`` in skin axes, ``robot_height`` and ``soma_to_retarget``, each with its
    ``doc__`` entry."""
    ns, nf = [], []
    for k, (f, b) in enumerate(zip(face_ids, bary)):
        keep = F[f][b >= TIE_BARY]
        ties = [g for g in np.flatnonzero(np.isin(F, keep).sum(1) == len(keep)) if g != f]
        ns += [k] * (1 + len(ties))
        nf += [f] + ties
    out = {
        "slot_face_ids": (face_ids.astype(np.int32), "(K,) int32. Face of the SOMA mesh (rig faces) of each slot"),
        "slot_bary": (bary.astype(np.float32), "(K, 3) float32. Barycentric weights of each slot on its face"),
        "normal_slot": (np.array(ns, dtype=np.int32), "(N,) int32. Slot index (0..K-1) of each face of the face sets, "
                        "sorted by slot: a slot's face, then the other faces that hold its point when it lies on an "
                        "edge or a vertex of that face; its normal is the normalized mean over its faces"),
        "normal_face_ids": (np.array(nf, dtype=np.int32), "(N,) int32. SOMA mesh face of each face of the face sets"),
        "robot_tpose_normals": (n_center[:, CENTER_TO_SOMA], "(K, 3). nR: robot slot normal at the retarget_slots "
                                "bind pose in the center_body frame, SOMA axes (y, z, x of that frame)"),
        "robot_height": (np.asarray(robot_height, dtype=np.float32), "() float32, m. The y-extent of the robot point "
                         "cloud of tools/bind_robot.py at the bind pose; smpl_scale is this over the y-extent of the "
                         "SOMA T-pose template"),
        "soma_to_retarget": (SMPL_TO_ROBOT, "p_retarget = p_soma @ this.T"),
    }
    return {**{k: v for k, (v, _) in out.items()}, **{f"doc__{k}": np.asarray(d) for k, (_, d) in out.items()}}


def character_segment(label: str) -> int:
    """Segment id of a character face labelled "<body> <geom>" (retarget_body_segment_surface_character.py:130-163)."""
    label = label.lower()
    for i, name in enumerate(CHARACTER_TABLE):
        if name in label:
            return i + 1
    side = "left" if "left" in label else "right" if "right" in label else ""
    for tokens, seg in ((("lower_arm", "forearm"), "lower_arm"), (("upper_arm",), "upper_arm"),
                        (("thigh", "hip"), "thigh"), (("shin", "leg"), "shin"), (("foot",), "foot"),
                        (("hand",), "hand")):
        if side and any(t in label for t in tokens):
            return list(CHARACTER_TABLE).index(f"{side}_{seg}") + 1
    if "pelvis" in label or "waist" in label:
        return 1
    return 3 if "head" in label or "neck" in label else 2


def robot_fields(model, data, mesh, points, parts, table) -> dict:
    """Robot slot fields of the slots of segments ``parts`` at robot points ``points`` (centre-body frame): each snaps
    to its nearest point of the exterior faces of the visual meshes ``mesh`` (``robot_mesh``) at the rest pose
    ``data``, takes that face's normal and rides the root of its body's weld group; ``table`` gives its costs."""
    rv, rf, rgeom, cpos, crot = mesh
    rfid, rcp, rcn = snap_exterior(points, rv, rf)
    world = rcp.astype(np.float64) @ crot.T + cpos
    nworld = rcn.astype(np.float64) @ crot.T
    nworld /= np.linalg.norm(nworld, axis=1, keepdims=True)
    body = model.body_weldid[model.geom_bodyid[rgeom[rfid]]]
    R = data.xmat[body].reshape(-1, 3, 3)
    names = list(table)
    return {
        "body_names": np.asarray([model.body(int(b)).name for b in body]),
        "local_pos": np.einsum("nji,nj->ni", R, world - data.xpos[body]),
        "local_normals": np.einsum("nji,nj->ni", R, nworld),
        "point_costs": np.array([table[names[p - 1]][1] for p in parts]),
        "normal_costs": np.array([table[names[p - 1]][2] for p in parts]),
        "part_ids": parts, "part_names": np.asarray([""] + names),
        "bind_world_pos": world, "bind_world_normals": nworld,
    }


def bind_parc(asset_dir: Path, char_xml: Path, seed: int) -> None:
    """UMR's character chain (humanoid_retarget_pipeline_character.py:202-324, retarget_character_to_humanoid_surface_
    vector.py:410-553, character_surface_retarget_common.py:181-328) for PARC's character, the MimicKit humanoid
    ``char_xml`` at its qpos0 T-pose: both point clouds in their own MuJoCo frames (z up; the character's about its
    pelvis, the robot's about its centre body; humanoid_retarget_defaults_humanoid_character.json:9-28), template sort
    z, y, x (:47), each source slot labelled by the "<body> <geom>" of its face (``character_segment``) and picked and
    weighted by CHARACTER_TABLE. Writes ASSET_DIR/PARC_FILE; ``height_scale`` is a ratio of
    z extents."""
    slots = dict(np.load(asset_dir / "retarget_slots.npz"))
    model = mujoco.MjModel.from_xml_path(str(asset_dir / str(slots["model_file"])))
    data = rest_data(model, slots)
    rv, rf, rgeom, cpos, crot = robot_mesh(model, data, str(slots["center_body"]))
    spec = mujoco.MjSpec.from_file(str(char_xml))
    for g in spec.worldbody.geoms:   # PARC's floor, whose material the file does not define
        spec.delete(g)
    cm = spec.compile()
    cd = mujoco.MjData(cm)
    mujoco.mj_forward(cm, cd)
    cv, cf, cgeom, _, _ = robot_mesh(cm, cd, "pelvis")
    sp, sfid = sample_surface(cv, cf, SKIN_SEED, exterior=True)
    rp, rfid = sample_surface(rv, rf, ROBOT_SEED, exterior=True)
    print(f"dataset: character {len(cv)} vertices, robot {len(rv)} vertices", flush=True)
    char_slots, robot_slots = train(np.stack([sp, rp]), [(cv, cf, sfid), (rv, rf, rfid)], seed, sort=(2, 1, 0))
    fid, _, cp, _ = closest_on_mesh(char_slots, cv, cf)
    face_body = cm.geom_bodyid[cgeom[fid]]
    part = np.array([character_segment(f"{cm.body(int(b)).name} {cm.geom(int(g)).name}")
                     for b, g in zip(face_body, cgeom[fid])], dtype=np.int32)
    sel = select_slots(part, CHARACTER_TABLE)
    cb = face_body[sel]
    out = {
        "slot_ids": sel, **robot_fields(model, data, (rv, rf, rgeom, cpos, crot), robot_slots[sel], part[sel],
                                        CHARACTER_TABLE),
        "character_body_names": np.asarray([cm.body(int(b)).name for b in cb]),
        "character_local_pos": np.einsum("nji,nj->ni", cd.xmat[cb].reshape(-1, 3, 3),
                                         cp[sel].astype(np.float64) - cd.xpos[cb]),
        "height_scale": np.asarray(np.ptp(rp[:, 2]) / np.ptp(cv[:, 2])),
    }
    np.savez_compressed(asset_dir / PARC_FILE, **out)
    print(f"{asset_dir / PARC_FILE}: {len(sel)} slots on {len(set(out['body_names'].tolist()))} robot bodies",
          flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("asset_dir", type=Path)
    ap.add_argument("template", type=Path, help="RIG.npz or HUMANOID.xml")
    ap.add_argument("--seed", type=int, default=0, help="training seed (default: UMR's 0)")
    args = ap.parse_args()
    if args.template.suffix == ".xml":
        return bind_parc(args.asset_dir, args.template, args.seed)
    slots = dict(np.load(args.asset_dir / "retarget_slots.npz"))
    rig = np.load(args.template)
    sv, sf = rig["template_vertices"].astype(np.float32), rig["faces"].astype(np.int32)
    model = mujoco.MjModel.from_xml_path(str(args.asset_dir / str(slots["model_file"])))
    data = rest_data(model, slots)
    mesh = robot_mesh(model, data, str(slots["center_body"]))
    rv_smpl = mesh[0] @ SMPL_TO_ROBOT   # the robot mesh in the SMPL frame
    sp, sfid = sample_surface(sv, sf, SKIN_SEED, exterior=False)
    rp, rfid = sample_surface(rv_smpl, mesh[1], ROBOT_SEED, exterior=True)
    print(f"dataset: skin {len(sv)} vertices, robot {len(mesh[0])} vertices", flush=True)
    skin_slots, robot_slots = train(np.stack([sp, rp]), [(sv, sf, sfid), (rv_smpl, mesh[1], rfid)], args.seed)

    fid, bary, cp, _ = closest_on_mesh(skin_slots, sv, sf)
    # segment of each skin slot: that of its nearest template joint (retarget_body_segment_surface.py:846-903)
    seg = np.array([PART_ID[joint_segment(str(n))] for n in rig["public_joint_names"]], dtype=np.int32)
    part = seg[cKDTree(rig["template_joints"]).query(cp, k=1)[1]]
    sel = select_slots(part)
    robot = robot_fields(model, data, mesh, robot_slots[sel] @ SMPL_TO_ROBOT.T, part[sel], SEGMENT_TABLE)
    robot.pop("part_names")
    slots.update({
        "slot_ids": sel, **robot,
        "doc__slot_ids": np.asarray("(K,) int32. Index of each selected slot in the 4096-slot SOMA-to-robot "
                                    "correspondence of tools/bind_robot.py; the per-frame targets of a clip follow "
                                    "this order."),
    })
    np.savez_compressed(args.asset_dir / "retarget_slots.npz", **slots)
    # robot height: the y-extent of its dataset points (UMR resolve_robot_height)
    soma = soma_fields(sf, fid[sel], bary[sel], robot["bind_world_normals"] @ mesh[4], np.ptp(rp[:, 1]))
    soma["slot_ids"] = sel
    soma["doc__slot_ids"] = np.asarray("(K,) int32. The slot ids of retarget_slots.npz, in its order")
    np.savez_compressed(args.asset_dir / "soma_targets.npz", **soma)
    print(f"{args.asset_dir}: {len(sel)} slots on {len(set(slots['body_names'].tolist()))} bodies, "
          f"{len(soma['normal_slot'])} faces, robot height {soma['robot_height']:.7f} m", flush=True)


if __name__ == "__main__":
    main()
