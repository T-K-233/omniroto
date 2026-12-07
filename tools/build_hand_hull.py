#!/usr/bin/env python3
"""Give each hand of a retarget model one convex surface, the convex hull of its hand meshes: its visual surface, the
source of its collider (build_colliders.py) and the robot side of its slots.

    build_hand_hull.py ASSET_DIR LEFT RIGHT

ASSET_DIR holds the MJCF (retarget_slots.npz model_file) and retarget_slots.npz, both rewritten; soma_targets.npz is
rewritten when the slots exist.

- LEFT and RIGHT are the hand bodies, the wrist links; their hulls are the meshes ``left_hand`` and ``right_hand``
  (HULLS). The hand of a hand body is every visual mesh rigid with it (its welded subtree: palm, fingers, rubber hand)
  except its own link mesh (the mesh named like the body, the wrist housing).
- The hull holds every hand mesh, so a pose that keeps it clear of a surface keeps the real hand clear, and it
  touches a surface where the real hand does.
- The model drops the hand meshes and the hand body's collision geoms; the hand body gets the hull as a collision geom
  and as a visual geom (floor samples and QA read visual meshes), on one mesh asset in the hand body
  frame, with the attributes of the dropped geoms. build_colliders.py, the last tool of an asset build that writes
  the MJCF, replaces the collision geom by the collider of the hull.
- The floor samples are rebuilt (build_retarget_slots.floor_fields; the script checks that bodies off the hands keep
  theirs). Where retarget_slots.npz has slots, every slot on a hand body moves to its nearest point on the hull
  surface and takes the outward normal there (``to_hull_surface``); bind_world_pos / bind_world_normals follow by
  forward kinematics and bake_soma_normals.py bakes the T-pose normals of soma_targets.npz again.

The XML keeps its comments and layout; the header comment that describes the hands is maintained by hand. On a model
that has the hulls (meshes ``left_hand``, ``right_hand``) the script keeps the MJCF and redoes the slots, floor samples
and normals.
"""
import argparse
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
import numpy as np
from scipy.spatial import ConvexHull

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_retarget_slots import bind_fk, floor_fields, read_mjcf  # noqa: E402

from roto.hull import closest_on_triangles  # noqa: E402
from roto.kin import mesh_vertices, visual_meshes  # noqa: E402

HULLS = ("left_hand", "right_hand")   # the hull mesh and collision geom of the LEFT and RIGHT hand bodies


def to_hull_surface(p: np.ndarray, hull: ConvexHull) -> tuple[np.ndarray, np.ndarray]:
    """(point (n, 3), outward unit normal (n, 3)) of the nearest point on the surface of the convex hull ``hull`` to
    each point p (n, 3): outside the hull the closest point of its triangles, with the normal along the offset; inside,
    the projection onto the plane of the nearest facet (it lies on that facet), with the facet normal; a point on the
    surface to round-off counts as inside."""
    n, off = hull.equations[:, :3], hull.equations[:, 3]
    s = p @ n.T + off                     # (n, F) signed distances to the facet planes, <= 0 inside
    out = s.max(axis=1) > 1e-12
    q, nrm = np.empty_like(p), np.empty_like(p)
    k = s.argmax(axis=1)
    q[~out] = p[~out] - s[~out, k[~out], None] * n[k[~out]]
    nrm[~out] = n[k[~out]]
    if out.any():
        tri = hull.points[hull.simplices]
        cp = closest_on_triangles(p[out][:, None], tri[:, 0], tri[:, 1], tri[:, 2])   # (n, F, 3)
        near = np.linalg.norm(cp - p[out][:, None], axis=2).argmin(axis=1)   # the lowest index among equal distances
        q[out] = cp[np.arange(len(cp)), near]
        off_ = p[out] - q[out]
        nrm[out] = off_ / np.linalg.norm(off_, axis=1, keepdims=True)
    return q, nrm


def hand_geometry(model: mujoco.MjModel, b: int):
    """(weld group body ids, hand visual geoms, {geom: vertices in the frame of body b}) of hand body b."""
    data = mujoco.MjData(model)
    mujoco.mj_kinematics(model, data)
    group = [x for x in range(model.nbody) if model.body_weldid[x] == model.body_weldid[b]]
    Rb, pb = data.xmat[b].reshape(3, 3), data.xpos[b]
    own = model.body(b).name
    verts = {}
    for g, v in visual_meshes(model):
        if model.geom_bodyid[g] in group and mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_MESH,
                                                               model.geom_dataid[g]) != own:
            verts[g] = (v @ data.geom_xmat[g].reshape(3, 3).T + data.geom_xpos[g] - pb) @ Rb
    return group, sorted(verts), verts


def hull_vertices(model: mujoco.MjModel, g: int) -> np.ndarray:
    """(n, 3) vertices of the mesh geom ``g`` in the frame of its body."""
    R = np.zeros(9)
    mujoco.mju_quat2Mat(R, model.geom_quat[g])
    return mesh_vertices(model, g) @ R.reshape(3, 3).T + model.geom_pos[g]


def hull_geom(model: mujoco.MjModel, hname: str) -> int:
    """The first geom of the hull mesh ``hname``."""
    mid = model.mesh(hname).id
    return next(g for g in range(model.ngeom)
                if model.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH and model.geom_dataid[g] == mid)


def is_visual(el: ET.Element) -> bool:
    """Whether a geom element of these MJCFs is visual: class visual, or contype and conaffinity 0."""
    return el.get("class") == "visual" or (el.get("contype") == "0" and el.get("conaffinity") == "0")


def fmt(x) -> str:
    return " ".join(f"{v:.9g}" for v in np.ravel(x))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("asset_dir", type=Path)
    ap.add_argument("hand_bodies", nargs=2, metavar=("LEFT", "RIGHT"), help="the left and right hand bodies")
    args = ap.parse_args()
    d = args.asset_dir
    slots = dict(np.load(d / "retarget_slots.npz"))
    xml = d / str(slots["model_file"])
    model = mujoco.MjModel.from_xml_path(str(xml))
    head, root = read_mjcf(xml)   # head: the header comment before the root element
    bodies = {el.get("name"): el for el in root.iter("body")}
    asset = root.find("asset")
    hulls = {}
    edited = False
    for name, hname in zip(args.hand_bodies, HULLS):
        b = model.body(name).id
        hulls[name] = hname
        if mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_MESH, hname) >= 0:   # the model has the hull
            continue
        edited = True
        group, geoms, verts = hand_geometry(model, b)
        hull = ConvexHull(np.concatenate([verts[g] for g in geoms]))
        ext = np.ptp(hull.points[hull.vertices], axis=0)
        dropped_meshes = {mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_MESH, model.geom_dataid[g]) for g in geoms}
        print(f"{name}: hull of {sorted(dropped_meshes)}: {len(hull.vertices)} vertices, extent "
              f"{np.round(1000 * ext, 1)} mm in the body frame, volume {1e6 * hull.volume:.1f} cm^3")
        # drop the weld group's hand meshes and the hand body's collision geoms; add the hull as visual and collision
        hand_el = bodies[name]
        vis_attr = col_attr = None
        for bel in [bodies[model.body(x).name] for x in group]:
            for gel in list(bel.findall("geom")):
                if is_visual(gel) and gel.get("mesh") in dropped_meshes:
                    if vis_attr is None:
                        vis_attr = {k: v for k, v in gel.attrib.items() if k not in ("pos", "quat", "mesh", "name")}
                    bel.remove(gel)
                elif bel is hand_el and not is_visual(gel):
                    col_attr = {k: v for k, v in gel.attrib.items()
                                if k not in ("pos", "quat", "fromto", "size", "mesh", "name", "type")}
                    bel.remove(gel)
        last = asset[-1]
        mesh_el = ET.SubElement(asset, "mesh", {"name": hname, "vertex": fmt(hull.points[hull.vertices])})
        mesh_el.tail, last.tail = last.tail, asset[-3].tail
        geom_tail = hand_el[-1].tail if len(hand_el) else "\n"
        ref = list(hand_el).index(hand_el.find("body")) if hand_el.find("body") is not None else len(hand_el)
        vis = ET.Element("geom", {**vis_attr, "type": "mesh", "mesh": hname})
        col = ET.Element("geom", {"name": hname, **col_attr, "type": "mesh", "mesh": hname})
        indent = hand_el.find("geom").tail if hand_el.find("geom") is not None else geom_tail
        for k, el in enumerate((vis, col)):
            el.tail = indent
            hand_el.insert(ref + k, el)
    if edited:
        xml.write_text(head + ET.tostring(root, encoding="unicode") + "\n")
    # the slots, floor samples and bind pose of the new model
    model = mujoco.MjModel.from_xml_path(str(xml))
    has_slots = "local_pos" in slots
    if has_slots:
        lp, ln = slots["local_pos"].copy(), slots["local_normals"].copy()
        for name, hname in hulls.items():
            hull = ConvexHull(hull_vertices(model, hull_geom(model, hname)))   # as stored (float32 vertices)
            on = np.flatnonzero(slots["body_names"] == name)
            p, n = to_hull_surface(lp[on], hull)
            moved = np.linalg.norm(p - lp[on], axis=1) > 1e-9   # a slot on the surface keeps its point and normal
            lp[on[moved]], ln[on[moved]] = p[moved], n[moved]
            print(f"{name}: {len(on)} slots moved by "
                  f"{np.round(1000 * np.linalg.norm(lp[on] - slots['local_pos'][on], axis=1), 1)} mm")
        slots["local_pos"], slots["local_normals"] = lp, ln
        _, slots["bind_world_pos"], slots["bind_world_normals"] = bind_fk(model, slots)
    fnames, floc = floor_fields(model)
    hand_group = {model.body(x).name for name in hulls for x in range(model.nbody)
                  if model.body_weldid[x] == model.body_weldid[model.body(name).id]}
    old_keep = ~np.isin(slots["floor_body_names"], list(hand_group))
    new_keep = ~np.isin(fnames, list(hand_group))
    if not (np.array_equal(slots["floor_body_names"][old_keep], fnames[new_keep])
            and np.array_equal(slots["floor_local_pos"][old_keep], floc[new_keep])):
        raise SystemExit("the floor samples of a body off the hands changed")
    print(f"floor samples: {len(slots['floor_body_names'])} -> {len(fnames)} ({(~old_keep).sum()} -> "
          f"{(~new_keep).sum()} on the hands)")
    slots["floor_body_names"], slots["floor_local_pos"] = fnames, floc
    np.savez_compressed(d / "retarget_slots.npz", **slots)
    if has_slots:
        subprocess.run([sys.executable, str(Path(__file__).with_name("bake_soma_normals.py")), str(d)], check=True)


if __name__ == "__main__":
    main()
