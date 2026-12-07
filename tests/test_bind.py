"""tools/bind_robot.py: the robot snap (a slot lands on the exterior surface of the visual meshes) and the fields of
soma_targets.npz that it writes."""
import importlib.util
from pathlib import Path

import mujoco
import numpy as np
import pytest

import conftest
from roto.retarget import ROBOTS, load_robot

for _module in ("torch", "trimesh"):
    pytest.importorskip(_module, reason=f"tools/bind_robot.py needs {_module}")

import trimesh  # noqa: E402

bind = conftest.load_tool("bind_robot")
needs_embree = pytest.mark.skipif(importlib.util.find_spec("embreex") is None, reason="the snap needs embreex")


@needs_embree
def test_snap_exterior_skips_inner_shell():
    """A foot-like box with an inner shell whose faces point inward: points next to the inner sole and inner side snap
    to the outer sole and side, with the outward normals of those faces. The nearest face of any kind is the inner
    shell."""
    outer = trimesh.creation.box(extents=(0.2, 0.1, 0.07)).subdivide().subdivide().subdivide()
    inner = trimesh.creation.box(extents=(0.18, 0.08, 0.05)).subdivide().subdivide().subdivide()
    v = np.concatenate([outer.vertices, inner.vertices]).astype(np.float32)
    f = np.concatenate([outer.faces, inner.faces[:, ::-1] + len(outer.vertices)]).astype(np.int32)
    points = np.array([[0.01, 0.005, -0.022], [0.02, 0.037, 0.0]], dtype=np.float32)
    fid, cp, cn = bind.snap_exterior(points, v, f)
    assert (fid < len(outer.faces)).all()
    np.testing.assert_allclose(cp, [[0.01, 0.005, -0.035], [0.02, 0.05, 0.0]], atol=1e-6)
    np.testing.assert_allclose(cn, [[0.0, 0.0, -1.0], [0.0, 1.0, 0.0]], atol=1e-6)
    any_fid, _, any_cp, any_cn = bind.closest_on_mesh(points, v, f)
    assert (any_fid >= len(outer.faces)).all()
    np.testing.assert_allclose(any_cp[:, [2, 1]].diagonal(), [-0.025, 0.04], atol=1e-6)
    np.testing.assert_allclose(any_cn, [[0.0, 0.0, 1.0], [0.0, -1.0, 0.0]], atol=1e-6)


@needs_embree
def test_snap_exterior_skips_the_seam_of_the_g1_sole():
    """The G1 left foot mesh at the bind pose, in the foot frame: the sole slab meets the shoe above it at z = -28.5 mm
    in two coincident inner faces, which a view in their plane reaches along the seam. A point 1 mm above the seam
    snaps to the underside of the sole, with a downward normal."""
    path = Path(load_robot("unitree_g1").model_path)
    model = mujoco.MjModel.from_xml_path(str(path))
    data = bind.rest_data(model, dict(np.load(path.parent / "retarget_slots.npz")))
    foot = model.body("left_ankle_roll_link").id
    g = next(int(g) for g in bind.visual_geoms(model) if model.geom_bodyid[g] == foot)
    v, f = bind.geom_mesh(model, g)
    v = (v @ data.geom_xmat[g].reshape(3, 3).T + data.geom_xpos[g] - data.xpos[foot]) @ data.xmat[foot].reshape(3, 3)
    _, cp, cn = bind.snap_exterior(np.array([[0.0534, -0.0122, -0.0275]], dtype=np.float32), v.astype(np.float32), f)
    assert cp[0, 2] < -0.033 and cn[0, 2] < -0.9


@pytest.mark.parametrize("name", ROBOTS)
def test_soma_fields_are_those_of_the_shipped_soma_targets(name):
    """soma_fields of two faces that share the edge 1-2, slot 0 inside face 0 and slot 1 on that edge, with the input
    dtypes of main: the fields of the robot's soma_targets.npz less slot_ids (main adds it), each with the dtype, rank
    and doc__ entry of the shipped file, and its soma_to_retarget. Slot 1 takes both faces of its edge, and the robot
    normals come in SOMA axes."""
    F = np.array([[0, 1, 2], [1, 3, 2]], dtype=np.int32)
    bary = np.array([[0.2, 0.3, 0.5], [0.0, 0.4, 0.6]], dtype=np.float32)
    n = np.array([[1.0, 0.0, 0.0], [0.0, 0.6, 0.8]])
    out = bind.soma_fields(F, np.array([0, 0]), bary, n, np.float32(1.25))
    with np.load(load_robot(name).asset_dir / "soma_targets.npz") as z:
        shipped = {k: z[k] for k in z.files}
    assert set(out) == set(shipped) - {"slot_ids", "doc__slot_ids"}
    for k, v in out.items():
        assert v.dtype == shipped[k].dtype and v.ndim == shipped[k].ndim, k
        if k.startswith("doc__") or k == "soma_to_retarget":
            assert np.array_equal(v, shipped[k]), k
    assert out["normal_slot"].tolist() == [0, 1, 1] and out["normal_face_ids"].tolist() == [0, 0, 1]
    assert np.array_equal(out["robot_tpose_normals"], n[:, [1, 2, 0]]) and out["robot_height"] == np.float32(1.25)
