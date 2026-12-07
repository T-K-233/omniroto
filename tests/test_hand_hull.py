"""The hand hulls (tools/build_hand_hull.py): one convex hull per hand, its visual surface and collider source, with
every slot of the hand body on the hull or on the link's own mesh."""
import mujoco
import numpy as np
import pytest
from scipy.spatial import ConvexHull

import conftest
from roto import collision, kin
from roto.hull import closest_on_triangles
from roto.retarget import load_robot

hh = conftest.load_tool("build_hand_hull")


def test_nearest_hull_surface_point_of_a_box():
    """On a box: a point outside goes to its clamp with the normal along the offset, a point inside to its nearest
    face with that face's normal."""
    h = np.array([0.07, 0.05, 0.02])
    hull = ConvexHull(conftest.box_mesh(-h, h)[0])
    p = np.array([[0.1, 0.0, 0.0], [0.1, 0.08, 0.0], [0.0, 0.0, 0.015], [0.06, 0.0, 0.0]])
    q, n = hh.to_hull_surface(p, hull)
    assert np.allclose(q, [[0.07, 0.0, 0.0], [0.07, 0.05, 0.0], [0.0, 0.0, 0.02], [0.07, 0.0, 0.0]], atol=1e-12)
    assert np.allclose(n, [[1, 0, 0], [0.5 ** 0.5, 0.5 ** 0.5, 0], [0, 0, 1], [1, 0, 0]], atol=1e-12)


@pytest.mark.parametrize("robot_name", ["unitree_g1", "a3_ultra_t3d0"])
def test_each_hand_is_one_hull(robot_name):
    robot = load_robot(robot_name)
    m = mujoco.MjModel.from_xml_path(str(robot.model_path))
    s = robot.slots
    for hname in hh.HULLS:
        b = int(m.geom_bodyid[hh.hull_geom(m, hname)])
        name = m.body(b).name
        group = [x for x in range(m.nbody) if m.body_weldid[x] == m.body_weldid[b]]
        vis = [v for v, _ in kin.visual_meshes(m) if m.geom_bodyid[v] in group]
        own = [v for v in vis if mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_MESH, m.geom_dataid[v]) == name]
        hand = [v for v in vis if v not in own]
        assert len(own) == 1 and len(hand) == 1 and m.geom_bodyid[hand[0]] == b
        assert hand[0] == hh.hull_geom(m, hname)                         # the hand's visual mesh is the hull
        assert collision.collision_geoms(m, b)                           # its collider (tools/build_colliders.py)
        hull = ConvexHull(hh.hull_vertices(m, hand[0]))
        # every slot at its bind-pose point, in this body's frame
        d = mujoco.MjData(m)
        kin.forward(m, d, robot.bind_qpos)
        x_all = (s["bind_world_pos"] - d.xpos[b]) @ d.xmat[b].reshape(3, 3)
        hull_gap = np.abs((x_all @ hull.equations[:, :3].T + hull.equations[:, 3]).max(axis=1))
        mid = m.geom_dataid[own[0]]
        tri = hh.hull_vertices(m, own[0])[m.mesh_face[m.mesh_faceadr[mid]: m.mesh_faceadr[mid] + m.mesh_facenum[mid]]]
        p = x_all[:, None]
        own_gap = np.linalg.norm(closest_on_triangles(p, tri[:, 0], tri[:, 1], tri[:, 2]) - p,
                                 axis=-1).min(axis=1)
        # UMR's snap (tools/bind_robot.py): a slot lies on this body's visual meshes (hull or own link mesh) exactly
        # when the bind file puts it on this body
        on = s["body_names"] == name
        on_mesh = np.minimum(hull_gap, own_gap) < 1e-6
        assert on.any() and np.array_equal(on, on_mesh)
        n = s["local_normals"][on]
        assert np.allclose(np.linalg.norm(n, axis=1), 1.0)
        on_hull = on & (hull_gap < 1e-6)
        x = s["local_pos"][on_hull]
        step = (x + 1e-4 * s["local_normals"][on_hull]) @ hull.equations[:, :3].T + hull.equations[:, 3]
        assert np.all(step.max(axis=1) > 0)   # outward: a step along the normal leaves the hull
