import numpy as np

import roto
from roto import omni

robot = roto.load_robot("unitree_g1")                          # Unitree G1 29-DoF
T = 30                                                         # 1 s at 30 fps
points = robot.slots["bind_world_pos"]                         # (K, 3) slot points of the bind pose (arms out), m
points = points - [0.0, 0.0, points[:, 2].min()]               # stand on the floor z = 0
normals = robot.slots["bind_world_normals"]                    # (K, 3) their unit normals
lean = 0.15 * np.sin(np.linspace(0.0, 2.0 * np.pi, T))         # forward shift per m of height at each frame
targets = points + lean[:, None, None] * points[None, :, 2:] * np.array([1.0, 0.0, 0.0])
src = roto.Source(fps=30.0, targets=targets, normal_targets=np.repeat(normals[None], T, axis=0),
                  toe=np.zeros((T, 0, 3)), heel=np.zeros((T, 0, 3)))
hand = points[robot.slots["body_names"] == "right_wrist_yaw_link"]   # the right hand slots
top = hand[:, 2].min()                                         # the box top touches the lowest of them
corners = np.array([[x, y, z] for x in (-0.1, 0.1) for y in (-0.1, 0.1) for z in (-0.3, 0.0)])
pos = np.column_stack([hand[:, 0].mean() + lean * top, np.full(T, hand[:, 1].mean()), np.full(T, top)])
box = omni.SceneObject("box", corners, pos, np.tile([1.0, 0.0, 0.0, 0.0], (T, 1)))   # leans with the hand
q, info = omni.solve(omni.problem_from_source(src, robot, objects=(box,)))   # OmniRoto: omni.OmniConfig()
print(q.shape, info["iterations"], info["reason"], info["n_gap_rows"])
