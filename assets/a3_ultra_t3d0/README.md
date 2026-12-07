# AgiBot A3 Ultra T3.0

The AgiBot A3 Ultra T3.0 with its fingers frozen in a closed fist.

| file | content |
|---|---|
| `a3_ultra_t3d0_retarget.xml` | the MJCF the solver loads, with a free root joint |
| `meshes/` | the 56 STL meshes of the MJCF, unmodified upstream files |
| `retarget_slots.npz` | the robot side: 426 slots, the bind pose, 4890 floor samples, the foot and centre bodies |
| `soma_targets.npz` | the SOMA binding: the slot faces of the SOMA mesh and their weights, the robot T-pose normals |
| `parc_targets.npz` | the PARC binding: 256 slots on 26 bodies |
| `fist_fingers.json` | the finger joint angles (rad) of the closed fist |
| `urdf/model.urdf` | the upstream URDF, unmodified: the source of the joint ranges and velocity limits |
| `licenses/MulanPSL-2.0.txt` | the license of the robot description |

The MJCF and meshes derive from [AgibotTech/A3-A3U-robot-model](https://github.com/AgibotTech/A3-A3U-robot-model)
(`a3_ultra_t3d0/`, commit `589f508ff357447c610a3f3004419035ddc8f153`) under the Mulan Permissive Software License v2;
keep that notice when redistributing. `retarget_slots.npz` and `soma_targets.npz` describe each field in the file as
`doc__<field>`.

## Model

- Root body `pelvis_link` with the free joint `free_joint`, and 31 hinges: waist 3, head 2, arms 7 + 7, legs 6 + 6.
  `qpos` has 38 entries.
- Each hinge has the `<limit lower upper>` of the URDF as its `range`, and the `<limit velocity>` (rad/s) as the
  `<custom>` numeric `velocity_limit/<joint>` (`tools/write_urdf_limits.py`).
- No finger joints (32 in the URDF): each finger link is a rigid child of `<side>_wrist_yaw_Link`, turned about its
  joint axis by its angle of `fist_fingers.json` (`tools/freeze_fingers.py`). Every angle lies in its URDF range, and
  every driven joint has its URDF `<mimic>` value, so the fist is a pose of the real hand.
- Each hand is one convex hull of its palm and finger meshes on `<side>_wrist_yaw_Link` (`tools/build_hand_hull.py`):
  extent 127.4 x 120.9 x 85.9 mm. The hull is the visual mesh of the hand and the source of its collider.
- 32 collision geoms, one convex hull per body (`tools/build_colliders.py`, the collider rule of
  [docs/robots.md](../../docs/robots.md#collision-geometry)). Those of the waist roll and ankle pitch links collide
  with no geom. 352 self-collision pairs.
- The bind pose has all hinges at zero except shoulder roll ±π/2 and elbow π/2, root at (0, 0, 1.3).

## Rebuild

`<A3 checkout>` is a checkout of AgibotTech/A3-A3U-robot-model at the commit above, and `<PARC checkout>` one of
[PARC](https://github.com/mshoe/PARC) at commit `846ed98`. `<SOMA rig>` is the rig of `roto prepare` at the uniform
shape of BONES-SEED ([docs/installation.md](../../docs/installation.md#soma-rig)); the shipped SOMA binding is the run
on its T-pose. A rig that differs from it, even by 0.03 mm at the skin, can bind other slots.

```
A=assets/a3_ultra_t3d0
uv run python tools/freeze_fingers.py $A/a3_ultra_t3d0_retarget.xml \
  <A3 checkout>/a3_ultra_t3d0/mjcf/a3_ultra_t3d0.xml $A/fist_fingers.json
uv run python tools/build_retarget_slots.py $A --model a3_ultra_t3d0_retarget.xml \
  --foot-bodies left_ankle_roll_Link right_ankle_roll_Link --center-body waist_yaw_Link --bind-root 0 0 1.3 \
  --bind-qpos left_shoulder_roll_joint=1.57079632679 right_shoulder_roll_joint=-1.57079632679 \
  left_elbow_joint=1.57079632679 right_elbow_joint=1.57079632679
uv run python tools/build_hand_hull.py $A left_wrist_yaw_Link right_wrist_yaw_Link
uv run python tools/build_colliders.py $A/a3_ultra_t3d0_retarget.xml
uv run --no-project --python 3.12 --with-requirements tools/bind_requirements.txt \
    python tools/bind_robot.py $A <SOMA rig> --seed 4
uv run --no-project --python 3.12 --with-requirements tools/bind_requirements.txt \
    python tools/bind_robot.py $A <PARC checkout>/data/assets/humanoid.xml
```

The commands run from the checkout. `bind_robot.py` runs in its own environment
([docs/robots.md](../../docs/robots.md#adding-a-robot)).

`freeze_fingers.py` poses the fingers of the upstream MJCF and copies the upstream hand geoms whose meshes the retarget
MJCF declares; the upstream wrist cameras (`<side>_hand_camera_Link`) are not among them, so the hand hulls hold the
palm and fingers only. `build_retarget_slots.py` writes the model file, the bind pose, the foot and centre bodies and the floor samples.
`build_hand_hull.py` makes the hulls of the two hand bodies and their floor samples. The first `bind_robot.py` call
writes the slots of the final model into both npz, the second writes `parc_targets.npz`. Each call trains its correspondence
on the CPU with the seed given (default 0), so two runs give the same bytes. The SOMA binding uses seed 4, the
best-scoring draw of the seeds 0 to 4 that passes the test suite: seed 2 scores best but fails
`test_two_warm_starts_in_one_basin_give_one_solution` ([docs/robots.md](../../docs/robots.md#provenance)). The
shipped model and floor samples are builds under MuJoCo 4.0.1, the outputs of `bind_robot.py` under MuJoCo 3.3.7 with torch 2.4.1.
