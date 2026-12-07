# Unitree G1 29-DoF

The Unitree G1 29-DoF of [mjlab](https://github.com/mujocolab/mjlab), with each hand one sphere
(`tools/build_hand_sphere.py`): radius 0.04 m, centred at (0.05, 0, 0) m in the frame of its `<side>_wrist_yaw_link`,
the hand collider of the G1 in an unpublished fork of mjlab that trains on the retargeted clips (public mjlab uses
capsule hand colliders). The retargeted robot has the kinematics of mjlab's G1 and those sphere hands.

| file | content |
|---|---|
| `g1_retarget.xml` | the MJCF the solver loads, with a free root joint |
| `meshes/` | the 35 STL meshes of the MJCF, unmodified files of mjlab's G1 |
| `retarget_slots.npz` | the robot side: 426 slots, the bind pose, 3933 floor samples, the foot and centre bodies |
| `soma_targets.npz` | the SOMA binding: the slot faces of the SOMA mesh and their weights, the robot T-pose normals |
| `parc_targets.npz` | the PARC binding: 256 slots on 28 bodies |
| `LICENSE` | the BSD-3-Clause license of unitreerobotics/unitree_ros, the source of the G1 meshes |

The MJCF and meshes derive from mjlab's G1, `src/mjlab/asset_zoo/robots/unitree_g1/xmls/g1.xml` and `xmls/assets/`
at commit [`55182f0`](https://github.com/mujocolab/mjlab/tree/55182f0903b8359033fca90560aab871c417465d) of
mujocolab/mjlab. Besides the changes of the Model section (hands, colliders, velocity limits, the parts left out), the
8 ankle tendons carry `solreflimit="0.01 1"` and `solimplimit="0.95 0.99 0.001 0.5 2"`, which that `g1.xml` does not
set (the rebuild below adds them to the copy) and roto does not read. mjlab is licensed under the Apache License 2.0,
the license of roto ([THIRD_PARTY_NOTICES.md](../../THIRD_PARTY_NOTICES.md)).
`retarget_slots.npz` and `soma_targets.npz` describe each field in the file as `doc__<field>`.

## Model

- Root body `pelvis` with the free joint `floating_base_joint`, and 29 hinges: legs 6 + 6, waist 3, arms 7 + 7.
  `qpos` has 36 entries.
- The joint ranges are those of mjlab's G1. The velocity limit of each hinge (rad/s), the `<custom>` numeric
  `velocity_limit/<joint>`, is the `velocity_limit` of the actuator that drives it in mjlab's
  `src/mjlab/asset_zoo/robots/unitree_g1/g1_constants.py`: 32 for the 7520-14 (hip pitch, hip yaw, waist yaw), 20 for
  the 7520-22 (hip roll, knee), 37 for the 5020 (shoulders, elbow, wrist roll; the waist roll and pitch and the ankles,
  each driven by two 5020 through a linkage of nominal ratio 1:1) and 22 for the 4010 (wrist pitch and yaw).
- 8 fixed tendons, 4 per ankle, with upper limits only: linear fits of the ankle's mechanical stops on roll and pitch,
  which roto enforces as per-frame limits.
- Each hand is an icosphere mesh of 642 vertices on `<side>_wrist_yaw_link` (`tools/build_hand_sphere.py`), the
  visual surface of the hand in the place of the rubber hand mesh.
- 30 collision geoms, one convex hull per body (`tools/build_colliders.py`, the collider rule of
  [docs/robots.md](../../docs/robots.md#collision-geometry)); the collider of each wrist_yaw link is the hull of the
  icosphere and the link mesh. Those of the waist roll and ankle pitch links collide with no geom. 303 self-collision
  pairs.
- The MJCF holds none of the light, camera, sites, sensors, contact excludes and collision primitives of mjlab's G1.
- The bind pose has all hinges at zero except shoulder roll ±π/2 and elbow π/2, root at the origin.

## Rebuild

`<mjlab checkout>` is a checkout of mjlab at the commit above, `<SOMA rig>` the rig of `roto prepare`
([assets/a3_ultra_t3d0](../a3_ultra_t3d0/README.md#rebuild)) and `<PARC checkout>` a checkout of
[PARC](https://github.com/mshoe/PARC) at commit `846ed98`. `g1_retarget.xml` starts as a copy of `g1.xml` with
`meshdir="meshes/"`, without the light, camera, sites, site default, sensors and contact excludes, and with the
`<custom>` block of velocity limits above; `meshes/` starts as a copy of `xmls/assets/`. Both robots are bound to one
human, the uniform shape of BONES-SEED.

```
G=assets/unitree_g1
uv run python tools/build_retarget_slots.py $G --model g1_retarget.xml \
  --foot-bodies left_ankle_roll_link right_ankle_roll_link --center-body waist_yaw_link \
  --bind-qpos left_shoulder_roll_joint=1.57079632679 right_shoulder_roll_joint=-1.57079632679 \
  left_elbow_joint=1.57079632679 right_elbow_joint=1.57079632679
uv run python tools/build_hand_hull.py $G left_wrist_yaw_link right_wrist_yaw_link
uv run python tools/build_hand_sphere.py $G left_wrist_yaw_link right_wrist_yaw_link 0.05 0 0 0.04
uv run python tools/build_colliders.py $G/g1_retarget.xml
uv run --no-project --python 3.12 --with-requirements tools/bind_requirements.txt \
    python tools/bind_robot.py $G <SOMA rig> --seed 4
uv run --no-project --python 3.12 --with-requirements tools/bind_requirements.txt \
    python tools/bind_robot.py $G <PARC checkout>/data/assets/humanoid.xml
```

The commands run from the checkout. `bind_robot.py` runs in its own environment
([docs/robots.md](../../docs/robots.md#adding-a-robot)).

`build_retarget_slots.py` writes the model file, the bind pose (that of the A3 and of UMR's G1: shoulder roll ±π/2,
elbow π/2), the foot and centre bodies and the floor samples. `build_hand_hull.py` replaces each rubber hand mesh by
its convex hull and `build_hand_sphere.py` puts the icosphere in its place; the rubber hand mesh assets stay in the
MJCF, as the replaced hand meshes of the A3 do. The first `bind_robot.py` call writes the slots of the final model
into both npz, the second writes `parc_targets.npz`. Each call trains its correspondence on the CPU with the seed
given (default 0), so two runs give the same bytes. The SOMA binding uses seed 4, the best-scoring draw of the seeds 0
to 4 that passes the test suite ([docs/robots.md](../../docs/robots.md#provenance)). The shipped model and floor samples
are builds under MuJoCo 4.0.1, the outputs of `bind_robot.py` under MuJoCo 3.3.7 with torch 2.4.1.
