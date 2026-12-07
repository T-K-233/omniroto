# Comparison gallery

![roto and four other retargeters on the same clips, on the G1 and the A3](_static/roto_gallery.webp)

The animation at the top of the [README](../README.md) has six cells. Each cell sets roto beside one other
retargeter on one BONES-SEED clip and one robot, for one defect type. Each cell shows a clip on which the other tool
has that defect: the cells are examples, not a benchmark.

## Tools

| tool | code | outputs |
|---|---|---|
| roto | 0.1.0 | `roto one` with its defaults |
| [UMR](https://github.com/hanyang9/UMR) | commit `d1cdaed` | the BONES-SEED batch command of its README, `humanoid_retarget_pipeline_batch.py --config robot_configs/humanoid_retarget_unitree_g1_example.json --batch-config humanoid_retarget_defaults_batch_bones_seed.json`; every 4th frame of its 120 fps output |
| [GMR](https://github.com/YanjieZe/GMR) | 0.2.0 | the steps of its `scripts/bvh_to_robot_dataset.py`, `GMR(src_human="bvh_lafan1", tgt_robot="unitree_g1")` with its own IK configuration and G1 model, without the viewer, and the ground offset of its `scripts/fbx_offline_to_robot.py` |
| [OmniRetarget](https://github.com/amazon-far/holosoma) | holosoma commit `b633c2f` | the LAFAN batch command of its README, `examples/parallel_robot_retarget.py --task-type robot_only --data_format lafan`, on its own `g1_29dof` |
| [SOMA Retargeter](https://github.com/NVIDIA/soma-retargeter) | commit `cbdb2b4` | its `app/bvh_to_csv_converter.py` with the default converter configuration; targets `unitree_g1` and `agibot-a3t3`, its own A3 setup |

Every tool solves the same clip, resampled once per robot by roto's time rule (`roto.datasets.timing`, s = 0.741 on
the G1 and 0.973 on the A3): roto resamples it itself, and the other tools read a BVH resampled by the same functions.
Each tool runs as published, with its documented defaults. UMR and SOMA Retargeter read the SOMA BVH clip. For GMR
and OmniRetarget a format converter writes the clip in the input format that the tool documents, with no
retargeting step:

- GMR: a LAFAN1-format BVH. The joints take the LAFAN1 names that GMR reads, the SOMA root and hips become one
  6-channel root, the limb bone frames turn by the fixed half turn between SOMA and LAFAN1, and every 4th frame is
  kept (30 fps).
- OmniRetarget: the LAFAN `.npy` of holosoma, the global positions of its 22 joints in m at 30 fps, each from the
  SOMA joint of the same body part, in its y-up frame.

The converters are not part of roto.

## Cells

| cell | robot | clip | other tool | measure | roto | the other tool | frames shown |
|---|---|---|---|---|---|---|---|
| No limb through the body | G1 | a neck scratch | OmniRetarget | self-collision depth | 0 mm | 75 mm | 63-158 of 181 |
| Nothing below the floor | A3 | a crawl | SOMA Retargeter | depth below the floor | 0 mm | 178 mm | 92-187 of 356 |
| Smooth motion | G1 | a lasso dance | UMR | joint jerk | 6.7k rad/s³ | 38.7k rad/s³ | all 81 |
| No sudden joint jumps | G1 | stadium cheering | GMR | joint step | 14° per frame | 48° per frame | 33-128 of 199 |
| Joint speeds within limits | A3 | a jog with a turn | SOMA Retargeter | joint speed over its limit | 1.00× | 1.51× | 9-104 of 139 |
| Feet stay planted | G1 | a jog loop | GMR | planted sole speed | 7 cm/s | 26 cm/s | all 59 |

The clips are SOMA BVH clips of BONES-SEED at the uniform shape (`soma_uniform/bvh/`). The tag of a tool gives its
largest value of the cell's measure over the frames that the cell shows: 96 frames at 30 fps, or the whole clip when
it is shorter. Frames count at 30 fps on the robot's time. Red marks the bodies of the defect.

## Measures

Each output is posed on roto's robot model of the cell, the MJCF in `assets/` (hinges matched by joint name), and
measured on it at 30 fps:

- self-collision depth: the deepest penetration between the colliders of two bodies at least three joints apart,
  hands included; pairs that touch in the model's default pose are left out.
- depth below the floor: the depth of the lowest point of the visual meshes under z = 0.
- joint jerk: the largest third difference of a hinge angle between frames, times 30³.
- joint step: the largest change of a hinge angle between two frames.
- joint speed over its limit: the largest ratio of a hinge speed (its step times 30) to the velocity limit of the
  MJCF.
- planted sole speed: the horizontal speed of the centre of a sole at frames where the source foot is planted at that
  frame and the one before. The source foot is planted where its toe joint is within 15 mm and its heel joint within
  30 mm of their lowest heights in the clip.

So every tool is measured on roto's colliders, visual meshes and velocity limits. roto solves on this model: the
floor and the velocity limits are hard constraints there, and its self-collision cost acts on these colliders. The
other tools solve on their own robot models.

The G1 is drawn with the visual meshes of mjlab's G1, its rubber hands included. roto solves and measures the G1 with
the sphere hands of its MJCF ([robots.md](robots.md)). The A3 is drawn with its palm and finger meshes in the closed
fist; roto solves and measures it with one hull per hand.
