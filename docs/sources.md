# Sources

A source is the human motion of one clip. Each reader of `roto.datasets` turns one input into a `roto.Clip` with
`load_clip(input, robot, ...)`. `roto.build_problem(clip, robot)` gives its `roto.Problem`;
`roto.solve_clip(clip, robot, out)` solves it and writes the npz ([output.md](output.md)).

| source | reader | command | default robot | ground |
|---|---|---|---|---|
| SOMA BVH (BONES-SEED) | `roto.datasets.soma` | `roto one`, `roto run` | `a3_ultra_t3d0` | the floor z = 0 |
| PARC | `roto.datasets.parc` | `roto parc`, `roto run_parc` | `a3_ultra_t3d0` | the terrain of the clip |

[THIRD_PARTY_NOTICES.md](../THIRD_PARTY_NOTICES.md#data-not-included) lists the datasets to get from their providers.

## SOMA BVH (BONES-SEED)

- CLIP.bvh: a SOMA BVH clip of BONES-SEED (huggingface.co/datasets/bones-studio/seed) at 120 fps, from the release
  tree `soma_uniform/bvh/`. Its joint rotations drive the SOMA rig of `roto prepare`, which has the skeleton of the
  uniform shape of that tree ([installation.md](installation.md#soma-rig)), on the slot faces of the robot's
  `soma_targets.npz`, at 30 fps with the time scaling of every source
  ([formulation.md](formulation.md#sources)). The reader does not check the skeleton: a clip of
  `soma_proportional/bvh/`, made on its actor's own skeleton, solves without an error but on the wrong skeleton.

```python
clip = soma.load_clip("CLIP.bvh", robot)
```

```
roto one CLIP.bvh OUT.npz [--robot ROBOT] [--soma-rig RIG]
roto run --stems STEMS.txt --bvh-root BVH_ROOT --out OUT --workers N [--robot ROBOT] [--soma-rig RIG]
```

BVH_ROOT is `soma_uniform/bvh/`, the tree of the archive `soma_uniform.tar.gz` of BONES-SEED (45 GB):
`tar -xzf soma_uniform.tar.gz` writes `soma_uniform/bvh/<date>/<key>.bvh`. `roto prepare` needs only the folder
`soma_shapes/` of the download ([installation.md](installation.md#soma-rig)). [cli.md](cli.md#drivers) gives the stem
list of `run`. Every clip stands on the floor z = 0, so give it flat-ground clips only.

## PARC

- CLIP.pkl: a clip file of PARC's `dec_release` (huggingface.co/datasets/mxucg/PARC) at 30 fps. A file with terrain
  (`initial_aug/`) holds `motion_data` (`root_pos` (T, 3) m, `root_rot` (T, 4) and `joint_rot` (T, 14, 4) quaternions
  x, y, z, w, `fps`) and `terrain_data` (`hf` (m, n) column heights in m, `min_point` (2,) and `dx`: column (i, j) is
  the dx by dx square centred on min_point + (i, j) dx). An original of `initial/` holds the motion only: `frames`
  (T, 34) and `fps`.
- The robot needs `parc_targets.npz` (`a3_ultra_t3d0`, `unitree_g1`).

`roto run_parc` solves the original clip set (`parc.original_clips`): every file of `initial/` except the category
`misc_mdm` and the mirrored `*_flipped` files, 139 clips. An original takes the terrain of its same-name file in
`initial_aug/` when that file holds the same motion (113 clips), otherwise a terrain inpainted from the supports of
its motion (`parc.inpaint_terrain`, 26 clips): ground at height 0 and 0.4 m columns raised to the height of the feet
and hands at rest on them. `terrain_source` in the output info records which (file, copy or inpainted).

A PARC clip file is a Python pickle read with `pickle.load`: load only files of the PARC release.

```python
clip = parc.load_clip("CLIP.pkl", robot)
```

```
roto parc CLIP.pkl OUT.npz [--robot ROBOT]
roto run_parc --release RELEASE --out OUT --workers N [--robot ROBOT]
```

## Your own source

A new source needs no reader: build a `roto.Source` with the target of every robot slot at every frame and call
`roto.problem_from_source`:

```python
import roto

robot = roto.load_robot("unitree_g1")
K = len(robot.slots["body_names"])          # the slots of the robot
src = roto.Source(fps=30.0,
                  targets=targets,          # (T, K, 3) slot points, m, z up
                  normal_targets=normals,   # (T, K, 3) unit slot normals
                  toe=toe, heel=heel)       # (T, 2, 3) left and right toe and ankle joints; (T, 0, 3) without them
problem = roto.problem_from_source(src, robot)   # the ground: the floor plane z = 0
q, info = roto.solve(problem)
```

Slot k sits on body `robot.slots["body_names"][k]` at `robot.slots["local_pos"][k]`; its target is the matching point
of the human body. The readers take that match from a binding file of the robot: `soma_targets.npz` (`robot.soma`)
or `parc_targets.npz` (`robot.parc`). `ground` takes the (P, 6) boxes of a static ground in the target frame
(`roto.ground`), as a PARC clip does with its terrain; the default, `roto.ground.FLOOR`, is the floor plane z = 0,
and the targets stand on it as given. `toe` and `heel` feed only the QA record: with `(T, 0, 3)` arrays the `slip_cms`
of `solve_clip` is NaN.
