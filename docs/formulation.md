# Formulation

The unknowns of a clip are the robot qpos at every frame. The source gives a target point and normal for every robot
slot at every frame. The solver is a feasible-path SQP over the whole clip (`retarget/solver.py`).

## Cost

- Tracking: the slot points, weighted by the slots' `point_costs`, and the slot normals at `w_normal`.
- Smoothness: the second difference of every dof (`w_acc`, `w_root_acc`, `w_root_rot`).
- Ground contact: the contact rule of [Ground](#ground). Its settings and the smoothness weights hold at 30 fps; at
  another rate fps the smoothness weights scale by (fps / 30)^4, `w_contact` by fps / 30 and `contact_delta` by
  30 / fps, so both terms weigh the same physical acceleration and slip speed at every rate.
- Self-collision: an L1 cost at `w_coll` on the body pairs of `collision.tree_pairs`
  ([robots.md](robots.md#collision-geometry)). Each pair keeps `coll_margin`, or its smallest distance over the build
  poses of the robot where that is closer (`collision.rest_clearance`).

## Hard constraints

- The joint ranges of the MJCF.
- Every fixed tendon of the MJCF with `limited="true"` and range [lo, hi] keeps lo <= sum_k coef_k q_k <= hi over
  its hinges at every frame.
- |dq_j| <= v_j / fps per hinge j per frame, with v_j the velocity limit of the MJCF (`velocity_limit/<joint>`). The
  A3 takes both limits from its URDF (`tools/write_urdf_limits.py`), the G1 from mjlab's G1 and its actuators.
- The ground ([Ground](#ground)): the floor samples at least `ground_margin` from every box, and the colliders at
  least `ground_margin` from every finite box. The visual surface so keeps at least `ground_margin` - `floor_hull_tol`
  from the ground; both are 1 mm on the shipped robots, so the surface can touch a floor.

A model with an active equality constraint raises ValueError.

## Ground

The static ground of a clip is a set of boxes with axis-aligned faces (`ground.py`), each finite or a floor, the
half-space z <= c, so every box has a top (`ground.check`). A SOMA BVH clip stands on the floor plane z = 0, the
half-space z <= 0; a PARC clip stands on its terrain, one finite box per block ([Sources](#sources)). The distance of
a point to the ground is its least signed distance to the boxes, negative inside a box. One rule holds for every box:
the floor samples keep a signed distance of at least `ground_margin` to it, and the visual surface at least
`ground_margin` - `floor_hull_tol` (`retarget_slots.npz`).

- Non-penetration (hard), floor samples: every floor sample keeps a distance of at least `ground_margin` to every box.
  The floor samples of a robot are hull vertices of the visual meshes of every body (`retarget_slots.npz`), and in
  every direction the visual surface reaches at most `floor_hull_tol` <= `ground_margin` beyond their hull, so against a
  half-space the samples keep the mesh out. Each SQP step linearises, at the current iterate, the distance of a
  sample to a box when it is under `ground_margin` + 3 cm, unless a row of another sample of the same body, box and
  face implies that row over the step box: over a face of the box the row is the face normal times the point Jacobian
  of the sample, over an edge or a corner the direction from the nearest point of the box. On the floor plane the row
  is the height of the sample.
- Non-penetration (hard), colliders: an edge or a corner of a finite box can enter a body between its samples, so the
  collision geoms of every body (the convex hull of its visual meshes, [robots.md](robots.md)) also keep a
  distance of at least `ground_margin` to every finite box. Each SQP step linearises that convex distance
  (`mj_geomDistance`) from its witness points when it is under `ground_margin` + 3 cm, as the self-collision rows.
- Root shift: a frame of a trial pose with a floor sample or a collider more than 1e-6 m (`HARD_TOL`) under
  `ground_margin` from a box moves its root by a translation d that puts every floor sample and every collider
  `ground_margin` from every box: the shorter of two local least-norm descents. The distance of a sample or a collider
  to a box is convex in d, so its row linearised at a translation holds only where the pair clears. A descent takes d
  as the least-norm translation over the rows of the pairs within 3 cm, a QP in three variables (dual active set,
  `_core.least_norm`); the pairs near the ground at the new d add their rows until every pair clears, and the rows
  linearised at a clearing d alone give a shorter one while they can (a convex-concave procedure). The clearing set
  is not convex, so one descent starts from the rows at d = 0 and one from the rows of their box tops. One pair's row
  gives the least move that clears it: on the floor plane d is the lift by the violation of the lowest sample, and a
  limb in the corner of two block faces moves out diagonally. Rows that no translation holds together (a collider
  between two opposite block sides) give way, the least lift first, to the rows of their box tops: every box has a
  top, so a lift always clears. A trial that puts such a pair with no row in its step QP that far under
  `ground_margin` before the shift is rejected; the rows of those pairs, linearised at the current iterate, join the
  QP, which is solved again at the same trust region within the same SQP iteration. So the shift of an accepted step
  corrects only the curvature of rows its QP held.
- Contact (Huber, `contacts.py`): a slot whose source lies within `contact_zero` of the source ground at two
  consecutive frames copies the displacement of its source slot along the two tangents of the ground at the midpoint
  of its two source positions, at `w_contact` times the fade of the larger of the two source distances (1 up to
  `contact_full`, a cubic smoothstep to 0 at `contact_zero`). Every body whose contact slots move at most
  `contact_speed` (the fade-weighted mean of their slot speeds) copies a zero displacement. A foot that turns about a
  point of its contact patch moves its slots in opposite directions; their speeds do not cancel in the mean, so a turn
  faster than the gate is copied.

  The ground normal at a point is the one of the non-penetration rows: the outward normal of the nearest face of the
  nearest box, or over an edge or a corner the direction from the nearest point of the box (`ground.normal`). The two
  contact rows of a slot span the plane normal to it (`contacts.tangents`): on the side of a block one row is
  horizontal and one vertical, on the floor plane they are x and y. The motion along the normal has no contact row;
  the non-penetration rows bound it.

## Objects and the interaction mesh

OmniRoto mode (`roto.omni`, [omniroto.md](omniroto.md)) adds the terms of this section to the problem; roto mode has
none of them. Its problem holds rigid objects (`ObjectProblem.objects`, `omni/objects.py`): each a convex hull with a
given pose at every frame. The solver does not move an object. A source that scales its motion to the robot scales its
objects, their trajectories and their timing by the same factor (`omni/body19.py`). Four terms act on them:

- Non-penetration (`obj_collide`): every robot collider keeps `obj_margin` from every object, as an L1 cost at
  `w_coll` on the pairs, with the self-collision pairs. It is a cost with an exact penalty, not a constraint.
- Object contact, tangential (`w_obj_contact`): the ground contact rule in the frame of the object. A slot whose
  source lies within `obj_contact_zero` of an object at two frames in a row moves relative to the object, along the
  two tangents of its surface, as its source does; a body whose contact slots move less than `contact_speed` relative
  to the object holds it without sliding.
- Object contact, normal (`w_obj_gap`): such a slot keeps a target distance to the object, Huber as the contact rows.
  The target is its source distance; with `obj_snap` a hand or foot whose source comes within `obj_contact_full`
  touches the object. Each body weighs at most `w_obj_gap`. A body with fixed children, such as a hand with a tool
  frame, is still a hand. A body that holds an object (`SceneObject.holds`) touches it also where the source leaves a
  gap: its source distances drop until the nearest slot touches, in full up to HOLD_FULL (0.15 m) and not at all from
  HOLD_ZERO (0.25 m) on, where the label is wrong. If a body holds more objects, it touches the nearest one.
- Interaction mesh (`w_mesh`, `omni/mesh.py`): at every frame a Delaunay tetrahedralization over `mesh_slots`
  source slots, `mesh_obj_samples` points of every object and a lattice of floor points (`mesh_ground`). With L the
  matrix I - D^-1 A of its edges, the cost is 0.5 `w_mesh` |L (p - p_src)|^2 over the vertices: the object and floor
  vertices are the same on both sides, so only the slot columns of L act. This is the Laplacian deformation energy
  of OmniRetarget (arXiv 2509.26633), here one term of the whole-clip problem, linear in the slot positions.
  `point_fade` lowers the absolute point weight of the slots near an object.

The object contact rows are stiff, so they take smooth targets: the object poses and the source distances pass a
Gaussian filter over time (`obj_smooth`, 1.5 frames at 30 fps), and the rows of a slot lose weight where the point of
the object under it jumps (`obj_jerk`). The non-penetration rows keep the given poses.

Ground gap rows (`w_ground_gap`) hold a body in ground contact at the mean height of its source
slots over the ground, one row per body and frame. With the object rows on, they keep a stance foot down when the
hands are pulled to a low object.

`stance="hard"` weighs the planted ground rows at `w_stance` in place of `w_contact`: an exact penalty on the planted
slots, not an equality constraint.

## Solver

Each SQP step is one optimal-control QP (`ocp.py`) with one stage per frame. The state of stage k is
[dq_k; dq_k - dq_{k-1}] and its input is dq_{k+1} - dq_k, so the velocity limits are input bounds. A primal-dual
interior-point method (Mehrotra's predictor-corrector, `cpp/qp.hpp`) solves the QP in the steps dq_k themselves from a
cold start: their Hessian is block-pentadiagonal in the frames, and its Cholesky factor runs from both ends of the
clip to the middle, on two threads. A box trust region bounds the step, and a line search on the merit accepts it. The root of each
frame of a trial pose moves by a short translation that clears the ground ([Ground](#ground)). So every iterate holds
every hard constraint, and any stop returns a feasible trajectory. A full step that fails on the curvature of its
collision rows gets one second-order correction.

Each stage of the QP also holds the step damping 0.5 λ |dq_k|^2, λ = 1e-3 (`W_DAMP` in `solver.py`), and so does the
one-frame QP of the warm start. The damping keeps every stage Hessian positive definite, also on a dof that no cost
term pins down. It is zero at a zero step, so the SQP stops at stationary points of the cost. The merit of the line
search is the cost. λ is far under the smallest tracking curvature of a stage (about 0.7 on the A3 and the G1), so
it changes the step of a tracked dof by at most 0.15 %, and far over 1e-8, at which the QP tolerance sets the
step of a dof that no cost term pins down.

The QP models the second difference of every dof as linear in the steps of three frames, with Jacobians I, -2I and
I. This is exact on the hinges and the root translation. On the root rotation the velocity is the log map of the
rotation between two frames, and the model is exact only at zero velocity. So each stage gradient, and that of a
warm-start frame, holds the exact gradient of the smoothness on the three root rotation dofs (the Jacobians of that
log map, MuJoCo's `mjd_subQuat`). The Hessian keeps the identity blocks: they are positive semidefinite, and the
damping makes every stage Hessian positive definite.

The SQP stops with `reason`:

- `stationary`: the QP bounds the decrease it predicts at the largest trust region under `FTOL` (1e-4) of the merit,
  and the last tried step lowered the merit by at most that fraction or was rejected;
- `trust_region_collapsed`: a rejected step halves the trust region below its minimum, 1e-3;
- `max_iter`: the iteration budget.

## Warm start

The warm start (`warm.py`) solves the same problem frame by frame in three passes: in time order, in reverse, and in
time order with every two-branch chain locked to the branch of the bind pose. A frame holds every term of the
trajectory problem that involves it and its fixed neighbours on the side the pass comes from. Its solve in a pass
also holds a proximal joint-velocity term that keeps each arm on its joint-space branch; that term is no part of the
trajectory problem. The solve takes a start in the ground (exact L1 merit), every iterate holds the joint and tendon
ranges and the velocity bounds, and each step QP holds the ground rows of an SQP step; a trial that crosses a pair
without a row adds the row, as in the SQP ([Ground](#ground)). The pick merit of a pose or a trajectory is the
objective of the trajectory problem ([Cost](#cost)) plus 1e6 times the violation of the ground, joint and tendon
ranges of every frame with a violation over 1e-6, an exact penalty. A frame starts from the pose of its neighbour,
or from the constant-velocity prediction of the two neighbours, its root shifted clear of the ground, when its pick
merit is lower. The first frame of a pass (frame 0, or the last frame in reverse) starts from the bind pose, fitted
rigidly to its targets and shifted clear of the ground, and is solved twice: with the collision term added after a
first solve without it, and with it from the start. When the better result has hinges within 1e-3 rad of a range
limit, both solves run again from it with those hinges at mid-range. The result of least pick merit is kept.

A chain is three consecutive hinges of the kinematic tree, with unit axes u1, u2, u3 at q = 0 and angles q1, q2, q3.
Two angle triples give its last body the same orientation. They meet where the first axis is parallel to the third:
there the chain loses a degree of freedom. The first hinge turns about u1, so the component of the third axis along the
first depends on q2 alone. By Rodrigues' formula it is

```
u1 . Rot(u2, q2) u3 = E + A cos q2 + B sin q2,   E = (u1 . u2)(u2 . u3),  A = u1 . u3 - E,  B = u1 . (u2 x u3)
```

with the extremes E + hypot(A, B) at q2 = atan2(B, A) and E - hypot(A, B) at q2 = atan2(-B, -A). An extreme that
brings the two axes within 1e-3 rad of parallel (+1) or antiparallel (-1) is a singular angle of q2, and it repeats
every 2 pi. A chain whose neighbouring axes are orthogonal (E = 0, hypot(A, B) = 1) has both, pi apart. Between two
singular angles the chain stays on one branch.

A chain is two-branch when the range of its middle hinge holds a singular angle. Its locked interval reaches from the
bind-pose angle of the middle hinge to the nearest singular angle in the range on each side, or to the range end. A
chain whose bind pose is within 1e-3 rad of a singular angle has none. The third pass holds every middle hinge to its
locked interval; the bound is part of that pass only. It takes the frames of the pass in time order before the first
frame at which that pass leaves a locked interval, and solves from that frame on. A pass in time order that leaves no
locked interval stands for the third pass too. The three passes run at once on their own threads: the third starts
as soon as the pass in time order has solved the frame at which it leaves (`Engine.sequential`), or at once when that
is the first frame.

A pass keeps the branch of its first frame to the far end of the clip, where that branch can end at a joint limit.
The warm start takes each frame from one pass: of the trajectories made this way, the one of least pick merit. The
merit sums terms of one, two (contact rows) and three (second differences) consecutive frames, so dynamic programming
over the passes of two consecutive frames finds it. At a switch the weights of the passes move toward the picked pass
as fast as every hinge velocity bound allows, so the warm start holds the joint and tendon ranges and the velocity
bounds. A blend of two poses clear of the ground can reach into it: every frame whose ground violation exceeds 1e-6 m
is solved again, in time order, with its neighbours fixed, so a limb in the ground bends out of it. The root of a
frame that this solve leaves in the ground shifts clear ([Ground](#ground)) before the SQP.

## Settings

`roto.SqpConfig` holds the weights, margins and iteration budget. Its defaults serve every robot:

| setting | default | setting | default |
|---|---|---|---|
| `w_point` | 1.0 | `contact_full`, `contact_zero` | 0.01 m, 0.03 m |
| `w_normal` | 0.5 | `contact_speed` | 0.02 m/s |
| `w_acc`, `w_root_acc`, `w_root_rot` | 10, 3e3, 3e2 | `w_contact`, `contact_delta` | 100, 0.003 m |
| `ground_margin` | 0.001 m | `coll_margin` | 0.01 m |
| `max_iter` | 30 | `w_coll` | 1e4 |

The [API reference](api.rst) defines each setting; solver internals are module constants of `retarget/` (`config.py`,
`solver.py`, `warm.py`, `contacts.py`) and `ocp.py`.

## Sources

- Time, one rule for every source (`timing.py`): a robot at the scale s (info `scale`, its length over the human's)
  plays the clip with its durations times sqrt(s), dynamic similarity at a constant Froude number. Speeds scale by
  sqrt(s), joint angular speeds by 1 / sqrt(s), and accelerations stay, so the robot falls at g in flight. Output
  frame k at the output rate f is the source at time k / (f sqrt(s)), its rotations by slerp and its positions
  linearly: a clip of duration D gives floor(D f sqrt(s)) + 1 frames. f is 30 fps unless set (`--fps` of the
  commands, `out_fps` of `timing.source_frames` and the readers). Everything the reader derives, the floor estimate
  included, comes from the source at these times.
- SOMA BVH (`soma.py`): s is `smpl_scale`, the robot height over the height of the SOMA T-pose. The BVH local
  rotations and the Hips translation at the source time of each output frame pose the SOMA rig. Linear blend skinning
  gives the slot points on the skinned mesh. A slot normal is the robot T-pose normal turned with the rotation of its
  face from the SOMA T-pose, the transport of UMR. The reader estimates the floor of the human from the resting slots
  of the two foot bodies (`soma.estimate_floor`, info `source_floor`) and shifts the source by it times s to put it at
  z = 0. The estimate is clamped to +-50 mm. A clip whose feet give no estimate (both lifted, or fewer than 10 stance
  frames) takes the BONES-SEED offset, -17 mm.
- PARC (`parc.py`): the slots of `parc_targets.npz` ride on the 15 rigid bodies of PARC's character, and their normals
  turn with those bodies. s is the robot height over the character height. The terrain is the ground of the clip: one
  box per maximal rectangle of equal-height columns, reaching 1 m below the lowest column in the PARC world, s m after
  the scale.

## Robots

- Hands: each hand of `a3_ultra_t3d0` is one convex hull on its wrist_yaw link (`tools/build_hand_hull.py`). It
  holds the real hand, so a pose that keeps it clear keeps the real hand clear. Each hand of `unitree_g1` is one
  sphere (`tools/build_hand_sphere.py`), the hand collider of the G1 in an unpublished fork of mjlab that trains on
  the retargeted clips.

## Known limitations

- The collision rows hold at the frames: between two frames a fast thin link can pass through another body.
- A clip can stop at `max_iter` before the stationarity test holds. The QA flag `stop` marks such a clip.
- A BVH clip stands on the floor plane z = 0.
- An object is its convex hull: a hand cannot reach into a concave object (a bowl, a handle), and the object rows
  act on colliders and slots at the frames only. The source skin is a generic body without finger motion, so the
  source distance of a hand to a held object is good to a few cm; `obj_snap` and `SceneObject.holds` close it. With
  the object contact rows a clip more often stops at `max_iter`.
- No contact row acts along the ground normal ([Ground](#ground)): only the point tracking pulls a slot in contact
  down to the ground, so a stance foot can rest a few mm above it. On 1000 BONES-SEED clips on the A3, the QA
  `hover_mm_med` is positive on 895 of the 998 clips that measure it, median 3.7 mm.
- The root shift of a frame moves the whole robot. In the warm start it clears the frames that their solve leaves in
  the ground. A collider within the margin of two opposite block sides clears only by a lift over a block top.
- An inpainted PARC terrain follows the supports of the motion only. It has no pits: ground lies under a jump gap.
  A block edge that no foot or hand touches lies halfway between the supports of its two levels. `parc.load_motion`
  inpaints on every load, 2 to 8 s per clip.
- PARC's character has no fingers, no toes and no hand rotation, so the hand slots sit on its hand sphere of 40 mm
  radius and the foot slots on its foot box.
- The slots on a mesh edge or vertex take the mean normal of their faces.
- The robot slots come from a trained correspondence, so their layout depends on its training seed. Both robots ship
  seed 4 ([robots.md](robots.md#provenance)); the draws of seeds 0 to 4 differ in mean bone-direction error by up to
  0.5 deg on the A3 and 0.7 deg on the G1. The layout is not mirror-symmetric: a left link and its right link can hold
  different slot counts, and some links hold none. On the A3 the right wrist pitch link holds no slot (the left one
  3), the left ankle pitch link none (the right one 1), and the ankle roll links 12 (left) and 16 (right). On the G1
  the right elbow link holds no slot (the left one 4), and the ankle roll links 14 (left) and 17 (right).
- `slip_cms` takes the source stance from the heights of the toe and heel joints of the source above the ground.
- `datasets.soma.read_bvh` reads plain decimal numbers only: `nan`, `inf`, hexadecimal numbers and digit separators
  raise ValueError.
