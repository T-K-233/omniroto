API reference
=============

``import roto`` gives the names below, each the object of the same name in ``roto.retarget``; the first use of one
loads that package. Each reader of ``roto.datasets`` has ``load_clip(input, robot, ...)``, which returns a
``roto.Clip``. ``roto.omni`` holds OmniRoto mode, the clips with scene objects (`OmniRoto mode`_); ``roto`` and
``roto.retarget`` never import it.

Robots
------

.. autodata:: roto.ROBOTS
   :no-value:

.. autofunction:: roto.load_robot

   The Robot of a name in ``ROBOTS`` or of an asset directory (``robot_dir``).

   The default is ``a3_ultra_t3d0``, the A3 Ultra T3.0 with closed fists. A value that is neither a name nor a
   directory raises ValueError, which lists the names. So does a name whose directory is missing, an install outside
   the source checkout.

.. autoclass:: roto.Robot

   Assets of one robot directory (``load_robot``).

   ``asset_dir``
      Directory of the MJCF, retarget_slots.npz and soma_targets.npz.
   ``model_path``
      MJCF file: ``model_file`` of retarget_slots.npz inside ``asset_dir``.
   ``slots``
      Fields of retarget_slots.npz.
   ``soma``
      Fields of soma_targets.npz: the slot faces of the SOMA mesh and their weights, the robot T-pose normals
      and the robot height (``roto.datasets.soma.bound_rig`` adds the SOMA rig).
   ``bind_qpos``
      (nq,) bind pose of retarget_slots.npz on the model's qpos0.
   ``rest_qpos``
      (R, nq) poses the robot is built in: qpos0 and the bind pose.
   ``parc``
      Fields of parc_targets.npz, the robot's slots bound to PARC's character (tools/bind_robot.py), or None.

Sources, clips and problems
---------------------------

.. autoclass:: roto.Source

   Source side of one clip, as every dataset reader returns it. K slots, T frames.

   ``fps``
      Frame rate.
   ``targets``
      (T, K, 3) slot points, retarget frame, m.
   ``normal_targets``
      (T, K, 3) unit slot normals.
   ``toe``
      (T, 2, 3) left and right toe joint (SOMA ToeBase), retarget frame, m; (T, 0, 3) when the source has none.
   ``heel``
      (T, 2, 3) left and right ankle joint (SOMA Foot), retarget frame, m; (T, 0, 3) when the source has none.

.. autoclass:: roto.Clip

   One dataset clip on one robot, as the reader's ``load_clip`` returns it.

   ``source``
      Source side of the clip.
   ``name``
      Default output stem: the input file name without its suffix.
   ``info``
      Reader fields added to the output info.
   ``ground``
      ``Problem.ground``: the boxes of the static ground, the floor plane by default (a PARC clip: its
      terrain).
   ``files``
      Input files whose md5 the output ``versions`` record by their key, after the three robot asset files
      (the SOMA rig: key ``soma_rig``).
   ``arrays``
      Reader npz fields as a function of the solver info, or None.
   ``slots``
      Robot slot fields of the source's own binding (a PARC clip: ``Robot.parc``); they replace those of
      retarget_slots.npz in the problem and the QA. None for the SOMA binding of retarget_slots.npz.

.. autoclass:: roto.Problem

   One clip on one robot: everything the solver reads. K slots, T frames, N floor samples; metres, world frame z
   up.

   ``model_path``
      MJCF of the robot. Its free root joint gives qpos[0:3], the position, and qpos[3:7], the
      quaternion w, x, y, z.
   ``fps``
      Frame rate of the targets and of the solution.
   ``body_names``
      (K,) robot body of each slot.
   ``local_pos``
      (K, 3) slot point in its body frame.
   ``local_normals``
      (K, 3) unit slot normal in its body frame.
   ``point_costs``
      (K,) point tracking weight of each slot; 0: not tracked.
   ``normal_costs``
      (K,) a slot with normal_costs > 0 tracks its normal, at the weight ``SqpConfig.w_normal``.
   ``targets``
      (T, K, 3) source position of every slot, in the frame of the ground.
   ``normal_targets``
      (T, K, 3) source unit normal of every slot.
   ``bind_qpos``
      (nq,) pose whose slots match the source rest shape (``warm.aligned_bind_pose``).
   ``floor_body_names``
      (N,) robot body of each floor sample (hard ground rows).
   ``floor_local_pos``
      (N, 3) floor sample in its body frame.
   ``floor_hull_tol``
      m, a body's visual surface lies at most this outside the hull of its floor samples.
   ``rest_qpos``
      (R, nq) poses the robot is built in (``Robot.rest_qpos``).
   ``ground``
      (P, 6) boxes of the static ground (``roto.ground``): ``roto.ground.FLOOR``, the floor plane z = 0, or
      the boxes of a terrain.

.. autofunction:: roto.build_problem

   The Problem of ``clip`` on ``robot`` (``clip.problem``, with the slots of ``clip_robot``).

.. autofunction:: roto.problem_from_source

   The Problem of the source ``src`` on ``robot`` on the ground ``ground`` (``Problem.ground``).

Solving
-------

.. autoclass:: roto.SqpConfig

   Weights, margins and iteration budget of the retargeting problem; one setting serves every robot. The per-frame
   settings w_acc, w_root_acc, w_root_rot, w_contact and contact_delta hold at RATE_FPS, scaled to the clip rate.

   ``w_point``
      Tracking. Multiplies the slot ``point_costs``.
   ``w_normal``
      Tracking. Flat weight on the normal of every slot with ``normal_costs`` > 0.
   ``w_acc``
      Smoothness of every hinge: second difference per frame, rad^-2 frame^2.
   ``w_root_acc``
      Smoothness of the root translation, m^-2 frame^2.
   ``w_root_rot``
      Smoothness of the root rotation (local angular increment), rad^-2 frame^2.
   ``ground_margin``
      Hard rows, m. The floor samples (ground_margin >= their ``floor_hull_tol``) and, against a finite
      ground box, the colliders keep a distance >= ground_margin to the ground, so the visual surface stays out
      of the ground.
   ``contact_full``
      Contact rule (contacts.py), m. Source distance to the ground at and below which the fade is 1.
   ``contact_zero``
      Contact rule, m. Source distance to the ground from which the fade is 0 (no contact row).
   ``contact_speed``
      Contact rule, m/s. A body whose contact slots have a fade-weighted mean speed (the mean of
      the slot speeds) of at most this gets zero displacement targets.
   ``w_contact``
      Contact rule. Huber slope per metre of residual.
   ``contact_delta``
      Contact rule, m per frame. Huber quadratic half-width.
   ``coll_margin``
      Collision, m, >= ground_margin. Clearance of every self-collision pair (less where the robot is
      built closer, ``collision.rest_clearance``) and cutoff of the line-search distance queries.
   ``w_coll``
      Collision. L1 weight per metre of clearance violation, on the self pairs (``collision.tree_pairs``).
   ``max_iter``
      Iteration budget of the SQP.
.. autofunction:: roto.solve

   Whole-trajectory SQP of one problem -> (q (T, nq) float64, info dict).

.. autofunction:: roto.solve_clip

   Solve ``clip`` on ``robot`` with ``solver`` (default ``roto.solve``) and write the npz ``out`` atomically -> the
   summary record of the clip.

   The npz holds qpos, fps, stem, joint_names, info and the fields of ``clip.arrays(info)``. ``info`` is the solver
   info plus the QA record ``qa`` (``qa.clip_qa``), the ``versions`` of the code, asset and input files, and
   ``clip.info``. ``stem`` defaults to ``clip.name``; ``t0`` is the clip start time (``time.perf_counter``; default:
   the call time). A missing input file raises before the solve.

.. autoclass:: roto.Solver

   The SQP of one ``Problem``: model, slots, targets, contact rows, floor samples, collision pairs. A subclass adds
   terms through four hooks, each empty here: ``scene_model`` (the solver model, with the bodies and geoms of the
   scene), ``scene_rows`` (rows after the ground contact rows), ``scene_pairs`` (collision pairs of the robot with
   the scene) and ``scene_settings`` (engine settings of those terms).

Readers
-------

.. autofunction:: roto.datasets.soma.load_clip

   The Clip of a SOMA BVH clip on ``robot`` with the SOMA rig ``rig`` (``bound_rig``): the source with its floor
   (``estimate_floor`` on the human, the targets over smpl_scale, from the slots of the robot's foot bodies) at z = 0,
   on the floor plane, the file stem as name, the info fields ``bvh``, ``scale`` (smpl_scale) and ``source_floor``
   (the floor estimate, on the human) and the rig file in ``files``.

.. autofunction:: roto.datasets.soma.prepare

   Write the SOMA rig at the uniform shape of BONES-SEED (``build_rig`` on SHAPE_FILE of the BONES-SEED download
   ``bones_seed``) to the path ``rig``, atomically (``write_npz``) -> ``rig``. ``soma_x``: the SOMA-X assets; None
   downloads those of the installed py-soma-x (``soma.assets.get_assets_dir``).

.. autofunction:: roto.datasets.parc.load_clip

   The Clip of a PARC clip file (``parc_clip``) on ``robot``: the terrain as its ground, the file stem as name,
   the slot fields of the PARC binding and parc_targets.npz as an input file. The npz fields of ``arrays`` hold the
   terrain in the retarget frame, which is the output frame because a clip on its own ground has no floor shift.

OmniRoto mode
-------------

``from roto import omni``: roto's problem plus scene objects, the object contact rule, the interaction mesh and the
ground gap rows (:doc:`formulation`, :doc:`omniroto`). Its solver is
a subclass of ``roto.Solver`` on the same engine.

.. autoclass:: roto.omni.OmniConfig

   ``roto.SqpConfig`` plus the settings below. The defaults are OmniRoto (``roto-omni run --variant combined``).
   A ``stance`` other than "soft" or "hard", or ``obj_margin`` above ``coll_margin``, raises ValueError.

   ``stance``
      "soft": every ground contact row at ``w_contact``. "hard": the rows of a planted body (zero
      displacement targets) at ``w_stance``, an exact penalty that holds them as the collision term holds a pair.
   ``w_stance``
      Contact rule. Huber slope per metre of the planted rows under ``stance`` "hard".
   ``obj_collide``
      Objects. Every robot collider keeps ``obj_margin`` to every scene object (L1, ``w_coll``).
   ``obj_margin``
      Objects, m. Clearance of a robot collider to an object.
   ``w_obj_contact``
      Object contact rule (objects.py). Huber slope per metre of the tangential rows in the frame of
      the object; 0: no rows.
   ``w_obj_gap``
      Object contact rule. Huber slope per metre of the gap rows (the distance of a slot to an object,
      along the contact normal); 0: no rows.
   ``obj_smooth``
      Object contact rule, frames at 30 fps. The rows take their targets from the object poses and the
      source distances after a Gaussian filter of this standard deviation over time (``objects.smoothed``): the
      noise of a tracked object pose does not reach the arms. The non-penetration rows keep the given poses.
      0: no filter.
   ``obj_jerk``
      Object contact rule, m/s^3. The rows of a slot weigh 1 / (1 + (j / obj_jerk)^2), j the jerk of the
      point of the object under the slot (``objects.steadiness``): a row does not pull the robot along a jump of
      a tracked object pose. 0: the rows keep their weight.
   ``w_ground_gap``
      Huber slope per metre of the ground gap rows: the slots of a body in ground contact (the fade of
      the contact rule) keep the mean height of their source slots over the ground, one row per body and frame.
      0: no rows, the rule of roto 0.1.0, which has no contact row along the ground normal.
   ``obj_snap``
      Object contact rule. The gap rows bring a body that the source holds within ``obj_contact_full`` of
      an object onto it (``objects.gap_rows``); False: they keep the source distance.
   ``obj_contact_full``
      Object contact rule, m. Source distance to an object at and below which the fade is 1.
   ``obj_contact_zero``
      Object contact rule, m. Source distance to an object from which the fade is 0.
   ``w_mesh``
      Interaction mesh (mesh.py). Weight of the Laplacian deformation energy; 0: no mesh.
   ``mesh_slots``
      Interaction mesh. Robot slots among its vertices (farthest-point sample); 0: every slot.
   ``mesh_obj_samples``
      Interaction mesh. Surface samples of each object among its vertices.
   ``mesh_ground``
      Interaction mesh. Floor lattice points under the source among its vertices.
   ``point_fade``
      Tracking. Share of the point weight that a slot loses at an object (1 at ``obj_contact_zero``
      from it, 0 from MESH_FAR on): the interaction mesh takes over what the absolute target gives up.

.. autoclass:: roto.omni.SceneObject

   A rigid object: the convex hull of ``points`` (object frame, m) with its pose at every frame, ``pos`` (T, 3) and
   ``quat`` (T, 4, w x y z). ``holds`` names the robot bodies that hold it: body id to a (T,) weight, 0 to 1.

.. autoclass:: roto.omni.ObjectProblem

   A ``roto.Problem`` with ``objects``, a tuple of ``SceneObject`` with a pose at every frame of the targets.

.. autoclass:: roto.omni.ObjectClip

   A ``roto.Clip`` with ``objects``; its ``problem`` is an ``ObjectProblem``.

.. autofunction:: roto.omni.problem_from_source

   ``roto.problem_from_source`` with the scene objects ``objects``.

.. autofunction:: roto.omni.solve

   ``roto.solve`` with the OmniRoto terms -> (q, info); ``cfg`` defaults to ``OmniConfig()``. The info adds
   ``n_objects`` and ``n_gap_rows``.

.. autofunction:: roto.omni.solve_clip

   ``roto.solve_clip`` with ``roto.omni.solve``.

.. autoclass:: roto.omni.OmniSolver

   ``roto.Solver`` with the hooks of the OmniRoto terms. It also solves a ``roto.Problem`` (no objects).

.. autofunction:: roto.omni.body19.load_clip

   The ObjectClip of a 19-body clip npz on ``robot`` (:doc:`omniroto`): the window ``start`` to ``end`` s, the
   human and its objects scaled to the robot and timed by roto's time rule, the objects of the types in
   ``meshes`` (type -> OBJ file), only those of ``kinds`` when given.
