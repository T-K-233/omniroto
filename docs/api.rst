API reference
=============

``import roto`` gives the names below, each the object of the same name in ``roto.retarget``; the first use of one
loads that package. Each reader of ``roto.datasets`` has ``load_clip(input, robot, ...)``, which returns a
``roto.Clip``.

Robots
------

.. autodata:: roto.ROBOTS
   :no-value:

.. autofunction:: roto.load_robot

.. autoclass:: roto.Robot

Sources, clips and problems
---------------------------

.. autoclass:: roto.Source

.. autoclass:: roto.Clip

.. autoclass:: roto.Problem

.. autofunction:: roto.build_problem

.. autofunction:: roto.problem_from_source

Solving
-------

.. autoclass:: roto.SqpConfig

.. autofunction:: roto.solve

.. autofunction:: roto.solve_clip

.. autoclass:: roto.Solver

Readers
-------

.. autofunction:: roto.datasets.soma.load_clip

.. autofunction:: roto.datasets.soma.prepare

.. autofunction:: roto.datasets.parc.load_clip
