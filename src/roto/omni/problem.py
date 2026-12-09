from dataclasses import dataclass

import numpy as np

from ..ground import FLOOR
from ..retarget import problem as core
from ..retarget.clip import Clip
from ..retarget.problem import Problem, Robot, Source


@dataclass
class ObjectProblem(Problem):
    objects: tuple = ()

    def __post_init__(self):
        super().__post_init__()
        self.objects = tuple(self.objects)
        T = len(self.targets)
        for o in self.objects:
            if len(o.pos) != T or len(o.quat) != T:
                raise ValueError(f"object {o.name} has {len(o.pos)} poses for {T} frames")


def problem_from_source(src: Source, robot: Robot, ground: np.ndarray = FLOOR, objects: tuple = ()) -> ObjectProblem:
    return ObjectProblem(**vars(core.problem_from_source(src, robot, ground)), objects=objects)


@dataclass(frozen=True)
class ObjectClip(Clip):
    objects: tuple = ()

    def problem(self, robot: Robot) -> ObjectProblem:
        return ObjectProblem(**vars(super().problem(robot)), objects=self.objects)
