"""The retargeting problem of a MuJoCo humanoid, its contact rules and its QA record."""
from .config import SqpConfig
from .problem import ROBOTS, Problem, Robot, Source, load_robot, problem_from_source

__all__ = ["ROBOTS", "Problem", "Robot", "Source", "SqpConfig", "load_robot", "problem_from_source"]
