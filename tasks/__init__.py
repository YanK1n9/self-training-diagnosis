"""Procedurally generated, contamination-free task families for RRN.

Families (see design doc §3.2):
  arith     - multi-step arithmetic, difficulty = digits x steps
  codeexec  - predict the output of a small Python program, difficulty = loop length x nesting
  countdown - reach a target with given numbers and + - * /, difficulty = #numbers x magnitude

Every task is a pure function of (family, level, split, index), so the eval set,
the fixed training pool and each round's fresh stream are reproducible and disjoint.
"""
from .common import Task, FAMILIES, LEVELS, make_task, make_tasks
from .verify import verify

__all__ = ["Task", "FAMILIES", "LEVELS", "make_task", "make_tasks", "verify"]
