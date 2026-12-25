"""Exact verifiers. verify(task, completion) -> {"correct", "extracted", "parsed", "reason"}."""
from __future__ import annotations

import ast
from collections import Counter
from fractions import Fraction
from typing import Any

from .bench import BENCH_FAMILIES, bench_answer, boxed
from .common import Task, extract_answer, parse_int


def _verify_int(task: Task, completion: str) -> dict[str, Any]:
    ext = extract_answer(completion)
    val = parse_int(ext)
    if ext is None:
        return dict(correct=False, extracted=None, parsed=None, reason="no_answer")
    if val is None:
        return dict(correct=False, extracted=ext, parsed=None, reason="unparseable")
    ok = val == int(task.answer)
    return dict(correct=ok, extracted=ext, parsed=val, reason="ok" if ok else "wrong")


def _verify_bench(task: Task, completion: str) -> dict[str, Any]:
    ext = extract_answer(completion)
    box = boxed(completion or "")
    if box is not None and (ext is None or "boxed" in ext or "\\[" in ext or "$$" in ext):
        ext = box  # many maths answers put only the box on the last line
    if ext is None:
        return dict(correct=False, extracted=None, parsed=None, reason="no_answer")
    key, val = bench_answer(ext)
    if not key:
        return dict(correct=False, extracted=ext, parsed=None, reason="unparseable")
    ok = val is not None and val == int(task.answer)
    return dict(correct=ok, extracted=ext, parsed=key, reason="ok" if ok else "wrong")


class _Invalid(Exception):
    pass


_OPS = {ast.Add: lambda a, b: a + b, ast.Sub: lambda a, b: a - b,
        ast.Mult: lambda a, b: a * b, ast.Div: lambda a, b: a / b}


def _eval_countdown(node, used: list[int]) -> Fraction:
    """Evaluate with exact fractions; every intermediate must be a positive integer."""
    if isinstance(node, ast.Expression):
        return _eval_countdown(node.body, used)
    if isinstance(node, ast.Constant) and type(node.value) is int:
        used.append(node.value)
        return Fraction(node.value)
    if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
        a = _eval_countdown(node.left, used)
        b = _eval_countdown(node.right, used)
        if isinstance(node.op, ast.Div) and b == 0:
            raise _Invalid("div_by_zero")
        v = _OPS[type(node.op)](a, b)
        if v.denominator != 1 or v <= 0:
            raise _Invalid("non_positive_integer_intermediate")
        return v
    raise _Invalid(f"disallowed_{type(node).__name__}")


def normalize_countdown_expr(ext: str, target: int) -> str:
    s = ext.replace("×", "*").replace("÷", "/").replace("x", "*").replace("−", "-")
    s = s.replace("\\times", "*").replace("\\div", "/").replace("\\cdot", "*")
    if "=" in s:  # accept "expr = target" and "target = expr"
        parts = [p.strip() for p in s.split("=") if p.strip()]
        non_target = [p for p in parts if p != str(target)]
        s = non_target[0] if non_target else parts[0]
    return s.strip()


def _verify_countdown(task: Task, completion: str) -> dict[str, Any]:
    ext = extract_answer(completion)
    if ext is None:
        return dict(correct=False, extracted=None, parsed=None, reason="no_answer")
    target = task.meta["target"]
    expr = normalize_countdown_expr(ext, target)
    try:
        tree = ast.parse(expr, mode="eval")
        used: list[int] = []
        val = _eval_countdown(tree, used)
    except (SyntaxError, _Invalid, ValueError, RecursionError) as e:
        reason = str(e) if isinstance(e, _Invalid) else "unparseable"
        return dict(correct=False, extracted=ext, parsed=expr, reason=reason)
    if Counter(used) - Counter(task.meta["numbers"]):
        return dict(correct=False, extracted=ext, parsed=expr, reason="number_not_available")
    if Counter(used) != Counter(task.meta["numbers"]):
        return dict(correct=False, extracted=ext, parsed=expr, reason="not_all_numbers_used")
    ok = val == target
    return dict(correct=ok, extracted=ext, parsed=expr, reason="ok" if ok else "wrong")


def verify(task: Task, completion: str) -> dict[str, Any]:
    if task.family in ("arith", "codeexec"):
        return _verify_int(task, completion)
    if task.family in BENCH_FAMILIES:
        return _verify_bench(task, completion)
    if task.family == "countdown":
        return _verify_countdown(task, completion)
    raise ValueError(task.family)


def solution_key(task: Task, completion: str) -> str | None:
    """Canonical answer for majority voting / mode counting.

    arith/codeexec: the parsed integer. countdown: the normalized expression of a
    *correct* solution (distinct correct solutions = distinct modes); wrong answers
    are keyed by their parsed value so that votes on the same wrong number agree.
    """
    r = verify(task, completion)
    if r["parsed"] is None:
        return None
    if task.family == "countdown":
        return ("ok:" if r["correct"] else "bad:") + "".join(str(r["parsed"]).split())
    return str(r["parsed"])
