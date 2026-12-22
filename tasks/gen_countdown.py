"""Family C: Countdown. Combine given numbers with + - * / to hit a target.

Difficulty = how many numbers x whether large numbers (25/50/75/100) are in the pool.
Each target is built from a random expression over ALL given numbers, so every task
is solvable. v2 (2026-12-05): the answer must use EVERY number exactly once. In v1
("at most once") accuracy was flat across levels (≈0.1–0.2 for both 0.6B and 8B),
because more numbers also meant more easy partial solutions, so the knob did nothing.
Countdown has many correct solutions per task, which lets us measure solution-mode collapse.
"""
from __future__ import annotations

import random
from fractions import Fraction

# level -> (how many numbers, use large numbers)
PARAMS = {
    1: (3, False), 2: (3, True), 3: (4, False), 4: (4, True),
    5: (5, False), 6: (5, True), 7: (6, False), 8: (6, True),
}
LARGE = (25, 50, 75, 100)
TARGET_RANGE = (10, 999)


def _pool(rng: random.Random, n: int, large: bool) -> list[int]:
    if large:
        n_large = rng.randint(1, min(2, n - 1))
        nums = rng.sample(LARGE, n_large) + [rng.randint(1, 10) for _ in range(n - n_large)]
    else:
        nums = [rng.randint(1, 10) for _ in range(n)]
    return nums


def _combine(rng: random.Random, a, b):
    """Pick a random op with a positive-integer result; None if none works."""
    (va, ea), (vb, eb) = a, b
    if va < vb:
        (va, ea), (vb, eb) = (vb, eb), (va, ea)
    ops = ["+", "*"]
    if va > vb:
        ops.append("-")
    if vb > 1 and va % vb == 0:
        ops.append("/")
    op = rng.choice(ops)
    val = {"+": va + vb, "-": va - vb, "*": va * vb, "/": va // vb}[op]
    return val, f"({ea} {op} {eb})"


def generate(level: int, rng: random.Random):
    n, large = PARAMS[level]
    for _ in range(1000):
        nums = _pool(rng, n, large)
        items = [(x, str(x)) for x in nums]
        while len(items) > 1:
            i, j = rng.sample(range(len(items)), 2)
            a, b = items[i], items[j]
            items = [it for k, it in enumerate(items) if k not in (i, j)]
            items.append(_combine(rng, a, b))
        target, expr = items[0]
        if TARGET_RANGE[0] <= target <= TARGET_RANGE[1] and target not in nums:
            break
    else:
        raise RuntimeError("could not build a countdown target")
    expr = expr[1:-1] if expr.startswith("(") and expr.endswith(")") else expr
    rng.shuffle(nums)
    body = (
        f"Using the numbers {nums}, make {target}.\n"
        "You may use + - * / and parentheses. You must use every number exactly once. "
        "Every intermediate result must be a positive integer.\n"
        "Give the final answer as a single expression, e.g. 'Answer: (3 + 5) * 7'."
    )
    assert Fraction(eval(expr)) == target  # reference is correct by construction
    return body, expr, {"numbers": nums, "target": target, "n": n, "large": large}
