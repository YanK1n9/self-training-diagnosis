"""Family A: multi-step arithmetic. Difficulty = operand digits x number of steps."""
from __future__ import annotations

import random

# level -> (digits of +/- operands, number of operations, digits of multipliers)
# v2 (2026-12-05): v1 levels were saturated for Qwen3-8B (p≈1 at every level), so the
# range was shifted up; v1 L8 (5 digits, 6 steps) ≈ v2 L3.
PARAMS = {1: (3, 4, 1), 2: (4, 5, 1), 3: (5, 6, 1), 4: (5, 6, 2),
          5: (6, 7, 2), 6: (7, 8, 2), 7: (8, 9, 2), 8: (8, 10, 3)}


def _num(rng: random.Random, digits: int) -> int:
    return rng.randint(10 ** (digits - 1), 10**digits - 1)


def generate(level: int, rng: random.Random):
    digits, steps, mul_digits = PARAMS[level]
    value = _num(rng, digits)
    lines = [f"Start with {value}."]
    ops = []
    for _ in range(steps):
        op = rng.choice(("add", "sub", "mul"))
        if op == "mul":
            k = rng.randint(2, 9) if mul_digits == 1 else _num(rng, mul_digits)
            value *= k
            lines.append(f"Multiply by {k}.")
        elif op == "add":
            k = _num(rng, digits)
            value += k
            lines.append(f"Add {k}.")
        else:
            k = _num(rng, digits)
            value -= k
            lines.append(f"Subtract {k}.")
        ops.append(op)
    body = "Follow the instructions in order.\n" + "\n".join(lines) + "\nWhat is the final number?"
    return body, str(value), {"digits": digits, "steps": steps, "mul_digits": mul_digits, "ops": ops}
