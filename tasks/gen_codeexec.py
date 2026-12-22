"""Family B: predict the final value of a variable after running a small Python program.

Difficulty = loop iterations x statements per iteration x conditional nesting depth.
All arithmetic is mod 100 on non-negative values, so the answer is always in [0, 99]
and the difficulty comes from state tracking, not from big-number arithmetic.
"""
from __future__ import annotations

import random

# level -> (n_vars, loop iterations, statements per block, max if-nesting)
# v2 (2026-12-05): v1 jumped from p≈1 (L3) to p≈0.5 with 47% truncation (L4) on Qwen3-8B,
# and L6+ was mostly truncated at 1024 tokens. v2 spread the old L2–L5 range over 8 levels.
# v3 (2026-12-05): v2 had no level with p in [0.2, 0.6] for 8B (L7 = 0.85, L8 = 0.25).
# Dropped two redundant levels (v2 L2, v2 L6) and inserted two between v2 L7 and v2 L8.
PARAMS = {
    1: (2, 3, 2, 0),   # = v2 L1
    2: (3, 4, 2, 1),   # = v2 L3
    3: (3, 4, 3, 1),   # = v2 L4
    4: (3, 5, 3, 1),   # = v2 L5
    5: (3, 6, 3, 2),   # = v2 L7
    6: (3, 7, 3, 2),   # new
    7: (4, 6, 3, 2),   # new
    8: (4, 6, 4, 2),   # = v2 L8
}
VARS = "abcd"
MOD = 100


def _stmt(rng: random.Random, names: str) -> str:
    v, w = rng.choice(names), rng.choice(names)
    k = rng.randint(2, 5)
    form = rng.randrange(4)
    if form == 0:
        return f"{v} = ({v} + {w}) % {MOD}"
    if form == 1:
        return f"{v} = ({v} + i * {k}) % {MOD}"
    if form == 2:
        return f"{v} = ({v} * {k} + {w}) % {MOD}"
    return f"{v} = ({w} + {k}) % {MOD}"


def _cond(rng: random.Random, names: str) -> str:
    v = rng.choice(names)
    m = rng.choice((2, 3))
    return f"if ({v} + i) % {m} == 0:"


def _block(rng: random.Random, names: str, n_stmts: int, depth: int, indent: str) -> list[str]:
    lines = []
    for _ in range(n_stmts):
        if depth > 0 and rng.random() < 0.5:
            lines.append(indent + _cond(rng, names))
            lines += _block(rng, names, max(1, n_stmts - 1), depth - 1, indent + "    ")
        else:
            lines.append(indent + _stmt(rng, names))
    return lines


def run_program(code: str) -> dict:
    ns: dict = {}
    exec(code, {"__builtins__": {"range": range}}, ns)  # code is generated here, never user input
    return ns


def generate(level: int, rng: random.Random):
    n_vars, iters, n_stmts, nest = PARAMS[level]
    names = VARS[:n_vars]
    lines = [f"{v} = {rng.randint(0, 9)}" for v in names]
    lines.append(f"for i in range({iters}):")
    lines += _block(rng, names, n_stmts, nest, "    ")
    code = "\n".join(lines)
    # Ask about the variable written by the most statements, so the answer depends on
    # most of the program (asking a fixed variable often made the task trivial).
    writes = {v: sum(1 for ln in lines[n_vars + 1:] if ln.strip().startswith(f"{v} = ")) for v in names}
    target = max(names, key=lambda v: (writes[v], -names.index(v)))
    answer = run_program(code)[target]
    body = (
        "Consider the following Python program.\n\n"
        f"```python\n{code}\n```\n\n"
        f"What is the value of `{target}` after the program finishes?"
    )
    return body, str(answer), {"code": code, "target": target, "iters": iters, "n_stmts": n_stmts, "nest": nest}
