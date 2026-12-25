"""Public benchmarks as task families: gsm8k, math (integer-answer subset of MATH).

Unlike the generated families these are finite and may be in the base model's pretraining data, so
they answer "does the finding hold on real problems", not "is it contamination-free".

Pools are built once by scripts/prepare_bench.py. Round k of the fresh stream is the k-th slice of the
shuffled TRAIN split (every problem used at most once), calib is its tail, eval comes from the TEST split.
"""
from __future__ import annotations

import json
import re
from functools import lru_cache
from pathlib import Path

BENCH_FAMILIES = ("gsm8k", "math")
BENCH_DIR = Path.home() / "datasets/rsi-measurement/bench"
N_CALIB = 200


@lru_cache(maxsize=None)
def pool(family: str, part: str) -> tuple[dict, ...]:
    with (BENCH_DIR / f"{family}_{part}.jsonl").open(encoding="utf-8") as f:
        return tuple(json.loads(l) for l in f)


def slice_bounds(split: str, n: int, n_train: int) -> tuple[str, int, int]:
    """(part, start, stop) of a split holding n problems."""
    if split == "eval":
        return "test", 0, n
    if split == "calib":
        if n > N_CALIB:
            raise ValueError(f"calib holds {N_CALIB} problems")
        return "train", n_train - N_CALIB, n_train - N_CALIB + n
    m = re.fullmatch(r"fresh-r(\d+)", split)
    if not m or int(m[1]) < 1:
        raise ValueError(f"split {split!r} is not available for benchmark families")
    k = int(m[1])
    if k * n > n_train - N_CALIB:
        raise ValueError(f"train split exhausted: round {k} x {n} problems > {n_train - N_CALIB}")
    return "train", (k - 1) * n, k * n


def bench_tasks(family: str, split: str, n: int):
    from .common import ANSWER_INSTRUCTION, Task

    part, a, b = slice_bounds(split, n, len(pool(family, "train")))
    rows = pool(family, part)[a:b]
    if len(rows) != n:
        raise ValueError(f"{family} {split}: only {len(rows)} of {n} problems")
    return [Task(family, r["level"], split, i, f"{r['problem']}\n\n{ANSWER_INSTRUCTION}", r["answer"])
            for i, r in enumerate(rows)]


_NUM = re.compile(r"-?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?")
_NON_INT = re.compile(r"\\[dt]?frac|\\sqrt|\\pi|\^(?!\{?\\circ)|\d\s*/\s*\d|\d\s*[a-zA-Z]*\s*[+*]|_")


def boxed(text: str) -> str | None:
    """Content of the last \\boxed{...}, with balanced braces."""
    i = text.rfind("\\boxed{")
    if i < 0:
        return None
    start, depth = i + 7, 1
    for j in range(start, len(text)):
        depth += {"{": 1, "}": -1}.get(text[j], 0)
        if depth == 0:
            return text[start:j]
    return None


def bench_answer(ext: str) -> tuple[str, int | None]:
    """(canonical key, integer value or None). A number counts only if it is the whole answer up to
    units; fractions, expressions and lists are kept as strings and never match an integer."""
    s = ext.replace("\\!", "").replace("\\,", "").replace("\\$", "").replace("$", "").replace("−", "-")
    s = re.sub(r"\\(?:text|mathrm|textbf|mathbf)\{([^{}]*)\}", r" \1", s).replace("{,}", ",").replace("**", "")
    s = re.sub(r"\b(cm|mm|km|m|ft|in|inches|feet|meters|units?)\s*\^\s*\{?[23]\}?", r"\1", s)  # squared / cubed units
    s = s.split("=")[-1].strip().rstrip(".").strip()
    nums = _NUM.findall(s)
    if len(nums) == 1 and not _NON_INT.search(s):
        whole, _, dec = nums[0].replace(",", "").partition(".")
        dec = dec.rstrip("0")
        if len(whole) <= 100:  # a runaway digit string is not an answer; keep it as text
            return (f"{whole}.{dec}", None) if dec else (str(int(whole)), int(whole))
    return "".join(s.split()).lower(), None
