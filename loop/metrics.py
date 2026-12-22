"""Per-problem scoring and per-round summaries. Pure functions, no GPU needed."""
from __future__ import annotations

import math
from collections import defaultdict
from typing import Any

from tasks import Task, verify
from tasks.verify import solution_key


def score_problem(task: Task, row: dict) -> dict[str, Any]:
    texts, fin = row["texts"], row["finish"]
    ver = [verify(task, t) for t in texts]
    keys = [solution_key(task, t) for t in texts]
    lps = [x for x in row.get("lp", []) if x is not None]
    return {
        "uid": task.uid, "family": task.family, "level": task.level,
        "n": len(texts),
        "correct": sum(v["correct"] for v in ver),
        "truncated": sum(f == "length" for f in fin),
        "no_answer": sum(v["reason"] == "no_answer" for v in ver),
        "tok_mean": round(sum(row["ntok"]) / len(texts), 1),
        "lp_mean": round(sum(lps) / len(lps), 4) if lps else None,  # mean per-token logprob of sampled tokens
        "n_distinct": len({k for k in keys if k is not None}),
        "n_distinct_correct": len({k for k, v in zip(keys, ver) if v["correct"] and k is not None}),
    }


def head_row(row: dict, n: int) -> dict:
    """First n samples of a sample row. x depends on n through the smoothing, so rounds evaluated
    with a larger n (key rounds) are compared with the others on their first n samples."""
    return {k: (v[:n] if isinstance(v, list) else v) for k, v in row.items()}


def logit_p(correct: int, n: int) -> float:
    p = (correct + 0.5) / (n + 1.0)  # Jeffreys-style smoothing keeps 0/n and n/n finite
    return math.log(p / (1 - p))


def _summ(rows: list[dict]) -> dict[str, Any]:
    p = [r["correct"] / r["n"] for r in rows]
    n_all = sum(r["n"] for r in rows)
    lps = [r["lp_mean"] for r in rows if r["lp_mean"] is not None]
    return {
        "n_problems": len(rows),
        "mean_p": round(sum(p) / len(p), 4),
        "x": round(sum(logit_p(r["correct"], r["n"]) for r in rows) / len(rows), 4),  # capability coordinate x_t
        "coverage": round(sum(r["correct"] > 0 for r in rows) / len(rows), 4),       # pass@n
        "frac_p0": round(sum(x == 0 for x in p) / len(p), 4),
        "frac_p1": round(sum(x == 1 for x in p) / len(p), 4),
        "mid_band": round(sum(0.1 <= x <= 0.9 for x in p) / len(p), 4),
        "trunc_rate": round(sum(r["truncated"] for r in rows) / n_all, 4),
        "tok_mean": round(sum(r["tok_mean"] * r["n"] for r in rows) / n_all, 1),
        "lp_mean": round(sum(lps) / len(lps), 4) if lps else None,
        "distinct_mean": round(sum(r["n_distinct"] for r in rows) / len(rows), 3),
    }


def summarize(rows: list[dict]) -> dict[str, Any]:
    out = {"all": _summ(rows), "by_family": {}, "by_level": {}}
    fam: dict[str, list] = defaultdict(list)
    lvl: dict[str, list] = defaultdict(list)
    for r in rows:
        fam[r["family"]].append(r)
        lvl[f"{r['family']}-L{r['level']}"].append(r)
    out["by_family"] = {k: _summ(v) for k, v in sorted(fam.items())}
    out["by_level"] = {k: _summ(v) for k, v in sorted(lvl.items())}
    return out
