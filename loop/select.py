"""Training-data selection for the self-training loops. Pure functions, no GPU needed.

L1 STaR (grounded):    keep samples that the exact verifier accepts.
L2 majority vote:      keep samples that agree with the plurality answer of the first
                       `vote_k` samples; the verifier is NOT consulted for selection,
                       only to log how often the pseudo-label was actually right.
"""
from __future__ import annotations

from collections import Counter
from typing import Any

from tasks import Task, verify
from tasks.verify import solution_key


def _usable(texts, finishes):
    """Indices of samples that finished normally, deduplicated by exact text."""
    seen, out = set(), []
    for i, (t, f) in enumerate(zip(texts, finishes)):
        if f == "stop" and t not in seen:
            seen.add(t)
            out.append(i)
    return out


def star_select(task: Task, texts, finishes, max_per_problem: int = 2) -> dict[str, Any]:
    keep = [i for i in _usable(texts, finishes) if verify(task, texts[i])["correct"]][:max_per_problem]
    return {"keep": keep, "pseudo_label": task.answer if keep else None, "label_correct": bool(keep) or None}


def mv_select(task: Task, texts, finishes, vote_k: int = 8, max_per_problem: int = 2,
              min_votes: int = 2) -> dict[str, Any]:
    votes = [solution_key(task, texts[i]) for i in range(min(vote_k, len(texts))) if finishes[i] == "stop"]
    votes = [v for v in votes if v is not None]
    if not votes:
        return {"keep": [], "pseudo_label": None, "label_correct": None}
    label, count = Counter(votes).most_common(1)[0]
    if count < min_votes:
        return {"keep": [], "pseudo_label": None, "label_correct": None}
    keep = [i for i in _usable(texts, finishes) if solution_key(task, texts[i]) == label][:max_per_problem]
    label_correct = verify(task, texts[keep[0]])["correct"] if keep else None
    return {"keep": keep, "pseudo_label": label, "label_correct": label_correct}


SELECTORS = {"star": star_select, "mv": mv_select}


def build_sft_data(tasks: list[Task], samples: list[dict], loop: str) -> tuple[list[dict], dict[str, Any]]:
    """Return (sft examples, selection stats). `samples` rows come from loop.sample (same order)."""
    sel = SELECTORS[loop]
    data, n_label, n_label_ok, n_problems_kept = [], 0, 0, 0
    for task, row in zip(tasks, samples):
        assert row["uid"] == task.uid, (row["uid"], task.uid)
        r = sel(task, row["texts"], row["finish"])
        if r["keep"]:
            n_problems_kept += 1
        if r["label_correct"] is not None:
            n_label += 1
            n_label_ok += int(r["label_correct"])
        for i in r["keep"]:
            data.append({"uid": task.uid, "prompt": task.prompt, "completion": row["texts"][i],
                         "correct": verify(task, row["texts"][i])["correct"]})
    stats = {
        "n_problems": len(tasks),
        "n_problems_kept": n_problems_kept,
        "n_examples": len(data),
        # fraction of selected examples that are actually correct; 1.0 for STaR by construction
        "data_precision": round(sum(d["correct"] for d in data) / len(data), 4) if data else None,
        "label_precision": round(n_label_ok / n_label, 4) if n_label else None,
    }
    return data, stats
