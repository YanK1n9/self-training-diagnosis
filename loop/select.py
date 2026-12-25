"""Training-data selection for the self-training loops. Pure functions, no GPU needed.

L1 STaR (grounded):    keep samples that the exact verifier accepts.
L2 majority vote:      keep samples that agree with the plurality answer of the first
                       `vote_k` samples; the verifier is NOT consulted for selection,
                       only to log how often the pseudo-label was actually right.

Low-label loops (2026-12-22, design in designs/low_label.md). Votes are counted over all 16 samples:
  hi      fixed threshold HI_VOTES, no labels.
  mix     the plain mv rule + verified solutions of the labelled problems.
  hilab   the hi rule + verified solutions of the labelled problems.
  lab     verified solutions of the labelled problems only.
  gate    labelled problems calibrate P(plurality answer correct | votes) each round; the lowest
          threshold whose predicted precision reaches GATE_TARGET is used, or no pseudo-labels at
          all if none does; + verified solutions of the labelled problems.
Labelled problems are the first LABELS_PER_CELL of every family x level (96 of 992). Truth of any
other problem is used for logging only.
"""
from __future__ import annotations

from collections import Counter
from typing import Any

import numpy as np

from tasks import Task, verify
from tasks.bench import BENCH_FAMILIES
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


def self_select(task: Task, texts, finishes, max_per_problem: int = 2) -> dict[str, Any]:
    """Control without any filter: the first distinct finished samples, right or wrong."""
    keep = _usable(texts, finishes)[:max_per_problem]
    return {"keep": keep, "pseudo_label": None, "label_correct": None}


SELECTORS = {"star": star_select, "mv": mv_select, "self": self_select}


HI_VOTES = 12
GATE_TARGET = 0.9
GATE_THRESHOLDS = range(2, 17)
LABELS_PER_CELL = 6
BENCH_LABELS = 48  # per family per round for gsm8k / math, same 10% budget
LOW_LABEL_LOOPS = ("hi", "mix", "hilab", "lab", "gate")


def is_labelled(task: Task) -> bool:
    return int(task.uid.rsplit("-", 1)[1]) < (BENCH_LABELS if task.family in BENCH_FAMILIES else LABELS_PER_CELL)


def fit_calibration(votes, correct, ridge: float = 1.0) -> np.ndarray:
    """Ridge logistic P(correct | votes); returns (intercept, slope) on votes/16."""
    X = np.column_stack([np.ones(len(votes)), np.asarray(votes, float) / 16])
    y, w, R = np.asarray(correct, float), np.zeros(2), np.diag([1e-3, ridge / 16])
    for _ in range(50):
        p = 1 / (1 + np.exp(-np.clip(X @ w, -30, 30)))
        step = np.linalg.solve((X * (p * (1 - p))[:, None]).T @ X + R, X.T @ (y - p) - R @ w)
        w = w + np.clip(step, -5, 5)
        if np.abs(step).max() < 1e-8:
            break
    return w


def gate_threshold(lab_votes, lab_correct, pool_votes, target: float = GATE_TARGET) -> tuple[int | None, float | None]:
    """Lowest vote threshold whose predicted precision on the unlabelled pool is >= target."""
    pool = np.asarray(pool_votes, float)
    if not len(lab_votes) or not len(pool):
        return None, None
    w = fit_calibration(lab_votes, lab_correct)
    p = 1 / (1 + np.exp(-np.clip(w[0] + w[1] * pool / 16, -30, 30)))
    for th in GATE_THRESHOLDS:
        m = pool >= th
        if m.any() and p[m].mean() >= target:
            return th, float(p[m].mean())
    return None, None


def _low_label_selection(tasks, samples, loop: str) -> tuple[list[dict], dict[str, Any]]:
    use_labels = loop != "hi"
    lab = [use_labels and is_labelled(t) for t in tasks]
    info: dict[str, Any] = {"n_labels": sum(lab)}
    if loop == "mix":
        kw = {}  # exactly the plain mv baseline
    elif loop == "lab":
        kw = None
    else:
        th = HI_VOTES
        if loop == "gate":
            top = []
            for t, r in zip(tasks, samples):
                c = Counter(v for v in (solution_key(t, x) for x, f in zip(r["texts"], r["finish"]) if f == "stop")
                            if v is not None)
                top.append(c.most_common(1)[0] if c else None)
            votes_l, ok_l = [], []
            for t, r, l, tp in zip(tasks, samples, lab, top):
                if l and tp:  # labelled problems only: compare the plurality answer with the truth
                    i = next(i for i, x in enumerate(r["texts"])
                             if r["finish"][i] == "stop" and solution_key(t, x) == tp[0])
                    votes_l.append(tp[1])
                    ok_l.append(verify(t, r["texts"][i])["correct"])
            th, pred = gate_threshold(votes_l, ok_l, [tp[1] for l, tp in zip(lab, top) if not l and tp])
            info["predicted_precision"] = round(pred, 4) if pred is not None else None
        info["threshold"] = th
        kw = {"vote_k": 16, "min_votes": th} if th is not None else None
    empty = {"keep": [], "pseudo_label": None, "label_correct": None}
    out = []
    for t, r, l in zip(tasks, samples, lab):
        if l:
            out.append(star_select(t, r["texts"], r["finish"]))
        else:
            out.append(mv_select(t, r["texts"], r["finish"], **kw) if kw is not None else empty)
    pseudo = [s["label_correct"] for s, l in zip(out, lab) if not l and s["keep"]]
    info["n_pseudo_problems"] = len(pseudo)
    info["pseudo_precision"] = round(sum(map(bool, pseudo)) / len(pseudo), 4) if pseudo else None
    return out, info


def build_sft_data(tasks: list[Task], samples: list[dict], loop: str) -> tuple[list[dict], dict[str, Any]]:
    """Return (sft examples, selection stats). `samples` rows come from loop.sample (same order)."""
    extra: dict[str, Any] = {}
    if loop in LOW_LABEL_LOOPS:
        picks, extra = _low_label_selection(tasks, samples, loop)
    else:
        picks = [SELECTORS[loop](t, r["texts"], r["finish"]) for t, r in zip(tasks, samples)]
    data, n_label, n_label_ok, n_problems_kept = [], 0, 0, 0
    for task, row, r in zip(tasks, samples, picks, strict=True):
        assert row["uid"] == task.uid, (row["uid"], task.uid)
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
        **extra,
    }
    return data, stats
