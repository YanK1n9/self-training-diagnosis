"""Shared task type, deterministic seeding and answer extraction."""
from __future__ import annotations

import hashlib
import random
import re
from dataclasses import asdict, dataclass, field
from typing import Any

FAMILIES = ("arith", "codeexec", "countdown")
LEVELS = tuple(range(1, 9))  # 8 difficulty levels per family

ANSWER_INSTRUCTION = (
    "Work it out step by step, briefly. "
    "On the last line, write the final answer in the form 'Answer: <answer>'."
)

# Splits. "eval" is fixed for all rounds; "train" is the fixed pool (H4 fixed-pool
# condition); "fresh-r<k>" is the new-problem stream for round k.
FIXED_SPLITS = ("eval", "calib", "train")


@dataclass(frozen=True)
class Task:
    family: str
    level: int
    split: str
    index: int
    prompt: str
    answer: str  # reference answer; for countdown, one valid expression
    meta: dict[str, Any] = field(default_factory=dict)

    @property
    def uid(self) -> str:
        return f"{self.family}-L{self.level}-{self.split}-{self.index}"

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["uid"] = self.uid
        return d

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "Task":
        return cls(d["family"], d["level"], d["split"], d["index"], d["prompt"], d["answer"], d.get("meta", {}))


def check_split(split: str) -> None:
    if split in FIXED_SPLITS or re.fullmatch(r"fresh-r\d+", split):
        return
    raise ValueError(f"unknown split {split!r}; use {FIXED_SPLITS} or 'fresh-r<k>'")


def task_rng(family: str, level: int, split: str, index: int, attempt: int = 0) -> random.Random:
    check_split(split)
    h = hashlib.sha256(f"rrn|{family}|{level}|{split}|{index}|{attempt}".encode()).digest()
    return random.Random(int.from_bytes(h[:8], "big"))


# Content-hash partition. Low levels have a small task space, so different seeds can
# produce the same problem. Each problem's *content* decides which partition it may
# belong to, which makes eval / calib / training disjoint by construction.
_N_BUCKETS = 4


def _bucket_ok(split: str, body: str) -> bool:
    b = int.from_bytes(hashlib.sha256(body.encode()).digest()[:4], "big") % _N_BUCKETS
    if split == "eval":
        return b == 0
    if split == "calib":
        return b == 1
    return b >= 2  # train and fresh-r<k> share the training partition


def make_task(family: str, level: int, split: str, index: int) -> Task:
    from . import gen_arith, gen_codeexec, gen_countdown

    gens = {"arith": gen_arith, "codeexec": gen_codeexec, "countdown": gen_countdown}
    if family not in gens:
        raise ValueError(f"unknown family {family!r}")
    if level not in LEVELS:
        raise ValueError(f"level must be in {LEVELS}")
    for attempt in range(1000):
        body, answer, meta = gens[family].generate(level, task_rng(family, level, split, index, attempt))
        if _bucket_ok(split, body):
            break
    else:
        raise RuntimeError("partition rejection sampling failed")
    prompt = f"{body}\n\n{ANSWER_INSTRUCTION}"
    return Task(family, level, split, index, prompt, answer, meta)


def make_tasks(family: str, levels, split: str, n_per_level: int) -> list[Task]:
    """n unique problems per level; duplicates within a split are skipped deterministically."""
    from .bench import BENCH_FAMILIES, bench_tasks

    if family in BENCH_FAMILIES:  # real problems keep their own level mix; only the total matters
        return bench_tasks(family, split, len(tuple(levels)) * n_per_level)
    out: list[Task] = []
    for lv in levels:
        seen: set[str] = set()
        idx = 0
        while len(seen) < n_per_level:
            if idx > 50 * n_per_level:
                raise RuntimeError(f"{family} L{lv}: task space too small for {n_per_level} unique tasks")
            t = make_task(family, lv, split, idx)
            idx += 1
            if t.prompt not in seen:
                seen.add(t.prompt)
                out.append(t)
    return out


_ANSWER_RE = re.compile(r"answer\s*[:：]\s*(.+)", re.IGNORECASE)


def extract_answer(text: str) -> str | None:
    """Text after the LAST 'Answer:' marker, stripped of markdown/latex wrappers."""
    matches = _ANSWER_RE.findall(text or "")
    if not matches:
        return None
    ans = matches[-1].strip()
    ans = re.sub(r"^\$+|\$+$", "", ans)                 # $...$
    ans = re.sub(r"\\boxed\{(.*)\}", r"\1", ans)          # \boxed{...}
    ans = ans.strip().strip("*`").strip().rstrip(".").strip()
    return ans or None


_INT_RE = re.compile(r"-?\d[\d,]*")


def parse_int(ans: str | None) -> int | None:
    if ans is None:
        return None
    # Use the LAST integer so that "a = 3 + 4 = 7" parses as 7.
    found = _INT_RE.findall(ans)
    if not found:
        return None
    try:
        return int(found[-1].replace(",", ""))
    except ValueError:
        return None
