"""CLI: dump tasks to JSONL.

  python -m tasks.generate --family arith --split eval --levels 1-8 --n 300 --out data/eval_arith.jsonl
  python -m tasks.generate --family all --split fresh-r3 --levels 3-6 --n 500 --out data/fresh_r3.jsonl
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .common import FAMILIES, make_tasks


def parse_levels(s: str) -> list[int]:
    out: list[int] = []
    for part in s.split(","):
        if "-" in part:
            a, b = part.split("-")
            out += list(range(int(a), int(b) + 1))
        else:
            out.append(int(part))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--family", default="all", help="arith | codeexec | countdown | all")
    ap.add_argument("--split", required=True, help="eval | calib | train | fresh-r<k>")
    ap.add_argument("--levels", default="1-8")
    ap.add_argument("--n", type=int, required=True, help="tasks per (family, level)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    fams = FAMILIES if a.family == "all" else (a.family,)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with out.open("w", encoding="utf-8") as f:
        for fam in fams:
            for t in make_tasks(fam, parse_levels(a.levels), a.split, a.n):
                f.write(json.dumps(t.to_dict(), ensure_ascii=False) + "\n")
                n += 1
    print(f"wrote {n} tasks -> {out}")


if __name__ == "__main__":
    main()
