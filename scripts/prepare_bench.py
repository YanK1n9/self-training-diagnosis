"""Build ~/datasets/rsi-measurement/bench/{gsm8k,math}_{train,test}.jsonl from the raw parquet files.

MATH keeps only problems whose reference answer is an integer (exact matching and exact vote counting).
Train problems whose text also appears in the test split are dropped; both splits are shuffled once.
Sources: openai/gsm8k@740312ad, EleutherAI/hendrycks_math@21a56338 (both MIT).
"""
import json
import random
import re
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tasks.bench import BENCH_DIR, bench_answer, boxed  # noqa: E402

norm = lambda s: re.sub(r"\W+", "", s.lower())  # noqa: E731
raw = BENCH_DIR / "raw"


def rows(family, part):
    if family == "gsm8k":
        d = pd.read_parquet(raw / f"gsm8k/main/{part}-00000-of-00001.parquet")
        src = [(q, a.split("####")[-1].strip(), 1) for q, a in zip(d.question, d.answer)]
    else:
        d = pd.concat([pd.read_parquet(p) for p in sorted(raw.glob(f"hendrycks_math/*/{part}-*.parquet"))])
        src = [(q, boxed(s) or "", int(l[-1]) if l[-1].isdigit() else 0) for q, s, l in zip(d.problem, d.solution, d.level)]
    out, seen = [], set()
    for q, a, lv in src:
        v = bench_answer(a)[1]
        if v is not None and lv > 0 and norm(q) not in seen:
            seen.add(norm(q))
            out.append({"problem": q.strip(), "answer": str(v), "level": lv})
    return len(src), out


for fam in ("gsm8k", "math"):
    n_te, te = rows(fam, "test")
    n_tr, tr = rows(fam, "train")
    test_q = {norm(r["problem"]) for r in te}
    kept = [r for r in tr if norm(r["problem"]) not in test_q]
    print(fam, "test", n_te, "->", len(te), "| train", n_tr, "->", len(tr), "->", len(kept), "after removing test overlap")
    for part, rs in (("test", te), ("train", kept)):
        random.Random(20261223).shuffle(rs)
        (BENCH_DIR / f"{fam}_{part}.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rs), encoding="utf-8")
