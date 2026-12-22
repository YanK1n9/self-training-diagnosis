"""n-matched capability coordinate for a chain and its interventions.

  python -m analysis.matched_x --run-id Qwen3-0.6B-star-fresh-s0 [--n 32]

x = mean logit((c+0.5)/(n+1)) depends on n (problems at 0/n or n/n move with n), so every eval
(chain rounds and interventions) is rescored on its first --n samples before comparing.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from loop.metrics import head_row, score_problem, summarize  # noqa: E402
from tasks import Task  # noqa: E402

HOME = Path.home()


def matched(tasks: list[Task], path: Path, n: int) -> dict:
    rows = [json.loads(l) for l in path.open(encoding="utf-8")]
    return summarize([score_problem(t, head_row(r, n)) for t, r in zip(tasks, rows)])["all"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--n", type=int, default=32)
    a = ap.parse_args()
    data = HOME / "datasets/rsi-measurement" / a.run_id
    tasks = [Task.from_dict(json.loads(l)) for l in (data / "eval_tasks.jsonl").open(encoding="utf-8")]
    chain = {int(p.name[1:3]): matched(tasks, p, a.n) for p in sorted(data.glob("r??_eval_samples.jsonl"))}
    interv = {p.name.split("_eval")[0]: matched(tasks, p, a.n)
              for p in sorted((data / "interventions").glob("*_eval_samples.jsonl"))}
    x0 = chain.get(0, {}).get("x")
    print(f"run {a.run_id}  n={a.n}")
    exts = sorted({k.rsplit("_r", 1)[0] for k in interv if k.startswith("ext")})
    print("round  x_t      mean_p  " + "  ".join(f"{p:>14}" for p in exts) + "   swap_V")
    for t, e in chain.items():
        cols = []
        for p in exts:
            ext = interv.get(f"{p}_r{t:02d}")
            cols.append(f"{ext['x'] - e['x']:+14.3f}" if ext else f"{'-':>14}")
        sw = interv.get(f"swap_r{t:02d}")
        v = f"{sw['x'] - x0:+.3f}" if sw and x0 is not None else "   -  "
        print(f"{t:5d}  {e['x']:+.3f}  {e['mean_p']:.3f}  " + "  ".join(cols) + f"  {v:>7}")
    out = ROOT / "results" / f"matched_x_{a.run_id}_n{a.n}.json"
    out.write_text(json.dumps({"chain": chain, "interventions": interv}, indent=1))


if __name__ == "__main__":
    main()
