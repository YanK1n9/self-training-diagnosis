"""Novelty intervention (2026-12-12): how much of round t's data is new to the model being trained.

  python -m loop.novelty --run-id Qwen3-0.6B-star-fixed-s0 --rounds 2,6,10,4,8,12

Why: at matched capability x, swap (ĝ) and the external dose (σ̂) read the same for the fixed-pool
and fresh-problem chains, yet the fixed-pool chain grows about half as fast late on. Swap trains the
base model and the external dose is new to every chain, so neither sees that a fixed pool keeps
handing the current model problems it has already trained on.

For round t, starting from the chain's own adapter_{t-1} (same model, so same plasticity):
  own   : train on the chain's round-t data (r{t}_sft.jsonl) again with a new seed. A replicate of
          the chain step, so the chain's own Δx_t gets a second, independent measurement.
  fresh : sample adapter_{t-1} on new problems (split 'fresh-r<t>', the fresh chains' split; disjoint
          from 'train' by content hash), select with the chain's own loop, train on that.
Same generator, same selection rule, same model, same steps: only the problems' novelty differs.
Novelty factor  ν_t = gain(own) / gain(fresh), gains relative to x_{t-1} at matched n (--eval-n).
Results go to results/novelty.jsonl.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from loop.metrics import head_row, score_problem, summarize  # noqa: E402
from loop.run_chain import HOME, read_jsonl, run, write_jsonl  # noqa: E402
from loop.select import build_sft_data  # noqa: E402
from tasks import LEVELS, Task, make_tasks  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--rounds", required=True, help="comma list, t >= 2 (t = 1 starts from the base model)")
    ap.add_argument("--arms", default="own,fresh")
    ap.add_argument("--eval-n", type=int, default=32)
    a = ap.parse_args()

    data = HOME / "datasets/rsi-measurement" / a.run_id
    ckpt = HOME / "checkpoints/rsi-measurement" / a.run_id
    cfg = json.loads((data / "config.json").read_text())
    model_dir = str(HOME / "checkpoints/hf" / cfg["model"])
    fams = cfg["families"].split(",")
    py, log = sys.executable, ROOT / "logs" / f"novelty_{a.run_id}.log"
    eval_tasks = [Task.from_dict(r) for r in read_jsonl(data / "eval_tasks.jsonl")]
    out_dir = data / "novelty"
    out_dir.mkdir(exist_ok=True)
    seed = cfg["seed"]

    def x_of(path: Path) -> dict:
        rows = [score_problem(tk, head_row(r, a.eval_n)) for tk, r in zip(eval_tasks, read_jsonl(path))]
        return summarize(rows)["all"]

    for t in [int(s) for s in a.rounds.split(",")]:
        init = ckpt / f"r{t-1:02d}"
        if t < 2 or not (init / "adapter_config.json").exists():
            print(f"[{a.run_id}] novelty r{t}: needs adapter r{t-1:02d}, skipping", flush=True)
            continue
        x_prev = x_of(data / f"r{t-1:02d}_eval_samples.jsonl")
        for arm in a.arms.split(","):
            tag = f"{arm}_r{t:02d}"
            if (out_dir / f"{tag}.done").exists():
                continue
            sel = None
            if arm == "own":
                sft = data / f"r{t:02d}_sft.jsonl"
            else:
                tasks = [tk for f in fams for tk in make_tasks(f, LEVELS, f"fresh-r{t}", cfg["problems_per_level"])]
                tp, sp, sft = out_dir / f"{tag}_tasks.jsonl", out_dir / f"{tag}_samples.jsonl", out_dir / f"{tag}_sft.jsonl"
                write_jsonl(tp, [tk.to_dict() for tk in tasks])
                if not sp.exists():
                    run([py, "-m", "loop.sample", "--model", model_dir, "--adapter", str(init), "--tasks", str(tp),
                         "--out", str(sp), "--n", str(cfg["samples"]), "--max-tokens", str(cfg["max_tokens"]),
                         "--seed", str(10_000 * seed + 600 + t), "--lora-rank", str(cfg["lora_r"])], log)
                rows, sel = build_sft_data(tasks, read_jsonl(sp), cfg["loop"])
                write_jsonl(sft, rows)
            adapter = ckpt / "novelty" / tag
            t_info = {}
            if not (adapter / "adapter_config.json").exists():
                t_info = run([py, "-m", "loop.train", "--model", model_dir, "--data", str(sft), "--out", str(adapter),
                              "--steps", str(cfg["train_steps"]), "--batch", str(cfg["batch"]),
                              "--micro-batch", str(cfg["micro_batch"]), "--lr", str(cfg["lr"]),
                              "--lora-r", str(cfg["lora_r"]), "--init-adapter", str(init),
                              "--seed", str(10_000 * seed + 700 + t + (50 if arm == "fresh" else 0))], log)
            samp = out_dir / f"{tag}_eval_samples.jsonl"
            if not samp.exists():
                run([py, "-m", "loop.sample", "--model", model_dir, "--adapter", str(adapter),
                     "--tasks", str(data / "eval_tasks.jsonl"), "--out", str(samp), "--n", str(a.eval_n),
                     "--max-tokens", str(cfg["max_tokens"]), "--seed", str(10_000 * seed + 800 + t),
                     "--lora-rank", str(cfg["lora_r"])], log)
            e = x_of(samp)
            rec = {"run_id": a.run_id, "arm": arm, "round": t, "eval_n": a.eval_n, "x_prev": x_prev["x"],
                   "x_after": e["x"], "gain": round(e["x"] - x_prev["x"], 4), "eval": e, "selection": sel,
                   "train": t_info, "time": time.strftime("%F %T")}
            with (ROOT / "results" / "novelty.jsonl").open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")
            print(f"[{a.run_id}] novelty {tag}  x_prev={x_prev['x']:+.3f}  x_after={e['x']:+.3f}  "
                  f"gain={rec['gain']:+.3f}  {sel or ''}", flush=True)
            (out_dir / f"{tag}.done").touch()
    print(f"[{a.run_id}] NOVELTY_DONE")


if __name__ == "__main__":
    main()
