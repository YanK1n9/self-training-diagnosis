"""Run one self-training chain end to end (resumable).

  CUDA_VISIBLE_DEVICES=1 python -m loop.run_chain --model Qwen3-0.6B --loop star --cond fresh --seed 0

Round t (t >= 1):
  1. problems_t: fresh -> split 'fresh-r<t>' (new problems every round, shared across seeds/loops);
                 fixed -> split 'train' (the same pool every round)
  2. sample n=--samples on problems_t with adapter_{t-1}            (loop.sample)
  3. select training data: STaR (verifier) or majority vote          (loop.select)
  4. continue LoRA SFT from adapter_{t-1} for --train-steps steps    (loop.train) -> adapter_t
  5. evaluate adapter_t on the fixed eval set, n = --eval-n (--eval-n-key on key rounds)
Round 0 only evaluates the base model.

Every phase writes its output atomically; re-running the same command skips finished
phases, so a chain interrupted on the shared cluster can simply be restarted.
Per-round summaries are appended to results/chains.jsonl.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from loop.metrics import head_row, score_problem, summarize  # noqa: E402
from loop.select import LOW_LABEL_LOOPS, build_sft_data  # noqa: E402
from tasks import LEVELS, Task, make_tasks  # noqa: E402

HOME = Path.home()


def write_jsonl(path: Path, rows) -> None:
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    os.replace(tmp, path)


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.open(encoding="utf-8")]


def run(cmd: list[str], log: Path) -> dict:
    """Run a worker subprocess; return the JSON summary it prints on its last stdout line."""
    t0 = time.time()
    with log.open("a", encoding="utf-8") as lf:
        lf.write(f"\n$ {' '.join(cmd)}\n")
        lf.flush()
        p = subprocess.run(cmd, cwd=ROOT, stdout=subprocess.PIPE, stderr=lf, text=True)
        lf.write(p.stdout)
    if p.returncode != 0:
        raise RuntimeError(f"worker failed ({p.returncode}): {' '.join(cmd[:4])} ... see {log}")
    last = [l for l in p.stdout.strip().splitlines() if l.startswith("{")][-1]
    out = json.loads(last)
    out["wall_s"] = round(time.time() - t0, 1)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="dir name under ~/checkpoints/hf, e.g. Qwen3-0.6B")
    ap.add_argument("--loop", choices=["star", "mv", "self", *LOW_LABEL_LOOPS], required=True)
    ap.add_argument("--cond", choices=["fresh", "fixed"], default="fresh")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--rounds", type=int, default=12)
    ap.add_argument("--families", default="arith,codeexec")
    ap.add_argument("--problems-per-level", type=int, default=62, help="per family per level; 62 -> 992/round")
    ap.add_argument("--fixed-pool-per-level", type=int, default=62)
    ap.add_argument("--samples", type=int, default=16)
    ap.add_argument("--eval-per-level", type=int, default=38, help="per family per level; 38 -> 608 eval problems")
    ap.add_argument("--eval-n", type=int, default=32)
    ap.add_argument("--eval-n-key", type=int, default=128)  # 2026-12-05: was 256 on rounds 0,3,6,12 (budget)
    ap.add_argument("--key-rounds", default="0,6,12")
    ap.add_argument("--train-steps", type=int, default=64)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--micro-batch", type=int, default=2)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--lora-r", type=int, default=64)
    ap.add_argument("--max-tokens", type=int, default=2048)
    ap.add_argument("--train-temp", type=float, default=0.8, help="temperature of the samples trained on (eval stays 0.8)")
    ap.add_argument("--train-top-p", type=float, default=0.95)
    ap.add_argument("--sampler", choices=["prev", "base"], default="prev",
                    help="who writes the training samples: the previous round's model, or always the base model (control)")
    ap.add_argument("--eval-rounds", default="", help="evaluate only after these rounds, e.g. 0,4,6,7,8 (default: all)")
    ap.add_argument("--tag", default="", help="suffix for the run id, e.g. 'smoke'")
    a = ap.parse_args()

    fams = a.families.split(",")
    eval_rounds = {int(x) for x in a.eval_rounds.split(",")} if a.eval_rounds else set(range(a.rounds + 1))
    key_rounds = {int(x) for x in a.key_rounds.split(",")}
    run_id = f"{a.model}-{a.loop}-{a.cond}-s{a.seed}" + (f"-{a.tag}" if a.tag else "")
    model_dir = str(HOME / "checkpoints/hf" / a.model)
    ckpt = HOME / "checkpoints/rsi-measurement" / run_id
    data = HOME / "datasets/rsi-measurement" / run_id
    for d in (ckpt, data, ROOT / "results", ROOT / "logs"):
        d.mkdir(parents=True, exist_ok=True)
    log = ROOT / "logs" / f"chain_{run_id}.log"
    (data / "config.json").write_text(json.dumps(vars(a), indent=1))
    py = sys.executable

    eval_tasks = [t for f in fams for t in make_tasks(f, LEVELS, "eval", a.eval_per_level)]
    write_jsonl(data / "eval_tasks.jsonl", [t.to_dict() for t in eval_tasks])

    def evaluate(t: int, adapter: str | None) -> dict:
        n = a.eval_n_key if t in key_rounds else a.eval_n
        out = data / f"r{t:02d}_eval_samples.jsonl"
        info = {}
        if not out.exists():
            cmd = [py, "-m", "loop.sample", "--model", model_dir, "--tasks", str(data / "eval_tasks.jsonl"),
                   "--out", str(out), "--n", str(n), "--max-tokens", str(a.max_tokens),
                   "--seed", str(10_000 * a.seed + 100 + t), "--lora-rank", str(a.lora_r)]
            info = run(cmd + (["--adapter", adapter] if adapter else []), log)
        samples = read_jsonl(out)
        rows = [score_problem(tk, r) for tk, r in zip(eval_tasks, samples)]
        write_jsonl(data / f"r{t:02d}_eval_scores.jsonl", rows)
        res = {"eval_n": n, "eval": summarize(rows), "eval_sample": info}
        if n > a.eval_n:  # n-matched summary: x is only comparable across rounds at equal n
            res["eval_matched"] = summarize([score_problem(tk, head_row(r, a.eval_n))
                                             for tk, r in zip(eval_tasks, samples)])
        return res

    def record(rec: dict) -> None:
        with (ROOT / "results" / "chains.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")
        if "eval" not in rec:
            print(f"[{run_id}] round {rec['round']:2d}  not evaluated  {rec['selection']}", flush=True)
            return
        e = rec["eval"]["all"]
        print(f"[{run_id}] round {rec['round']:2d}  mean_p={e['mean_p']:.3f}  x={e['x']:+.3f}  "
              f"cov={e['coverage']:.3f}  mid={e['mid_band']:.3f}  trunc={e['trunc_rate']:.3f}  "
              f"{rec.get('selection', {})}", flush=True)

    done_marker = lambda t: data / f"r{t:02d}.done"  # noqa: E731

    if not done_marker(0).exists():
        rec = {"run_id": run_id, "round": 0, **evaluate(0, None), "time": time.strftime("%F %T")}
        record(rec)
        done_marker(0).touch()

    for t in range(1, a.rounds + 1):
        if done_marker(t).exists():
            continue
        prev = str(ckpt / f"r{t-1:02d}") if t > 1 else None
        split = f"fresh-r{t}" if a.cond == "fresh" else "train"
        n_lv = a.problems_per_level if a.cond == "fresh" else a.fixed_pool_per_level
        tasks = [tk for f in fams for tk in make_tasks(f, LEVELS, split, n_lv)]
        tasks_path = data / f"r{t:02d}_train_tasks.jsonl"
        write_jsonl(tasks_path, [tk.to_dict() for tk in tasks])

        samp = data / f"r{t:02d}_train_samples.jsonl"
        s_info = {}
        if not samp.exists():
            cmd = [py, "-m", "loop.sample", "--model", model_dir, "--tasks", str(tasks_path), "--out", str(samp),
                   "--n", str(a.samples), "--max-tokens", str(a.max_tokens),
                   "--seed", str(10_000 * a.seed + t), "--lora-rank", str(a.lora_r),
                   "--temperature", str(a.train_temp), "--top-p", str(a.train_top_p)]
            s_info = run(cmd + (["--adapter", prev] if prev and a.sampler == "prev" else []), log)

        sft, sel = build_sft_data(tasks, read_jsonl(samp), a.loop)
        sft_path = data / f"r{t:02d}_sft.jsonl"
        write_jsonl(sft_path, sft)

        adapter = ckpt / f"r{t:02d}"
        t_info = {}
        if not (adapter / "adapter_config.json").exists():
            if not sft:
                raise RuntimeError(f"round {t}: selection kept no data ({sel}); chain stopped")
            cmd = [py, "-m", "loop.train", "--model", model_dir, "--data", str(sft_path), "--out", str(adapter),
                   "--steps", str(a.train_steps), "--batch", str(a.batch), "--micro-batch", str(a.micro_batch),
                   "--lr", str(a.lr), "--lora-r", str(a.lora_r), "--seed", str(10_000 * a.seed + t)]
            t_info = run(cmd + (["--init-adapter", prev] if prev else []), log)

        # training-set statistics of the round's own samples (data quality at x_{t-1})
        train_rows = [score_problem(tk, r) for tk, r in zip(tasks, read_jsonl(samp))]
        rec = {"run_id": run_id, "round": t, "selection": sel, "train_pool": summarize(train_rows)["all"],
               "sample": s_info, "train": t_info, "time": time.strftime("%F %T")}
        if t in eval_rounds:
            rec.update(evaluate(t, str(adapter)))
        record(rec)
        done_marker(t).touch()

    print(f"[{run_id}] CHAIN_DONE")


if __name__ == "__main__":
    main()
