"""The two interventions that identify σ̂ and ĝ (design doc §2). Run after (or alongside) a chain.

  python -m loop.interventions --run-id Qwen3-0.6B-star-fresh-s0 --kind ext  --rounds 0-12
  python -m loop.interventions --run-id Qwen3-0.6B-star-fresh-s0 --kind swap --rounds 1-12

ext  (fixed external dose -> σ̂): start from the chain's checkpoint at round t and train for the
     chain's fixed number of steps on a FIXED dataset of verifier-correct solutions (built once per
     model from the base model's samples on the 'train' split). Gain Δ^ext_t = x(after) - x_t.
     Same data every round, so a shrinking gain measures hardening, not data quality.
swap (data swap -> ĝ): train a FRESH LoRA on the base model (the fixed reference, round 0) with
     round t's selected data for the same number of steps. Gain V_t = x(after) - x_0.
     Same starting model every round, so a growing gain measures data quality.

Both evaluate on the chain's eval set with n = --eval-n. Results go to results/interventions.jsonl;
R̂ itself is computed in analysis (analysis/rn.py).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from loop.metrics import score_problem, summarize  # noqa: E402
from loop.run_chain import HOME, read_jsonl, run, write_jsonl  # noqa: E402
from loop.select import build_sft_data  # noqa: E402
from tasks import LEVELS, Task, make_tasks  # noqa: E402


def parse_rounds(s: str) -> list[int]:
    a, _, b = s.partition("-")
    return list(range(int(a), int(b or a) + 1))


def ext_pool(model: str, cfg: dict, py: str, log: Path) -> Path:
    """Fixed external dose: verifier-correct solutions from `model` on the 'train' split. Built once per model.
    2026-12-07: a pool from the chain's own base model turned into a pull back toward the base once the chain
    passed it (gain went negative), so the dose now comes from a stronger model (--ext-model, e.g. Qwen3-8B)."""
    # keyed by pool size and sample count so a smoke-test pool is never reused by a real chain
    d = HOME / "datasets/rsi-measurement" / f"ext_{model}_p{cfg['fixed_pool_per_level']}_n{cfg['samples']}"
    d.mkdir(parents=True, exist_ok=True)
    pool = d / "ext_sft.jsonl"
    if pool.exists():
        return pool
    fams = cfg["families"].split(",")
    tasks = [t for f in fams for t in make_tasks(f, LEVELS, "train", cfg["fixed_pool_per_level"])]
    tp, sp = d / "tasks.jsonl", d / "samples.jsonl"
    write_jsonl(tp, [t.to_dict() for t in tasks])
    if not sp.exists():
        run([py, "-m", "loop.sample", "--model", str(HOME / "checkpoints/hf" / model), "--tasks", str(tp),
             "--out", str(sp), "--n", str(cfg["samples"]), "--max-tokens", str(cfg["max_tokens"]), "--seed", "777"], log)
    data, stats = build_sft_data(tasks, read_jsonl(sp), "star")
    write_jsonl(pool, data)
    (d / "stats.json").write_text(json.dumps(stats, indent=1))
    return pool


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--kind", choices=["ext", "swap"], required=True)
    ap.add_argument("--rounds", required=True, help="e.g. 0-12 (ext) or 1-12 (swap)")
    ap.add_argument("--eval-n", type=int, default=32)
    ap.add_argument("--ext-hard", action="store_true",
                    help="keep only problems the chain's base model never solved (0/n): separates a ceiling "
                         "effect (gain tracks distance to the pool) from hardening (gain shrinks on any pool)")
    ap.add_argument("--ext-model", default=None, help="source of the external dose (default: the chain's model)")
    a = ap.parse_args()

    data = HOME / "datasets/rsi-measurement" / a.run_id
    ckpt = HOME / "checkpoints/rsi-measurement" / a.run_id
    cfg = json.loads((data / "config.json").read_text())
    model, model_dir = cfg["model"], str(HOME / "checkpoints/hf" / cfg["model"])
    py, log = sys.executable, ROOT / "logs" / f"interv_{a.run_id}.log"
    eval_tasks = [Task.from_dict(r) for r in read_jsonl(data / "eval_tasks.jsonl")]
    out_dir = data / "interventions"
    out_dir.mkdir(exist_ok=True)
    seed = cfg["seed"]

    ext_src = a.ext_model or model
    prefix = a.kind if a.kind == "swap" or ext_src == model else f"ext-{ext_src}"
    pool = ext_pool(ext_src, cfg, py, log) if a.kind == "ext" else None
    if a.kind == "ext" and a.ext_hard:
        solved = {r["uid"] for r in read_jsonl(ext_pool(model, cfg, py, log))}  # base got >= 1 correct
        # hard = problems the chain's base model never solved, so the file is per chain model
        # (2026-12-15; the 0.6B file keeps its original name)
        hard = pool.with_name("ext_sft_hard.jsonl" if model == "Qwen3-0.6B" else f"ext_sft_hard_{model}.jsonl")
        if not hard.exists():
            write_jsonl(hard, [r for r in read_jsonl(pool) if r["uid"] not in solved])
        pool, prefix = hard, prefix + "-hard"

    for t in parse_rounds(a.rounds):
        tag = f"{prefix}_r{t:02d}"
        if (out_dir / f"{tag}.done").exists():
            continue
        if a.kind == "ext":
            init = str(ckpt / f"r{t:02d}") if t > 0 else None
            train_data = pool
        else:
            if t < 1:
                continue
            init, train_data = None, data / f"r{t:02d}_sft.jsonl"
        if not (init is None or Path(init, "adapter_config.json").exists()) or not train_data.exists():
            print(f"[{a.run_id}] {tag}: chain round {t} not finished yet, stopping", flush=True)
            break

        adapter = ckpt / "interventions" / tag
        t_info = {}
        if not (adapter / "adapter_config.json").exists():
            cmd = [py, "-m", "loop.train", "--model", model_dir, "--data", str(train_data), "--out", str(adapter),
                   "--steps", str(cfg["train_steps"]), "--batch", str(cfg["batch"]),
                   "--micro-batch", str(cfg["micro_batch"]), "--lr", str(cfg["lr"]), "--lora-r", str(cfg["lora_r"]),
                   "--seed", str(10_000 * seed + 500 + t)]
            t_info = run(cmd + (["--init-adapter", init] if init else []), log)

        samp = out_dir / f"{tag}_eval_samples.jsonl"
        e_info = {}
        if not samp.exists():
            e_info = run([py, "-m", "loop.sample", "--model", model_dir, "--adapter", str(adapter),
                          "--tasks", str(data / "eval_tasks.jsonl"), "--out", str(samp), "--n", str(a.eval_n),
                          "--max-tokens", str(cfg["max_tokens"]), "--seed", str(10_000 * seed + 900 + t),
                          "--lora-rank", str(cfg["lora_r"])], log)
        rows = [score_problem(tk, r) for tk, r in zip(eval_tasks, read_jsonl(samp))]
        rec = {"run_id": a.run_id, "kind": a.kind, "ext_model": ext_src if a.kind == "ext" else None, "tag": tag, "round": t, "eval_n": a.eval_n,
               "eval": summarize(rows), "train": t_info, "eval_sample": e_info, "time": time.strftime("%F %T")}
        with (ROOT / "results" / "interventions.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")
        e = rec["eval"]["all"]
        print(f"[{a.run_id}] {tag}  mean_p={e['mean_p']:.3f}  x={e['x']:+.3f}", flush=True)
        (out_dir / f"{tag}.done").touch()

    print(f"[{a.run_id}] INTERV_DONE {a.kind}")


if __name__ == "__main__":
    main()
