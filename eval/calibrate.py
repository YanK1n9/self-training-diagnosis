"""Round-0 difficulty calibration and real output-length measurement.

  python eval/calibrate.py --model ~/checkpoints/hf/Qwen3-8B --n-per-level 50 --samples 16 \
      --out results/calib_Qwen3-8B

Uses the 'calib' split (disjoint from eval/train). Thinking mode is OFF (design doc §5.1).
Writes <out>/per_task.jsonl (per-problem counts) and <out>/summary.json (per family x level).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tasks import FAMILIES, LEVELS, make_tasks, verify  # noqa: E402
from tasks.verify import solution_key  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--n-per-level", type=int, default=50)
    ap.add_argument("--samples", type=int, default=16)
    ap.add_argument("--max-tokens", type=int, default=1024)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--families", default=",".join(FAMILIES))
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    fams = tuple(a.families.split(","))

    from vllm import LLM, SamplingParams

    tasks = [t for fam in fams for t in make_tasks(fam, LEVELS, "calib", a.n_per_level)]
    llm = LLM(model=a.model, enable_prefix_caching=True, gpu_memory_utilization=0.90,
              max_model_len=a.max_tokens + 1024, seed=0)
    tok = llm.get_tokenizer()
    prompts = [tok.apply_chat_template([{"role": "user", "content": t.prompt}], tokenize=False,
                                       add_generation_prompt=True, enable_thinking=False) for t in tasks]
    sp = SamplingParams(n=a.samples, temperature=a.temperature, top_p=0.95, max_tokens=a.max_tokens, seed=0)
    t0 = time.time()
    res = llm.generate(prompts, sp)
    dt = time.time() - t0

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    with (out / "per_task.jsonl").open("w") as f:
        for t, r in zip(tasks, res):
            outs = r.outputs
            ver = [verify(t, o.text) for o in outs]
            keys = [solution_key(t, o.text) for o in outs]
            row = dict(uid=t.uid, family=t.family, level=t.level,
                       n=len(outs), correct=sum(v["correct"] for v in ver),
                       truncated=sum(o.finish_reason == "length" for o in outs),
                       no_answer=sum(v["reason"] == "no_answer" for v in ver),
                       out_tokens=[len(o.token_ids) for o in outs],
                       distinct_correct=len({k for k, v in zip(keys, ver) if v["correct"]}))
            rows.append(row)
            f.write(json.dumps(row) + "\n")
        f.write("")

    summary = {"model": Path(a.model).name, "seconds": round(dt, 1),
               "gen_tokens": int(sum(sum(r["out_tokens"]) for r in rows)), "cells": []}
    summary["tok_per_s"] = round(summary["gen_tokens"] / dt)
    for fam in fams:
        for lv in LEVELS:
            cell = [r for r in rows if r["family"] == fam and r["level"] == lv]
            p = np.array([r["correct"] / r["n"] for r in cell])
            toks = np.concatenate([r["out_tokens"] for r in cell])
            n_all = sum(r["n"] for r in cell)
            summary["cells"].append(dict(
                family=fam, level=lv, mean_p=round(float(p.mean()), 3),
                frac_p0=round(float((p == 0).mean()), 3), frac_p1=round(float((p == 1).mean()), 3),
                mid_band=round(float(((p >= 0.1) & (p <= 0.9)).mean()), 3),
                tok_mean=round(float(toks.mean())), tok_p95=int(np.percentile(toks, 95)),
                trunc_rate=round(sum(r["truncated"] for r in cell) / n_all, 3),
                no_answer_rate=round(sum(r["no_answer"] for r in cell) / n_all, 3)))
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    print(f"{summary['model']}: {summary['gen_tokens']} tokens in {dt:.0f}s ({summary['tok_per_s']} tok/s)")
    print(f"{'family':10s} L  mean_p  p=0   p=1   mid   tok  p95  trunc noans")
    for c in summary["cells"]:
        print(f"{c['family']:10s} {c['level']}  {c['mean_p']:.2f}   {c['frac_p0']:.2f}  {c['frac_p1']:.2f}  "
              f"{c['mid_band']:.2f}  {c['tok_mean']:4d} {c['tok_p95']:4d}  {c['trunc_rate']:.2f}  {c['no_answer_rate']:.2f}")
    print("CALIB_DONE")


if __name__ == "__main__":
    main()
