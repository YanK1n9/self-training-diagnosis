"""Verdicts of designs/benchmarks.md / designs/math_drop.md: accuracy change (rounds 6-8 mean minus r0, first 32 samples),
truncation, and accuracy of 16/16-unanimous training answers. python -m analysis.bench_verdict <run id without Qwen3-> ..."""
import json, sys
from collections import Counter
from multiprocessing import Pool
from pathlib import Path
from tasks import Task, verify
from tasks.verify import solution_key
B = Path.home() / "datasets/rsi-measurement"
L = lambda p: [json.loads(l) for l in p.open(encoding="utf-8")]
m = lambda v: sum(v) / len(v) if v else float("nan")
def job(a):
    rid, kind, k = a
    d = B / ("Qwen3-" + rid)
    if kind == "eval":
        f = d / f"r{k:02d}_eval_samples.jsonl"
        if not f.exists(): return a, None
        out = []
        for t, r in zip(L(d / "eval_tasks.jsonl"), L(f), strict=True):
            T = Task.from_dict(t)
            out.append((t["family"], m([verify(T, s)["correct"] for s in r["texts"][:32]]), m([x != "stop" for x in r["finish"][:32]])))
        return a, out
    f = d / f"r{k:02d}_train_samples.jsonl"
    if not f.exists(): return a, None
    ok = []
    for t, r in zip(L(d / f"r{k:02d}_train_tasks.jsonl"), L(f), strict=True):
        T = Task.from_dict(t)
        if any(x != "stop" for x in r["finish"]): continue
        key = [solution_key(T, s) for s in r["texts"]]
        if key[0] is not None and len(set(key)) == 1: ok.append((t["family"], verify(T, r["texts"][0])["correct"]))
    return a, ok
if __name__ == "__main__":
    R = sys.argv[1:]
    J = [(r, "eval", k) for r in R for k in range(9)] + [(r, "una", k) for r in R for k in (1, 8)]
    with Pool(12) as p: S = dict(p.map(job, J, chunksize=1))
    out = {}
    for r in R:
        o = out[r] = {}
        for fam in ("all", "gsm8k", "math"):
            pick = lambda v: [e for e in v if fam in ("all", e[0])]
            acc = [m([e[1] for e in pick(S[r, "eval", k])]) if S[r, "eval", k] else None for k in range(9)]
            tr = [m([e[2] for e in pick(S[r, "eval", k])]) if S[r, "eval", k] else None for k in range(9)]
            late = [acc[k] for k in (6, 7, 8) if acc[k] is not None]
            o[fam] = {"acc": acc, "trunc": tr, "delta_pp": round(100 * (m(late) - acc[0]), 2) if len(late) == 3 else None}
            print(f"{r:32s} {fam:5s} delta {o[fam]['delta_pp']}  acc", [a and round(100 * a, 1) for a in acc], " trunc", tr[0] and round(100 * tr[0], 1), tr[8] and round(100 * tr[8], 1))
        for k in (1, 8):
            v = S[r, "una", k]
            if v: o[f"unanimous_r{k}"] = {"n": len(v), "acc": m([e[1] for e in v])}; print("   unanimous r", k, len(v), round(m([e[1] for e in v]), 4))
    json.dump(out, open("results/bench_verdict.json", "w"), indent=1)
