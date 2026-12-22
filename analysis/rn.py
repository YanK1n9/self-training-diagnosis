"""Reproduction number R̂ from a set of chains (design doc §2), pooled across seeds.

  python -m analysis.rn --run-ids Qwen3-0.6B-star-fresh-s0,Qwen3-0.6B-star-fresh-s1 --ext ext-Qwen3-8B-hard

Inputs: results/matched_x_<run_id>_n32.json (analysis.matched_x; re-run first so it is current).

Plan definitions:  σ̂ = -d ln Δ^ext / dx,  ĝ = d ln V / dx,  R̂ = χ̂ · ĝ / σ̂.
Per-round log-differences are unusable: single-round noise (~0.2-0.4 in x) is as large as the late
gains, and Δ^ext crosses zero once the chain passes the external dose (2026-12-09). So both gains
are fitted as linear functions of the capability coordinate, pooled over seeds:
    Δ^ext(x) = a_e - b_e x          (paired with x_t: the dose is applied to adapter_t)
    V(x)     = a_v + b_v x          (paired with x_{t-1}: round t's data was sampled by adapter_{t-1})
which gives  σ̂(x) = b_e / Δ^ext(x),  ĝ(x) = b_v / V(x),  R̂(x) = χ̂ · ĝ(x) / σ̂(x) = χ̂ · (b_v/b_e) · Δ^ext(x)/V(x).
R̂ is reported only where both fitted gains are positive (inside the measured x range).
χ̂ (retention) needs an experiment not run yet and is set to 1 (reported as an upper bound).
Uncertainty: bootstrap over whole chains (seeds) x rounds, --boot resamples.
Model-free check (§2): ratio of consecutive chain gains Δx_{t+1}/Δx_t.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def load(run_id: str, ext: str, n: int) -> dict:
    d = json.loads((ROOT / "results" / f"matched_x_{run_id}_n{n}.json").read_text())
    chain = {int(t): v["x"] for t, v in d["chain"].items()}
    iv = d["interventions"]
    ext_pts = [(chain[t], iv[f"{ext}_r{t:02d}"]["x"] - chain[t]) for t in chain if f"{ext}_r{t:02d}" in iv]
    swap_pts = [(chain[t - 1], iv[f"swap_r{t:02d}"]["x"] - chain[0])
                for t in chain if t >= 1 and f"swap_r{t:02d}" in iv]
    return {"chain": chain, "ext": ext_pts, "swap": swap_pts}


def linfit(pts: list[tuple[float, float]]) -> tuple[float, float]:
    """OLS y = c0 + c1 x; returns (c0, c1)."""
    x, y = np.array(pts).T
    c1, c0 = np.polyfit(x, y, 1)
    return float(c0), float(c1)


def fit(runs: list[dict]) -> dict:
    a_e, s_e = linfit([p for r in runs for p in r["ext"]])
    a_v, b_v = linfit([p for r in runs for p in r["swap"]])
    return {"a_e": a_e, "b_e": -s_e, "a_v": a_v, "b_v": b_v,
            "x_ext0": a_e / -s_e if s_e else float("nan")}  # where the external dose stops helping


def rhat(f: dict, x: np.ndarray, chi: float = 1.0) -> np.ndarray:
    de, v = f["a_e"] - f["b_e"] * x, f["a_v"] + f["b_v"] * x
    with np.errstate(divide="ignore", invalid="ignore"):
        r = chi * (f["b_v"] / f["b_e"]) * de / v
    return np.where((de > 0) & (v > 0), r, np.nan)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-ids", required=True)
    ap.add_argument("--ext", default="ext-Qwen3-8B-hard", help="intervention tag prefix used for σ̂")
    ap.add_argument("--n", type=int, default=32)
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    ids = a.run_ids.split(",")
    runs = [load(r, a.ext, a.n) for r in ids]
    f = fit(runs)
    xs = sorted({x for r in runs for x in r["chain"].values()})
    grid = np.round(np.linspace(min(xs), max(xs), 9), 3)

    rng = np.random.default_rng(a.seed)
    boots, bR = [], []
    for _ in range(a.boot):
        rs = [runs[i] for i in rng.integers(0, len(runs), len(runs))]
        rs = [{k: ([r[k][j] for j in rng.integers(0, len(r[k]), len(r[k]))] if k != "chain" else r[k])
               for k in r} for r in rs]
        try:
            fb = fit(rs)
        except (np.linalg.LinAlgError, ValueError):
            continue
        boots.append(fb)
        bR.append(rhat(fb, grid))
    bR = np.array(bR)
    ci = lambda key: np.percentile([b[key] for b in boots], [2.5, 97.5])  # noqa: E731

    print(f"runs: {', '.join(ids)}   σ̂ from {a.ext}   n={a.n}   bootstrap={len(boots)}")
    print(f"Δ^ext(x) = {f['a_e']:+.3f} - {f['b_e']:.3f}·x   b_e 95% CI [{ci('b_e')[0]:.3f}, {ci('b_e')[1]:.3f}]"
          f"   zero at x = {f['x_ext0']:+.3f} [{ci('x_ext0')[0]:+.3f}, {ci('x_ext0')[1]:+.3f}]")
    print(f"V(x)     = {f['a_v']:+.3f} + {f['b_v']:.3f}·x   b_v 95% CI [{ci('b_v')[0]:.3f}, {ci('b_v')[1]:.3f}]")
    print("\n    x      σ̂      ĝ      R̂ (χ̂=1)   95% CI")
    R = rhat(f, grid)
    out_grid = []
    for i, x in enumerate(grid):
        de, v = f["a_e"] - f["b_e"] * x, f["a_v"] + f["b_v"] * x
        sig = f["b_e"] / de if de > 0 else float("nan")
        g = f["b_v"] / v if v > 0 else float("nan")
        col = bR[:, i]
        lo, hi = (np.nanpercentile(col, [2.5, 97.5]) if np.isfinite(col).mean() > 0.5 else (np.nan, np.nan))
        print(f"{x:+.3f}  {sig:6.3f}  {g:6.3f}   {R[i]:7.3f}   [{lo:.3f}, {hi:.3f}]")
        out_grid.append({"x": float(x), "sigma": sig, "g": g, "R": float(R[i]), "R_ci": [float(lo), float(hi)]})

    print("\nper chain: round, x_t, Δx_t, model-free Δx_{t+1}/Δx_t, R̂(x_t)")
    per = {}
    for rid, r in zip(ids, runs):
        c = r["chain"]
        ts = sorted(c)
        dx = {t: c[t] - c[t - 1] for t in ts if t >= 1}
        rows = []
        for t in ts:
            ratio = dx[t + 1] / dx[t] if t in dx and t + 1 in dx and abs(dx[t]) > 1e-9 else float("nan")
            rv = float(rhat(f, np.array([c[t]]))[0])
            rows.append({"round": t, "x": c[t], "dx": dx.get(t), "ratio": ratio, "R": rv})
        per[rid] = rows
        below = next((row["round"] for row in rows if not np.isnan(row["R"]) and row["R"] < 1), None)
        print(f"  {rid}: R̂ first < 1 at round {below}")
        for row in rows:
            d = f"{row['dx']:+.3f}" if row["dx"] is not None else "   -  "
            print(f"    {row['round']:2d}  {row['x']:+.3f}  {d}  {row['ratio']:+7.2f}  {row['R']:6.3f}")

    out = ROOT / "results" / f"rn_{a.ext}_{'+'.join(i.rsplit('-', 1)[-1] for i in ids)}.json"
    out.write_text(json.dumps({"run_ids": ids, "ext": a.ext, "fit": f, "grid": out_grid, "per_chain": per,
                               "chi": 1.0}, indent=1, default=float))
    print(f"\nwrote {out}")


if __name__ == "__main__":
    sys.exit(main())
