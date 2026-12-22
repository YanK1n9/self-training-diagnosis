"""Multiplicative gain model (2026-12-15): does  data value × plasticity  predict the chain's gains?

  python -m analysis.gain_model

Why: R̂ = χ̂·ĝ/σ̂ (analysis.rn) is a ratio of log-slopes. It fell below 1 at round 3-5 while every
STaR chain kept growing to round 12, so as defined it does not mark where growth stops. This tests
the direct alternative: predict the size of each chain step from the two measured gains,

    Δx̂_t = k · V(x_{t-1}) · P(x_{t-1})

  V : data value, swap gain (round-t data on a fresh LoRA over the base model, vs x_0)
  P : plasticity, the 8B hard external dose applied to adapter_{t-1} (x after - x_{t-1})
  k : one free scale, shared by all chains

Growth stops where V or P reaches zero, so the model predicts the plateau x* = first zero of V·P.

Two versions:
  pointwise : V_t and P_{t-1} measured on that same chain (noisy, ~0.1-0.2 per point)
  smooth    : V_c(x) linear per condition (fresh / fixed / mv), P(x) linear pooled over all chains
              (P depends on x and not on the condition, 2026-12-11). The smooth model is iterated
              from x_0 to give a whole trajectory, scored against chains it was not fitted on
              (fresh s2, s3 have no interventions) and per condition.
Baselines: V only, P only, constant step.  k is fitted leave-one-chain-out for the scores.
Writes results/gain_model.json.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
EXT = "ext-Qwen3-8B-hard"
RUNS = {
    "fresh": ["Qwen3-0.6B-star-fresh-s0", "Qwen3-0.6B-star-fresh-s1"],
    "fixed": ["Qwen3-0.6B-star-fixed-s0", "Qwen3-0.6B-star-fixed-s1"],
    "mv": ["Qwen3-0.6B-mv-fresh-s0", "Qwen3-0.6B-mv-fresh-s1"],
}
HELDOUT = {"fresh": ["Qwen3-0.6B-star-fresh-s2", "Qwen3-0.6B-star-fresh-s3"]}


def load(rid: str) -> dict:
    d = json.loads((ROOT / "results" / f"matched_x_{rid}_n32.json").read_text())
    x = {int(t): v["x"] for t, v in d["chain"].items()}
    iv = d["interventions"]
    rows = []
    for t in sorted(x):
        if t < 1:
            continue
        s, e = iv.get(f"swap_r{t:02d}"), iv.get(f"{EXT}_r{t-1:02d}")
        if s and e:
            rows.append({"t": t, "x_prev": x[t - 1], "dx": x[t] - x[t - 1],
                         "V": s["x"] - x[0], "P": e["x"] - x[t - 1]})
    return {"x": x, "rows": rows}


def line(xs, ys):
    b, a = np.polyfit(xs, ys, 1)
    return float(a), float(b)


def k_fit(feat, dx):
    feat, dx = np.asarray(feat), np.asarray(dx)
    return float(feat @ dx / (feat @ feat))


def main() -> None:
    data = {rid: load(rid) for c in RUNS for rid in RUNS[c]}
    out = {}

    # --- pointwise, leave-one-chain-out k
    feats = {"V*P": lambda r: r["V"] * r["P"], "V": lambda r: r["V"], "P": lambda r: r["P"],
             "const": lambda r: 1.0}
    print("pointwise step prediction, k fitted leave-one-chain-out")
    print(f"{'model':6s} {'R2':>6s} {'corr':>6s}   per-condition mean obs / pred")
    pw = {}
    for name, f in feats.items():
        obs, pred, cond = [], [], []
        for c in RUNS:
            for rid in RUNS[c]:
                train = [r for o in data if o != rid for r in data[o]["rows"]]
                k = k_fit([f(r) for r in train], [r["dx"] for r in train])
                for r in data[rid]["rows"]:
                    obs.append(r["dx"]); pred.append(k * f(r)); cond.append(c)
        obs, pred, cond = map(np.array, (obs, pred, cond))
        r2 = 1 - ((obs - pred) ** 2).sum() / ((obs - obs.mean()) ** 2).sum()
        cc = float(np.corrcoef(obs, pred)[0, 1]) if pred.std() > 0 else float("nan")
        per = {c: (round(float(obs[cond == c].mean()), 3), round(float(pred[cond == c].mean()), 3)) for c in RUNS}
        pw[name] = {"R2": round(float(r2), 3), "corr": round(cc, 3), "per_cond": per}
        print(f"{name:6s} {r2:+6.2f} {cc:+6.2f}   " + "  ".join(f"{c} {o:+.3f}/{p:+.3f}" for c, (o, p) in per.items()))
    out["pointwise"] = pw

    # --- smooth model: P(x) pooled, V_c(x) per condition
    allr = [r for d in data.values() for r in d["rows"]]
    a_p, b_p = line([r["x_prev"] for r in allr], [r["P"] for r in allr])
    vfit = {c: line([r["x_prev"] for rid in RUNS[c] for r in data[rid]["rows"]],
                    [r["V"] for rid in RUNS[c] for r in data[rid]["rows"]]) for c in RUNS}
    k = k_fit([(vfit[c][0] + vfit[c][1] * r["x_prev"]) * (a_p + b_p * r["x_prev"])
               for c in RUNS for rid in RUNS[c] for r in data[rid]["rows"]],
              [r["dx"] for c in RUNS for rid in RUNS[c] for r in data[rid]["rows"]])
    print(f"\nsmooth: P(x) = {a_p:+.3f} {b_p:+.3f}x  (zero at x = {-a_p/b_p:+.2f});  k = {k:.3f}")
    sm = {"P": [a_p, b_p], "k": k, "cond": {}}
    xs = np.linspace(-3, 1, 4001)
    for c in RUNS:
        a_v, b_v = vfit[c]
        g = k * (a_v + b_v * xs) * (a_p + b_p * xs)
        # plateau: first zero of the step function above the chains' start
        rids = RUNS[c] + HELDOUT.get(c, [])
        x0 = float(np.mean([data[r]["x"][0] if r in data else load_chain(r)[0] for r in rids]))
        traj = [x0]
        for _ in range(12):
            xx = traj[-1]
            traj.append(xx + k * (a_v + b_v * xx) * (a_p + b_p * xx))
        obs = np.array([[ (data[r]["x"] if r in data else load_chain(r))[t] for t in range(13)] for r in rids])
        held = np.array([load_chain(r) for r in HELDOUT.get(c, [])]) if c in HELDOUT else None
        zero = xs[np.where(np.diff(np.sign(g)) != 0)[0]]
        xstar = [round(float(z), 2) for z in zero]
        rmse = float(np.sqrt(((obs.mean(0) - np.array(traj)) ** 2).mean()))
        sm["cond"][c] = {"V": [a_v, b_v], "zeros_of_step": xstar, "traj_pred": [round(v, 3) for v in traj],
                         "traj_obs_mean": [round(float(v), 3) for v in obs.mean(0)], "rmse": round(rmse, 3)}
        print(f"\n{c:5s} V(x) = {a_v:+.3f} {b_v:+.3f}x   step zeros at x = {xstar}   traj RMSE {rmse:.3f}")
        print("  round " + " ".join(f"{t:6d}" for t in range(0, 13, 2)))
        print("  pred  " + " ".join(f"{traj[t]:+6.2f}" for t in range(0, 13, 2)))
        print("  obs   " + " ".join(f"{obs.mean(0)[t]:+6.2f}" for t in range(0, 13, 2)) + f"   (n={len(rids)})")
        if held is not None:
            print("  held  " + " ".join(f"{held.mean(0)[t]:+6.2f}" for t in range(0, 13, 2)) + "   (seeds without interventions)")
            sm["cond"][c]["traj_heldout_mean"] = [round(float(v), 3) for v in held.mean(0)]
    out["smooth"] = sm
    (ROOT / "results" / "gain_model.json").write_text(json.dumps(out, indent=1))


def load_chain(rid: str) -> list[float]:
    d = json.loads((ROOT / "results" / f"matched_x_{rid}_n32.json").read_text())
    return [d["chain"][str(t)]["x"] for t in range(13)]


if __name__ == "__main__":
    main()
