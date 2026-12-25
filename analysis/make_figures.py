"""Figures in docs/ and every headline number in README.md, from results/ only (no GPU).

  python -m analysis.make_figures
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
BLUE, ORANGE, AQUA, VIOLET = "#257de0", "#f47230", "#00b894", "#6a4ce2"
INK, MUTED, GRID = "#191919", "#666666", "#e7e7e7"
EXT = "ext-Qwen3-8B-hard"
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#c2c2c2", "axes.labelcolor": MUTED, "xtick.color": MUTED,
                     "ytick.color": MUTED, "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID,
                     "axes.axisbelow": True, "axes.titlesize": 11, "axes.titlelocation": "left",
                     "legend.frameon": False, "legend.labelcolor": MUTED, "lines.linewidth": 2})


def load(run: str) -> dict:
    d = json.loads((ROOT / "results" / f"matched_x_{run}_n32.json").read_text())
    ch = {int(t): v for t, v in d["chain"].items()}
    iv = d["interventions"]
    x = {t: v["x"] for t, v in ch.items()}
    return {"p": {t: v["mean_p"] for t, v in ch.items()}, "x": x, "n_iv": len(iv),
            "V": {t: iv[f"swap_r{t:02d}"]["x"] - x[0] for t in x if f"swap_r{t:02d}" in iv},
            "after": {t: iv[f"{EXT}_r{t:02d}"]["x"] for t in x if f"{EXT}_r{t:02d}" in iv}}


def line(ax, d, color, label=None, ls="-"):
    ax.plot(list(d), list(d.values()), color=color, ls=ls, label=label, solid_capstyle="round")


def delta(v: dict) -> float:
    """Points gained: mean accuracy of rounds 6-8 minus round 0."""
    return 100 * (sum(v["acc"][6:9]) / 3 - v["acc"][0])


def save(fig, name):
    fig.tight_layout()
    fig.savefig(ROOT / "docs" / name, dpi=160, facecolor="white")
    plt.close(fig)


def main() -> None:
    S06 = [load(f"Qwen3-0.6B-star-fresh-s{s}") for s in range(4)]
    FIX = [load(f"Qwen3-0.6B-star-fixed-s{s}") for s in range(2)]
    M06 = [load(f"Qwen3-0.6B-mv-fresh-s{s}") for s in range(2)]
    S17, M17 = load("Qwen3-1.7B-star-fresh-s0"), load("Qwen3-1.7B-mv-fresh-s0")
    sv = json.loads((ROOT / "results" / "selection_and_votes.json").read_text())

    fig, axs = plt.subplots(1, 2, figsize=(9, 3.6), sharey=True)
    for ax, star, mv, name in ((axs[0], S06, M06, "Qwen3-0.6B (4 / 2 seeds)"), (axs[1], [S17], [M17], "Qwen3-1.7B (1 seed)")):
        for i, r in enumerate(star):
            line(ax, r["p"], BLUE, None if i else "verifier-filtered (STaR)")
        for i, r in enumerate(mv):
            line(ax, r["p"], ORANGE, None if i else "majority vote")
        ax.set(title=name, xlabel="self-training round", ylim=(0, 0.8), xlim=(0, 20))
        ax.set_xticks(range(0, 21, 4))
    axs[0].set_ylabel("mean per-sample accuracy")
    axs[0].legend(loc="upper left")
    save(fig, "1_trajectories.png")

    fig, axs = plt.subplots(1, 2, figsize=(9, 3.6), sharey=True)
    for s, (ax, r) in enumerate(zip(axs, M06)):
        ax.axhline(0, color="#c2c2c2", lw=1)
        line(ax, {t: r["after"][t] - r["x"][t] for t in r["after"]}, AQUA, "gain from trusted 8B data")
        line(ax, r["V"], VIOLET, "value of the round's own data")
        ax.set(title=f"0.6B majority vote, seed {s}", xlabel="self-training round", ylim=(-1, 2.9))
        ax.set_xticks(range(0, 13, 3))
    axs[0].set_ylabel("change in capability x (logit)")
    axs[0].legend(loc="upper left", ncols=1, fontsize=9)
    save(fig, "2_diagnosis.png")

    fig, ax = plt.subplots(figsize=(6.2, 3.6))
    unan = {}
    for run, v in sv["votes"].items():
        unan[run] = {int(t): b["16"][1] / b["16"][0] for t, b in v.items()}
    for i in range(2):
        line(ax, unan[f"Qwen3-0.6B-mv-fresh-s{i}"], ORANGE, None if i else "Qwen3-0.6B (2 seeds)")
    line(ax, unan["Qwen3-1.7B-mv-fresh-s0"], ORANGE, "Qwen3-1.7B (1 seed)", ls="--")
    ax.set(title="Accuracy of answers all 16 samples agree on", xlabel="self-training round", ylim=(0, 1.05), ylabel="fraction correct")
    ax.set_xticks(range(1, 13))
    ax.legend(loc="lower left")
    save(fig, "3_unanimous_votes.png")

    fig, axs = plt.subplots(1, 2, figsize=(9, 3.6), sharey=True)
    for ax, runs, name in ((axs[0], S06[:2], "Qwen3-0.6B (2 seeds)"), (axs[1], [S17], "Qwen3-1.7B (1 seed)")):
        for i, r in enumerate(runs):
            line(ax, r["x"], BLUE, None if i else "self-training chain")
            line(ax, r["after"], AQUA, None if i else "same checkpoint + trusted 8B data")
        ax.set(title=name, xlabel="self-training round", xlim=(0, 20))
        ax.set_xticks(range(0, 21, 4))
    axs[0].set_ylabel("capability x (logit)")
    axs[1].legend(loc="lower right", fontsize=9)
    save(fig, "4_external_dose.png")

    bv = json.loads((ROOT / "results" / "benchmark_verdicts.json").read_text())
    d = lambda arm, fam: [delta(bv[f"0.6B-{arm.format(s)}"][fam]) for s in (0, 1)]  # noqa: E731

    def dots(ax, rows, fam, title):
        for i, (name, arm, hl) in enumerate(rows):
            v = d(arm, fam)
            ax.plot(v, [i, i], color=BLUE if hl else "#8f8f8f", lw=2, marker="o", ms=8, mec="white", mew=1)
            ax.annotate(f"{v[0]:+.1f} / {v[1]:+.1f}", (1.02, i), xycoords=("axes fraction", "data"), va="center", fontsize=9, color=MUTED)
        ax.axvline(0, color="#8f8f8f", lw=1)
        ax.set(title=title, xlabel="change from round 0, points (dot = seed)", ylim=(len(rows) - 0.5, -0.5))
        ax.set_yticks(range(len(rows)), [r[0] for r in rows])
        ax.grid(False, axis="y")
        ax.grid(True, axis="x")

    fig, axs = plt.subplots(1, 2, figsize=(11, 3.4))
    dots(axs[0], [("verifier-filtered, lr 1e-4", "star-fresh-s{}-bench", False), ("+ samples drawn at T=1", "star-fresh-s{}-bench-t1", False),
                  ("+ no filter", "self-fresh-s{}-bench", False), ("+ samples from base model", "star-fresh-s{}-bench-base", True),
                  ("+ lr 3e-5", "star-fresh-s{}-bench-lr3", True)], "math", "MATH: one change at a time")
    axs[0].set_xlim(-11, 5)
    dots(axs[1], [("100% labels", "star-fresh-s{}-bench-lr3", False), ("10% labels only", "lab-fresh-s{}-bench-lr3", True),
                  ("10% labels + gated votes", "gate-fresh-s{}-bench-lr3", False), ("majority vote, no labels", "mv-fresh-s{}-bench-lr3", False)],
         "all", "GSM8K + MATH: label budget at lr 3e-5")
    axs[1].set_xlim(-2, 5)
    save(fig, "5_benchmarks.png")

    low = json.loads((ROOT / "results" / "synth_low_lr_mv.json").read_text())
    fig, axs = plt.subplots(1, 2, figsize=(9, 3.6))
    for i in range(2):
        r = low[f"Qwen3-0.6B-mv-fresh-s{i}-lr3"]
        line(axs[0], {t: 100 * p for t, p in M06[i]["p"].items()}, ORANGE, None if i else "lr 1e-4 (2 seeds)")
        axs[0].plot([int(t) for t in r["acc"]], [100 * p for p in r["acc"].values()], color=VIOLET, ls="--", marker="o", ms=5,
                    label=None if i else "lr 3e-5 (2 seeds, dots = evaluated rounds)")
        line(axs[1], {t: 100 * p for t, p in unan[f"Qwen3-0.6B-mv-fresh-s{i}"].items()}, ORANGE)
        line(axs[1], {int(t): 100 * c / n for t, (n, c) in r["unanimous"].items()}, VIOLET, ls="--")
    axs[0].set(title="Majority vote: accuracy (%)", xlabel="self-training round", ylim=(0, 40), xticks=range(0, 13, 3))
    axs[1].set(title="Accuracy of unanimous answers (%)", xlabel="self-training round", ylim=(0, 105), xticks=range(0, 13, 3))
    axs[0].legend(loc="lower left")
    save(fig, "6_vote_learning_rate.png")

    pc = lambda v: f"{100 * v:.1f}%"  # noqa: E731
    for n, rs in (("0.6B star", S06), ("0.6B fixed", FIX), ("0.6B mv", M06), ("1.7B star", [S17]), ("1.7B mv", [M17])):
        for s, r in enumerate(rs):
            T = max(r["p"])
            print(f"{n} s{s}: acc {pc(r['p'][0])} -> r12 {pc(r['p'][12])} -> r{T} {pc(r['p'][T])}; x {r['x'][0]:+.2f} -> {r['x'][12]:+.2f} -> {r['x'][T]:+.2f}"
                  + (f"; V {min(r['V'].values()):+.2f}..{max(r['V'].values()):+.2f} mean {sum(r['V'].values())/len(r['V']):+.2f}, ext gain "
                     f"{min(r['after'][t]-r['x'][t] for t in r['after']):+.2f}..{max(r['after'][t]-r['x'][t] for t in r['after']):+.2f}" if r["V"] else ""))
    for run, u in unan.items():
        b, sel = sv["votes"][run], sv["selection"][run]
        print(run, "unanimous", [f"r{t} {pc(u[t])} (n={b[str(t)]['16'][0]})" for t in (1, 6, 12)],
              "training-data precision", [pc(sel[str(t)]["data_precision"]) for t in (1, 12)])
    for r, v in bv.items():
        print(f"benchmark {r}: all {delta(v['all']):+.1f}, gsm8k {delta(v['gsm8k']):+.1f}, math {delta(v['math']):+.1f} points; "
              f"unanimous r1 {pc(v['unanimous_r1']['acc'])}, r8 {pc(v['unanimous_r8']['acc'])}")
    for r, v in low.items():
        print(f"synthetic {r}: {v['delta_pp']:+.2f} points; data precision {pc(v['data_precision']['1'])} -> {pc(v['data_precision']['12'])}; "
              f"unanimous {pc(v['unanimous']['1'][1] / v['unanimous']['1'][0])} -> {pc(v['unanimous']['12'][1] / v['unanimous']['12'][0])}")
    allr = S06 + FIX + M06 + [S17, M17]
    nov = sum(1 for _ in (ROOT / "results" / "novelty.jsonl").open())
    print("chains", len(allr), "rounds", sum(max(r["p"]) for r in allr), "interventions", sum(r["n_iv"] for r in allr) + nov)


if __name__ == "__main__":
    main()
