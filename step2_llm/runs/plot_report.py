"""Report figure for Step 2: training-batch answer rate per step.

(a) the six main runs (group / batch / none, seeds 42 and 43); (b) the `none` follow-ups next to the all-tier run.
Reads results_t0s/runs/*/step_metrics.jsonl and results_t0s/followups/*/step_metrics.jsonl.

Usage:  python plot_report.py   -> results_t0s/fig_step2_answer_rate.png
"""
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

R = Path(__file__).resolve().parent / "results_t0s"
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.titlesize": 10, "axes.titleweight": "bold", "figure.facecolor": "white",
                     "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
                     "grid.linewidth": 0.6})


def curve(path):
    rows = [json.loads(l) for l in open(path)]
    x = np.array([r["step"] for r in rows])
    y = np.array([r["answer_rate"] for r in rows])
    pad = np.pad(y, (2, 2), mode="edge")  # centered 5-step mean
    return x, np.convolve(pad, np.ones(5) / 5, mode="valid")


fig, axs = plt.subplots(1, 2, figsize=(7.05, 2.75), constrained_layout=True, sharey=True)
ax = axs[0]
rules = [("group", "#eb6834"), ("batch", "#256abf"), ("none", "#00a888")]
ends = {}
for rule, c in rules:
    for seed, ls in (("42", "-"), ("43", (0, (3, 2)))):
        x, y = curve(R / "runs" / f"{rule}_s{seed}" / "step_metrics.jsonl")
        ax.plot(x, y, color=c, lw=1.6, ls=ls)
        ends[(rule, seed)] = y[-1]
ax.set_title("(a) Main runs", loc="left")
ax.set_xlabel("Training step")
ax.set_ylabel("Answer rate (training batch)")
ax.set_xlim(0, 228)
ax.set_ylim(-0.02, 1.02)
for rule, c in rules:  # direct labels at the right edge, nudged apart
    yl = {"group": 0.86, "batch": 0.52, "none": 0.08}[rule]
    ax.text(203, yl, rule, color=c, fontsize=8.5, fontweight="bold", va="center")
ax.text(4, 0.95, "solid: seed 42   dashed: seed 43", color=INK2, fontsize=7.5)

ax = axs[1]
fol = [("runs/none_s42", "all tiers", "#00a888", 0.05),
       ("followups/none_t0only_s42", "T0 only", "#6a4ce2", 0.93),
       ("followups/none_t0t5_s42", "T0 + T5", "#d28e05", 0.50),
       ("followups/none_p2_s42", "penalty 2", "#ee7fac", 0.33)]
for p, name, c, yl in fol:
    x, y = curve(R / p / "step_metrics.jsonl")
    ax.plot(x, y, color=c, lw=1.6)
    ax.text(x[-1] + 3, yl, name, color=INK, fontsize=8, va="center")
    ax.plot([x[-1]], [y[-1]], marker="o", ms=4, color=c)
ax.set_title("(b) Follow-ups, none, seed 42", loc="left")
ax.set_xlabel("Training step")
ax.set_xlim(0, 250)
out = R / "fig_step2_answer_rate.png"
fig.savefig(out, dpi=220)
print("wrote", out, {k: round(v, 2) for k, v in ends.items()})
