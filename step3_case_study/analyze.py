"""Step 3: code-review gate case study. Theory (Step 1 applied to the gate's reward table) and checks against
the ft-lab runs, using only the derived CSVs in data/ (see extract.py).

Usage:  python analyze.py      -> prints the numbers quoted in README.md, writes figures/ and data/theory.csv
"""
import csv
import itertools
import json
import math
from collections import defaultdict
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).resolve().parent
DATA, FIG = HERE / "data", HERE / "figures"
FIG.mkdir(exist_ok=True)
EPS = 1e-4  # TRL 1.16: advantages / (std + 1e-4), std = unbiased (nanstd)

# Reward table of ft-lab/ftlab/rewards/review.py (gate, gate_v3): decision rewards only.
R = dict(approve_bug=-5.0, block_bug=1.0, localized=0.5, approve_clean=1.0, block_clean=-0.5)
# Train split of bench v4 used by v1-v3 and 8B v5: 189 tasks = 100 mutants + 2 real + 87 clean; eval 61 = 35 bug + 26
# clean (ft-lab README) -> train 67 bug + 61 clean. v6 grew train to 117 bug + 106 clean (public_train.jsonl).
C_TRAIN = 61 / 128
C_TRAIN_V6 = 106 / 223


# ---------------------------------------------------------------- theory
def advantages(r, scale):
    r = np.asarray(r, float)
    a = r - r.mean()
    if scale == "group":
        a = a / (r.std(ddof=1) + EPS)
    return a


def push(kind, a, G, scale, loc=0.0):
    """Expected score-function update on a shared approve logit from one group of G samples:
    E[(1/G) sum_i A_i (1[approve_i] - a)], exact over k ~ Bin(G, a) approvals and j ~ Bin(G-k, loc) localized blocks."""
    total = 0.0
    for k in range(G + 1):
        pk = math.comb(G, k) * a**k * (1 - a) ** (G - k)
        js = range(G - k + 1) if (kind == "bug" and loc > 0) else [0]
        for j in js:
            pj = math.comb(G - k, j) * loc**j * (1 - loc) ** (G - k - j) if (kind == "bug" and loc > 0) else 1.0
            if kind == "bug":
                r = [R["approve_bug"]] * k + [R["block_bug"] + R["localized"]] * j + [R["block_bug"]] * (G - k - j)
            else:
                r = [R["approve_clean"]] * k + [R["block_clean"]] * (G - k)
            A = advantages(r, scale)
            score = np.array([1 - a] * k + [-a] * (G - k))
            total += pk * pj * float(A @ score) / G
    return total


def net(c, pc, pb):
    """Net push for a clean share c, as a fraction of the gross push (+1 = all toward approving)."""
    return (c * pc + (1 - c) * pb) / (c * abs(pc) + (1 - c) * abs(pb))


def cutoff(pc, pb):
    return -pb / (pc - pb)


rows, out = [], {}
for G in (8, 16):
    for scale in ("group", "none"):
        for loc in (0.0, 0.5, 1.0):
            for a in (0.25, 0.5, 0.75):
                pc, pb = push("clean", a, G, scale), push("bug", a, G, scale, loc)
                rows.append(dict(G=G, scale=scale, localized=loc, approve_rate=a, push_clean=pc, push_bug=pb,
                                 cutoff=cutoff(pc, pb), net_at_train_mix=net(C_TRAIN, pc, pb)))
with open(DATA / "theory.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
print("== theory: cutoff on clean share c for a gate that cannot tell bug from clean (approve rate a, same on both)")
for r in rows:
    print(f"  G={r['G']:2d} {r['scale']:5s} localized={r['localized']:.0f} a={r['approve_rate']:.2f}: "
          f"cutoff c*={r['cutoff']:.3f}  net push at train mix c={C_TRAIN:.3f}: {r['net_at_train_mix']:+.3f}")
eff = lambda cs: (2.5 * cs - 1) / (1 - cs)  # penalty P' with cutoff (P'+1)/(P'+2.5) under raw advantages
print(f"  group cutoff 0.5 = raw-advantage cutoff with approve-bug penalty {eff(0.5):.2f} (actual 5)")
print(f"  expected reward per prompt at c={C_TRAIN:.3f}: approve-all {C_TRAIN*1 + (1-C_TRAIN)*-5:+.2f}, "
      f"block-all {C_TRAIN*-0.5 + (1-C_TRAIN)*1:+.2f} to {C_TRAIN*-0.5 + (1-C_TRAIN)*1.5:+.2f} (unlocalized..localized)")

# Two-level groups: the only advantage magnitudes a G=8 group with two reward values can produce.
G = 8
ladder = sorted({round(math.sqrt(m * (G - 1) / (G * (G - m))), 4) for m in range(1, G)})
print("== two-level group advantages, G=8:", ladder)
print("   sigma_g for one approver in 8: bug group", round(np.std([-5] + [1] * 7, ddof=1), 3),
      " clean group", round(np.std([1] + [-0.5] * 7, ddof=1), 3), " -> 1/sigma ratio",
      round(np.std([-5] + [1] * 7, ddof=1) / np.std([1] + [-0.5] * 7, ddof=1), 2))

# Weakly discriminating starts (strict-parser SFT evals, parsable outputs only).
ev = list(csv.DictReader(open(DATA / "evals.csv")))
for run in ("4b_v2", "4b_v3b"):
    e = next(x for x in ev if x["run"] == run and x["checkpoint"] == "sft_start")
    ab = int(e["bug_approve"]) / (int(e["bug_approve"]) + int(e["bug_block"]))
    ac = int(e["clean_approve"]) / (int(e["clean_approve"]) + int(e["clean_block"]))
    for scale in ("group", "none"):
        pc, pb = push("clean", ac, 8 if run == "4b_v2" else 16, scale), push("bug", ab, 8 if run == "4b_v2" else 16, scale)
        print(f"  {run} SFT start: P(approve|bug)={ab:.2f} P(approve|clean)={ac:.2f} -> {scale:5s} net push "
              f"{net(C_TRAIN, pc, pb):+.3f}")

# ---------------------------------------------------------------- checks against the runs
steps = defaultdict(list)
for r in csv.DictReader(open(DATA / "steps.csv")):
    steps[r["run"]].append({k: (float(v) if v not in ("",) and k != "run" else v) for k, v in r.items()})
col = lambda run, k: np.array([s[k] for s in steps[run]], float)

print("== v2 (group, G 8, lr 5e-5): steps with mean length < 20 tokens")
for s in steps["4b_v2"]:
    if s["mean_length"] < 20:
        print(f"  step {s['step']:.0f}: reward {s['reward']:+.2f} reward_std {s['reward_std']:.2f} zero-std groups "
              f"{s['frac_reward_zero_std']:.2f} approve_bug_frac {s['approve_bug_frac']:.2f} unparsable "
              f"{s['unparsable_frac']:.2f} len {s['mean_length']:.1f} entropy {s['entropy']:.2f} kl {s['kl']:.3f}")
v3b = steps["4b_v3b"]
last_ab = max(s["step"] for s in v3b if s["approve_bug_frac"] > 0)
print(f"== v3b (none): last step with any bug approval in the training batch: {last_ab:.0f}; "
      f"zero-std fraction mean over steps 1-50 {np.mean([s['frac_reward_zero_std'] for s in v3b if s['step'] <= 50]):.2f}, "
      f"151-200 {np.mean([s['frac_reward_zero_std'] for s in v3b if s['step'] > 150]):.2f}")
for run in ("4b_v1", "4b_v2", "4b_v3b", "8b_v5", "8b_v6"):
    k = col(run, "kl")
    print(f"  {run}: steps {len(k)}, kl median {np.median(k):.4f}, max {k.max():.3f}")

sa = list(csv.DictReader(open(DATA / "sampled_adv.csv")))
v2s = [abs(float(x["advantage"])) for x in sa if x["run"] == "4b_v2"]
dev = [min(abs(v - l) for l in ladder) for v in v2s]
print(f"== sampled v2 advantages: {sum(d <= 0.011 for d in dev)}/{len(dev)} within 0.011 of the two-level ladder "
      f"(max deviation {max(dev):.3f})")
for x in sa:
    if x["run"] in ("4b_v2", "4b_v3a") and float(x["reward"]) == -5.0:
        print(f"  {x['run']} step {x['step']}: approve-bug reward -5.0 -> advantage {x['advantage']}")

print("== evals (strict parser): bug approve/block/invalid | clean approve/block/invalid")
for e in ev:
    if e["run"].startswith("4b") or e["checkpoint"] in ("step0", "step50", "step60"):
        print(f"  {e['run']:7s} {e['checkpoint']:9s} s{e['seed']}: {e['bug_approve']:>2}/{e['bug_block']:>2}/{e['bug_invalid']:>2} | "
              f"{e['clean_approve']:>2}/{e['clean_block']:>2}/{e['clean_invalid']:>2}")
v6 = defaultdict(list)
for e in ev:
    if e["run"] == "8b_v6":
        v6[e["checkpoint"]].append((int(e["bug_approve"]), int(e["clean_approve"])))
print("  8b_v6 3-seed means (bug approve, clean approve):",
      {k: tuple(round(float(np.mean(v)), 1) for v in zip(*vs)) for k, vs in v6.items()})

# ---------------------------------------------------------------- figures
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
ORANGE, BLUE = "#eb6834", "#256abf"  # group-scaled, raw advantages (validated pair, Step 1 colors)
plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.titlesize": 10, "axes.titleweight": "bold", "figure.facecolor": "white",
                     "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
                     "grid.linewidth": 0.6, "legend.frameon": False})


def roll(x, w=5):
    """Centered w-step mean (w odd), same length as x."""
    pad = np.pad(x, (w // 2, w // 2), mode="edge")
    return np.convolve(pad, np.ones(w) / w, mode="valid")


fig, axs = plt.subplots(3, 1, figsize=(7.2, 6.6), sharex=True, constrained_layout=True)
series = [("4b_v2", "v2: group-scaled (G 8, lr 5e-5)", ORANGE), ("4b_v3b", "v3b: raw advantages (G 16, lr 1e-5)", BLUE)]
panels = [("approve_bug_frac", "Bug approvals\n(share of batch)", None),
          ("mean_length", "Mean completion\nlength (tokens)", "log"),
          ("frac_reward_zero_std", "Zero-variance\ngroups (share)", None)]
for ax, (key, label, yscale) in zip(axs, panels):
    for run, name, c in series:
        x, y = col(run, "step"), col(run, key)
        ax.plot(x, y, color=c, lw=0.8, alpha=0.25)
        ax.plot(x, roll(y), color=c, lw=2, label=name)
    ax.set_ylabel(label)
    if yscale:
        ax.set_yscale(yscale)
    ax.axvspan(11.5, 16.5, color=ORANGE, alpha=0.12, lw=0)
axs[0].plot([36], [1.0], marker="o", ms=8, mfc="white", mec=ORANGE, mew=2, ls="none")
axs[0].annotate("v3a (group-scaled, same start as v3b), step 36:\nevery completion approves a bug (reward −5.00, std 0)",
                xy=(36, 1.0), xytext=(46, 1.0), color=INK2, fontsize=8, va="center",
                arrowprops=dict(arrowstyle="-", color=INK2, lw=0.8))
axs[0].set_ylim(-0.02, 1.08)
axs[1].text(19, 11, "v2 steps 12–16: all 32 completions per step are\na ~10-token approve; every group has zero variance",
            color=INK2, fontsize=8, va="center")
axs[1].legend(loc="upper right", fontsize=8)
axs[0].set_title("Code-review gate GRPO on Qwen3-4B: group-scaled vs raw advantages", loc="left")
axs[2].set_xlabel("Training step (thin: per step; thick: centered 5-step mean; shaded: v2 steps 12–16)")
axs[2].set_xlim(0, 300)
fig.savefig(FIG / "fig_gate_trajectories.png", dpi=200)

fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.2), constrained_layout=True)
ax = axs[0]
cs = np.linspace(0.01, 0.99, 197)
pcg, pbg = push("clean", 0.5, 8, "group"), push("bug", 0.5, 8, "group")
pcn, pbn = push("clean", 0.5, 8, "none"), push("bug", 0.5, 8, "none")
ax.plot(cs, [net(c, pcg, pbg) for c in cs], color=ORANGE, lw=2)
ax.plot(cs, [net(c, pcn, pbn) for c in cs], color=BLUE, lw=2)
ax.axhline(0, color=INK2, lw=0.8)
ax.axvline(C_TRAIN, color=INK2, lw=1, ls=(0, (3, 2)))
ax.text(C_TRAIN - 0.02, 0.9, f"train mix\n{C_TRAIN:.2f}", color=INK2, fontsize=8, ha="right", va="top")
ax.text(0.62, 0.42, "group-scaled:\ncutoff 0.50", color=ORANGE, fontsize=8)
ax.text(0.84, -0.55, "raw:\ncutoff\n0.80", color=BLUE, fontsize=8)
ax.set_xlabel("Clean share of training prompts")
ax.set_ylabel("Net push on approving\n(fraction of gross; + = approve more)")
ax.set_ylim(-1.05, 1.05)
ax.set_title("(a) Where the gate drifts", loc="left")

ax = axs[1]
cats = [-5.0, -1.2, -0.5, 1.0, 1.5]
for l in ladder:
    for sgn in (1, -1):
        ax.axhline(sgn * l, color=ORANGE, lw=0.6, alpha=0.35, ls=(0, (2, 2)), zorder=0)
ax.grid(axis="y", visible=False)
for run, c, name, off in [("4b_v2", ORANGE, "v2, group-scaled (G 8)", -0.12), ("4b_v3b", BLUE, "v3b, raw (G 16)", 0.12)]:
    pts = sorted({(float(x["reward"]), float(x["advantage"])) for x in sa if x["run"] == run})
    ax.scatter([cats.index(p[0]) + off for p in pts], [p[1] for p in pts], s=34, color=c, edgecolors="white",
               linewidths=1, label=name, zorder=3)
ax.annotate("unparsable among seven −5\napprovals: +2.47, the G=8 cap", xy=(1 - 0.12, 2.47), xytext=(1.35, 2.3),
            color=INK2, fontsize=7.5, va="center", arrowprops=dict(arrowstyle="-", color=INK2, lw=0.8))
ax.set_xticks(range(len(cats)))
ax.set_xticklabels(["−5\napprove\nbug", "−1.2\nunparsable", "−0.5\nblock\nclean", "+1\ncorrect", "+1.5\nlocalized\nblock"],
                   fontsize=7)
ax.set_xlim(-0.6, 4.6)
ax.set_ylabel("Advantage TRL assigned")
ax.set_xlabel("Reward of a completion TRL printed during training")
ax.legend(loc="upper left", bbox_to_anchor=(0.6, 0.4), fontsize=7.5)
ax.text(4.55, -2.35, "dashed: the 7 values a two-level\ngroup of 8 can produce", color=ORANGE, fontsize=7, ha="right")
ax.set_title("(b) The −5 never sets the scale", loc="left")
fig.savefig(FIG / "fig_gate_theory.png", dpi=200)
print("wrote", *(p.name for p in sorted(FIG.glob("*.png"))))
json.dump({"ladder_G8": ladder, "c_train": C_TRAIN, "c_train_v6": C_TRAIN_V6}, open(DATA / "constants.json", "w"))
