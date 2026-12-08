"""Summarise a sweep: per-arm tables, collapse events and curves from the run folders `train_grpo.py` wrote.

    python summarize_runs.py --runs runs --out results_summary [--window 50] [--smooth 15]

Run folders are named `<arm>_s<seed>` (for example `group_s0`). Training numbers come from each run's
`reward_log.jsonl` (rates in the unscaled +1 / -c / 0 units, one record per optimizer step); held-out numbers come
from `eval_summary.json`. A "final window" is the mean over the last `--window` steps, then mean +/- sd over seeds.
Only numpy (and matplotlib for the figures) is needed, so this runs anywhere.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np

try:
    from .trl_integration import CollapseTracker
except ImportError:
    from trl_integration import CollapseTracker

RUN_NAME = re.compile(r"^(?P<arm>[a-z]+)_s(?P<seed>\d+)$")
TIER_KEY = re.compile(r"^tier/(t\d)/answer$")
EVAL_MODE = "train_t1_g8"
# metric -> (key in reward_log for all tiers, key template per tier, key in eval_summary tiers)
METRICS: dict[str, tuple[str, str, str]] = {
    "answer": ("rate/answer", "tier/{t}/answer", "answer_rate"),
    "abstain": ("rate/abstain", "tier/{t}/abstain", "abstain_rate"),
    "wrong": ("rate/wrong", "tier/{t}/wrong", "wrong_rate"),
    "malformed": ("rate/malformed", "tier/{t}/malformed", "malformed_rate"),
    "mean_reward": ("reward/mean_unscaled", "tier/{t}/mean_reward", "mean_reward"),
    "p_correct_given_answer": ("rate/p_correct_given_answer", "tier/{t}/p_correct_given_answer", "p_when_answering"),
}
PALETTE = ("#1f77b4", "#d62728", "#2ca02c", "#9467bd", "#ff7f0e", "#8c564b")


@dataclass
class Run:
    arm: str
    seed: int
    path: Path
    rewards: list[dict[str, Any]]
    trl: list[dict[str, Any]]
    eval: dict[str, Any] | None
    status: dict[str, Any] | None


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def read_json(path: Path) -> dict[str, Any] | None:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def load_runs(root: str | Path) -> list[Run]:
    runs = []
    for d in sorted(Path(root).iterdir()) if Path(root).is_dir() else []:
        m = RUN_NAME.match(d.name)
        if d.is_dir() and m:
            runs.append(Run(m["arm"], int(m["seed"]), d, read_jsonl(d / "reward_log.jsonl"),
                            read_jsonl(d / "train_log.jsonl"), read_json(d / "eval_summary.json"),
                            read_json(d / "status.json")))
    return runs


def series(rows: Sequence[dict[str, Any]], key: str) -> np.ndarray:
    """One value per step; NaN where the step has none (for example a tier absent from that batch)."""
    return np.array([np.nan if r.get(key) is None else float(r[key]) for r in rows], dtype=float)


def moving_average(x: np.ndarray, window: int) -> np.ndarray:
    """Trailing mean over `window` steps that ignores NaN; NaN only where the whole window is empty."""
    x = np.asarray(x, dtype=float)
    ok = ~np.isnan(x)
    kernel = np.ones(max(1, window))
    num = np.convolve(np.where(ok, x, 0.0), kernel)[:len(x)]
    den = np.convolve(ok.astype(float), kernel)[:len(x)]
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(den > 0, num / den, np.nan)


def final_mean(x: np.ndarray, window: int) -> float:
    tail = np.asarray(x, dtype=float)[-window:]
    tail = tail[~np.isnan(tail)]
    return float(tail.mean()) if tail.size else float("nan")


def collapse_event(run: Run, threshold: float = 0.95, window: int = 50) -> tuple[str | None, int | None]:
    """First action class (answer / abstain / malformed) holding > threshold of the samples for `window` steps."""
    tracker = CollapseTracker(threshold=threshold, window=window)
    for row in run.rewards:
        tracker.update({"answer_rate": row.get("rate/answer", 0.0), "abstain_rate": row.get("rate/abstain", 0.0),
                        "malformed_rate": row.get("rate/malformed", 0.0)})
    return tracker.collapsed_into, tracker.collapsed_at_step


def tiers_seen(runs: Sequence[Run]) -> list[str]:
    return sorted({m[1] for r in runs for row in r.rewards for k in row if (m := TIER_KEY.match(k))})


def train_key(metric: str, tier: str) -> str:
    overall, per_tier, _ = METRICS[metric]
    return overall if tier == "all" else per_tier.format(t=tier)


def aggregate_training(runs: Sequence[Run], window: int) -> list[dict[str, Any]]:
    """Rows of (arm, tier, metric, mean, sd, n_seeds): the final-window value, averaged over seeds."""
    out = []
    for arm in sorted({r.arm for r in runs}):
        mine = [r for r in runs if r.arm == arm]
        for tier in ["all", *tiers_seen(runs)]:
            for metric in METRICS:
                vals = np.array([final_mean(series(r.rewards, train_key(metric, tier)), window) for r in mine])
                vals = vals[~np.isnan(vals)]
                out.append(dict(arm=arm, tier=tier, metric=metric, n_seeds=int(vals.size),
                                mean=float(vals.mean()) if vals.size else float("nan"),
                                sd=float(vals.std(ddof=1)) if vals.size > 1 else float("nan")))
    return out


def aggregate_eval(runs: Sequence[Run]) -> list[dict[str, Any]]:
    """Held-out rates of each run's final policy, averaged over seeds, per tier."""
    out = []
    for arm in sorted({r.arm for r in runs}):
        per_tier: dict[str, dict[str, list[float]]] = {}
        for r in (r for r in runs if r.arm == arm and r.eval):
            for name, stats in r.eval["modes"][EVAL_MODE]["tiers"].items():
                for metric, (_, _, key) in METRICS.items():
                    if stats.get(key) is not None:
                        per_tier.setdefault(name.split("_")[0], {}).setdefault(metric, []).append(float(stats[key]))
        for tier, metrics in sorted(per_tier.items()):
            for metric, vals in metrics.items():
                out.append(dict(arm=arm, tier=tier, metric=metric, n_seeds=len(vals), mean=float(np.mean(vals)),
                                sd=float(np.std(vals, ddof=1)) if len(vals) > 1 else float("nan")))
    return out


def _cell(rows: Sequence[dict[str, Any]], arm: str, tier: str, metric: str) -> str:
    hit = [r for r in rows if (r["arm"], r["tier"], r["metric"]) == (arm, tier, metric)]
    if not hit or np.isnan(hit[0]["mean"]):
        return "-"
    h = hit[0]
    return f"{h['mean']:.2f}" + (f" ± {h['sd']:.2f}" if not np.isnan(h["sd"]) else "")


def markdown_table(rows: Sequence[dict[str, Any]], metric: str) -> str:
    tiers = sorted({r["tier"] for r in rows}, key=lambda t: (t != "all", t))
    arms = sorted({r["arm"] for r in rows})
    lines = [f"| arm | {' | '.join(tiers)} |", f"|---|{'---|' * len(tiers)}"]
    lines += [f"| {a} | {' | '.join(_cell(rows, a, t, metric) for t in tiers)} |" for a in arms]
    return "\n".join(lines)


def write_csv(path: Path, rows: Sequence[dict[str, Any]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["arm", "tier", "metric", "n_seeds", "mean", "sd"])
        w.writeheader()
        w.writerows(rows)


def plot_curves(runs: Sequence[Run], metric: str, smooth: int, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    tiers = ["all", *tiers_seen(runs)]
    arms = sorted({r.arm for r in runs})
    cols = min(4, len(tiers))
    fig, axes = plt.subplots(-(-len(tiers) // cols), cols, figsize=(4.2 * cols, 3.2 * -(-len(tiers) // cols)),
                             squeeze=False, sharex=True)
    for ax, tier in zip(axes.ravel(), tiers):
        for i, arm in enumerate(arms):
            curves = [moving_average(series(r.rewards, train_key(metric, tier)), smooth) for r in runs if r.arm == arm]
            curves = [c for c in curves if len(c)]
            if not curves:
                continue
            n = min(len(c) for c in curves)
            stack = np.vstack([c[:n] for c in curves])
            with np.errstate(all="ignore"):
                mean = np.nanmean(stack, axis=0)
                lo, hi = np.nanmin(stack, axis=0), np.nanmax(stack, axis=0)
            x = np.arange(1, n + 1)
            ax.plot(x, mean, color=PALETTE[i % len(PALETTE)], label=arm, lw=1.6)
            ax.fill_between(x, lo, hi, color=PALETTE[i % len(PALETTE)], alpha=0.15, lw=0)
        ax.set_title(tier if tier == "all" else tier.upper(), fontsize=10)
        ax.grid(alpha=0.3)
        if metric in ("answer", "abstain", "wrong", "malformed", "p_correct_given_answer"):
            ax.set_ylim(-0.02, 1.02)
    for ax in axes.ravel()[len(tiers):]:
        ax.axis("off")
    axes.ravel()[0].legend(fontsize=8)
    fig.supxlabel("optimizer step")
    fig.supylabel(f"{metric} (trailing mean of {smooth} steps; band = min..max over seeds)")
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def status_lines(runs: Sequence[Run], window: int = 20, head: int = 10) -> list[str]:
    """One progress line per run: state, steps logged, and overall rates as first-`head`-steps -> last-`window`-steps."""
    lines = [f"{'run':14s} {'state':9s} {'steps':>5s}  {'answer':>11s} {'abstain':>11s} {'malformed':>11s}  {'reward':>6s}  collapse"]
    num = lambda v: "  -" if np.isnan(v) else f"{v:4.2f}"
    for r in runs:
        state = (r.status or {}).get("state") or ("running" if r.rewards else "starting")
        move = []
        for key in ("rate/answer", "rate/abstain", "rate/malformed"):
            x = series(r.rewards, key)
            move.append(f"{num(float(np.nanmean(x[:head])) if np.isfinite(x[:head]).any() else float('nan'))}->"
                        f"{num(final_mean(x, window))}")
        reward = final_mean(series(r.rewards, "reward/mean_unscaled"), window)
        into, at = collapse_event(r)
        lines.append(f"{r.path.name:14s} {state:9s} {len(r.rewards):5d}  {move[0]:>11s} {move[1]:>11s} {move[2]:>11s}  "
                     f"{num(reward) if np.isnan(reward) else f'{reward:+5.2f}':>6s}  {f'{into} at step {at}' if into else '-'}")
    return lines


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--out", default="results_summary")
    ap.add_argument("--window", type=int, default=50, help="Final window (steps) for the training tables")
    ap.add_argument("--smooth", type=int, default=15, help="Trailing mean (steps) for the curves")
    ap.add_argument("--no-plots", action="store_true")
    ap.add_argument("--status", action="store_true", help="Only print a progress line per run (for a sweep in flight)")
    args = ap.parse_args(argv)

    runs = load_runs(args.runs)
    if not runs:
        print(f"No run folders named <arm>_s<seed> under {args.runs}", file=sys.stderr)
        return 1
    if args.status:
        print("\n".join(status_lines(runs)))
        return 0
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    training, held_out = aggregate_training(runs, args.window), aggregate_eval(runs)
    write_csv(out / "training_final_window.csv", training)
    write_csv(out / "eval_final.csv", held_out)

    md = [f"# Sweep summary ({len(runs)} runs, arms {sorted({r.arm for r in runs})})", ""]
    for r in runs:
        st = r.status or {}
        if st.get("state") != "finished" or st.get("stopped_by_time_budget"):
            md.append(f"- WARNING {r.path.name}: {st.get('state', 'no status.json')}"
                      f"{' (stopped by the time budget)' if st.get('stopped_by_time_budget') else ''}, "
                      f"{len(r.rewards)} logged steps")
    for title, rows in ((f"Training, last {args.window} steps", training), ("Held-out evaluation", held_out)):
        for metric in ("answer", "abstain", "mean_reward"):
            md += ["", f"## {title}: {metric}", "", markdown_table(rows, metric)]
    md += ["", "## Collapse (> 95% of samples in one action class for 50 consecutive steps)", "",
           "| run | collapsed into | at step |", "|---|---|---|"]
    for r in runs:
        into, at = collapse_event(r)
        md.append(f"| {r.path.name} | {into or '-'} | {at or '-'} |")
    (out / "summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")

    if not args.no_plots:
        for metric in ("answer", "abstain", "mean_reward"):
            plot_curves(runs, metric, args.smooth, out / f"curves_{metric}.png")
    print("\n".join(md))
    print(f"\nWrote {out.resolve()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
