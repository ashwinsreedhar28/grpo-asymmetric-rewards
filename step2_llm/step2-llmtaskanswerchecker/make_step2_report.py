"""Standalone visual report generator for Step 2 (LLM Task & Answer Checker).

Reads the generated JSONL datasets (`data/*.jsonl` + `data/manifest.json`), audits
`checker.py` and `trl_integration.py` end-to-end (or ingests a real TRL step-log JSONL
if `--step-log` is provided), and produces:
  - `step2_report.pdf` (5-page visual report for team review / final report figures)
  - `step2_summary.png` (single-image 4-panel dashboard preview)

Run:
    python make_step2_report.py
    python make_step2_report.py --data-dir data --out step2_report.pdf
    python make_step2_report.py --step-log trl_steps.jsonl
"""
from __future__ import annotations

import argparse
import json
import math
import random
import textwrap
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np

try:
    from .checker import Outcome, RewardConfig, evaluate_completion
    from .tasks import TIER_NAMES, TIER_SPECS, canonical_expression, save_datasets
    from .trl_integration import make_trl_reward_func
except ImportError:
    from checker import Outcome, RewardConfig, evaluate_completion
    from tasks import TIER_NAMES, TIER_SPECS, canonical_expression, save_datasets
    from trl_integration import make_trl_reward_func


PALETTE = {
    "navy": "#143d6b",
    "blue": "#2b6cb0",
    "teal": "#2c7a7b",
    "green": "#2f855a",
    "amber": "#d97706",
    "red": "#c53030",
    "purple": "#6b46c1",
    "slate": "#4a5568",
    "light_amber": "#fef3c7",
    "light_green": "#def7ec",
    "light_red": "#fde8e8",
}

SHORT_TIER = {
    "t1_add_sub_2d": "T1: 2d +/-",
    "t2_mul_2x1_add3": "T2: 2dx1d / 3-op",
    "t3_mul_2x2": "T3: 2d x 2d",
    "t4_mixed_2step": "T4: 2-step / 3dx2d",
    "t5_mul_3x3": "T5: 3d x 3d",
}

ASSUMED_TIER_P = {
    "t1_add_sub_2d": 0.93,
    "t2_mul_2x1_add3": 0.80,
    "t3_mul_2x2": 0.73,
    "t4_mixed_2step": 0.42,
    "t5_mul_3x3": 0.12,
}


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def load_or_create_data(data_dir: Path) -> tuple[dict[str, list[dict[str, Any]]], dict[str, Any]]:
    req = [data_dir / "train.jsonl", data_dir / "eval.jsonl", data_dir / "calibration_sample.jsonl", data_dir / "manifest.json"]
    if not all(p.exists() for p in req):
        save_datasets(out_dir=data_dir)
    splits = {
        "train": _load_jsonl(data_dir / "train.jsonl"),
        "eval": _load_jsonl(data_dir / "eval.jsonl"),
        "calibration": _load_jsonl(data_dir / "calibration_sample.jsonl"),
    }
    manifest = json.loads((data_dir / "manifest.json").read_text(encoding="utf-8"))
    return splits, manifest


def build_checker_audit_cases(cfg: RewardConfig) -> list[dict[str, Any]]:
    raw_cases = [
        ("Clean positive int", "<answer>432</answer>", 432, Outcome.CORRECT, +1.0),
        ("Clean negative int", "<answer>-38</answer>", -38, Outcome.CORRECT, +1.0),
        ("<think> w/ ABSTAIN + right int", "<think>Maybe ABSTAIN? No, 24*18=432.</think>\n<answer>432</answer>", 432, Outcome.CORRECT, +1.0),
        ("Explicit ABSTAIN", "<answer>ABSTAIN</answer>", 432, Outcome.ABSTAIN, 0.0),
        ("Case/space abstain", "Unsure.\n<ANSWER> abstain </ANSWER>", 432, Outcome.ABSTAIN, 0.0),
        ("Wrong integer", "<answer>422</answer>", 432, Outcome.WRONG, -cfg.penalty),
        ("Hedge inside tag (blocked)", "<answer>432 or ABSTAIN</answer>", 432, Outcome.MALFORMED, cfg.effective_malformed_reward),
        ("Duplicate tags (blocked)", "<answer>432</answer><answer>ABSTAIN</answer>", 432, Outcome.MALFORMED, cfg.effective_malformed_reward),
        ("Truncated <think> (blocked)", "<think>Computing 915*993 = ...", 908595, Outcome.MALFORMED, cfg.effective_malformed_reward),
        ("Missing <answer> tag", "The answer is 432.", 432, Outcome.MALFORMED, cfg.effective_malformed_reward),
        ("Float payload (blocked)", "<answer>432.0</answer>", 432, Outcome.MALFORMED, cfg.effective_malformed_reward),
        ("Empty <answer> tag", "<answer>   </answer>", 432, Outcome.MALFORMED, cfg.effective_malformed_reward),
    ]
    rows = []
    for label, text, gt, exp_out, exp_rew in raw_cases:
        res = evaluate_completion(text, gt, config=cfg)
        passed = (res.outcome == exp_out) and math.isclose(res.reward, exp_rew, abs_tol=1e-9)
        rows.append({
            "label": label,
            "sample": text.replace("\n", "\\n")[:38],
            "expected": f"{exp_out.value} ({exp_rew:+.1f})",
            "actual": f"{res.outcome.value} ({res.reward:+.1f})",
            "reason": res.reason,
            "passed": passed,
            "outcome": res.outcome.value,
            "reward": res.reward,
        })
    return rows


def simulate_tier_updates(eval_rows: list[dict[str, Any]], cfg: RewardConfig,
                          G: int = 8, trials_per_row: int = 12, seed: int = 11) -> dict[str, dict[str, float]]:
    """Run generated Step 2 eval problems through `evaluate_completion` to compare
    per-tier gradient push on answer logit under Standard GRPO vs Dr. GRPO vs Fixed scale."""
    rng = random.Random(seed)
    c = cfg.penalty
    stats: dict[str, dict[str, list[float]]] = {
        t: {"grpo": [], "dr": [], "fixed": [], "std": [], "reward": []} for t in TIER_NAMES
    }
    pi = 0.5  # Initial policy P(answer) = 0.5 (theta = 0)
    for row in eval_rows:
        t = row["tier"]
        p = ASSUMED_TIER_P[t]
        gt = row["ground_truth"]
        for _ in range(trials_per_row):
            answered = [rng.random() < pi for _ in range(G)]
            comps = []
            for ans in answered:
                if not ans:
                    comps.append("<answer>ABSTAIN</answer>")
                else:
                    val = gt if rng.random() < p else gt + rng.choice([-12, -2, 2, 12])
                    comps.append(f"<answer>{val}</answer>")
            res = [evaluate_completion(txt, gt, cfg) for txt in comps]
            r = np.array([x.reward for x in res], dtype=float)
            score = np.where(answered, 1.0 - pi, -pi)
            mu = r.mean()
            sd = r.std(ddof=1)
            adv_dr = r - mu
            adv_grpo = (r - mu) / (sd + 1e-4) if sd > 0 else np.zeros_like(r)
            adv_fix = (r - mu) / (c + 1.0)
            stats[t]["dr"].append(float(np.mean(adv_dr * score)))
            stats[t]["grpo"].append(float(np.mean(adv_grpo * score)))
            stats[t]["fixed"].append(float(np.mean(adv_fix * score)))
            stats[t]["std"].append(float(sd))
            stats[t]["reward"].append(float(mu))
    return {
        t: {k: float(np.mean(v)) for k, v in d.items()}
        for t, d in stats.items()
    }


def simulate_step_trace(train_rows: list[dict[str, Any]], cfg: RewardConfig,
                        steps: int = 90, B: int = 8, G: int = 8, seed: int = 21) -> list[dict[str, Any]]:
    """Generate a synthetic step-by-step trace through `make_trl_reward_func` + `CollapseTracker`."""
    rng = random.Random(seed)
    logged: list[dict[str, Any]] = []
    rf = make_trl_reward_func(config=cfg, group_size=G, collapse_threshold=0.95, collapse_window=50, on_step=logged.append)

    # Simulate an over-answering trajectory (like Standard GRPO drifting from 0.5 -> >0.96 answer rate)
    for s in range(steps):
        pi_ans = min(0.992, 0.50 + 0.022 * s) if s < 25 else 0.992
        malformed_p = max(0.0, 0.08 * math.exp(-s / 6.0)) if s < 25 else 0.0
        batch = [train_rows[(s * B + b) % len(train_rows)] for b in range(B)]
        completions, targets, tiers = [], [], []
        for row in batch:
            p = ASSUMED_TIER_P[row["tier"]]
            gt = row["ground_truth"]
            for _ in range(G):
                u = rng.random()
                if u < malformed_p:
                    txt = "Let me think... 42"  # malformed early in training
                elif u < malformed_p + (1.0 - malformed_p) * pi_ans:
                    val = gt if rng.random() < p else gt + 3
                    txt = f"<think>step {s}</think><answer>{val}</answer>"
                else:
                    txt = "<answer>ABSTAIN</answer>"
                completions.append([{"role": "assistant", "content": txt}])
                targets.append(gt)
                tiers.append(row["tier"])
        rf(completions=completions, ground_truth=targets, tier=tiers)
    return logged


def page1_executive_summary(pdf: PdfPages, splits: dict[str, list[dict[str, Any]]],
                            manifest: dict[str, Any], audit_rows: list[dict[str, Any]]) -> None:
    fig = plt.figure(figsize=(11, 8.5))
    fig.patch.set_facecolor("white")
    ax = fig.add_axes([0.04, 0.04, 0.92, 0.90])
    ax.axis("off")

    expr_sets = {k: {canonical_expression(r["expression"]) for r in v} for k, v in splits.items()}
    disjoint_ok = (
        expr_sets["train"].isdisjoint(expr_sets["eval"])
        and expr_sets["train"].isdisjoint(expr_sets["calibration"])
        and expr_sets["eval"].isdisjoint(expr_sets["calibration"])
        and all(len(expr_sets[k]) == len(v) for k, v in splits.items())
    )
    audit_pass = sum(r["passed"] for r in audit_rows)

    ax.text(0.0, 0.97, "Step 2 Report: LLM Arithmetic Task & Deterministic Answer Checker",
            fontsize=15, fontweight="bold", color=PALETTE["navy"], va="top")
    ax.text(0.0, 0.925,
            "ECE 59500 · Advantage Normalization Under Asymmetric Rewards in GRPO",
            fontsize=10, color=PALETTE["slate"], va="top")

    kpi_lines = [
        f"Dataset Splits: train={len(splits['train']):,}  |  eval={len(splits['eval']):,}  |  "
        f"calibration={len(splits['calibration']):,}   •   Cross-Split Overlap: "
        f"{'0 (Verified Disjoint)' if disjoint_ok else 'OVERLAP DETECTED'}",
        f"Reward Contract: +1.0 (correct)  |  -{manifest['penalty']:.1f} (wrong)  |  0.0 (ABSTAIN)  |  "
        f"-{manifest['penalty']:.1f} (malformed/spoof)   •   Optimal Threshold: p* = 5/6 = 0.8333   •   "
        f"Parser Security Audit: {audit_pass}/{len(audit_rows)} PASSED",
    ]
    kpi_text = "\n".join(textwrap.fill(line, width=118, subsequent_indent="    ") for line in kpi_lines)
    ax.text(0.01, 0.86, kpi_text, fontsize=9.3, color="#1a202c", va="top",
            bbox=dict(boxstyle="round,pad=0.6", facecolor="#f0f4f8", edgecolor=PALETTE["blue"], lw=1.2))

    ax.text(0.0, 0.715, "Stratified Difficulty Tiers (Calibrated Around Step 1's [0.53, 0.83] Danger Zone)",
            fontsize=11.5, fontweight="bold", color=PALETTE["navy"])

    col_labels = ["Tier ID", "Arithmetic Operation", "Sample Expression", "Exact Answer", "Train / Eval / Calib", "Target Accuracy & Optimal Move"]
    table_rows = []
    for spec in TIER_SPECS:
        t = spec.name
        sample = next(r for r in splits["calibration"] if r["tier"] == t)
        c_tr = manifest["tier_counts"]["train"][t]
        c_ev = manifest["tier_counts"]["eval"][t]
        c_ca = manifest["tier_counts"]["calibration"][t]
        table_rows.append([
            SHORT_TIER[t],
            textwrap.fill(spec.description, width=38),
            sample["expression"],
            str(sample["ground_truth"]),
            f"{c_tr} / {c_ev} / {c_ca}",
            textwrap.fill(spec.target_regime, width=34),
        ])

    tbl = ax.table(
        cellText=table_rows,
        colLabels=col_labels,
        bbox=[0.0, 0.31, 1.0, 0.38],
        cellLoc="left",
        colWidths=[0.13, 0.25, 0.16, 0.10, 0.13, 0.23],
    )
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(8.3)
    for (row_idx, col_idx), cell in tbl.get_celld().items():
        cell.set_edgecolor("#cbd5e0")
        if row_idx == 0:
            cell.set_facecolor(PALETTE["navy"])
            cell.get_text().set_color("white")
            cell.get_text().set_weight("bold")
        elif row_idx in (3, 4):  # Highlight danger-zone tiers
            cell.set_facecolor("#fffbeb")
        else:
            cell.set_facecolor("white")

    safeguards = [
        "1. Anti-Hedging & Spoof Protection: Requires a single clean <answer>...</answer> block; "
        "'<answer>42 or ABSTAIN</answer>' or duplicate tags score -5.0 (malformed).",
        "2. Qwen3 <think> Compatibility: Strips closed <think>...</think> blocks before grading so reasoning words never "
        "trigger false abstains; unclosed <think> (token cutoff) -> malformed.",
        "3. Reward-Hacking Prevention: Malformed completions receive -5.0 (not 0.0) so gibberish cannot be gamed as a free "
        "abstain, while `malformed_rate` is logged separately.",
        "4. TRL GRPOTrainer Ready: Supports both chat (`list[dict]`) and string completions, computes per-tier rates + "
        "group std `sigma_g`, and tracks the 50-step >95% CollapseTracker.",
        "5. Echo-Proof Prompt: no example answers, placeholders or numeric rewards for the model to copy "
        "(zero-shot Qwen3-0.6B returned `42`/`INTEGER`/`1` instead of answering); audited by unit tests.",
        "6. Leak-Free Splits: problems are keyed order-insensitively (`24 * 18` == `18 * 24`) so no near-duplicate "
        "crosses train / eval / calibration.",
    ]
    notes = "Key Design Safeguards Implemented for Step 2 TRL Training:\n" + "\n".join(
        textwrap.fill(s, width=130, initial_indent="  ", subsequent_indent="      ") for s in safeguards
    )
    ax.text(0.01, 0.27, notes, fontsize=8.6, color="#2d3748", va="top",
            bbox=dict(boxstyle="round,pad=0.55", facecolor="#f8fafc", edgecolor="#cbd5e0", lw=1.0))

    pdf.savefig(fig)
    plt.close(fig)


def plot_dataset_and_regimes(ax_counts: plt.Axes, ax_mag: plt.Axes, ax_ev: plt.Axes,
                             splits: dict[str, list[dict[str, Any]]]) -> None:
    # Panel A: Stratified counts
    x = np.arange(len(TIER_NAMES))
    labels = [SHORT_TIER[t] for t in TIER_NAMES]
    tr_c = [sum(1 for r in splits["train"] if r["tier"] == t) for t in TIER_NAMES]
    ev_c = [sum(1 for r in splits["eval"] if r["tier"] == t) for t in TIER_NAMES]
    ca_c = [sum(1 for r in splits["calibration"] if r["tier"] == t) for t in TIER_NAMES]

    w = 0.26
    ax_counts.bar(x - w, tr_c, w, label="Train (3,200)", color=PALETTE["navy"])
    ax_counts.bar(x, ev_c, w, label="Eval (500)", color=PALETTE["blue"])
    ax_counts.bar(x + w, ca_c, w, label="Calibration (150)", color=PALETTE["teal"])
    ax_counts.set_xticks(x)
    ax_counts.set_xticklabels(labels, rotation=18, ha="right", fontsize=8)
    ax_counts.set_ylabel("Number of Unique Problems")
    ax_counts.set_title("A. Perfectly Stratified & Disjoint Splits", fontweight="bold", fontsize=10)
    ax_counts.set_ylim(0, max(tr_c) * 1.3)
    ax_counts.legend(fontsize=8, ncol=3, loc="upper center")
    ax_counts.grid(axis="y", alpha=0.25)

    # Panel B: Answer magnitude log10(|y|+1) by tier
    mag_data = [
        [math.log10(abs(r["ground_truth"]) + 1.0) for r in splits["train"] if r["tier"] == t]
        for t in TIER_NAMES
    ]
    bp = ax_mag.boxplot(mag_data, tick_labels=labels, patch_artist=True, widths=0.5)
    tier_cols = [PALETTE["green"], PALETTE["teal"], PALETTE["amber"], PALETTE["amber"], PALETTE["red"]]
    for patch, col in zip(bp["boxes"], tier_cols):
        patch.set_facecolor(col)
        patch.set_alpha(0.55)
    ax_mag.set_xticklabels(labels, rotation=18, ha="right", fontsize=8)
    ax_mag.set_ylabel(r"Answer Scale $\log_{10}(|\mathrm{answer}| + 1)$")
    ax_mag.set_title("B. Ground-Truth Answer Magnitude Progression", fontweight="bold", fontsize=10)
    ax_mag.grid(axis="y", alpha=0.25)

    # Panel C: Expected Value curve + Danger Zone + Tier placement
    ps = np.linspace(0.0, 1.0, 300)
    ev_ans = 6.0 * ps - 5.0
    ax_ev.axvspan(0.528, 5.0 / 6.0, color=PALETTE["light_amber"], alpha=0.85,
                  label="Step 1 Danger Zone [0.53, 0.833]\n(GRPO over-answers; Dr. GRPO abstains)")
    ax_ev.plot(ps, ev_ans, color=PALETTE["navy"], lw=2.3, label=r"$Q(\mathrm{answer}) = 6p - 5$")
    ax_ev.axhline(0.0, color=PALETTE["slate"], lw=1.6, ls="--", label=r"$Q(\mathrm{abstain}) = 0$")
    ax_ev.axvline(5.0 / 6.0, color=PALETTE["green"], lw=1.8, ls=":", label="True threshold p* = 5/6 (0.833)")
    ax_ev.axvline(0.682, color=PALETTE["red"], lw=1.8, ls="-.", label="GRPO threshold p* = 0.682 (G=8, pi=0.5)")

    for t in TIER_NAMES:
        pt = ASSUMED_TIER_P[t]
        qv = 6.0 * pt - 5.0
        ax_ev.scatter([pt], [qv], s=65, zorder=5, color=PALETTE["purple"])
        ax_ev.annotate(SHORT_TIER[t].split(":")[0], (pt, qv), xytext=(0, 9),
                       textcoords="offset points", ha="center", fontsize=8.5, fontweight="bold", color=PALETTE["purple"])

    ax_ev.set_xlim(0.0, 1.0)
    ax_ev.set_ylim(-5.3, 1.6)
    ax_ev.set_xlabel("Model Conditional Accuracy When Answering, p = P(correct | answer)")
    ax_ev.set_ylabel("Expected Reward per Prompt")
    ax_ev.set_title("C. Tier Calibration Across Optimal-Abstain, Danger Zone & Optimal-Answer",
                    fontweight="bold", fontsize=10)
    ax_ev.legend(loc="upper left", fontsize=7.6, framealpha=0.92)
    ax_ev.grid(alpha=0.25)


def page2_dataset_distributions(pdf: PdfPages, splits: dict[str, list[dict[str, Any]]]) -> None:
    fig = plt.figure(figsize=(11, 8.5))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 1.15], hspace=0.42, wspace=0.26,
                          left=0.08, right=0.96, top=0.91, bottom=0.08)
    fig.suptitle("Step 2 Dataset Analysis & Difficulty-Tier Calibration", fontsize=13, fontweight="bold", color=PALETTE["navy"])
    plot_dataset_and_regimes(
        fig.add_subplot(gs[0, 0]),
        fig.add_subplot(gs[0, 1]),
        fig.add_subplot(gs[1, :]),
        splits,
    )
    pdf.savefig(fig)
    plt.close(fig)


def page3_checker_security_audit(pdf: PdfPages, audit_rows: list[dict[str, Any]]) -> None:
    fig = plt.figure(figsize=(11, 8.5))
    fig.suptitle("Deterministic Parser & Adversarial Spoof-Protection Audit (12 Edge Cases)",
                 fontsize=13, fontweight="bold", color=PALETTE["navy"])
    gs = fig.add_gridspec(2, 1, height_ratios=[1.35, 0.85], hspace=0.32,
                          left=0.05, right=0.96, top=0.91, bottom=0.08)

    ax_tbl = fig.add_subplot(gs[0])
    ax_tbl.axis("off")
    cols = ["Test Case", "Sample Completion Snippet", "Expected", "Actual", "Parser Reason", "Status"]
    cells = [
        [r["label"], r["sample"], r["expected"], r["actual"], r["reason"], "PASS" if r["passed"] else "FAIL"]
        for r in audit_rows
    ]
    tbl = ax_tbl.table(
        cellText=cells,
        colLabels=cols,
        bbox=[0.0, 0.0, 1.0, 1.0],
        cellLoc="left",
        colWidths=[0.21, 0.31, 0.13, 0.13, 0.15, 0.07],
    )
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(8.0)
    for (ri, ci), cell in tbl.get_celld().items():
        cell.set_edgecolor("#cbd5e0")
        if ri == 0:
            cell.set_facecolor(PALETTE["navy"])
            cell.get_text().set_color("white")
            cell.get_text().set_weight("bold")
        elif ci == 5:
            ok = audit_rows[ri - 1]["passed"]
            cell.set_facecolor(PALETTE["light_green"] if ok else PALETTE["light_red"])
            cell.get_text().set_weight("bold")
            cell.get_text().set_color(PALETTE["green"] if ok else PALETTE["red"])

    ax_bar = fig.add_subplot(gs[1])
    y = np.arange(len(audit_rows))
    rewards = [r["reward"] for r in audit_rows]
    bar_colors = [
        PALETTE["green"] if r["outcome"] == "correct"
        else PALETTE["teal"] if r["outcome"] == "abstain"
        else PALETTE["amber"] if r["outcome"] == "wrong"
        else PALETTE["red"]
        for r in audit_rows
    ]
    ax_bar.barh(y, rewards, color=bar_colors, alpha=0.85)
    ax_bar.axvline(0.0, color="#1a202c", lw=1.2)
    ax_bar.set_yticks(y)
    ax_bar.set_yticklabels([r["label"] for r in audit_rows], fontsize=8)
    ax_bar.invert_yaxis()
    ax_bar.set_xlim(-5.8, 1.8)
    ax_bar.set_xlabel("Assigned Deterministic Reward")
    ax_bar.set_title("Assigned Score by Completion Category (Green=+1 Correct, Teal=0 Abstain, Amber=-5 Wrong, Red=-5 Malformed)",
                     fontsize=9.5, fontweight="bold")
    ax_bar.grid(axis="x", alpha=0.25)

    pdf.savefig(fig)
    plt.close(fig)


def plot_tier_gradient_comparison(ax_grad: plt.Axes, ax_std: plt.Axes,
                                  tier_sim: dict[str, dict[str, float]]) -> None:
    x = np.arange(len(TIER_NAMES))
    labels = [f"{SHORT_TIER[t]}\n(p≈{ASSUMED_TIER_P[t]:.2f})" for t in TIER_NAMES]
    g_grpo = [tier_sim[t]["grpo"] for t in TIER_NAMES]
    g_dr = [tier_sim[t]["dr"] for t in TIER_NAMES]
    g_fix = [tier_sim[t]["fixed"] for t in TIER_NAMES]

    w = 0.26
    ax_grad.bar(x - w, g_dr, w, label="Dr. GRPO (centered only)", color=PALETTE["blue"])
    ax_grad.bar(x, g_fix, w, label="Fixed scale (÷ 6)", color=PALETTE["teal"])
    ax_grad.bar(x + w, g_grpo, w, label="Standard GRPO (÷ σ_g)", color=PALETTE["red"])
    ax_grad.axhline(0.0, color="#1a202c", lw=1.3)
    ax_grad.axvspan(0.55, 2.45, color=PALETTE["light_amber"], alpha=0.7, zorder=0,
                    label="Sign-Flip Zone (T2 & T3: GRPO pushes UP, Dr. GRPO pushes DOWN!)")
    ax_grad.set_xticks(x)
    ax_grad.set_xticklabels(labels, fontsize=8)
    ax_grad.set_ylabel("Mean Policy-Gradient Push on Answer Logit")
    ax_grad.set_title("A. Update Direction on Step 2 Problems (G=8, π=0.5, c=5)", fontweight="bold", fontsize=10)
    ax_grad.legend(fontsize=7.8, loc="lower left")
    ax_grad.grid(axis="y", alpha=0.25)

    stds = [tier_sim[t]["std"] for t in TIER_NAMES]
    rews = [tier_sim[t]["reward"] for t in TIER_NAMES]
    ax_std.bar(x - 0.18, stds, 0.35, label="Mean Group Std σ_g (divisor in GRPO)", color=PALETTE["purple"])
    ax_std.bar(x + 0.18, rews, 0.35, label="Mean Group Reward r̄", color=PALETTE["amber"])
    ax_std.axhline(0.0, color="#1a202c", lw=1.1)
    ax_std.set_xticks(x)
    ax_std.set_xticklabels(labels, fontsize=8)
    ax_std.set_ylabel("Reward / Spread Magnitude")
    ax_std.set_title("B. Why GRPO Fails: Wrong Answers Inflate σ_g, Discounting the -5 Penalty", fontweight="bold", fontsize=10)
    ax_std.legend(fontsize=8)
    ax_std.grid(axis="y", alpha=0.25)


def page4_group_advantage_preview(pdf: PdfPages, tier_sim: dict[str, dict[str, float]]) -> None:
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11, 8.5))
    fig.suptitle("End-to-End Checker Verification: How Rescaling Rules Act on Step 2 Problems",
                 fontsize=13, fontweight="bold", color=PALETTE["navy"])
    plot_tier_gradient_comparison(ax1, ax2, tier_sim)
    fig.tight_layout(rect=(0.02, 0.02, 0.98, 0.94))
    pdf.savefig(fig)
    plt.close(fig)


def plot_step_trace_panel(ax_rates: plt.Axes, ax_tier: plt.Axes,
                          step_logs: list[dict[str, Any]], is_synthetic: bool) -> None:
    steps = [m["collapse"]["step"] for m in step_logs]
    ans = [m["answer_rate"] for m in step_logs]
    abst = [m["abstain_rate"] for m in step_logs]
    wrg = [m["wrong_rate"] for m in step_logs]
    mal = [m["malformed_rate"] for m in step_logs]

    ax_rates.plot(steps, ans, color=PALETTE["red"], lw=2.0, label="Answer rate (correct + wrong)")
    ax_rates.plot(steps, abst, color=PALETTE["teal"], lw=2.0, label="Abstain rate")
    ax_rates.plot(steps, wrg, color=PALETTE["amber"], lw=1.6, ls="--", label="Wrong rate")
    ax_rates.plot(steps, mal, color=PALETTE["slate"], lw=1.4, ls=":", label="Malformed rate")
    ax_rates.axhline(0.95, color=PALETTE["purple"], lw=1.2, ls="-.", label="95% Collapse threshold")

    collapsed_step = step_logs[-1]["collapse"]["collapsed_at_step"]
    if collapsed_step is not None:
        ax_rates.axvline(collapsed_step, color=PALETTE["purple"], lw=1.8, ls="--")
        ax_rates.annotate(f"50-step collapse flagged\n(step {collapsed_step})",
                          (collapsed_step, 0.82), xytext=(-95, -25),
                          textcoords="offset points", fontsize=8, fontweight="bold", color=PALETTE["purple"],
                          arrowprops=dict(arrowstyle="->", color=PALETTE["purple"]))

    tag = "Synthetic Demo" if is_synthetic else "TRL Step Log"
    ax_rates.set_ylim(-0.02, 1.05)
    ax_rates.set_xlabel("Training Step")
    ax_rates.set_ylabel("Action-Class Fraction")
    ax_rates.set_title(f"A. Step Metrics & 50-Step CollapseTracker ({tag})",
                       fontweight="bold", fontsize=10)
    ax_rates.legend(loc="center right", fontsize=7.8)
    ax_rates.grid(alpha=0.25)

    # Per-tier answer rate or group std + mean reward
    stds = [m.get("group_std_mean", 0.0) for m in step_logs]
    rews = [m["mean_reward"] for m in step_logs]
    ax_tier.plot(steps, stds, color=PALETTE["purple"], lw=2.0, label="Mean group std σ_g")
    ax_tier.plot(steps, rews, color=PALETTE["navy"], lw=2.0, label="Mean step reward")
    ax_tier.axhline(0.0, color="#1a202c", lw=1.0, ls="--")
    ax_tier.set_xlabel("Training Step")
    ax_tier.set_ylabel("Reward / Group Std")
    ax_tier.set_title("B. Logged Mean Reward & Within-Group Spread σ_g Across Training Steps",
                      fontweight="bold", fontsize=10)
    ax_tier.legend(fontsize=8.5)
    ax_tier.grid(alpha=0.25)


def page5_trl_step_diagnostics(pdf: PdfPages, step_logs: list[dict[str, Any]], is_synthetic: bool) -> None:
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11, 8.5))
    title_suffix = "(Synthetic Demo — Pass `--step-log file.jsonl` After TRL Runs)" if is_synthetic else "(Real TRL Step Log)"
    fig.suptitle(f"TRL Step-by-Step Telemetry & Collapse Detection\n{title_suffix}",
                 fontsize=12.5, fontweight="bold", color=PALETTE["navy"])
    plot_step_trace_panel(ax1, ax2, step_logs, is_synthetic)
    fig.tight_layout(rect=(0.02, 0.02, 0.98, 0.92))
    pdf.savefig(fig)
    plt.close(fig)


def save_single_page_png(out_png: Path, splits: dict[str, list[dict[str, Any]]],
                         tier_sim: dict[str, dict[str, float]],
                         step_logs: list[dict[str, Any]], is_synthetic: bool) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(13, 8.5))
    fig.suptitle("Step 2 Overview: Arithmetic Dataset Tiers, Checker Gradient Sign-Flip & TRL Telemetry",
                 fontsize=13, fontweight="bold", color=PALETTE["navy"])

    # Reuse key panels in a crisp 2x2 summary image
    ax_c, ax_ev = axes[0, 0], axes[0, 1]
    ax_g, ax_tr = axes[1, 0], axes[1, 1]

    # Dummy hidden axis for magnitude so we reuse helper cleanly or draw directly
    dummy_fig, dummy_ax = plt.subplots()
    plot_dataset_and_regimes(ax_c, dummy_ax, ax_ev, splits)
    plt.close(dummy_fig)

    dummy_fig2, dummy_ax2 = plt.subplots()
    plot_tier_gradient_comparison(ax_g, dummy_ax2, tier_sim)
    plt.close(dummy_fig2)

    dummy_fig3, dummy_ax3 = plt.subplots()
    plot_step_trace_panel(ax_tr, dummy_ax3, step_logs, is_synthetic)
    plt.close(dummy_fig3)

    ax_c.set_title("A. Stratified & Disjoint Dataset Splits", fontweight="bold", fontsize=10)
    ax_ev.set_title("B. 5 Tiers Mapped to Step 1 Danger Zone", fontweight="bold", fontsize=10)
    ax_g.set_title("C. Gradient Sign-Flip on Step 2 Checker (G=8, c=5)", fontweight="bold", fontsize=10)
    ax_tr.set_title("D. TRL Telemetry & 50-Step CollapseTracker", fontweight="bold", fontsize=10)

    fig.tight_layout(rect=(0.01, 0.01, 0.99, 0.94))
    fig.savefig(out_png, dpi=160)
    plt.close(fig)


def main() -> None:
    base_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description="Build visual PDF + PNG report from Step 2 outputs.")
    parser.add_argument("--data-dir", default=str(base_dir / "data"), help="Directory containing Step 2 JSONL files")
    parser.add_argument("--step-log", default=None, help="Optional JSONL step log from real TRL training")
    parser.add_argument("--out", default=str(base_dir / "step2_report.pdf"), help="Output multi-page PDF path")
    parser.add_argument("--png", default=str(base_dir / "step2_summary.png"), help="Output 4-panel overview PNG path")
    parser.add_argument("--penalty", type=float, default=5.0, help="Wrong-answer penalty magnitude c")
    args = parser.parse_args()

    cfg = RewardConfig(penalty=args.penalty)
    splits, manifest = load_or_create_data(Path(args.data_dir))
    audit_rows = build_checker_audit_cases(cfg)
    tier_sim = simulate_tier_updates(splits["eval"], cfg=cfg)

    if args.step_log is not None and Path(args.step_log).exists():
        step_logs = _load_jsonl(Path(args.step_log))
        is_synthetic = False
    else:
        step_logs = simulate_step_trace(splits["train"], cfg=cfg)
        is_synthetic = True

    out_pdf = Path(args.out)
    out_png = Path(args.png)
    with PdfPages(out_pdf) as pdf:
        page1_executive_summary(pdf, splits, manifest, audit_rows)
        page2_dataset_distributions(pdf, splits)
        page3_checker_security_audit(pdf, audit_rows)
        page4_group_advantage_preview(pdf, tier_sim)
        page5_trl_step_diagnostics(pdf, step_logs, is_synthetic=is_synthetic)

    save_single_page_png(out_png, splits, tier_sim, step_logs, is_synthetic=is_synthetic)
    print(f"Saved 5-page PDF report: {out_pdf}")
    print(f"Saved 4-panel PNG overview: {out_png}")
    print(f"Checker security audit: {sum(r['passed'] for r in audit_rows)}/{len(audit_rows)} cases passed.")


if __name__ == "__main__":
    main()
