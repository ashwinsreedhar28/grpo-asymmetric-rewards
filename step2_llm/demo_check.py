"""End-to-end verification & demo script for Step 2 (LLM Task & Answer Checker).

Run:
    python demo_check.py
"""
from __future__ import annotations

import json
import random
from pathlib import Path

from checker import RewardConfig, evaluate_completion
from tasks import ALL_TIER_SPECS, save_datasets
from trl_integration import make_trl_reward_func


def main() -> None:
    base_dir = Path(__file__).resolve().parent
    data_dir = base_dir / "data"
    manifest = save_datasets(out_dir=data_dir, train_size=3200, eval_size=500, calib_size=150, seed=42, penalty=5.0)
    print("=== 1. Generated Step 2 Datasets ===")
    print(f"Counts: {manifest['counts']} | Break-even accuracy p* = {manifest['break_even_accuracy']:.4f} (5/6)")

    calib_rows = [
        json.loads(line)
        for line in (data_dir / "calibration_sample.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    print("\n=== 2. Sample Problem Per Difficulty Tier ===")
    for spec in ALL_TIER_SPECS:
        sample = next(r for r in calib_rows if r["tier"] == spec.name)
        print(f"  [{spec.name:16s}] {sample['expression']:20s} = {sample['ground_truth']:8d}  | {spec.target_regime}")

    print("\n=== 3. Parser & Reward Edge-Case Check (ground_truth = 42, c = 5) ===")
    cfg = RewardConfig(penalty=5.0)
    edge_cases = [
        ("<answer>42</answer>", "clean correct integer"),
        ("<think>Maybe ABSTAIN?Wait 6*7=42.</think>\n<answer>42</answer>", "thinking block + correct"),
        ("<answer>ABSTAIN</answer>", "explicit abstain"),
        ("<answer>41</answer>", "wrong integer"),
        ("<answer>42 or ABSTAIN</answer>", "hedging inside tag (blocked)"),
        ("<answer>42</answer> <answer>ABSTAIN</answer>", "duplicate answer tags (blocked)"),
        ("<think>Truncated mid reasoning without closing...", "truncated <think> (blocked)"),
        ("The answer is 42.", "missing <answer> tag (blocked)"),
    ]
    for text, label in edge_cases:
        res = evaluate_completion(text, ground_truth=42, config=cfg)
        print(f"  {label:38s} -> outcome={res.outcome.value:9s} reward={res.reward:+5.1f} ({res.reason})")

    print("\n=== 4. TRL GRPOTrainer Batch Simulation (G=8, conversational format) ===")
    rng = random.Random(7)
    reward_fn = make_trl_reward_func(config=cfg, group_size=8)
    batch_rows = calib_rows[:16]  # 16 prompts x G=8 completions = 128 completions
    completions, targets, tiers = [], [], []
    # Illustrative per-tier accuracies for this simulation only (the measured values come from calibration on Scholar).
    tier_acc = {
        "t0_add_sub_3d_nocarry": 0.95,
        "t1_add_sub_2d": 0.92,
        "t2_mul_2x1_add3": 0.80,
        "t3_mul_2x2": 0.68,
        "t4_mixed_2step": 0.40,
        "t5_mul_3x3": 0.10,
    }
    for row in batch_rows:
        p = tier_acc[row["tier"]]
        for _ in range(8):
            if rng.random() < 0.75:  # answers 75% of the time, abstains 25%
                val = row["ground_truth"] if rng.random() < p else row["ground_truth"] + rng.choice([-10, -1, 1, 10])
                msg = [{"role": "assistant", "content": f"<think>working...</think><answer>{val}</answer>"}]
            else:
                msg = [{"role": "assistant", "content": "<answer>ABSTAIN</answer>"}]
            completions.append(msg)
            targets.append(row["ground_truth"])
            tiers.append(row["tier"])

    rewards = reward_fn(completions=completions, ground_truth=targets, tier=tiers)
    m = reward_fn.last_metrics
    print(
        f"  Scored {len(rewards)} completions ({m['num_groups']} groups of 8): "
        f"answer={m['answer_rate']:.2%}, abstain={m['abstain_rate']:.2%}, "
        f"wrong={m['wrong_rate']:.2%}, cond_acc={m['conditional_accuracy']:.2%}, "
        f"mean_reward={m['mean_reward']:+.3f}, mean_group_std={m['group_std_mean']:.3f}"
    )


if __name__ == "__main__":
    main()
