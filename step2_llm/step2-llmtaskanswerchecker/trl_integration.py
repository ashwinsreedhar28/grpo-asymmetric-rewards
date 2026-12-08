"""Hugging Face TRL `GRPOTrainer` reward-function adapter, metrics, and collapse detector."""
from __future__ import annotations

import math
from typing import Any, Callable, Sequence

try:
    from .checker import CheckResult, DEFAULT_CONFIG, Outcome, RewardConfig, evaluate_completion
except ImportError:
    from checker import CheckResult, DEFAULT_CONFIG, Outcome, RewardConfig, evaluate_completion


def _basic_stats(results: Sequence[CheckResult]) -> dict[str, Any]:
    n = len(results)
    if n == 0:
        return {
            "n": 0, "correct": 0, "wrong": 0, "abstain": 0, "malformed": 0,
            "answer_rate": 0.0, "correct_rate": 0.0, "wrong_rate": 0.0,
            "abstain_rate": 0.0, "malformed_rate": 0.0,
            "conditional_accuracy": None, "mean_reward": 0.0,
        }
    counts = {o.value: 0 for o in Outcome}
    total_reward = 0.0
    for r in results:
        counts[r.outcome.value] += 1
        total_reward += r.reward
    answered = counts["correct"] + counts["wrong"]
    return {
        "n": n,
        **counts,
        "answer_rate": answered / n,
        "correct_rate": counts["correct"] / n,
        "wrong_rate": counts["wrong"] / n,
        "abstain_rate": counts["abstain"] / n,
        "malformed_rate": counts["malformed"] / n,
        "conditional_accuracy": (counts["correct"] / answered) if answered > 0 else None,
        "mean_reward": total_reward / n,
    }


def summarize_outcomes(results: Sequence[CheckResult],
                       tiers: Sequence[str] | None = None,
                       group_size: int | None = None) -> dict[str, Any]:
    """Compute batch-level rates, optional group-std diagnostics, and per-tier breakdowns."""
    summary = _basic_stats(results)
    n = len(results)

    if group_size is not None and group_size > 1 and n > 0 and n % group_size == 0:
        num_groups = n // group_size
        stds: list[float] = []
        zero_groups = 0
        for g in range(num_groups):
            grp = [results[g * group_size + i].reward for i in range(group_size)]
            mu = sum(grp) / group_size
            # Bessel std (ddof=1) matching TRL GRPOTrainer
            var = sum((x - mu) ** 2 for x in grp) / (group_size - 1)
            sd = math.sqrt(var)
            stds.append(sd)
            if sd <= 1e-12:
                zero_groups += 1
        summary["num_groups"] = num_groups
        summary["group_std_mean"] = sum(stds) / num_groups
        summary["zero_std_group_frac"] = zero_groups / num_groups

    if tiers is not None:
        if len(tiers) != n:
            raise ValueError(f"Length of tiers ({len(tiers)}) must match results ({n}).")
        by_tier: dict[str, list[CheckResult]] = {}
        for r, t in zip(results, tiers):
            by_tier.setdefault(t, []).append(r)
        summary["by_tier"] = {t: _basic_stats(sub) for t, sub in sorted(by_tier.items())}

    return summary


class CollapseTracker:
    """Tracks proposal collapse criterion: >threshold mass on one action class for `window` steps.

    Action classes are `answer` (correct + wrong), `abstain`, and `malformed`.
    """

    def __init__(self, threshold: float = 0.95, window: int = 50) -> None:
        if not (0.5 < threshold <= 1.0):
            raise ValueError("threshold must be in (0.5, 1.0].")
        if window < 1:
            raise ValueError("window must be >= 1.")
        self.threshold = threshold
        self.window = window
        self.step = 0
        self.streaks = {"answer": 0, "abstain": 0, "malformed": 0}
        self.collapsed_into: str | None = None
        self.collapsed_at_step: int | None = None

    def update(self, summary: dict[str, Any]) -> dict[str, Any]:
        self.step += 1
        rates = {
            "answer": float(summary.get("answer_rate", 0.0)),
            "abstain": float(summary.get("abstain_rate", 0.0)),
            "malformed": float(summary.get("malformed_rate", 0.0)),
        }
        for cls_name, rate in rates.items():
            if rate > self.threshold:
                self.streaks[cls_name] += 1
                if self.collapsed_into is None and self.streaks[cls_name] >= self.window:
                    self.collapsed_into = cls_name
                    self.collapsed_at_step = self.step
            else:
                self.streaks[cls_name] = 0
        return {
            "step": self.step,
            "streaks": dict(self.streaks),
            "is_collapsed": self.collapsed_into is not None,
            "collapsed_into": self.collapsed_into,
            "collapsed_at_step": self.collapsed_at_step,
        }


def make_trl_reward_func(config: RewardConfig = DEFAULT_CONFIG,
                         group_size: int | None = None,
                         collapse_threshold: float = 0.95,
                         collapse_window: int = 50,
                         on_step: Callable[[dict[str, Any]], None] | None = None) -> Callable[..., list[float]]:
    """Build a `reward_funcs`-compatible callable for Hugging Face TRL `GRPOTrainer`.

    TRL calls `reward_func(prompts=..., completions=..., **dataset_columns)` and expects `list[float]`.
    """
    tracker = CollapseTracker(threshold=collapse_threshold, window=collapse_window)
    history: list[dict[str, Any]] = []

    def arithmetic_reward_func(prompts: Sequence[Any] | None = None,
                               completions: Sequence[Any] = (),
                               ground_truth: Sequence[int | str] | None = None,
                               answer: Sequence[int | str] | None = None,
                               tier: Sequence[str] | None = None,
                               **kwargs: Any) -> list[float]:
        del prompts, kwargs  # Accepted for full TRL signature compatibility
        targets = ground_truth if ground_truth is not None else answer
        if targets is None:
            raise ValueError("TRL batch must provide either `ground_truth` or `answer` column.")
        if len(completions) != len(targets):
            raise ValueError(f"completions ({len(completions)}) and targets ({len(targets)}) length mismatch.")

        results = [evaluate_completion(c, gt, config=config) for c, gt in zip(completions, targets)]
        metrics = summarize_outcomes(results, tiers=tier, group_size=group_size)
        metrics["collapse"] = tracker.update(metrics)

        arithmetic_reward_func.last_metrics = metrics  # type: ignore[attr-defined]
        arithmetic_reward_func.last_results = results  # type: ignore[attr-defined]
        history.append(metrics)
        if on_step is not None:
            on_step(metrics)

        return [r.reward for r in results]

    arithmetic_reward_func.config = config  # type: ignore[attr-defined]
    arithmetic_reward_func.collapse_tracker = tracker  # type: ignore[attr-defined]
    arithmetic_reward_func.history = history  # type: ignore[attr-defined]
    arithmetic_reward_func.last_metrics = None  # type: ignore[attr-defined]
    arithmetic_reward_func.last_results = None  # type: ignore[attr-defined]
    return arithmetic_reward_func
