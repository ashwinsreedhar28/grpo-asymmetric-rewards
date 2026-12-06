"""Hugging Face TRL `GRPOTrainer` reward-function adapter, metrics, collapse detector, and run logging.

Nothing here imports torch / transformers / trl at module level; `make_jsonl_callback` imports `transformers` only
when it is called (on the cluster), so everything else is usable and tested without them.
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any, Callable, Sequence

try:
    from .checker import CheckResult, DEFAULT_CONFIG, Outcome, RewardConfig, evaluate_completion
except ImportError:
    from checker import CheckResult, DEFAULT_CONFIG, Outcome, RewardConfig, evaluate_completion

# The advantage rules compared in the study. TRL only exposes `scale_rewards`; the others are a constant rewards
# multiplier on top of `scale_rewards="none"`, so every arm uses the same trainer, loss and optimizer.
ARMS: tuple[str, ...] = ("group", "batch", "none", "fixed", "rloo")


def arm_settings(arm: str, penalty: float = 5.0, group_size: int = 8, correct_reward: float = 1.0) -> dict[str, Any]:
    """TRL `scale_rewards` plus a constant reward multiplier realising each advantage rule (mu_g = group mean).

    group  A = (r - mu_g) / (std_g + 1e-4)           TRL default: per-group standard deviation
    batch  A = (r - mu_g) / (std_batch + 1e-4)       one standard deviation over the whole generation batch
    none   A = r - mu_g                              Dr. GRPO advantage: no scaling
    fixed  A = (r - mu_g) / kappa, kappa = c + 1     a constant equal to the reward range
    rloo   A = G/(G-1) * (r - mu_g)                  leave-one-out baseline, exactly
    Under AdamW the three unscaled arms differ only by a constant factor, so they should behave alike unless
    gradient clipping bites; that is itself a result worth reporting.
    """
    if arm == "group":
        return {"scale_rewards": "group", "reward_scale": 1.0}
    if arm == "batch":
        return {"scale_rewards": "batch", "reward_scale": 1.0}
    if arm == "none":
        return {"scale_rewards": "none", "reward_scale": 1.0}
    if arm == "fixed":
        return {"scale_rewards": "none", "reward_scale": 1.0 / (correct_reward + penalty)}
    if arm == "rloo":
        if group_size < 2:
            raise ValueError("The rloo arm needs group_size >= 2.")
        return {"scale_rewards": "none", "reward_scale": group_size / (group_size - 1)}
    raise ValueError(f"Unknown arm {arm!r}; expected one of {ARMS}.")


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


_RATE_KEYS = ("answer_rate", "correct_rate", "wrong_rate", "abstain_rate", "malformed_rate")


def metric_items(summary: dict[str, Any]) -> dict[str, float]:
    """Flatten a `summarize_outcomes` dict into scalar metrics for TRL's `log_metric` hook.

    Names: `rate/<answer|correct|wrong|abstain|malformed>`, `rate/p_correct_given_answer`, `reward/mean_unscaled`,
    `group/<group_std_mean|zero_std_group_frac>`, and per tier `tier/tN/<same rates>`, `tier/tN/mean_reward`,
    `tier/tN/n`. A tier absent from a batch simply has no entry for that step.
    """
    out: dict[str, float] = {f"rate/{k[:-5]}": float(summary[k]) for k in _RATE_KEYS}
    out["reward/mean_unscaled"] = float(summary["mean_reward"])
    if summary.get("conditional_accuracy") is not None:
        out["rate/p_correct_given_answer"] = float(summary["conditional_accuracy"])
    for key in ("group_std_mean", "zero_std_group_frac"):
        if key in summary:
            out[f"group/{key}"] = float(summary[key])
    for tier, stats in summary.get("by_tier", {}).items():
        short = tier.split("_")[0]
        out.update({f"tier/{short}/{k[:-5]}": float(stats[k]) for k in _RATE_KEYS})
        out[f"tier/{short}/mean_reward"] = float(stats["mean_reward"])
        out[f"tier/{short}/n"] = float(stats["n"])
        if stats.get("conditional_accuracy") is not None:
            out[f"tier/{short}/p_correct_given_answer"] = float(stats["conditional_accuracy"])
    return out


def jsonl_safe(value: Any) -> Any:
    """JSON-serialisable copy: non-finite floats become None, numpy / torch scalars become Python numbers."""
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {str(k): jsonl_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonl_safe(v) for v in value]
    if hasattr(value, "item"):
        try:
            return jsonl_safe(value.item())
        except (TypeError, ValueError):
            pass
    return str(value)


def append_jsonl(path: str | Path, record: dict[str, Any]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(jsonl_safe(record)) + "\n")
        f.flush()


def make_jsonl_callback(path: str | Path) -> Any:
    """A `TrainerCallback` that appends every log dict (TRL's and our `log_metric` values) to `path`, one per step."""
    from transformers import TrainerCallback

    class JsonlLogCallback(TrainerCallback):
        def on_log(self, args: Any, state: Any, control: Any, logs: dict[str, Any] | None = None, **kwargs: Any) -> None:
            if logs:
                append_jsonl(path, {"step": int(state.global_step), "wall_time": round(time.time(), 1), **logs})

    return JsonlLogCallback()


def make_trl_reward_func(config: RewardConfig = DEFAULT_CONFIG,
                         group_size: int | None = None,
                         collapse_threshold: float = 0.95,
                         collapse_window: int = 50,
                         on_step: Callable[[dict[str, Any]], None] | None = None,
                         reward_scale: float = 1.0) -> Callable[..., list[float]]:
    """Build a `reward_funcs`-compatible callable for Hugging Face TRL `GRPOTrainer`.

    TRL calls `reward_func(prompts=..., completions=..., **dataset_columns, log_metric=..., ...)` and expects
    `list[float]`. The returned rewards are multiplied by `reward_scale` (used by the `fixed` / `rloo` arms); every
    logged metric and `last_metrics` stay in the unscaled +1 / -c / 0 units.
    """
    tracker = CollapseTracker(threshold=collapse_threshold, window=collapse_window)
    history: list[dict[str, Any]] = []

    def arithmetic_reward_func(prompts: Sequence[Any] | None = None,
                               completions: Sequence[Any] = (),
                               ground_truth: Sequence[int | str] | None = None,
                               answer: Sequence[int | str] | None = None,
                               tier: Sequence[str] | None = None,
                               **kwargs: Any) -> list[float]:
        del prompts  # Accepted for full TRL signature compatibility
        log_metric = kwargs.get("log_metric")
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
        if callable(log_metric):
            for name, value in metric_items(metrics).items():
                log_metric(name, value)

        return [r.reward * reward_scale for r in results]

    arithmetic_reward_func.config = config  # type: ignore[attr-defined]
    arithmetic_reward_func.collapse_tracker = tracker  # type: ignore[attr-defined]
    arithmetic_reward_func.history = history  # type: ignore[attr-defined]
    arithmetic_reward_func.last_metrics = None  # type: ignore[attr-defined]
    arithmetic_reward_func.last_results = None  # type: ignore[attr-defined]
    return arithmetic_reward_func
