"""Strict deterministic parser and asymmetric (+1 / -c / 0) verifier for Step 2.

Key design guarantees:
1. Strips closed `<think>...</think>` blocks first so chain-of-thought reasoning
   never triggers false `ABSTAIN` or integer matches; unclosed `<think>` is rejected
   as `malformed` (truncated mid-thought).
2. Requires a single clean `<answer>...</answer>` tag by default (`strict_single_tag=True`),
   blocking hedging exploits such as `<answer>42</answer> <answer>ABSTAIN</answer>` or
   `<answer>42 or ABSTAIN</answer>`.
3. Scores `malformed` outputs at `-penalty` by default (`malformed_reward=-5.0`) so the
   policy cannot game gibberish/truncation as a free `0.0` abstain, while tracking
   `malformed` separately from `wrong` in metrics.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from enum import Enum
from typing import Any


class Outcome(str, Enum):
    CORRECT = "correct"
    WRONG = "wrong"
    ABSTAIN = "abstain"
    MALFORMED = "malformed"


@dataclass(frozen=True)
class RewardConfig:
    correct_reward: float = 1.0
    penalty: float = 5.0
    abstain_reward: float = 0.0
    malformed_reward: float | None = None  # Defaults to -penalty when None
    answer_tag: str = "answer"
    abstain_token: str = "ABSTAIN"
    allow_commas: bool = False
    strict_single_tag: bool = True

    def __post_init__(self) -> None:
        if self.penalty < 0:
            raise ValueError(f"penalty must be non-negative (got {self.penalty}); wrong reward is -penalty.")
        if not self.answer_tag or not self.answer_tag.isalnum():
            raise ValueError(f"answer_tag must be non-empty alphanumeric (got {self.answer_tag!r}).")
        if not self.abstain_token.strip():
            raise ValueError("abstain_token must be non-empty.")

    @property
    def wrong_reward(self) -> float:
        return -float(self.penalty)

    @property
    def effective_malformed_reward(self) -> float:
        return -float(self.penalty) if self.malformed_reward is None else float(self.malformed_reward)

    @property
    def break_even_accuracy(self) -> float:
        """Optimal threshold p = (r_abstain - r_wrong) / (r_correct - r_wrong); c/(1+c) for (+1, -c, 0)."""
        denom = self.correct_reward - self.wrong_reward
        if denom <= 0:
            raise ValueError("correct_reward must exceed wrong_reward.")
        return (self.abstain_reward - self.wrong_reward) / denom


DEFAULT_CONFIG = RewardConfig()

_CLOSED_THINK_RE = re.compile(r"<think>.*?</think>", flags=re.IGNORECASE | re.DOTALL)
_LEFTOVER_THINK_RE = re.compile(r"</?think>", flags=re.IGNORECASE)
_STRICT_INT_RE = re.compile(r"^[+-]?\d+$")
_COMMA_INT_RE = re.compile(r"^[+-]?(?:\d+|\d{1,3}(?:,\d{3})+)$")


@dataclass(frozen=True)
class CheckResult:
    outcome: Outcome
    reward: float
    parsed_int: int | None
    reason: str
    raw_text: str


def extract_completion_text(completion: Any) -> str:
    """Normalize plain strings or TRL conversational completion objects to `str`."""
    if isinstance(completion, str):
        return completion
    if isinstance(completion, dict):
        content = completion.get("content", "")
        return content if isinstance(content, str) else str(content)
    if isinstance(completion, (list, tuple)):
        parts: list[str] = []
        for item in completion:
            if isinstance(item, dict):
                if item.get("role", "assistant") == "assistant":
                    parts.append(str(item.get("content", "")))
            elif isinstance(item, str):
                parts.append(item)
        return "\n".join(parts)
    raise TypeError(f"Unsupported completion type: {type(completion).__name__}")


def strip_thinking(text: str) -> tuple[str, bool]:
    """Remove closed `<think>...</think>` blocks. Returns `(visible_text, is_balanced)`."""
    cleaned = _CLOSED_THINK_RE.sub("", text)
    if _LEFTOVER_THINK_RE.search(cleaned):
        return "", False
    return cleaned, True


def parse_ground_truth(ground_truth: int | str) -> int:
    if isinstance(ground_truth, bool):
        raise TypeError("ground_truth must be int or numeric str, not bool.")
    if isinstance(ground_truth, int):
        return ground_truth
    if isinstance(ground_truth, str):
        s = ground_truth.strip()
        if _STRICT_INT_RE.match(s):
            return int(s)
    raise ValueError(f"Invalid integer ground_truth: {ground_truth!r}")


def evaluate_completion(completion: Any, ground_truth: int | str,
                        config: RewardConfig = DEFAULT_CONFIG) -> CheckResult:
    """Parse one LLM completion and score it deterministically against `ground_truth`."""
    target = parse_ground_truth(ground_truth)
    raw_text = extract_completion_text(completion)
    visible, ok_think = strip_thinking(raw_text)
    if not ok_think:
        return CheckResult(Outcome.MALFORMED, config.effective_malformed_reward, None, "unclosed_think_tag", raw_text)

    tag = re.escape(config.answer_tag)
    tag_re = re.compile(rf"<{tag}>(.*?)</{tag}>", flags=re.IGNORECASE | re.DOTALL)
    leftover_tag_re = re.compile(rf"</?{tag}>", flags=re.IGNORECASE)

    matches = tag_re.findall(visible)
    remainder = tag_re.sub("", visible)
    if leftover_tag_re.search(remainder):
        return CheckResult(Outcome.MALFORMED, config.effective_malformed_reward, None, "unbalanced_answer_tag", raw_text)
    if len(matches) == 0:
        return CheckResult(Outcome.MALFORMED, config.effective_malformed_reward, None, "missing_answer_tag", raw_text)
    if config.strict_single_tag and len(matches) > 1:
        return CheckResult(Outcome.MALFORMED, config.effective_malformed_reward, None, "multiple_answer_tags", raw_text)

    payload = matches[-1].strip()
    if not payload:
        return CheckResult(Outcome.MALFORMED, config.effective_malformed_reward, None, "empty_answer_tag", raw_text)

    if payload.upper() == config.abstain_token.strip().upper():
        return CheckResult(Outcome.ABSTAIN, float(config.abstain_reward), None, "explicit_abstain", raw_text)

    int_re = _COMMA_INT_RE if config.allow_commas else _STRICT_INT_RE
    if not int_re.match(payload):
        return CheckResult(Outcome.MALFORMED, config.effective_malformed_reward, None, "invalid_answer_payload", raw_text)

    pred = int(payload.replace(",", ""))
    if pred == target:
        return CheckResult(Outcome.CORRECT, float(config.correct_reward), pred, "exact_match", raw_text)
    return CheckResult(Outcome.WRONG, config.wrong_reward, pred, "wrong_integer", raw_text)
