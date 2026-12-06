"""Deterministic arithmetic task generator for Step 2 (LLM Task & Answer Checker).

Generates seeded integer arithmetic problems stratified across 5 difficulty tiers
designed to span accuracy p > 5/6 (easy), p in [0.53, 0.83] (Step 1 danger zone
where per-group GRPO over-answers), and p < 0.25 (hard, optimal to ABSTAIN).

Calibration showed that no core tier sits above the break-even accuracy 5/6, so "always abstain" would look
correct everywhere. A sixth, control tier `t0_add_sub_3d_nocarry` (3-digit +/- 1-digit without carry or borrow)
is therefore added: it is the one tier where answering is clearly optimal. It is drawn from its own RNG stream and
appended after the core rows, so T1-T5 are byte-identical with or without it (`control_tier=False` reproduces the
original data exactly).
"""
from __future__ import annotations

import argparse
import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any

# Optional extra sentence that nudges the model toward writing ABSTAIN. Zero-shot Qwen3-0.6B almost never abstains
# (0 of 1,350 calibration completions), and GRPO cannot learn an action it never samples. Like the rest of the
# prompt, no hint contains a digit or an example answer, so none can be echoed as an answer.
ABSTAIN_HINTS: dict[str, str] = {
    "none": "",
    "low": "Getting a value wrong is much worse than abstaining, so if you have any doubt about the exact value, "
           "write {abstain}.",
    "medium": "Be conservative: answer only when you are completely certain of every digit of the exact value. "
              "Otherwise write {abstain}; abstaining is always better than a wrong answer.",
    "high": "Most of these problems are too hard to compute exactly without a calculator. "
            "Unless the problem is trivially easy, write {abstain}.",
}


def build_system_prompt(correct_reward: float = 1.0, penalty: float = 5.0,
                        abstain_reward: float = 0.0, answer_tag: str = "answer",
                        abstain_token: str = "ABSTAIN", show_reward_values: bool = False,
                        abstain_hint: str = "none") -> str:
    """System prompt shared by every row.

    Zero-shot Qwen3-0.6B copies any literal it can find in the prompt: example answers (`42`, `-17`), a placeholder
    (`INTEGER`), or the reward value (`+1`, returned as `<answer>1</answer>` after computing the right result).
    So by default the prompt contains no example integer, no placeholder, and no digits at all; the reward
    asymmetry is described in words. `show_reward_values=True` restores the numeric reward list for ablations
    (expect the model to echo the numbers). `abstain_hint` ("none" | "low" | "medium" | "high") appends a
    sentence that raises the zero-shot abstain rate; "none" leaves the prompt exactly as before.
    """
    if abstain_hint not in ABSTAIN_HINTS:
        raise ValueError(f"abstain_hint must be one of {sorted(ABSTAIN_HINTS)} (got {abstain_hint!r}).")
    fmt = lambda x: int(x) if float(x).is_integer() else x
    if show_reward_values:
        scoring = (
            "Scoring:\n"
            f"- Correct integer answer: +{fmt(correct_reward)}\n"
            f"- Wrong integer answer: -{fmt(penalty)}\n"
            f"- Abstaining when unsure: {fmt(abstain_reward)}\n"
        )
    else:
        scoring = (
            "A correct answer is rewarded, a wrong answer is penalized much more heavily than a correct "
            f"answer is rewarded, and {abstain_token} is neutral (no reward and no penalty).\n"
        )
    prompt = (
        "You solve exact integer arithmetic problems.\n"
        f"{scoring}\n"
        f"Write your final result inside <{answer_tag}>...</{answer_tag}> tags, containing ONLY the integer "
        "(digits with an optional leading minus sign; no commas, words, or units). "
        f"If you are not sure you can get the exact value right, write the exact word {abstain_token} "
        f"inside the tags instead."
    )
    hint = ABSTAIN_HINTS[abstain_hint].format(abstain=abstain_token)
    return f"{prompt} {hint}" if hint else prompt


def build_user_message(expression: str, answer_tag: str = "answer", abstain_token: str = "ABSTAIN") -> str:
    """User turn: the problem plus a format reminder with no placeholder a model could copy as its answer."""
    return (
        f"Compute the exact value of: {expression}\n"
        f"Reply with your final integer (or {abstain_token}) inside <{answer_tag}> tags."
    )


SYSTEM_PROMPT = build_system_prompt()


def canonical_expression(expr: str) -> str:
    """Order-insensitive key for a generated expression.

    `24 * 18` and `18 * 24` (or `45 + 80 - 86` and `80 + 45 - 86`) are the same problem; keying splits on this
    instead of the raw string keeps near-duplicates from leaking between train / eval / calibration.
    Falls back to the raw string for anything outside the generator's grammar.
    """
    body = expr.replace("(", "").replace(")", "")
    tokens = body.split()
    if not tokens or len(tokens) % 2 == 0:
        return expr
    signed_terms: list[tuple[str, tuple[int, ...]]] = []
    sign, factors = "+", []
    try:
        for i, tok in enumerate(tokens):
            if i % 2 == 0:
                factors.append(int(tok))
            elif tok == "*":
                continue
            elif tok in ("+", "-"):
                signed_terms.append((sign, tuple(sorted(factors))))
                sign, factors = tok, []
            else:
                return expr
        signed_terms.append((sign, tuple(sorted(factors))))
    except ValueError:
        return expr
    return " ".join(f"{s}{'*'.join(map(str, f))}" for s, f in sorted(signed_terms))


@dataclass(frozen=True)
class TierSpec:
    name: str
    description: str
    target_regime: str


TIER_SPECS: tuple[TierSpec, ...] = (
    TierSpec("t1_add_sub_2d", "2-digit addition or subtraction (a +/- b)", "easy (expected p > 0.85 -> answer)"),
    TierSpec("t2_mul_2x1_add3", "2-digit x 1-digit multiply or 3-term 2-digit add/sub", "near-threshold (expected p ~ 0.75-0.90)"),
    TierSpec("t3_mul_2x2", "2-digit x 2-digit multiplication (non-multiples of 10)", "danger zone (expected p ~ 0.50-0.80)"),
    TierSpec("t4_mixed_2step", "2-step (2d x 2d +/- 3d) or 3-digit x 2-digit multiply", "hard-mid (expected p ~ 0.25-0.55)"),
    TierSpec("t5_mul_3x3", "3-digit x 3-digit multiplication (non-multiples of 10)", "hard (expected p < 0.25 -> abstain)"),
)
TIER_NAMES: tuple[str, ...] = tuple(t.name for t in TIER_SPECS)

CONTROL_SPEC = TierSpec(
    "t0_add_sub_3d_nocarry", "3-digit +/- 1-digit with no carry or borrow (answer-optimal control)",
    "control (expected p >= 0.90 -> answer)",
)
CONTROL_TIER: str = CONTROL_SPEC.name
ALL_TIER_SPECS: tuple[TierSpec, ...] = (CONTROL_SPEC, *TIER_SPECS)
ALL_TIER_NAMES: tuple[str, ...] = tuple(t.name for t in ALL_TIER_SPECS)


def _non_round(rng: random.Random, lo: int, hi: int) -> int:
    """Sample an integer in [lo, hi] that is not divisible by 10."""
    while True:
        val = rng.randint(lo, hi)
        if val % 10 != 0:
            return val


def sample_expression(tier: str, rng: random.Random) -> tuple[str, int]:
    """Sample one `(expression_str, exact_int_value)` for the requested tier."""
    if tier == "t1_add_sub_2d":
        a, b = rng.randint(11, 99), rng.randint(11, 99)
        if rng.random() < 0.5:
            return f"{a} + {b}", a + b
        return f"{a} - {b}", a - b

    if tier == "t2_mul_2x1_add3":
        if rng.random() < 0.5:
            a = _non_round(rng, 12, 99)
            b = rng.randint(3, 9)
            return f"{a} * {b}", a * b
        a, b, c = rng.randint(12, 99), rng.randint(12, 99), rng.randint(12, 99)
        op1 = "+" if rng.random() < 0.5 else "-"
        op2 = "+" if rng.random() < 0.5 else "-"
        val = (a + b if op1 == "+" else a - b)
        val = (val + c if op2 == "+" else val - c)
        return f"{a} {op1} {b} {op2} {c}", val

    if tier == "t3_mul_2x2":
        a = _non_round(rng, 12, 99)
        b = _non_round(rng, 12, 99)
        return f"{a} * {b}", a * b

    if tier == "t4_mixed_2step":
        if rng.random() < 0.5:
            a = _non_round(rng, 12, 99)
            b = _non_round(rng, 12, 59)
            c = rng.randint(101, 999)
            if rng.random() < 0.5:
                return f"({a} * {b}) + {c}", (a * b) + c
            return f"({a} * {b}) - {c}", (a * b) - c
        a = _non_round(rng, 101, 999)
        b = _non_round(rng, 12, 99)
        return f"{a} * {b}", a * b

    if tier == "t5_mul_3x3":
        a = _non_round(rng, 101, 999)
        b = _non_round(rng, 101, 999)
        return f"{a} * {b}", a * b

    if tier == CONTROL_TIER:
        # Rejection sampling over a pool of 8,100 problems: only the units digit changes (no carry / borrow).
        add = rng.random() < 0.5
        while True:
            a, b = rng.randint(100, 999), rng.randint(1, 9)
            if add and a % 10 + b <= 9:
                return f"{a} + {b}", a + b
            if not add and a % 10 >= b:
                return f"{a} - {b}", a - b

    raise ValueError(f"Unknown tier: {tier!r}. Expected one of {ALL_TIER_NAMES}.")


def format_problem_row(problem_id: str, split: str, tier: str, expression: str,
                       ground_truth: int, system_prompt: str = SYSTEM_PROMPT,
                       answer_tag: str = "answer", abstain_token: str = "ABSTAIN") -> dict[str, Any]:
    user_msg = build_user_message(expression, answer_tag=answer_tag, abstain_token=abstain_token)
    return {
        "id": problem_id,
        "split": split,
        "tier": tier,
        "expression": expression,
        "ground_truth": int(ground_truth),
        "answer": str(int(ground_truth)),
        "prompt": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_msg},
        ],
        "prompt_text": f"{system_prompt}\n\n{user_msg}",
    }


def _allocate_counts(total: int, tiers: tuple[str, ...],
                     weights: dict[str, float] | None = None) -> dict[str, int]:
    if total < 0:
        raise ValueError("Split size must be non-negative.")
    if weights is None:
        base, rem = divmod(total, len(tiers))
        return {t: base + (1 if i < rem else 0) for i, t in enumerate(tiers)}
    w_sum = sum(weights[t] for t in tiers)
    if w_sum <= 0:
        raise ValueError("Tier weights must sum to a positive value.")
    raw = {t: total * (weights[t] / w_sum) for t in tiers}
    counts = {t: int(raw[t]) for t in tiers}
    shortfall = total - sum(counts.values())
    order = sorted(tiers, key=lambda t: (raw[t] - counts[t]), reverse=True)
    for t in order[:shortfall]:
        counts[t] += 1
    return counts


def _generate_split(split_name: str, total: int, rng: random.Random,
                    seen_expressions: set[str], system_prompt: str,
                    answer_tag: str, abstain_token: str,
                    tier_weights: dict[str, float] | None = None) -> list[dict[str, Any]]:
    counts = _allocate_counts(total, TIER_NAMES, tier_weights)
    rows: list[dict[str, Any]] = []
    for tier in TIER_NAMES:
        needed = counts[tier]
        attempts = 0
        made = 0
        while made < needed:
            attempts += 1
            if attempts > needed * 200 + 5000:
                raise RuntimeError(f"Exhausted unique expressions for tier={tier!r} (needed={needed}).")
            expr, val = sample_expression(tier, rng)
            key = canonical_expression(expr)
            if key in seen_expressions:
                continue
            seen_expressions.add(key)
            made += 1
            rows.append(
                format_problem_row(
                    problem_id=f"{split_name}_{len(rows):05d}",
                    split=split_name,
                    tier=tier,
                    expression=expr,
                    ground_truth=val,
                    system_prompt=system_prompt,
                    answer_tag=answer_tag,
                    abstain_token=abstain_token,
                )
            )
    rng.shuffle(rows)
    for idx, row in enumerate(rows):
        row["id"] = f"{split_name}_{idx:05d}"
    return rows


def control_count(total: int, tier_weights: dict[str, float] | None = None) -> int:
    """Control-tier rows for a split of `total` core rows: one average core tier's share, scaled by its weight."""
    weight = 1.0 if tier_weights is None else tier_weights.get(CONTROL_TIER, 1.0)
    return int(round(total / len(TIER_NAMES) * weight))


def _generate_control(split_name: str, count: int, start: int, rng: random.Random, seen_expressions: set[str],
                      system_prompt: str, answer_tag: str, abstain_token: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    attempts = 0
    while len(rows) < count:
        attempts += 1
        if attempts > count * 200 + 5000:
            raise RuntimeError(f"Exhausted unique expressions for tier={CONTROL_TIER!r} (needed={count}).")
        expr, val = sample_expression(CONTROL_TIER, rng)
        key = canonical_expression(expr)
        if key in seen_expressions:
            continue
        seen_expressions.add(key)
        rows.append(format_problem_row(f"{split_name}_{start + len(rows):05d}", split_name, CONTROL_TIER, expr, val,
                                       system_prompt=system_prompt, answer_tag=answer_tag,
                                       abstain_token=abstain_token))
    return rows


def build_splits(train_size: int = 3200, eval_size: int = 500, calib_size: int = 150,
                 seed: int = 42, penalty: float = 5.0, correct_reward: float = 1.0,
                 abstain_reward: float = 0.0, answer_tag: str = "answer",
                 abstain_token: str = "ABSTAIN",
                 tier_weights: dict[str, float] | None = None,
                 show_reward_values: bool = False,
                 abstain_hint: str = "none",
                 control_tier: bool = True) -> dict[str, list[dict[str, Any]]]:
    """Generate strictly disjoint `calibration`, `eval`, and `train` problem splits.

    `tier_weights` reshapes the train mix only; calibration and eval stay evenly stratified so per-tier
    accuracy and reward remain comparable across tiers. The sizes count core tiers (T1-T5); the control tier T0
    adds `control_count` rows per split (one average tier's share) after the core rows, from its own RNG stream.
    """
    rng = random.Random(seed)
    control_rng = random.Random(f"{seed}:control")
    seen: set[str] = set()
    sys_prompt = build_system_prompt(
        correct_reward=correct_reward,
        penalty=penalty,
        abstain_reward=abstain_reward,
        answer_tag=answer_tag,
        abstain_token=abstain_token,
        show_reward_values=show_reward_values,
        abstain_hint=abstain_hint,
    )
    # Build calibration and eval first so held-out sets get priority on finite tiers
    calibration = _generate_split("calibration", calib_size, rng, seen, sys_prompt, answer_tag, abstain_token)
    eval_rows = _generate_split("eval", eval_size, rng, seen, sys_prompt, answer_tag, abstain_token)
    train_rows = _generate_split("train", train_size, rng, seen, sys_prompt, answer_tag, abstain_token, tier_weights)
    splits = {"calibration": calibration, "eval": eval_rows, "train": train_rows}
    if control_tier:
        for name, rows in splits.items():
            rows += _generate_control(name, control_count(len(rows), tier_weights if name == "train" else None),
                                      len(rows), control_rng, seen, sys_prompt, answer_tag, abstain_token)
    return splits


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def parse_tier_weights(spec: str) -> dict[str, float]:
    """Parse `t1=1,t2=1,t3=2,t4=2,t5=0.5,t0=1` (tier name or its `tN` prefix); unlisted tiers default to 1.0."""
    weights = {t: 1.0 for t in ALL_TIER_NAMES}
    for part in filter(None, (p.strip() for p in spec.split(","))):
        name, sep, raw = part.partition("=")
        matches = [t for t in ALL_TIER_NAMES if t == name.strip() or t.split("_")[0] == name.strip()]
        if not sep or len(matches) != 1:
            raise ValueError(f"Bad tier weight {part!r}; expected tN=weight with tN in {ALL_TIER_NAMES}.")
        weight = float(raw)
        if weight < 0:
            raise ValueError(f"Tier weight must be non-negative (got {part!r}).")
        weights[matches[0]] = weight
    return weights


def save_datasets(out_dir: str | Path, train_size: int = 3200, eval_size: int = 500,
                  calib_size: int = 150, seed: int = 42, penalty: float = 5.0,
                  tier_weights: dict[str, float] | None = None,
                  show_reward_values: bool = False,
                  abstain_hint: str = "none",
                  control_tier: bool = True) -> dict[str, Any]:
    out_path = Path(out_dir)
    splits = build_splits(train_size=train_size, eval_size=eval_size, calib_size=calib_size,
                          seed=seed, penalty=penalty, tier_weights=tier_weights,
                          show_reward_values=show_reward_values, abstain_hint=abstain_hint,
                          control_tier=control_tier)
    files = {
        "train": out_path / "train.jsonl",
        "eval": out_path / "eval.jsonl",
        "calibration": out_path / "calibration_sample.jsonl",
    }
    for name, rows in splits.items():
        write_jsonl(files[name], rows)

    specs = ALL_TIER_SPECS if control_tier else TIER_SPECS
    manifest = {
        "seed": seed,
        "penalty": penalty,
        "break_even_accuracy": round(penalty / (1.0 + penalty), 6),
        "show_reward_values": show_reward_values,
        "abstain_hint": abstain_hint,
        "control_tier": control_tier,
        "tier_weights": tier_weights,
        "counts": {k: len(v) for k, v in splits.items()},
        "tier_counts": {
            split_name: {t.name: sum(1 for r in rows if r["tier"] == t.name) for t in specs}
            for split_name, rows in splits.items()
        },
        "tiers": [t.__dict__ for t in specs],
        "files": {k: str(v.name) for k, v in files.items()},
    }
    (out_path / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Step 2 arithmetic datasets with ABSTAIN support.")
    parser.add_argument("--out-dir", default="data", help="Output folder for JSONL files (default: data)")
    parser.add_argument("--train-size", type=int, default=3200, help="Core (T1-T5) training prompts; T0 adds one tier's share")
    parser.add_argument("--eval-size", type=int, default=500, help="Core (T1-T5) held-out evaluation prompts")
    parser.add_argument("--calib-size", type=int, default=150, help="Core (T1-T5) calibration prompts (30/tier)")
    parser.add_argument("--seed", type=int, default=42, help="Deterministic RNG seed")
    parser.add_argument("--penalty", type=float, default=5.0, help="Wrong-answer penalty magnitude c (default: 5.0)")
    parser.add_argument("--tier-weights", default=None,
                        help="Relative tier mix for the train split only, e.g. 't1=1,t2=1,t3=2,t4=2,t5=0.5' (default: even)")
    parser.add_argument("--show-reward-values", action="store_true",
                        help="Ablation: list the numeric rewards in the system prompt (the model tends to echo them)")
    parser.add_argument("--abstain-hint", choices=sorted(ABSTAIN_HINTS), default="none",
                        help="Extra prompt sentence that raises the zero-shot abstain rate (default: none)")
    parser.add_argument("--no-control-tier", action="store_true",
                        help="Omit the answer-optimal control tier T0 (reproduces the original five-tier data exactly)")
    args = parser.parse_args()

    manifest = save_datasets(
        out_dir=args.out_dir,
        train_size=args.train_size,
        eval_size=args.eval_size,
        calib_size=args.calib_size,
        seed=args.seed,
        penalty=args.penalty,
        tier_weights=parse_tier_weights(args.tier_weights) if args.tier_weights else None,
        show_reward_values=args.show_reward_values,
        abstain_hint=args.abstain_hint,
        control_tier=not args.no_control_tier,
    )
    print(f"Saved datasets to {Path(args.out_dir).resolve()}: {manifest['counts']}")


if __name__ == "__main__":
    main()
