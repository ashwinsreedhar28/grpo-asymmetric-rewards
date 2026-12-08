"""Build the data for the Step 2b runs (CPU, a few seconds).

    python prep_data.py

Reads Vidhya's data/train.jsonl and data/eval.jsonl and writes runs/data/:
  train.jsonl          her 3,200 training problems (+ T0 easy problems with --with-t0)
  eval.jsonl           her 500 eval problems (+ T0 easy problems with --with-t0)
  warmup_prompts.jsonl 200 fresh problems per tier for the warm-up fine-tune, none in train, eval or calibration

The team kept Vidhya's five tiers (Dec 2), so T0 is off by default. --with-t0 adds "t0_easy" (1-digit +, -, x or
2-digit +/- 1-digit), a tier the model should keep answering under every rule.
Every problem uses Vidhya's prompt, so the model sees the same system prompt everywhere.
"""
from __future__ import annotations

import argparse
import random
from collections import Counter

from common import RUNS_DIR, read_jsonl, step2a_dir, write_jsonl

import tasks  # Vidhya's generator

T0 = "t0_easy"


def sample_t0(rng: random.Random) -> tuple[str, int]:
    if rng.random() < 1 / 3:
        a, b = rng.randint(2, 9), rng.randint(2, 9)
        op = rng.choice("+-*")
        return f"{a} {op} {b}", {"+": a + b, "-": a - b, "*": a * b}[op]
    a, b = rng.randint(11, 99), rng.randint(2, 9)
    if rng.random() < 0.5:
        return f"{a} + {b}", a + b
    return f"{a} - {b}", a - b


def single_digit_pool() -> list[tuple[str, int]]:
    """Every single-digit problem, once per canonical form: a + b (1-9), a - b with a >= b (1-9), a x b (2-9).
    The warm-up model answers these right 95-99 % of the time when it answers (T = 1.0), the mixed T0 only 81 %."""
    out = {}
    for a in range(1, 10):
        for b in range(1, 10):
            out.setdefault(tasks.canonical_expression(f"{a} + {b}"), (f"{a} + {b}", a + b))
            if a >= b:
                out.setdefault(tasks.canonical_expression(f"{a} - {b}"), (f"{a} - {b}", a - b))
            if a >= 2 and b >= 2:
                out.setdefault(tasks.canonical_expression(f"{a} * {b}"), (f"{a} * {b}", a * b))
    return list(out.items())


def single_t0(n_train: int, n_eval: int, n_warm: int, rng: random.Random, seen: set[str]):
    """T0 from the single-digit pool. There are only ~125 such problems, so the eval problems are held out (unique,
    unseen) and train / warm-up repeat the rest, cycling through a fresh shuffle each pass."""
    pool = [(k, p) for k, p in single_digit_pool() if k not in seen]
    rng.shuffle(pool)
    if n_eval >= len(pool):
        raise RuntimeError(f"only {len(pool)} single-digit problems, cannot hold out {n_eval} for eval")
    held, rest = pool[:n_eval], [p for _, p in pool[n_eval:]]
    seen.update(k for k, _ in pool)

    def cycle(n: int) -> list[tuple[str, int]]:
        out = []
        while len(out) < n:
            out += rng.sample(rest, len(rest))
        return out[:n]

    fmt = lambda split, items: [tasks.format_problem_row(f"{split}_{T0}_{i:05d}", split, T0, e, v)
                                for i, (e, v) in enumerate(items)]
    return fmt("train", cycle(n_train)), fmt("eval", [p for _, p in held]), fmt("warmup", cycle(n_warm))


def fresh(split: str, n: int, sampler, tier: str, rng: random.Random, seen: set[str]) -> list[dict]:
    rows, tries = [], 0
    while len(rows) < n:
        tries += 1
        if tries > 200 * n + 5000:
            raise RuntimeError(f"ran out of unique {tier} problems")
        expr, val = sampler(rng)
        key = tasks.canonical_expression(expr)
        if key in seen:
            continue
        seen.add(key)
        rows.append(tasks.format_problem_row(f"{split}_{tier}_{len(rows):05d}", split, tier, expr, val))
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", default=None, help="Vidhya's data folder (default: <step2a>/data)")
    ap.add_argument("--out", default=str(RUNS_DIR / "data"))
    ap.add_argument("--t0-train", type=int, default=400)
    ap.add_argument("--t0-eval", type=int, default=100)
    ap.add_argument("--warmup-per-tier", type=int, default=200)
    ap.add_argument("--with-t0", action="store_true", help="add the T0 easy tier (off by default)")
    ap.add_argument("--t0-kind", choices=["mixed", "single"], default="mixed",
                    help="mixed = 1-digit or 2-digit +/- 1-digit, all unique (Dec 6 run); single = single-digit only, "
                         "eval held out and train / warm-up repeating the rest (pass --t0-eval 40)")
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()

    src = args.src or str(step2a_dir() / "data")
    train, evl = read_jsonl(f"{src}/train.jsonl"), read_jsonl(f"{src}/eval.jsonl")
    calib = read_jsonl(f"{src}/calibration_sample.jsonl")
    seen = {tasks.canonical_expression(r["expression"]) for r in train + evl + calib}
    rng = random.Random(args.seed)

    warm_t0 = None
    if args.with_t0 and args.t0_kind == "single":
        t0_train, t0_eval, warm_t0 = single_t0(args.t0_train, args.t0_eval, args.warmup_per_tier, rng, seen)
        train += t0_train
        evl += t0_eval
    elif args.with_t0:
        train += fresh("train", args.t0_train, sample_t0, T0, rng, seen)
        evl += fresh("eval", args.t0_eval, sample_t0, T0, rng, seen)
    rng.shuffle(train)

    tiers = ([T0] if args.with_t0 else []) + list(tasks.TIER_NAMES)
    warm = []
    for t in tiers:
        if t == T0 and warm_t0 is not None:
            warm += warm_t0
            continue
        sampler = sample_t0 if t == T0 else (lambda r, t=t: tasks.sample_expression(t, r))
        warm += fresh("warmup", args.warmup_per_tier, sampler, t, rng, seen)
    rng.shuffle(warm)

    write_jsonl(f"{args.out}/train.jsonl", train)
    write_jsonl(f"{args.out}/eval.jsonl", evl)
    write_jsonl(f"{args.out}/warmup_prompts.jsonl", warm)
    for name, rows in [("train", train), ("eval", evl), ("warmup_prompts", warm)]:
        print(f"{name:15s} {len(rows):5d}  {dict(sorted(Counter(r['tier'] for r in rows).items()))}")


if __name__ == "__main__":
    main()
