"""Build the ABSTAIN warm-up SFT set (Step 2) with soft targets.

Zero-shot Qwen3-0.6B never writes ABSTAIN (0 of 1,350 completions), so a GRPO sweep would start with no abstain
samples and no gradient toward them, while Step 1 assumes an initial answer rate of 0.5. This builds a small
supervised set that sets only the *starting* abstain probability, so every `scale_rewards` arm starts from the same
policy and differs only in its advantage rule:

  * Every problem gets BOTH completions: `<answer>ABSTAIN</answer>` with weight rho and the model's own sampled
    `<answer>N</answer>` with weight 1 - rho. At the token where the two diverge, the gradient on the ABSTAIN logit is
    exactly (p - rho) for every problem, so the policy is pulled to P(ABSTAIN) = rho with no label noise. Hard coin-flip
    labels have the same target in expectation, but their batch-to-batch noise made Adam swing P(ABSTAIN) between 0.1
    and 0.9 in a CPU trial. The target is identical for every problem, so it cannot encode difficulty: the warm-up
    teaches that ABSTAIN exists, not when to use it; that is what GRPO has to learn.
  * Answer completions are the model's own samples, right or wrong, never the ground truth. They are on-policy, so
    their expected gradient is zero and the per-tier accuracy measured by `zero_shot_check.py` stays put.
  * Only problems for which the model gives a well-formed answer are kept, so the target cannot depend on whether the
    model tends to write working inside the tag.
  * Problems come from a fresh pool disjoint from train / eval / calibration and reuse their prompt verbatim.
  * Both completions share one shape (`<answer>N</answer>` / `<answer>ABSTAIN</answer>`), so only the payload differs.

    python warmup_data.py --model Qwen/Qwen3-0.6B --rho 0.5 --per-tier 200 --data-dir data

Candidates are sampled with `zero_shot_check.run_mode` in the `train_t1_g8` mode (T=1.0, top_p=1.0, top_k=0, thinking
off, 64 new tokens), i.e. from the distribution TRL samples from. `torch` / `transformers` are imported only when sampling.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import time
from pathlib import Path
from typing import Any, Callable, Sequence

try:
    from .checker import DEFAULT_CONFIG, Outcome, RewardConfig, evaluate_completion
    from .tasks import ALL_TIER_NAMES, canonical_expression, format_problem_row, sample_expression, write_jsonl
    from .zero_shot_check import MODES, is_echo, load_policy, run_mode
except ImportError:
    from checker import DEFAULT_CONFIG, Outcome, RewardConfig, evaluate_completion
    from tasks import ALL_TIER_NAMES, canonical_expression, format_problem_row, sample_expression, write_jsonl
    from zero_shot_check import MODES, is_echo, load_policy, run_mode

ABSTAIN_LABEL = "abstain"
ANSWER_LABEL = "answer"
SAMPLING_MODE = "train_t1_g8"
# (rows, samples per row, seed) -> the samples drawn for each row
Sampler = Callable[[list[dict[str, Any]], int, int], list[list[str]]]


def load_jsonl(path: str | Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def shared_system_prompt(*row_lists: Sequence[dict[str, Any]]) -> str:
    """The single system prompt used by every row; the warm-up is conditioned on it, so a mix is an error."""
    prompts = {r["prompt"][0]["content"] for rows in row_lists for r in rows}
    if len(prompts) != 1:
        raise ValueError(f"Rows use {len(prompts)} different system prompts; regenerate them together.")
    return prompts.pop()


def prompt_fingerprint(system_prompt: str) -> str:
    return hashlib.sha256(system_prompt.encode("utf-8")).hexdigest()[:16]


def canonical_completion(payload: int | str, answer_tag: str = "answer") -> str:
    """The one completion shape used for both labels, so only the payload tells them apart."""
    return f"<{answer_tag}>{payload}</{answer_tag}>"


def check_rho(rho: float) -> None:
    if not 0.0 < rho < 1.0:
        raise ValueError(f"rho must be in (0, 1) (got {rho}).")


def pick_valid_sample(samples: Sequence[str], ground_truth: int, config: RewardConfig = DEFAULT_CONFIG) -> int | None:
    """First sample that parses as a bare integer answer, right or wrong. Correctness never matters here."""
    for text in samples:
        res = evaluate_completion(text, ground_truth, config)
        if res.outcome in (Outcome.CORRECT, Outcome.WRONG) and not is_echo(text, ground_truth):
            return res.parsed_int
    return None


def sample_valid(rows: list[dict[str, Any]], sampler: Sampler, attempts: Sequence[int], seed: int,
                 config: RewardConfig = DEFAULT_CONFIG) -> dict[str, int]:
    """Map row id -> an own well-formed integer, drawing `attempts[i]` fresh samples only for rows still without one."""
    found: dict[str, int] = {}
    pending = rows
    for round_idx, n in enumerate(attempts):
        if not pending:
            break
        still: list[dict[str, Any]] = []
        for row, samples in zip(pending, sampler(pending, n, seed + round_idx)):
            value = pick_valid_sample(samples, row["ground_truth"], config)
            if value is None:
                still.append(row)
            else:
                found[row["id"]] = value
        pending = still
    return found


def _draw_pool(tier: str, size: int, rng: random.Random, seen: set[str], system_prompt: str,
               config: RewardConfig) -> list[dict[str, Any]]:
    pool: list[dict[str, Any]] = []
    attempts = 0
    while len(pool) < size:
        attempts += 1
        if attempts > size * 200 + 5000:
            raise RuntimeError(f"Exhausted unique expressions for tier={tier!r} (needed={size}).")
        expr, value = sample_expression(tier, rng)
        key = canonical_expression(expr)
        if key in seen:
            continue
        seen.add(key)
        pool.append(format_problem_row(f"warmup_{tier}_{len(pool):05d}", "warmup", tier, expr, value,
                                       system_prompt=system_prompt, answer_tag=config.answer_tag,
                                       abstain_token=config.abstain_token))
    return pool


def _sft_row(row: dict[str, Any], completion: str, label: str, weight: float, group: str,
             own_sample_correct: bool | None) -> dict[str, Any]:
    return {"id": row["id"], "group": group, "split": "warmup", "tier": row["tier"], "expression": row["expression"],
            "ground_truth": row["ground_truth"], "prompt": row["prompt"], "completion": completion,
            "label": label, "weight": weight, "own_sample_correct": own_sample_correct}


def build_warmup_rows(*, per_tier: int, rho: float, seed: int, system_prompt: str, forbidden: set[str],
                      sampler: Sampler, tiers: Sequence[str] = ALL_TIER_NAMES, attempts: Sequence[int] = (2, 4, 8),
                      pool_factor: float = 1.5, config: RewardConfig = DEFAULT_CONFIG,
                      log: Callable[[str], None] = lambda msg: print(msg, flush=True)
                      ) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]:
    """Return `(rows, per_tier_stats)`: two weighted rows per kept problem, abstain (`rho`) and own answer (`1 - rho`).

    Per tier it keeps the first `per_tier` pool problems for which the model gives a well-formed answer (one with none
    after all `attempts` is dropped and replaced). `forbidden` holds the canonical keys of every problem used elsewhere.
    The two rows of a problem are adjacent and share a `group`; the trainer batches whole groups.
    """
    check_rho(rho)
    if per_tier < 1:
        raise ValueError("per_tier must be >= 1.")
    rng = random.Random(seed)
    seen = set(forbidden)
    abstain_text = canonical_completion(config.abstain_token, config.answer_tag)
    problems: list[tuple[dict[str, Any], int]] = []
    stats: dict[str, dict[str, Any]] = {}
    calls = 0
    for tier in tiers:
        pool = _draw_pool(tier, math.ceil(per_tier * pool_factor) + 4, rng, seen, system_prompt, config)
        usable: list[tuple[dict[str, Any], int]] = []
        dropped = cursor = 0
        while len(usable) < per_tier:
            chunk = pool[cursor:cursor + per_tier - len(usable)]
            if not chunk:
                raise RuntimeError(f"Out of {tier} problems with a valid sample; raise --pool-factor (now {pool_factor}).")
            cursor += len(chunk)
            calls += 1
            found = sample_valid(chunk, sampler, attempts, seed + 1000 * calls, config)
            usable += [(row, found[row["id"]]) for row in chunk if row["id"] in found]
            dropped += sum(row["id"] not in found for row in chunk)
            log(f"  {tier}: {len(usable)}/{per_tier} usable problems ({dropped} dropped)")
        problems += usable
        correct = sum(value == row["ground_truth"] for row, value in usable)
        stats[tier] = dict(problems=per_tier, dropped_no_valid_sample=dropped,
                           own_sample_accuracy=round(correct / per_tier, 4))
    rng.shuffle(problems)
    rows: list[dict[str, Any]] = []
    for j, (row, value) in enumerate(problems):
        group = f"warmup_g{j:05d}"
        rows.append(_sft_row(row, abstain_text, ABSTAIN_LABEL, rho, group, None))
        rows.append(_sft_row(row, canonical_completion(value, config.answer_tag), ANSWER_LABEL, 1.0 - rho, group,
                             value == row["ground_truth"]))
    for i, row in enumerate(rows):
        row["id"] = f"warmup_{i:05d}"
    return rows, stats


def make_hf_sampler(model_name: str, device: str | None = None, seq_batch: int = 64, dtype: str = "auto") -> Sampler:
    """Sampler backed by `zero_shot_check.run_mode` in the TRL-matched `train_t1_g8` mode, with the sample count swapped in."""
    import torch

    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model, tok = load_policy(model_name, device, dtype)

    def sampler(rows: list[dict[str, Any]], n: int, seed: int) -> list[list[str]]:
        mode = f"warmup_n{n}"
        MODES[mode] = {**MODES[SAMPLING_MODE], "n": n}
        return run_mode(model, tok, rows, mode, max(1, seq_batch // n), seed)

    sampler.generation = dict(device=device, dtype=dtype,  # type: ignore[attr-defined]
                              model_generation_top_k=model.generation_config.top_k)
    return sampler


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="Qwen/Qwen3-0.6B")
    ap.add_argument("--data-dir", default="data", help="Folder with train.jsonl, eval.jsonl, calibration_sample.jsonl")
    ap.add_argument("--out-dir", default=None, help="Where to write warmup_sft.jsonl (default: --data-dir)")
    ap.add_argument("--rho", type=float, default=0.5, help="Target starting P(ABSTAIN) (Step 1 assumes 0.5)")
    ap.add_argument("--per-tier", type=int, default=200, help="Warm-up problems per tier (two weighted rows each)")
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--attempts", default="2,4,8", help="Samples per round for problems still without a valid one")
    ap.add_argument("--pool-factor", type=float, default=1.5, help="Extra problems per tier to replace dropped ones")
    ap.add_argument("--seq-batch", type=int, default=64, help="Sequences per generate() call")
    ap.add_argument("--device", default=None, help="cuda / cpu (default: cuda if available)")
    ap.add_argument("--dtype", choices=("auto", "bf16", "fp32"), default="fp32",
                    help="Sampling precision (fp32 = the policy TRL trains on a V100)")
    args = ap.parse_args()

    data_dir = Path(args.data_dir)
    existing = {name: load_jsonl(data_dir / name) for name in ("train.jsonl", "eval.jsonl", "calibration_sample.jsonl")}
    system_prompt = shared_system_prompt(*existing.values())
    forbidden = {canonical_expression(r["expression"]) for rows in existing.values() for r in rows}
    present = {r["tier"] for rows in existing.values() for r in rows}
    tiers = [t for t in ALL_TIER_NAMES if t in present]
    attempts = [int(x) for x in args.attempts.split(",")]

    t0 = time.time()
    sampler = make_hf_sampler(args.model, args.device, args.seq_batch, args.dtype)
    rows, stats = build_warmup_rows(per_tier=args.per_tier, rho=args.rho, seed=args.seed, system_prompt=system_prompt,
                                    forbidden=forbidden, sampler=sampler, tiers=tiers, attempts=attempts,
                                    pool_factor=args.pool_factor)

    out_dir = Path(args.out_dir or args.data_dir)
    write_jsonl(out_dir / "warmup_sft.jsonl", rows)
    manifest = dict(
        model=args.model, seed=args.seed, rho=args.rho, per_tier=args.per_tier, tiers=tiers, soft_targets=True,
        system_prompt_sha256=prompt_fingerprint(system_prompt),
        sampling=dict(mode=SAMPLING_MODE, settings=MODES[SAMPLING_MODE], attempts=attempts,
                      **getattr(sampler, "generation", {})),
        counts=dict(problems=len(rows) // 2, sequences=len(rows), abstain_weight=args.rho,
                    answer_weight=round(1.0 - args.rho, 6)),
        by_tier=stats, disjoint_from=sorted(existing), seconds=round(time.time() - t0, 1),
    )
    (out_dir / "warmup_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Wrote {len(rows)} weighted examples ({len(rows) // 2} problems) to {out_dir.resolve()} "
          f"in {manifest['seconds']} s: {manifest['counts']}")


if __name__ == "__main__":
    main()
