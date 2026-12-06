"""One GRPO run of the Step 2 study: a single advantage rule (`--arm`) and seed, trained with TRL's GRPOTrainer.

    python train_grpo.py --arm group --seed 0 --model warmup_ckpt --out runs/group_s0 --steps 300

Every arm shares the trainer, loss, optimizer, sampler (T=1.0, top_p=1.0, top_k=0, 64 new tokens, thinking off, G=8)
and, for a given seed, the prompt order. Only the advantage rule differs (`trl_integration.arm_settings`).
One optimizer step = one generation batch of `--prompts-per-step` prompts x G completions, so our reward function is
called once per step and `reward_log.jsonl` has one record per step.

Outputs in `--out`:
  config.json        args, resolved GRPOConfig, library versions, GPU, prompt hash, data counts
  reward_log.jsonl   per step, from our reward function: overall and per-tier answer / abstain / wrong / malformed rates,
                     p(correct | answered) and mean reward, all in the unscaled +1 / -c / 0 units
  train_log.jsonl    TRL's own per-step log (loss, entropy, grad_norm, frac_reward_zero_std, completion length, ...)
  eval_summary.json  held-out per-tier outcome rates of the final policy, same format as zero_shot_summary.json
  status.json        finished or failed, steps done, collapse info, peak GPU memory

`torch`, `datasets`, `transformers` and `trl` are imported only inside `run()`, so the pure helpers are tested without them.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import random
import sys
import time
import traceback
from pathlib import Path
from typing import Any, Sequence

try:
    from .checker import RewardConfig
    from .trl_integration import (ARMS, append_jsonl, arm_settings, jsonl_safe, make_jsonl_callback,
                                  make_trl_reward_func, metric_items)
    from .warmup_data import load_jsonl, prompt_fingerprint, shared_system_prompt
    from .zero_shot_check import MODES, _select_rows, run_mode, summarize
except ImportError:
    from checker import RewardConfig
    from trl_integration import (ARMS, append_jsonl, arm_settings, jsonl_safe, make_jsonl_callback,
                                 make_trl_reward_func, metric_items)
    from warmup_data import load_jsonl, prompt_fingerprint, shared_system_prompt
    from zero_shot_check import MODES, _select_rows, run_mode, summarize

EVAL_MODE = "train_t1_g8"  # the sampler training uses, so held-out numbers are comparable to the training curves
# GRPOConfig fields the study cannot run without. Anything else we pass is dropped (and recorded) if this TRL lacks it.
REQUIRED_CONFIG_FIELDS = (
    "output_dir", "seed", "learning_rate", "max_steps", "per_device_train_batch_size", "gradient_accumulation_steps",
    "num_generations", "max_completion_length", "temperature", "top_p", "top_k", "chat_template_kwargs",
    "scale_rewards", "loss_type", "beta", "logging_steps", "report_to",
)


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arm", required=True, choices=ARMS, help="Advantage rule (see trl_integration.arm_settings)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--model", default="warmup_ckpt", help="Warm-up checkpoint folder (or a hub id for a cold start)")
    ap.add_argument("--train-data", default="data/train.jsonl")
    ap.add_argument("--eval-data", default="data/eval.jsonl")
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=300, help="Optimizer steps")
    ap.add_argument("--lr", type=float, default=5e-6)
    ap.add_argument("--lr-schedule", default="constant", help="transformers lr_scheduler_type (constant keeps Step 1's setting)")
    ap.add_argument("--num-generations", type=int, default=8, help="G: completions per prompt")
    ap.add_argument("--prompts-per-step", type=int, default=8, help="Prompts per optimizer step (batch = this x G)")
    ap.add_argument("--micro-batch", type=int, default=4, help="Sequences per forward/backward pass (memory knob)")
    ap.add_argument("--max-completion-length", type=int, default=64)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--loss-type", default="dapo", help="TRL loss_type; keep it identical across arms")
    ap.add_argument("--beta", type=float, default=0.0, help="KL coefficient (0 = no reference model)")
    ap.add_argument("--penalty", type=float, default=5.0, help="Wrong-answer penalty c")
    ap.add_argument("--optim", default=None, help="transformers optim name; default keeps TRL's (AdamW)")
    ap.add_argument("--gradient-checkpointing", action="store_true", help="Trade speed for memory")
    ap.add_argument("--bf16", action="store_true",
                    help="bf16 autocast on GPUs that support it. Default is fp32 on every node type, so runs stay comparable")
    ap.add_argument("--tiers", default=None, help="Only these tiers, e.g. t0,t3,t5 (default: all)")
    ap.add_argument("--train-limit-per-tier", type=int, default=None, help="Dry runs: first N train problems per tier")
    ap.add_argument("--eval-limit-per-tier", type=int, default=None)
    ap.add_argument("--eval-batch", type=int, default=28, help="Prompts x 8 samples are generated per call / 4")
    ap.add_argument("--no-eval", action="store_true")
    ap.add_argument("--save-model", action="store_true", help="Also save the final policy to <out>/final_model (2.4 GB)")
    ap.add_argument("--time-budget-min", type=float, default=None,
                    help="Stop training after this many minutes, then still evaluate and write status.json")
    ap.add_argument("--allow-cpu", action="store_true", help="Debug only: run without a GPU")
    return ap


def batch_plan(prompts_per_step: int, num_generations: int, micro_batch: int) -> dict[str, int]:
    """One optimizer step is one generation batch of `prompts_per_step` prompts x G completions."""
    if min(prompts_per_step, num_generations, micro_batch) < 1:
        raise ValueError("prompts_per_step, num_generations and micro_batch must all be >= 1.")
    total = prompts_per_step * num_generations
    if total % micro_batch:
        raise ValueError(f"micro_batch={micro_batch} must divide prompts_per_step x G = {total}.")
    return {"per_device_train_batch_size": micro_batch, "gradient_accumulation_steps": total // micro_batch}


def config_kwargs(args: argparse.Namespace, *, bf16: bool) -> dict[str, Any]:
    """GRPOConfig keyword arguments for one run. Only `scale_rewards` (and the reward multiplier) depends on the arm."""
    settings = arm_settings(args.arm, penalty=args.penalty, group_size=args.num_generations)
    kwargs: dict[str, Any] = dict(
        output_dir=str(Path(args.out) / "trainer"), seed=args.seed, learning_rate=args.lr,
        lr_scheduler_type=args.lr_schedule, max_steps=args.steps,
        **batch_plan(args.prompts_per_step, args.num_generations, args.micro_batch),
        num_generations=args.num_generations, max_completion_length=args.max_completion_length,
        temperature=args.temperature, top_p=1.0, top_k=0,  # top_k=0 is "off", as in TRL's default and train_t1_g8
        chat_template_kwargs={"enable_thinking": False},
        scale_rewards=settings["scale_rewards"], loss_type=args.loss_type, beta=args.beta,
        logging_steps=1, save_strategy="no", report_to="none", disable_tqdm=True,
        bf16=bf16, fp16=False, remove_unused_columns=False, shuffle_dataset=True,
        gradient_checkpointing=args.gradient_checkpointing,
    )
    if args.optim:
        kwargs["optim"] = args.optim
    return kwargs


def split_supported(kwargs: dict[str, Any], supported: set[str],
                    required: Sequence[str] = REQUIRED_CONFIG_FIELDS) -> tuple[dict[str, Any], list[str]]:
    """Keep the kwargs the installed GRPOConfig knows; fail loudly if a required one is missing, report the rest."""
    missing = [k for k in required if k not in supported]
    if missing:
        raise RuntimeError(f"The installed TRL's GRPOConfig has no field(s) {missing}. This study was written for "
                           "TRL 1.x; install the version recorded in requirements-lock.txt.")
    kept = {k: v for k, v in kwargs.items() if k in supported}
    return kept, sorted(set(kwargs) - set(kept))


def trl_columns(rows: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """The columns TRL passes through to the reward function (`ground_truth`, `tier`) plus the chat `prompt`."""
    return [{"prompt": r["prompt"], "ground_truth": int(r["ground_truth"]), "answer": r["answer"],
             "tier": r["tier"], "id": r["id"], "expression": r["expression"]} for r in rows]


def tier_counts(rows: Sequence[dict[str, Any]]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for r in rows:
        counts[r["tier"]] = counts.get(r["tier"], 0) + 1
    return dict(sorted(counts.items()))


def write_json(path: Path, obj: Any) -> None:
    path.write_text(json.dumps(jsonl_safe(obj), indent=2), encoding="utf-8")


def make_budget_callback(minutes: float, start: float) -> Any:
    """Stops training once `minutes` have elapsed since `start`; `.stopped` tells the caller whether it did."""
    from transformers import TrainerCallback

    class BudgetCallback(TrainerCallback):
        stopped = False

        def on_step_end(self, args: Any, state: Any, control: Any, **kwargs: Any) -> Any:
            if time.time() - start > minutes * 60:
                control.should_training_stop = True
                self.stopped = True
            return control

    return BudgetCallback()


def evaluate_policy(policy: Any, tok: Any, rows: list[dict[str, Any]], seed: int, batch: int,
                    mode: str = EVAL_MODE) -> dict[str, Any]:
    """Held-out per-tier outcome rates, sampled exactly like training (`zero_shot_check.MODES[mode]`)."""
    policy.eval()
    policy.config.use_cache = True
    tok.padding_side = "left"
    t0 = time.time()
    completions = run_mode(policy, tok, rows, mode, max(1, batch // 4), seed)
    return {"settings": MODES[mode], "seconds": round(time.time() - t0, 1), "tiers": summarize(rows, completions)}


def _versions() -> dict[str, str]:
    import importlib
    out = {}
    for name in ("torch", "transformers", "trl", "datasets", "accelerate"):
        try:
            out[name] = importlib.import_module(name).__version__
        except Exception as exc:  # noqa: BLE001 - recorded, not fatal
            out[name] = f"unavailable ({type(exc).__name__})"
    return out


def run(args: argparse.Namespace) -> dict[str, Any]:
    import torch
    from datasets import Dataset
    from trl import GRPOConfig, GRPOTrainer

    has_gpu = torch.cuda.is_available()
    if not has_gpu and not args.allow_cpu:
        raise SystemExit("No CUDA device: submit this with sbatch on a GPU node (or pass --allow-cpu to debug).")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for name in ("reward_log.jsonl", "train_log.jsonl", "eval_summary.json", "status.json"):
        (out / name).unlink(missing_ok=True)

    train_rows = _select_rows(load_jsonl(args.train_data), args.train_limit_per_tier, args.tiers)
    random.Random(args.seed).shuffle(train_rows)  # the file lists the control tier last; do not rely on the trainer to mix
    eval_rows = [] if args.no_eval else _select_rows(load_jsonl(args.eval_data), args.eval_limit_per_tier, args.tiers)
    system_prompt = shared_system_prompt(train_rows, eval_rows)
    settings = arm_settings(args.arm, penalty=args.penalty, group_size=args.num_generations)

    capability = torch.cuda.get_device_capability()[0] if has_gpu else 0
    kept, dropped = split_supported(config_kwargs(args, bf16=args.bf16 and capability >= 8),
                                    {f.name for f in dataclasses.fields(GRPOConfig)})
    config = GRPOConfig(**kept)

    calls = {"n": 0}

    def on_step(metrics: dict[str, Any]) -> None:
        calls["n"] += 1
        append_jsonl(out / "reward_log.jsonl", {"call": calls["n"], **metric_items(metrics),
                                                "collapsed_into": metrics["collapse"]["collapsed_into"]})

    reward = make_trl_reward_func(config=RewardConfig(penalty=args.penalty), group_size=args.num_generations,
                                  reward_scale=settings["reward_scale"], on_step=on_step)
    start = time.time()
    callbacks: list[Any] = [make_jsonl_callback(out / "train_log.jsonl")]
    budget = make_budget_callback(args.time_budget_min, start) if args.time_budget_min else None
    if budget is not None:
        callbacks.append(budget)

    write_json(out / "config.json", dict(
        args=vars(args), arm_settings=settings, grpo_config_kwargs=kept, dropped_fields=dropped,
        grpo_config_resolved=config.to_dict() if hasattr(config, "to_dict") else dataclasses.asdict(config),
        versions=_versions(),
        gpu=torch.cuda.get_device_name(0) if has_gpu else None, compute_capability=capability,
        system_prompt_sha256=prompt_fingerprint(system_prompt),
        train_tier_counts=tier_counts(train_rows), eval_tier_counts=tier_counts(eval_rows)))
    print(f"arm={args.arm} seed={args.seed} steps={args.steps} train prompts={len(train_rows)} "
          f"scale_rewards={settings['scale_rewards']!r} reward_scale={settings['reward_scale']:.4f} "
          f"dropped config fields={dropped}", flush=True)

    trainer = GRPOTrainer(model=args.model, reward_funcs=reward, args=config,
                          train_dataset=Dataset.from_list(trl_columns(train_rows)), callbacks=callbacks)
    trainer.train()
    train_seconds = round(time.time() - start, 1)

    tok = getattr(trainer, "processing_class", None) or trainer.tokenizer
    policy = trainer.accelerator.unwrap_model(trainer.model)
    if eval_rows:
        summary = dict(model=args.model, arm=args.arm, seed=args.seed, n_problems=len(eval_rows),
                       steps_done=int(trainer.state.global_step),
                       modes={EVAL_MODE: evaluate_policy(policy, tok, eval_rows, args.seed, args.eval_batch)})
        write_json(out / "eval_summary.json", summary)
    if args.save_model:
        trainer.save_model(str(out / "final_model"))

    tracker = reward.collapse_tracker
    status = dict(state="finished", steps_done=int(trainer.state.global_step), planned_steps=args.steps,
                  stopped_by_time_budget=bool(budget is not None and budget.stopped), train_seconds=train_seconds,
                  seconds_per_step=round(train_seconds / max(1, int(trainer.state.global_step)), 2),
                  collapsed_into=tracker.collapsed_into, collapsed_at_call=tracker.collapsed_at_step,
                  peak_gpu_gb=round(torch.cuda.max_memory_allocated() / 2**30, 2) if has_gpu else None)
    write_json(out / "status.json", status)
    print(json.dumps(status), flush=True)
    return dict(trainer=trainer, reward=reward, out=out, config=config, status=status, tok=tok)


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        run(args)
    except SystemExit:
        raise
    except BaseException as exc:  # noqa: BLE001 - leave a status file behind, then re-raise
        out = Path(args.out)
        out.mkdir(parents=True, exist_ok=True)
        write_json(out / "status.json", dict(state="failed", error=f"{type(exc).__name__}: {exc}",
                                              traceback=traceback.format_exc()[-4000:]))
        raise
    return 0


if __name__ == "__main__":
    sys.exit(main())
