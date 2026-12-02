"""One GRPO run with TRL (GPU, about an hour per run on a V100).

    python train_grpo.py --scale group --model checkpoints/warmup --out runs_out/group
    python train_grpo.py --scale batch --model checkpoints/warmup --out runs_out/batch
    python train_grpo.py --scale none  --model checkpoints/warmup --out runs_out/none

Only --scale changes between the three runs. Everything else is fixed to match the Step 1 setup:
  G = 8, temperature 1.0, thinking off, 64-token answers, beta = 0 (no KL term), one update per batch
  (num_iterations = 1, so no clipping), loss_type = "dr_grpo" (sums token losses, no averaging over answer length).
  TRL 1.19's default loss_type is "dapo", so it is set explicitly here.

Rewards come from Vidhya's checker: +1 correct, -5 wrong, 0 ABSTAIN, -5 malformed.
No reward rescaling for "none": Adam's update size does not depend on a constant factor on the gradient, so
dividing rewards by 6 (Step 1's fixed scale) would change nothing.

Writes, in --out:
  step_metrics.jsonl  one line per training step: answer / abstain / wrong / malformed rate and mean reward,
                      overall and per tier, on that step's training batch (16 prompts x 8 samples)
  checkpoint-*/       model every --save-steps steps (score them with eval_checkpoints.sh)
  log_history.json    TRL's per-step log: reward_std, frac_reward_zero_std, completion lengths, loss
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import GRPOConfig, GRPOTrainer

from common import RUNS_DIR

from checker import RewardConfig
from trl_integration import make_trl_reward_func


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scale", required=True, choices=["group", "batch", "none"])
    ap.add_argument("--model", default="checkpoints/warmup")
    ap.add_argument("--data", default=str(RUNS_DIR / "data/train.jsonl"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--lr", type=float, default=2e-6)
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--max-steps", type=int, default=-1, help="overrides --epochs when > 0")
    ap.add_argument("--prompts-per-step", type=int, default=16)
    ap.add_argument("--per-device-batch", type=int, default=32, help="completions per forward pass")
    ap.add_argument("--save-steps", type=int, default=50)
    ap.add_argument("--penalty", type=float, default=5.0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--dtype", default="float32", help="float32 is safe on a V100; bfloat16 on A100/H100")
    args = ap.parse_args()

    G = 8
    completions_per_step = args.prompts_per_step * G
    assert completions_per_step % args.per_device_batch == 0, "prompts-per-step * 8 must divide by per-device-batch"
    accum = completions_per_step // args.per_device_batch

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    log = open(out / "step_metrics.jsonl", "w", encoding="utf-8")

    def on_step(m: dict) -> None:
        keep = ("answer_rate", "abstain_rate", "wrong_rate", "correct_rate", "malformed_rate", "mean_reward",
                "conditional_accuracy", "zero_std_group_frac", "group_std_mean")
        rec = {"step": m["collapse"]["step"], **{k: m.get(k) for k in keep},
               "by_tier": {t: {k: v.get(k) for k in keep} for t, v in m.get("by_tier", {}).items()}}
        log.write(json.dumps(rec) + "\n")
        log.flush()
        if rec["step"] % 5 == 0:
            print(f"step {rec['step']:4d}  answer {rec['answer_rate']:.2f}  abstain {rec['abstain_rate']:.2f}  "
                  f"wrong {rec['wrong_rate']:.2f}  reward {rec['mean_reward']:+.2f}", flush=True)

    reward_fn = make_trl_reward_func(
        config=RewardConfig(correct_reward=1.0, penalty=args.penalty, abstain_reward=0.0,
                            malformed_reward=-args.penalty),
        group_size=G, on_step=on_step)

    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=getattr(torch, args.dtype))
    data = load_dataset("json", data_files=args.data, split="train")

    cfg = GRPOConfig(
        output_dir=str(out),
        scale_rewards=args.scale,
        loss_type="dr_grpo",
        beta=0.0,
        num_iterations=1,
        num_generations=G,
        temperature=1.0,
        top_p=1.0,
        max_completion_length=64,
        chat_template_kwargs={"enable_thinking": False},
        per_device_train_batch_size=args.per_device_batch,
        gradient_accumulation_steps=accum,
        learning_rate=args.lr,
        lr_scheduler_type="constant",
        warmup_steps=0,
        max_grad_norm=1.0,
        num_train_epochs=args.epochs,
        max_steps=args.max_steps,
        logging_steps=5,
        save_steps=args.save_steps,
        save_only_model=True,
        report_to="none",
        seed=args.seed,
        bf16=args.dtype == "bfloat16",
        fp16=False,
    )
    (out / "run_config.json").write_text(json.dumps(
        {**vars(args), "accum": accum, "completions_per_step": completions_per_step}, indent=2))

    trainer = GRPOTrainer(model=model, processing_class=tok, reward_funcs=reward_fn, args=cfg, train_dataset=data)
    trainer.train()
    trainer.save_model(str(out / "final"))
    # TRL's own per-step log (reward_std, frac_reward_zero_std, completion lengths, loss), for the report
    (out / "log_history.json").write_text(json.dumps(trainer.state.log_history, indent=1))
    log.close()


if __name__ == "__main__":
    main()
