# Step 2b results: local run, Dec 3 2026

All of Step 2b (`STAGE=all`) on one RTX 4070 Ti SUPER (16 GB), float32, with the code in `step2_llm/runs/` unchanged.
Seed 42, one seed per rule.

## Environment and how it differed from the README

- Windows, Python 3.12, its own venv: torch 2.14.1+cu126, TRL 1.19.0, transformers 5.25.1, datasets 5.2.0,
  accelerate 1.16.0.
- `USE_HUB_KERNELS=NO`: transformers 5 loads Liger hub kernels on `model.train()`, and they need Triton, which
  Windows does not have (first attempt: `logs/stage_warmup_attempt1_triton.log`). With it off, plain PyTorch ops are
  used; the method is the same.
- `STEP2A_DIR` pointed at Vidhya's `step2_for_team.zip`, unzipped outside the repo.
- `run_all.sh` / `eval_checkpoints.sh` call `python3`, which Windows lacks, so `logs/stage_warmup.sh` and
  `logs/stage_grpo.sh` run the same commands in the same order with the venv's python.
- Time: warm-up generation about 1 min, warm-up fine-tune 20 min, each GRPO run about 2 h (38 s per step, mostly
  generation without vLLM), each checkpoint eval about 20 s. About 6.5 h in all.

## Files

| File | What |
|---|---|
| `eval_by_step.csv` | Every checkpoint (step 0 = warm-up, then 50 / 100 / 150 / 200) on 40 eval problems per tier, 8 samples each, T = 1.0 |
| `train_by_step.csv` | Per-step training-batch rates per tier (16 prompts x 8), from each run's `step_metrics.jsonl` |
| `runs/<rule>/` | `step_metrics.jsonl`, TRL `log_history.json`, `run_config.json`, and each checkpoint's eval summary |
| `warmup/` | Warm-up model eval and the 752-row warm-up training set (`warmup_sft.jsonl`) |
| `logs/` | Run scripts and logs (progress bars removed) |

## Results (eval, answer rate / accuracy when answering; answering pays only above 5/6 = 0.83)

| Rule | Step | T1 | T2 | T3 | T4 | T5 |
|---|---|---|---|---|---|---|
| warm-up | 0 | 0.57 / 0.77 | 0.62 / 0.59 | 0.55 / 0.50 | 0.59 / 0.08 | 0.55 / 0.00 |
| group | 50 | 1.00 / 0.95 | 0.89 / 0.78 | 0.60 / 0.86 | 0.14 / 0.41 | 0.01 / 0.00 |
| group | 100 | 1.00 / 0.94 | 0.93 / 0.83 | 0.30 / 0.97 | 0.00 / – | 0.00 / – |
| group | 150 | 1.00 / 0.99 | 0.94 / 0.76 | 0.05 / 1.00 | 0.00 / – | 0.00 / – |
| group | 200 | 1.00 / 1.00 | 1.00 / 0.76 | 0.95 / 0.72 | 0.34 / 0.25 | 0.00 / – |
| batch | 50 to 200 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| none | 50 to 200 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |

(`–` = no answers to score. The warm-up abstained 0.37 to 0.45 per tier, inside the README's go range.)

- **group** keeps answering where it is right (T1) and also answers where it should not: T2 at 0.76 and T3 at 0.72
  accuracy by step 200, both under 0.83, plus a third of T4 at 0.25. This is the over-answering Step 1 predicts for
  per-group scaling.
- **batch** and **none** abstain on every tier from about step 10 on and never answer again. After the warm-up every
  tier was under 0.83 (T1 0.77), so abstaining everywhere is the reward-maximising policy at that start. But it is
  also absorbing: once all 8 samples in a group abstain, every reward is 0, the advantage is 0, and nothing can move
  the model back, so T1 never gets the chance its accuracy improved in the group run (0.77 to 1.00).
- `batch` and `none` behave the same here: dividing every advantage in a batch by one number changes little under
  Adam.

Caveats: one seed per rule, 40 eval problems per tier, one local GPU run. The comparison needs a tier the model is
clearly right on from the start (for example the opt-in T0 tier, `prep_data.py --with-t0`), otherwise `none` and
`batch` have nothing to keep answering.
