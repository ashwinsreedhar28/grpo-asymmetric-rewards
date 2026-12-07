# Step 2b rerun with a single-digit T0 tier: changes and why (Dec 7 2026)

## Background

- **Dec 3** (`results/`): Vidhya's five tiers, penalty 5, seed 42. `group` over-answers; `batch` and `none` fall
  into abstaining on everything. After the warm-up no tier was above the break-even 5/6 = 0.83 accuracy when
  answering, so abstaining everywhere was the best policy, and the all-abstain state is absorbing (all rewards 0,
  advantage 0).
- **Dec 6** (`results_t0/`): added the opt-in T0 tier (`--with-t0`) to give the model a tier worth answering. After
  the warm-up T0 was only 0.81 when answering (mixed T0: 1-digit +, -, x and 2-digit +/- 1-digit, negative answers
  included; errors like 13 - 5 -> 7, 74 + 3 -> 78, 3 - 7 -> -1). `none` collapsed again by step 13; stopped at step
  30.
- **Dec 7 check** (no training): the Dec 6 warm-up model on every single-digit problem, 8 samples at T = 1.0:
  a + b 0.96, a - b (answer >= 0) 0.95, a x b (2-9) 0.99 accuracy when answering. Single-digit problems clear 0.83
  easily; the 2-digit and negative-answer problems were what pulled T0 down.

## Changes

1. **`prep_data.py`: new option `--t0-kind single`** (default stays `mixed`, so earlier runs reproduce exactly;
   checked: the default path writes an identical train.jsonl).
   - T0 = single-digit problems only: a + b (1-9), a - b with a >= b (1-9), a x b (2-9), once per canonical form
     (about 125 problems).
   - That pool is too small for the old rule "every T0 problem unique across train / eval / warm-up" (400 + 100 +
     200). So 40 problems are held out for eval (eval scores 40 per tier anyway; never seen in training) and the
     training (400) and warm-up (200) T0 prompts repeat the other 86. Repetition is acceptable because T0's role is
     a tier the model should keep answering, not a generalisation test.
   - Why an option and not a replacement: keeps the team's default data and the Dec 6 run reproducible.
2. **`results_t0s/logs/run_t0s.sh`**: the Dec 6 run script with the new data (`data_t0s/`), new folders
   (`checkpoints/warmup_t0s`, `runs_out/t0s/`), and a gate that stops after the warm-up unless T0 accuracy when
   answering is above 5/6 + 0.02.

Unchanged: penalty 5, all other tiers and the prompt, `train_grpo.py`, the eval, 200 steps per run (`--max-steps
200`, as Dec 6), seeds 42 and 43, the order (seed by seed: none, batch, group).

## Run log

(filled in as the run goes)
