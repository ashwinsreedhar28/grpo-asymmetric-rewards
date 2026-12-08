# Step 2b rerun with the T0 tier: stopped after the warm-up check (Dec 6 2026)

Plan: `prep_data.py --with-t0`, redo the warm-up, then GRPO with seeds 42 and 43 for group / batch / none
(`logs/run_t0.sh`, code unchanged). Stopped 30 steps into the first run (`none`, seed 42), because the precondition
for the comparison failed.

## Why it was stopped

The comparison needs at least one tier where answering pays at the start, i.e. accuracy when answering above the
break-even 5/6 = 0.83 (penalty 5). Otherwise abstaining everywhere is the best policy, and `none` / `batch` fall into
the all-abstain state, which is absorbing (every reward 0, advantage 0). T0 was added to be that tier.

Warm-up eval (40 problems per tier, 8 samples, T = 1.0; `warmup/zero_shot_summary.csv`):

| Tier | answer rate | p when answering |
|---|---|---|
| T0 easy | 0.63 | **0.81** |
| T1 | 0.52 | 0.70 |
| T2 | 0.57 | 0.50 |
| T3 | 0.53 | 0.48 |
| T4 | 0.63 | 0.01 |
| T5 | 0.51 | 0.01 |

T0 is below 0.83, so no tier pays. The `none` run then abstained on every tier from step 13 on
(`none_s42_partial/step_metrics.jsonl`), the same collapse as the Dec 3 run. The other 5.5 runs were not started.

T0 errors are sampling slips, not a parsing problem: e.g. 13 - 5 -> 7, 74 + 3 -> 78, 3 - 7 -> -1. Qwen3-0.6B at T = 1.0
gets about 81 % of these right (base model greedy: 80 %, 160 / 200 in `make_warmup`).

## Options (team decision)

1. Lower the penalty (`train_grpo.py --penalty`, existing flag). Break-even = P / (1 + P): P = 3 -> 0.75 (T0 above,
   T1 below); P = 2 -> 0.67 (T0 and T1 above, T2-T5 below). P = 2 gives tiers on both sides of break-even with the
   data as it is.
2. Make T0 easier (e.g. 1-digit + only, no negative results), a change to `prep_data.py`. Not sure to reach 0.83 at
   T = 1.0.
3. Sample at a lower temperature in training and eval. Changes the setup more.

Data (`data_t0/`) and the warm-up (`checkpoints/warmup_t0`) are kept locally, so option 1 can start straight away
(about 2 h per run).
