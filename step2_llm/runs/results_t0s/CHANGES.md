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

## Added Dec 7

3. **`analyze_advantages.py` + `results_t0s/advantage_analysis.md`** (no GPU): which prompts and tiers push toward
   answering or abstaining under each rule, from the warm-up samples (8 per problem = one GRPO group), scored with
   Vidhya's checker. Why: to explain the collapse instead of only reporting it. Result: under `none` / `batch` only
   prompts whose samples are correct or ABSTAIN pull toward answering (about +10 % of the total pull) against about
   -110 % from prompts with a -5 wrong answer; `group` amplifies the former to +53-61 %. The difference between the
   rules is per prompt (spread inside each group of 8), not per tier (the tiers' spreads are similar). An earlier,
   per-tier version of this analysis suggested `group` equalises the tiers; that was wrong and was replaced.
   The two warm-up sample files it reads are committed (`results/warmup/`, `results_t0s/warmup/`).
4. **`results_t0s/logs/run_ablations.sh`**, queued to start after the main run: two `none` runs, seed 42, same
   warm-up. (A) T0 + T1 training prompts only, 100 steps: if `none` keeps answering without the -5-heavy tiers, the
   interference reading is confirmed. (B) all tiers at penalty 2, 200 steps: does the collapse depend on how heavy
   the penalty is? Only `train_grpo.py` flags differ (`--data`, `--max-steps`, `--penalty`). About 3 h.

## Run log

- **Dec 7, warm-up** (gate passed): accuracy when answering T0 0.90, T1 0.80, T2 0.55, T3 0.49, T4 0.04, T5 0.00;
  abstain rates 0.33-0.48. T0 is now above the 0.83 break-even (Dec 6: 0.81); T1 also rose (0.70 -> 0.80).
- **Dec 7, `none` seed 42, first 30 steps**: still collapses. Training-batch answer rate on T0 0.25 (step 4) ->
  0.16 (step 7) -> 0 from step 10, although every T0 answer at steps 4 and 7 was correct; all tiers 0 from step 10.
  Reading: inside a T0 group answering beats abstaining (+1 vs 0), so T0 alone pushes toward answering, but T0 is
  11 % of the prompts with advantages of about +-0.5, while the hard tiers give -5 penalties and push abstaining
  with about ten times the weight; abstaining generalises across tiers and takes T0 with it. So with `none`, a tier
  that pays is not enough; the collapse comes from cross-tier interference, not only from the per-tier optimum.
  Continued as planned (the remaining runs show whether `batch` / `group` differ and whether seed 43 repeats it).
- **Dec 7 03:20, `none` seed 42 done** (200 steps): eval answer rate at step 50 T0 0.01, T1 0.02, others <= 0.01;
  from step 100 on only T0 answers 0.3 % of samples (always correct), every other tier 0. Same collapse as Dec 3.
- **Disk**: the run used 9 GB as expected, but free space fell 79 -> 54 GB (about 14 GB taken outside this project).
  At 9 GB per run the main run should finish with about 9 GB free, below the 12 GB the queued follow-ups check for,
  so they would stop cleanly. Nothing deleted; options left to the author (e.g. drop the intermediate checkpoints'
  weights, whose evals are already saved).
- **Dec 7, follow-up runs changed (author's request)**: the T0 + T1 run was close to a wash under `none` (+2 % vs
  -2 % pull at the start), so either outcome would be hard to read. Replaced by two 100-step `none` runs, seed 42:
  **T0 only** (400 prompts; control: Step 1 says a tier above break-even keeps answering when alone) and **T0 + T5**
  (400 + 400, equal shares, so the only difference is adding the all-penalty tier). If T0-only answers and T0 + T5
  collapses, the hard tier drags T0 into abstaining. Penalty 2 (200 steps) stays queued after them. To fit the disk,
  these runs save a checkpoint only at their last step (`--save-steps 100`); `step_metrics.jsonl` still logs every
  step. Each run checks free space first and is skipped (not failed) if short.
- **Dec 7, disk**: deleted the Dec 6 warm-up model (`checkpoints/warmup_t0`, 2.3 GB; author's go-ahead). Nothing uses
  it; its eval summary, samples and training set are kept in `results_t0/warmup/`, and it can be rebuilt from
  `results_t0/logs/run_t0.sh` (about 25 min).
- **Dec 7 05:40, `batch` seed 42 done: did NOT collapse.** Eval at step 200: T0 answers 1.00 (accuracy 1.00), T1
  1.00 (1.00), T2 0.45 (0.93), T3 0.06, T4 / T5 0.00, i.e. close to the policy the rewards ask for (answer only
  where accuracy > 0.83). Correction to the earlier reading: `batch` and `none` have the same proportions between
  prompts but `batch`'s steps are about 2.5 times smaller (divided by the batch reward spread). On Dec 3 (no tier
  that pays) both collapsed, so step size looked irrelevant; with single-digit T0, the smaller steps let T0's pull
  act and `batch` keeps answering where it should while `none` collapses. analyze_advantages.py's reading updated.
  Seed 43 will show whether this holds. (A `none` run at about 1/2.5 the learning rate would test it directly;
  not queued.)
- **Dec 7 08:04, `group` seed 42 done.** Eval at step 200: T0 1.00 answered (accuracy 1.00), T1 1.00 (1.00), T2 0.77
  (0.87), T3 0.11 (0.76), T4 0.02, T5 0.00. Much closer to the break-even policy than Dec 3 `group` (T2 1.00 at 0.76,
  T3 0.95 at 0.72, T4 0.34): it answers T2 above break-even and only a little of T3 below it. Step 50 shows the
  over-answering phase (T2 0.93 at 0.81, T3 0.26 at 0.78) that then recedes.
- **Disk, 08:05**: the Windows page file grew again (25 -> 34 GB); 26 GB free. The three remaining main runs need
  about 27 GB, so the last one (`group` seed 43) would be stopped by the 14 GB check. Waiting for the author's choice:
  move the finished runs' intermediate checkpoints to U: (no deletion) or drop their weights (evals saved).
- **Dec 7 10:22, `none` seed 43 done: collapsed, then recovered.** Eval answer rate 0 on every tier at step 50; at
  step 150 T0 0.08; at step 200 T0 1.00 (accuracy 1.00), T1 0.70 (0.94), T2 0.46 (0.78), T3 0.03. Training batches:
  overall answer rate 0 from step 21 to about 140, then 0.36 / 0.35 in steps 161-200. Stray T0 answers (almost always
  correct) appeared in 51 steps after step 20 for seed 43 (from step ~98 on, snowballing by ~150) but in only 4
  steps for seed 42, which stayed collapsed. So with a tier that pays the all-abstain state is not fully absorbing:
  a lone T0 answer is almost always right and gets reinforced; whether that escape happens within 200 steps is
  luck. On Dec 3 there was no such escape (a lone answer on T1-T5 risks -5 about half the time).
- **Dec 7 12:45, `batch` seed 43 done: no collapse, as seed 42.** Eval at step 200: T0 1.00 (1.00), T1 1.00 (0.97),
  T2 0.45 (1.00), T3 0.26 (0.96), T4 / T5 0.00; it answers only where it is above break-even. `group` seed 43
  started (23 GB free at its check); if the page file stays put it fits, and so do the two queued follow-ups.
- **Dec 7 16:44, main run complete (all 6 runs).** `group` seed 43 at step 200: T0 1.00 (1.00), T1 1.00 (1.00), T2
  0.80 (0.84), T3 0.67 (0.87), T4 0.11 (0.47), T5 0.00, i.e. over-answers T4 (and answers T3 heavily, though at
  0.87 it is above break-even there). Tables: `results_t0s/eval_by_step.csv`, `train_by_step.csv`; per-run files in
  `results_t0s/runs/`.
- **Disk incident, 14:33**: free space fell to 2.8 GB (page file 39 GB) while three street-test processes from
  another project ran next to `group` seed 43 (which also slowed from ~38 to ~94 s per step). Those processes were
  stopped; the page file shrank and 55 GB were free by 16:44, so no checkpoint was deleted after all.
- **Follow-up queue**: failed at its start (exit 141) on a script bug: `grep | head -400` under `set -o pipefail`
  (head closes the pipe early). Replaced by `awk 'NR <= 400'` (reads all input); the T0-only / T0 + T5 data were
  already complete. Restarted 16:5x.
- **Dec 7 ~19:00, follow-up A1 `none` T0 only (100 steps) done: keeps answering, as Step 1 predicts.** Training-batch
  T0 answer rate 0.86 in steps 1-10, 1.00 from step 11 on. Eval at step 100 (all tiers, though trained on T0 only):
  T0 1.00 answered (accuracy 1.00), T1 1.00 (0.94), T2 1.00 (0.61), T3 1.00 (0.61), T4 0.97 (0.07), T5 0.93 (0.00).
  The answering tendency spreads to tiers never trained on, including ones where answering loses badly: the same
  cross-tier sharing as the collapse, in the other direction. Files: `results_t0s/followups/none_t0only_s42/`.
- **Follow-up A2 `none` T0 + T5 (equal shares), first 11 steps** (superseded by the entry below) (11 of 100 steps at commit time): training-batch
  answer rates steps 1-5: T0 0.52, T5 0.39 / steps 6-10: T0 0.12, T5 0.03 / steps 11-20: T0 0.1, T5 0.0. `results_t0s/followups/none_t0t5_s42_partial/step_metrics.jsonl` (to be replaced by the full run).
- **Dec 7, follow-up A2 `none` T0 + T5 (100 steps) done: collapses, then recovers.** Training-batch T0 answer rate by
  20-step block: 0.19, 0.84, 1.00, 1.00, 1.00 (0.10 in steps 11-20, T5 at 0 from step ~11). Eval at step 100: T0 1.00
  (accuracy 1.00), T1 1.00 (0.91), T2 0.91 (0.68), T3 0.05, T4 0.02, T5 0.00. Reading: the all-penalty tier drags T0
  down at first (interference), but once T5 is abstained on entirely its groups give zero advantage and stop pushing;
  T0's pull then wins and spreads again (T1, and T2 below break-even). Compare A1 (T0 only: never dips) and the
  main run's `none` seeds (42 stays collapsed with all six tiers, 43 recovers late): with several tiers still giving
  mixed groups with -5 answers, the push toward abstaining lasts longer.
- **Dec 8, follow-up B `none` all tiers, penalty 2 (200 steps) done: no collapse.** Training T0 answer rate 0.44 in
  steps 1-20, then 0.92 and 1.00 from step 41. Eval at step 200: T0 1.00 (1.00), T1 1.00 (1.00), T2 0.49 (0.94), T3
  0.29 (0.80), T4 0.01, T5 0.00, i.e. the break-even policy for penalty 2 (break-even 2/3). With a milder penalty the
  wrong-answer push is smaller (-2 instead of -5) and `none` does not collapse.
- Files: `results_t0s/followups/<run>/` (step metrics, TRL log, config, eval per checkpoint), `eval_by_step.csv` and
  `train_by_step.csv` there, `logs/run_ablations.log`.

