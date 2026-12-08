# Step 3: code-review case study

Question (proposal, Experiment 3): in the earlier code-review-gate GRPO runs (Qwen3-4B and Qwen3-8B, −5 for approving a
buggy PR), what were the per-group reward spreads σ_g and weights 1/σ_g, and did the collapse happen in the regime
Step 1 predicts?

Short answer: Step 1's mechanism explains why the group-scaled runs got no usable signal from the −5. With per-group
scaling, the gate's cutoff on the share of clean PRs is 0.50, where the correct cutoff is 0.80, and the training mix
sat at 0.48. Group scaling makes the −5 act like a −0.5. With nothing pulling toward blocking, both group-scaled 4B
runs collapsed to approving everything within 12–18 steps. Started from the same SFT checkpoint as one of those runs,
the raw-advantage run went to blocking everything, which is the expected-reward optimum for a gate that cannot tell
the two kinds of PR apart. Step 1 does not predict that the group-scaled runs drifted toward approving rather than
staying put: the decision rewards alone give a net push within ±0.05 of zero.

## Data: what survived and what didn't

Source: Ashwin's ft-lab repo (`docs/phase3b/`, plus the `results/*` branches). TRL 1.16.0.

- **Per-step TRL metrics** for every run: mean reward, reward std over the whole batch, fraction of completions in
  zero-variance groups, share of the batch that approved a bug, unparsable share, mean length, entropy, and KL.
- **Per-group rewards were not saved.** TRL 1.16 logs only batch aggregates, and the runs used `report_to: none`. So
  σ_g histograms cannot be rebuilt from rollouts. Instead, σ_g and 1/σ_g are computed exactly from the reward table
  (rewards are discrete). They are then checked against the **46 completions TRL printed with their advantages**,
  which survive in committed log tails.
- **v3a's log was overwritten** by v3b under the same run name. Only one per-step line (step 36) and its printed
  completions survive. The collapse step (by 18) comes from the config comment.
- Eval decisions on the 61-task held-out set were **re-counted with ft-lab's strict parser**. The counts in ft-lab's
  Oct 21 brief used a lenient regex that an Oct 25 audit rejected. v3b's periodic eval histogram has the same flaw
  and saved no completions, so only its final eval is used here.

`extract.py /path/to/ft-lab` writes the small derived CSVs in `data/`. `analyze.py` reads only those, prints every
number below and draws `figures/`.

## Runs

| run | model, start | advantages | G | lr | β | steps | outcome (strict parser, 61-task eval) |
|---|---|---|---|---|---|---|---|
| v1 | 4B, block-heavy SFT | group | 8 | 1e-5 | 0.04 | 120 | barely moved (median KL 0.002); its eval used an earlier task set, so not compared |
| v2 | 4B, SFT (25:25) | **group** | 8 | 5e-5 | 0.01 | 300 | approve-all: 0 blocks on 61 tasks (bug 15 approve / 20 invalid, clean 26 approve) |
| v3a | 4B, SFT v3 | **group** | 16 | 2e-5 | 0.02 | stopped | approve-all by step 18; step 36 batch: all 32 completions approve a bug |
| v3b | 4B, SFT v3 (same as v3a) | **none** | 16 | 1e-5 | 0.02 | 200 | block-all: bug 0/35/0, clean 0/25/1 invalid |
| 8B v5 | 8B thinking, no SFT | none | 16 | 1e-5 | 0.02 | 50 | no movement (KL ≤ 0.002) |
| 8B v6 | 8B thinking, no SFT | none | 16 | 3e-5 | 0.02 | 60 | no collapse; 3-seed drift slightly toward blocking, within seed noise |

SFT starts (strict parser, parsable outputs only): v2 approved 4/18 bugs and 5/15 clean PRs; v3 approved 6/20 and 6/15.
Both are weak discriminators.

## 1. σ_g and 1/σ_g for the gate's reward table

Rewards: approve a bug −5, block a bug +1 (+0.5 more if the block localizes the bug), approve a clean PR +1, block a
clean PR −0.5. A bug group spans a gap of 6 and a clean group a gap of 1.5, so at the same approve rate
σ_bug = 4·σ_clean. Example: one approver in 8 gives σ = 2.12 for a bug group and 0.53 for a clean group (unbiased
std, as TRL uses). Division by σ_g weights clean groups 4× bug groups, exactly cancelling the 4× larger reward gap. A
group with two reward levels keeps only the ranking: at G = 8 its advantages can take only 7 magnitudes (0.35, 0.54,
0.72, 0.94, 1.21, 1.62, 2.47), whatever the gap.

**Check against the run.** All 20 advantages TRL printed during v2 sit on that ladder (max deviation 0.010).
Approving a bug (−5) earned −0.35 or −0.72. An unparsable output (−1.2) in a group where the other seven approved a
bug earned +2.47, the G = 8 cap from Step 1. In v3a at step 36, completions approving a bug got advantage 0.00
because every completion in the group did the same.

## 2. Where Step 1 says the gate should drift

Take a gate that cannot tell bugs from clean PRs (same approve rate a on both) and a training set with clean share c.
The expected update on the approve logit is computed exactly over all group outcomes, using TRL's advantage formula
(`analyze.py`, `data/theory.csv`). The cutoff c* is where the net push changes sign:

| advantages | cutoff c* (G 8 and 16, a ∈ {0.25, 0.5, 0.75}) | net push at train mix c = 0.477 |
|---|---|---|
| group-scaled | **0.500** (0.499–0.500 with any localization rate) | −0.047 (≈ 0) |
| raw (`none`) | **0.800** (0.812 if every block localizes) | −0.63 (strongly toward blocking) |

Net push is a fraction of the gross push: +1 means every group pushes toward approving.

- Group scaling turns the −5 into a −0.5: under raw advantages, an approve-bug penalty of 0.5 gives the same cutoff.
  The distortion is larger than in Step 1's toy, where −5 acted like about −2. Here each group has only two reward
  levels, so per-group scaling removes the magnitude entirely.
- The training mix (61 clean / 67 bug in the 128-task train split) sits at the group-scaled cutoff. So the −5
  provides essentially no direction. The sign depends on how the start discriminates: +0.044 (toward approving) from
  v2's SFT start, −0.010 from v3's. Under raw advantages, both starts get −0.55 to −0.59.
- At this mix, block-all is worth +0.29 to +0.55 per prompt and approve-all −2.14. Raw advantages pull hard toward
  the right corner. Group scaling does not pull toward either.

![theory](figures/fig_gate_theory.png)

## 3. What the runs did

![trajectories](figures/fig_gate_trajectories.png)

- **v2 (group-scaled) collapsed at step 12.** In steps 12–16, every completion is a ~10-token approve: mean length
  9.0–11.8, entropy 0.07–0.20, reward exactly −2.00 on three of the steps (two bug and two clean prompts, all
  approved). 75–100% of completions are in zero-variance groups, so their advantage is 0 and the −5 sends no
  gradient. In step 17, 31 of 32 completions approve a bug. The policy left this state only through the KL term
  (KL fell from 0.31 to 0.07 by step 17), not through the reward. It then oscillated for 280 steps without learning
  to block, and its final eval has no blocks at all.
- **v3a (group-scaled, same start as v3b) collapsed to approve-all by step 18.** At step 36: reward −5.00, std 0,
  mean length 15.6.
- **v3b (raw advantages, same start) went to block-all.** After step 58, only 8 of the remaining 142 training
  batches contain a bug approval, never more than 2 of 32 completions. The final eval blocks 35/35 bugs and 25/26 clean PRs.
- **8B runs (raw advantages)** never collapsed, but they barely trained: KL ≤ 0.002 (v5) and ≤ 0.014 (v6). v6's
  3-seed mean went from 18.3 to 16.7 bug approvals and from 22.7 to 19.7 clean approvals. That is a slight move toward
  blocking, as raw advantages predict at c = 0.475, but within the ±2–4 seed noise ft-lab measured.

## Verdict

- **Consistent with Step 1.** The group-scaled runs were in the regime where the asymmetric penalty is invisible:
  train mix 0.48, group cutoff 0.50, correct cutoff 0.80. The raw-advantage run from the same start went where
  expected reward points. The sampled advantages show the mechanism directly: the −5 never sets the advantage scale.
- **Not predicted by Step 1.** The approve direction. With the decision rewards giving ≈ 0 net push, the drift came
  from terms the model leaves out: unparsable outputs (~20% of v2's early batches), length, lr 5e-5, and sampling
  noise. Once everything was approve, the all-approve groups had zero variance. That is the same absorbing state as
  Step 2's all-abstain collapse, with the sign flipped.
- **Raw advantages also collapse here, to the right corner.** Block-all is optimal for a gate that cannot
  discriminate, so v3b's outcome is the reward working as specified, not a fix. Getting a useful gate needs a start
  that discriminates (ft-lab's later 8B thinking runs), not a different normalization.

## Corrections to the proposal's motivation paragraph

- Only the **4B group-scaled** runs (v2, v3a) collapsed to approve-all. The 8B runs used raw advantages and did not
  collapse.
- The collapse came within **12–18 steps**, not "a few hundred".
- The proposal's optional intervention (rerun one 4B configuration with `scale_rewards=none`) already exists: v3b is
  that run, from v3a's starting checkpoint.

## Limits

- v2 vs v3b differs in more than scaling: G 8 vs 16, lr 5e-5 vs 1e-5, β 0.01 vs 0.02, unparsable −1 vs −3, and the
  SFT checkpoint. The clean pair is v3a vs v3b (same start, G and β; lr 2e-5 vs 1e-5), but v3a's log is mostly lost.
- One seed per run.
- The drift model covers approve and block only. Escalate (under 1% of samples on average), unparsable outputs and token costs
  are left out.
- σ_g is computed from the reward table, not measured per group. The 46 printed advantages are a spot check, not a
  histogram.

## Reproduce

```bash
git clone https://github.com/ashwinsreedhar28/ft-lab && cd ft-lab
git fetch origin '+refs/heads/results/*:refs/remotes/origin/results/*'
cd ../grpo-asymmetric-rewards/step3_case_study
python extract.py ../../ft-lab   # writes data/*.csv (already committed)
python analyze.py                # prints the numbers above, writes figures/ and data/theory.csv
```
