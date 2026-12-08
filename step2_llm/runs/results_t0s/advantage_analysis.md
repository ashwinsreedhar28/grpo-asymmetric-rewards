# Which prompts and tiers drive answer vs abstain (advantage analysis)

## Reading

- Under `none` and `batch` (same proportions), only prompts whose 8 samples are correct or ABSTAIN pull toward answering, about +10 % of the total; prompts with a -5 wrong answer pull toward abstaining at about -110 %. T0 contributes +2 %. The net push is almost all toward abstaining: the Dec 3 collapse of both and the Dec 7 collapse of `none`.
- Same proportions do not mean the same run: `batch` divides every advantage by the batch spread (about 2.5), so its steps are about 2.5 times smaller. On Dec 7 (with single-digit T0) `batch` seed 42 did NOT collapse (T0 and T1 answered 1.00 at 1.00 accuracy, T2 0.45 at 0.93, T3-T5 abstained) while `none` collapsed by step 10. With a tier that pays, the size of the step decides whether T0's small pull acts before abstaining spreads; without one (Dec 3) both collapse.
- Under `group`, the correct-or-ABSTAIN prompts have a small spread and are amplified to +53 to +61 %; T0 and T1 pull toward answering (+12 to +17 %). The net is still toward abstaining but about half as strong, and the easy tiers keep answering (Dec 3: T1 answered at 1.00 by step 200).
- So the difference between the rules is per prompt, not per tier: the tiers' reward spreads are similar (1.5-2.5), but per-prompt spreads are not, and `group` up-weights prompts the model is sure about. That same up-weighting is why `group` over-answers (it amplifies a lucky all-correct-or-ABSTAIN group on a tier below break-even).
- A tier that pays (single-digit T0, 0.90 when answering) is not enough under `none`: it is 11 % of the prompts and its prompts carry small advantages (+-0.5) next to -5 penalties.

## Method

    python analyze_advantages.py

GRPO's advantage for sample i of a prompt is A_i = (r_i - mean of the prompt's 8 rewards) / s, with s = that group's
reward std (`group`), the whole batch's reward std (`batch`) or 1 (`none`). The part of the update that moves
"answer vs ABSTAIN" is proportional to sum_i x_i A_i, x_i = 1 if sample i answered (not ABSTAIN). Per prompt:

    pull = mean_i x_i A_i      > 0: toward answering, < 0: toward abstaining

`batch` divides every advantage by one number, so its pulls are those of `none` times a constant: identical
proportions. `group` divides each prompt by its own spread: a prompt whose samples are only correct or ABSTAIN has a
small spread (about 0.5) and is amplified, a prompt with -5 wrong answers has a spread of about 2.5.

Data: the warm-up model's eval samples (40 problems per tier, 8 samples at T = 1.0 = a GRPO group, the same model
every run starts from), scored with Vidhya's checker (+1 correct, -5 wrong or malformed, 0 ABSTAIN). Tier weights =
the tier's share of the training prompts. Std as in TRL (unbiased, + 1e-4).
Writes results_t0s/advantage_analysis.md.

## Dec 3 warm-up (5 tiers)

| Tier | share of prompts | pull, none / batch (% of total) | pull, group (% of total) |
|---|---|---|---|
| T1 | 0.20 | -3 | +17 |
| T2 | 0.20 | -14 | -3 |
| T3 | 0.20 | -14 | -6 |
| T4 | 0.20 | -35 | -36 |
| T5 | 0.20 | -34 | -38 |
| **net** | | **-100** | **-66** |

By kind of prompt group (all tiers, weighted by tier share):

| Group of 8 samples | prompts | pull, none / batch (% of total) | pull, group (% of total) |
|---|---|---|---|
| only correct + ABSTAIN | 51 | +10 | +53 |
| wrong / malformed in the group | 142 | -110 | -119 |
| all same (no signal) | 7 | +0 | +0 |

+ = toward answering, - = toward abstaining; % of the total absolute pull under that rule.

## Dec 7 warm-up (single-digit T0 + 5 tiers)

| Tier | share of prompts | pull, none / batch (% of total) | pull, group (% of total) |
|---|---|---|---|
| T0 | 0.11 | +2 | +14 |
| T1 | 0.18 | -2 | +12 |
| T2 | 0.18 | -16 | -6 |
| T3 | 0.18 | -13 | -1 |
| T4 | 0.18 | -32 | -31 |
| T5 | 0.18 | -35 | -35 |
| **net** | | **-96** | **-46** |

By kind of prompt group (all tiers, weighted by tier share):

| Group of 8 samples | prompts | pull, none / batch (% of total) | pull, group (% of total) |
|---|---|---|---|
| only correct + ABSTAIN | 77 | +12 | +61 |
| wrong / malformed in the group | 152 | -108 | -107 |
| all same (no signal) | 11 | +0 | +0 |

+ = toward answering, - = toward abstaining; % of the total absolute pull under that rule.
