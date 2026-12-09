# Step 4: VRU micro-Doppler case study — classify now, or wait for more radar data?

Question: does the asymmetric-reward story of Steps 1–3 hold on a real perception task, and does RL with the right
advantage scaling improve it? The task: a CNN that classifies vulnerable road users (pedestrian, bicycle, e-scooter)
from a stationary 77 GHz radar's velocity–time (V-T) micro-Doppler signature. Its mistakes come mostly when it has
little data: with 0.5 s it is wrong more often than with 2 s, and some of those mistakes are confident. Here
"abstain" becomes "wait": the RL policy decides, moment by moment, whether to commit to the CNN's class now or wait
0.5 s for more data.

Short answer: with the project's rewards (+1 right, −5 wrong), a gate trained with `none` / RLOO / fixed scaling beats
every fixed rule and a confidence threshold tuned on validation data, and cuts wrong classifications 4–7× compared with
classifying immediately (10.5% → 2.5% when waiting costs something, → 1.5% when it is free). Standard GRPO (`group`) learns to commit too eagerly — when waiting costs anything it
never waits at all and does no better than always classifying at 0.5 s. The decisions it commits on are right only
63–75% of the time, below the 5/6 break-even, which is the same weakened penalty as in Steps 1–3.

## Setup

**Classifier (not trained here).** The pre-trained CNNs from the radar project, one per window length (0.5, 1, 1.5,
2 s), each with 3 training seeds (probabilities averaged). They were trained on other recordings: every recording used
here was held out from their training (the radar project's validation and test roles).

**Decision moments.** 9,921 of them. Windows end every 8 radar frames (~0.5 s). A moment is a recording and the end
frame e of its 0.5 s window; the 1, 1.5 and 2 s windows end at e + 8, e + 16 and e + 24, so each step adds 0.5 s of
data to what the previous one saw. Validation-role recordings (3,591 moments) train the
gate; test-role recordings (6,330 moments: 4,698 pedestrian, 1,013 bicycle, 619 e-scooter) evaluate it. The CNN's
accuracy on the test moments grows as it waits:

| data so far | 0.5 s | 1 s | 1.5 s | 2 s |
|---|---|---|---|---|
| pedestrian | 0.971 | 0.979 | 0.990 | 0.991 |
| bicycle | 0.831 | 0.894 | 0.863 | 0.908 |
| e-scooter | 0.882 | 0.901 | 0.926 | 0.922 |

381 test moments are wrong at 0.5 s; 271 of those are right at 2 s. 129 of the 0.5 s mistakes have confidence ≥ 0.9,
so a plain confidence threshold cannot catch them (`figures/fig_step4_calibration.png`).

**Episode and rewards.** At each step (0.5, 1, 1.5, 2 s) the gate either commits to the CNN's current class (+1 if
right, −5 if wrong) or waits (cost w per wait: w = 0, as in Steps 1–3's abstain, or w = 0.1). Waiting past 2 s =
abstain (0, minus the waits). Break-even: commit only when right with probability > 5/6.

**Gate.** Logistic commit probability per step, sigmoid(θ_k · φ), with features φ = [1, logit of the top class
probability, top − second probability, agreement of the 3 CNN seeds]; 4 × 4 = 16 parameters.

**Training** (`rl_gate.py`). Each step samples 16 moments (class-balanced) and G = 8 rollouts of each (one group = one
moment, like a prompt in GRPO), computes advantages with the rule, and takes a policy-gradient step
(Σ over visited steps of (a − π) φ times the advantage), Adam, lr 0.02, 3,000 steps, 3 seeds. The rules are Step 1's:

| rule | advantage | as in |
|---|---|---|
| `group` | (r − group mean) / (group std + 1e-4) | standard GRPO, TRL `scale_rewards="group"` |
| `batch` | (r − group mean) / (batch std + 1e-4) | TRL `"batch"` |
| `none` | r − group mean | Dr. GRPO, TRL `"none"` |
| `rloo` | r − mean of the other 7 | RLOO |
| `fixed` | (r − group mean) / 6 | fixed scale κ = c + 1 |

**Evaluation.** The greedy gate (commit if π > 0.5) on the test moments, class-balanced (mean over the three VRU
types), against fixed rules: always classify at 0.5 s; always wait to 2 s and classify; and "commit at the first step
whose top probability ≥ τ" with τ = 5/6 and with τ tuned on the validation moments.

## Results

Class-balanced, test moments; RL rows are the mean of 3 training seeds (sd ≤ 0.004 except `batch` at w = 0.1, ±0.06).

**Waiting is free (w = 0)**

| policy | reward | wrong | acc. when committing | abstain | time |
|---|---|---|---|---|---|
| `group` (standard GRPO) | +0.643 | 6.0% | 0.940 | 0% | 2.0 s |
| `batch` | +0.643 | 6.0% | 0.940 | 0% | 2.0 s |
| **`none` / `rloo` / `fixed`** | **+0.783** | **1.5%** | **0.982** | 13% | 2.0 s |
| always classify at 0.5 s | +0.368 | 10.5% | 0.895 | 0% | 0.5 s |
| always wait to 2 s and classify | +0.643 | 6.0% | 0.940 | 0% | 2.0 s |
| confidence ≥ 5/6 | +0.577 | 6.9% | 0.930 | 1% | 0.6 s |
| confidence ≥ τ = 0.999 (tuned on validation) | +0.726 | 1.7% | 0.978 | 17% | 1.0 s |

**Waiting costs 0.1 per 0.5 s (w = 0.1)**

| policy | reward | wrong | acc. when committing | abstain | time |
|---|---|---|---|---|---|
| `group` (standard GRPO) | +0.368 | 10.5% | 0.895 | 0% | 0.5 s |
| `batch` | +0.449 | 9.0% | 0.910 | 0% | 0.55 s |
| **`none` / `rloo` / `fixed`** | **+0.676** | **2.5%** | **0.971** | 10% | 0.89 s |
| always classify at 0.5 s | +0.368 | 10.5% | 0.895 | 0% | 0.5 s |
| always wait to 2 s and classify | +0.343 | 6.0% | 0.940 | 0% | 2.0 s |
| confidence ≥ 5/6 | +0.554 | 6.9% | 0.930 | 1% | 0.6 s |
| confidence ≥ τ = 0.990 (tuned on validation) | +0.665 | 3.0% | 0.966 | 9% | 0.8 s |

![rules](figures/fig_step4_rules.png)

- **RL improves the process.** With `none`, RLOO or fixed scaling the gate learns, from rewards alone, to commit
  early on clear signatures and to wait (or abstain) on unclear ones. At w = 0.1 it decides in 0.89 s on average,
  wrong 2.5% of the time, against 10.5% when classifying at 0.5 s and 6.0% when always waiting 2 s, and it beats the
  validation-tuned confidence threshold (+0.676 vs +0.665; at w = 0, +0.783 vs +0.726) because it also uses the
  margin and seed agreement, and sets a different threshold at each step.
- **Standard GRPO commits too eagerly.** At w = 0 it never abstains (it classifies everything at 2 s). At w = 0.1 it
  collapses to classifying everything at 0.5 s — no waiting at all — i.e. it ends no better than the trivial rule.
  The decisions it commits on with the least certainty (the 10% with commit probability nearest 0.5) are right only
  0.75 (w = 0) and 0.63 (w = 0.1) of the time, below the 5/6 break-even; for `none` / RLOO / fixed they are right
  0.93 and 0.96 of the time. This is Step 1's mechanism: per-group scaling shrinks the −5 relative to the +1, so
  committing looks better than it is.
- **`batch`** lands between the two at w = 0.1 and depends on the seed (+0.47, +0.51, +0.37; the last ends like
  `group`), as Step 1 predicts for a batch-wide scale; at w = 0 it ends with `group`.
- **`none`, RLOO and fixed scale learn the same gate**, as Step 1 predicts (their advantages differ only by a
  positive constant).

**Who waits.** The `none` gate abstains on 17% of bicycles and 16% of e-scooters but 3% of pedestrians (w = 0), and
on 16% of tangential moments (viewing angle 80–100°, where the radar sees the least Doppler) against 5–7% elsewhere.
At w = 0.1 tangential moments also wait longest (1.1 s vs 0.7–0.8 s). Wrong commits on tangential moments: 2.2% with
`none` vs 14% with `group` (w = 0.1). By class, `none` vs `group` (w = 0.1): bicycle reward +0.53 vs −0.01, e-scooter
+0.59 vs +0.29, pedestrian +0.91 vs +0.83.

**Examples** (`figures/fig_step4_examples.png`): test moments where the CNN is wrong — and confident — after 0.5 s.
Standard GRPO commits at 0.5 s and is wrong; the `none` gate waits until the signature is clear (1–2 s) and is right,
or abstains when the CNN keeps flipping between classes.

![examples](figures/fig_step4_examples.png)

Training curves: `figures/fig_step4_curves.png`.

## Verdict

- **Consistent with Steps 1–3**, on a real perception model: per-group scaling makes the −5 too weak, so standard
  GRPO commits where it should wait; `none` / RLOO / fixed scaling put the decision at the right confidence. Here the
  over-commitment does not end in a collapse to abstain (Step 2) but in a collapse to "never wait" — the absorbing
  corner on the other side, as in Step 3's approve-all.
- **RL adds value beyond a threshold**: it learns per-step thresholds on several confidence signals and beats a
  threshold tuned on validation data, without retraining the classifier.

## Limits

- The gate sees only the CNN's output summaries (confidence, margin, seed agreement), not the V-T itself; a richer
  gate could wait more selectively.
- Moments overlap in time (a new one every ~0.5 s per recording), so they are not independent samples.
- The gate's greedy decision is evaluated, the stochastic policy is what was trained; one classifier (no retraining),
  stationary radar only, one train / test split by recording.
- "Wait 0.5 s" = the next longer window ending 8 frames later; window starts can differ by a frame from the previous
  window's.

## Files and reproduce

```
data/moments.npz        per moment: CNN class probabilities at 0.5/1/1.5/2 s (mean of 3 seeds), per-seed classes,
                        true class, role, recording id, viewing angle / range / azimuth
data/results.json       every policy's test metrics (overall, class-balanced, per type), gate parameters per seed
data/analysis.json      boundary accuracy, decision step, by VRU type and viewing band, what waiting fixes, examples
data/curves.npz         training curves
```

```bash
python rl_gate.py      # from data/moments.npz: trains every rule x wait cost x seed (about a minute), writes results.json
python report.py       # figures + analysis.json (the example V-T needs VRU_CLASSIFIER_DIR, see below)
# data/moments.npz itself comes from the radar project's classifier and data (not in this repo):
VRU_CLASSIFIER_DIR=<vru-radar-classifier/analysis/directvt_2026-11-27> python extract_moments.py
```
