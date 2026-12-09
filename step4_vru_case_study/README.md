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

## Background: radar, VRUs, V-T graphs and the classifier

**VRU.** A vulnerable road user: someone on the road without a vehicle's protection. Here: pedestrians, bicyclists
and e-scooter riders. Telling them apart matters for driver assistance because they move at different speeds and
behave differently.

**The radar.** A commercial off-the-shelf (COTS) 77 GHz automotive radar, the smartmicro DRVEGRD 152 ([data
sheet](https://www.smartmicro.com/fileadmin/media/Partner_Zone/Automotive_Radar/DRVEGRD_152_Automotive_Datasheet.pdf)),
in its medium-range mode, mounted at a fixed roadside position 0.55 m above the ground. It sends short frequency sweeps
(FMCW chirps) and measures, for every reflection, its distance (range), its speed toward or away from the radar (radial
velocity, from the Doppler shift) and its direction (azimuth, from the phase differences across its receive antennas).
Besides its CAN object list, it streams the full range × Doppler × receiver "radar cube" over automotive Ethernet every
frame, which is what the V-T graphs are built from. Parameters (classifier paper, Table 1; checked against the stored
cubes):

| | |
|---|---|
| carrier frequency | 77 GHz band (wavelength 3.9 mm) |
| bandwidth | 450 MHz |
| receive channels | 8 (uniform linear array, 6 mm spacing) |
| field of view | 100° (±50° in azimuth) |
| range | 200 bins of 0.33 m, up to 66 m (medium-range mode) |
| radial velocity | 128 Doppler bins of 0.127 m/s, −8 to +8 m/s (the central 124 are used) |
| chirp interval / frame period | 120 µs / 60.6 ms (16.5 frames per second) |

**V-T graph (micro-Doppler signature).** Track one road user, and at every frame take the radar's Doppler spectrum at
that user's range: how much reflected power arrives at each radial velocity. Stack these spectra over time and you get
a velocity–time (V-T) graph — x = time, y = radial velocity, colour = reflected power. The body gives a bright line at
the walking or riding speed; the parts that move relative to the body add a spread around it, the *micro-Doppler*:
a pedestrian's swinging arms and legs make a wide, periodic spread; a bicycle's pedalling legs and wheel spokes a
different one; an e-scooter rider stands still on the board, so the line is clean with little spread. These patterns
are what the classifier learns. Speeds are radial: someone walking across the radar's line of sight (viewing angle
near 90°) shows almost no Doppler, which is why crossing ("tangential") users are the hardest.

![V-T samples](figures/fig_step4_vt_samples.png)

**The classifier.** A small CNN takes a V-T window (0.5, 1, 1.5 or 2 s of data; 124 velocity bins × 32 time samples
per second, power in dB) and outputs a probability for each of pedestrian, bicycle and e-scooter. It sees only the
V-T, not the position or the camera.

## Database

The data come from the Toyota / Purdue VRU micro-Doppler collection, organized in a searchable database with web
access: **https://in-engr-tasi02.it.purdue.edu/Toyota/**. Per the team's papers, the pedestrian micro-Doppler data
set is available there for public use [1], and the bicyclist data set will be added on publication of [2].

This step uses the stationary-radar part (batches 23–42): recordings of a single pedestrian, bicyclist or e-scooter
rider on straight paths in eight directions or on curved paths with a 45° or 90° right turn, in a parking lot free of
other moving objects, with a time-synchronized camera and per-frame annotation of the road user. The classifier paper
counts 1,055 such recordings; the split used here has the 1,028 that have windows inside the analysis region.

[1] S. Murali et al., "Pedestrian micro-Doppler signatures: Experimental analysis with 77 GHz automotive radar," IEEE
Intelligent Vehicles Symposium (IV), 2026, pp. 1511–1518, doi: 10.1109/IV66570.2026.11623980.
[2] "Bicyclist micro-Doppler signatures and data set: Analysis with 77 GHz automotive radar," submitted to IEEE ITSC 2026.

## The classifier: training, validation and test

Done in the radar project before this step; nothing here retrains it.

- **Data.** V-T windows of every length, taken every 8 frames (~0.5 s) along each annotated track, inside the region
  0–60 m and −10° to +30° azimuth. Each window is labelled with its own mean range, azimuth and viewing angle.
- **Split (by recording, so no frame of a training window appears in validation or test):** 60 / 15 / 25 % of each
  type's recordings — pedestrian 344 / 86 / 143, bicycle 167 / 42 / 70, e-scooter 106 / 26 / 44. The split balances
  every range band (15 m), azimuth band (20°) and 15° viewing-angle band across the roles, and inside every
  (range, azimuth, viewing) cell each role holds the same number of windows of each type.
- **Windows per type** (train / validation / test): 0.5 s 1,329 / 292 / 524; 1 s 1,279 / 281 / 516; 1.5 s 1,223 /
  273 / 491; 2 s 1,167 / 255 / 470.
- **Training.** Four CNN designs (compact or multiscale, one network or one "specialist" per class) × four window
  lengths × 3 random seeds. AdamW (lr 3e-4, weight decay 0.01), batch 32, 3-epoch warm-up then cosine decay, 20–60
  epochs with early stopping (patience 12), gradient clipping 5. The kept checkpoint is the epoch with the best
  validation macro F1.
- **Model selection on validation**, per window length: 0.5 s Compact CNN (specialists), 1 s Compact CNN, 1.5 s and 2 s
  Multiscale CNN (specialists). The four designs are within ~1 point of each other.
- **Test results** (macro F1 over the three types, mean of 3 seeds; the test recordings were used only here):

| window | 0.5 s | 1 s | 1.5 s | 2 s |
|---|---|---|---|---|
| macro F1 | 90.7 | 93.5 | 94.6 | 96.3 |
| pedestrian F1 | 95.7 | 97.3 | 98.1 | 99.4 |
| bicycle F1 | 87.3 | 91.9 | 93.2 | 94.8 |
| e-scooter F1 | 89.1 | 91.2 | 92.6 | 94.7 |

More data helps, and bicycles vs e-scooters is where it errs. That is the opening for Step 4: decide per moment
whether the classifier has seen enough.

## The RL problem: classify now or wait

**Classifier.** The models above, one per window length, 3 seeds each (probabilities averaged). Every recording
used here is from the validation or test role, so none was used to train them.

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

### How RL improves the classifier's decisions (before / after, waiting costs 0.1)

| | classifier alone, decide at 0.5 s | classifier alone, decide at 2 s | **classifier + RL gate** (`none`) |
|---|---|---|---|
| pedestrian: wrong / decision time | 2.9% / 0.5 s | 0.9% / 2 s | **0.4% / 0.72 s** |
| bicycle: wrong / decision time | 16.9% / 0.5 s | 9.2% / 2 s | **3.9% / 1.04 s** |
| e-scooter: wrong / decision time | 11.8% / 0.5 s | 7.8% / 2 s | **3.1% / 0.97 s** |
| reward (ped / bic / e-sc) | +0.83 / −0.01 / +0.29 | +0.64 / +0.15 / +0.23 | **+0.91 / +0.53 / +0.59** |

The gate makes fewer mistakes than even waiting the full 2 s every time, while deciding in about half that time:
it commits early on clear signatures and spends the extra data only where the classifier is unsure. The classifier
itself is unchanged; the gain comes only from learning *when* to trust it.

![improvement](figures/fig_step4_improvement.png)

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
data/classifier_summary.json  the classifier's split counts and validation / test F1; before / after numbers
```

```bash
python rl_gate.py      # from data/moments.npz: trains every rule x wait cost x seed (about a minute), writes results.json
python report.py       # figures + analysis.json (the example V-T needs VRU_CLASSIFIER_DIR, see below)
python figs_extra.py   # V-T samples, before / after figure, classifier_summary.json (needs VRU_CLASSIFIER_DIR)
# data/moments.npz itself comes from the radar project's classifier and data (not in this repo):
VRU_CLASSIFIER_DIR=<vru-radar-classifier/analysis/directvt_2026-11-27> python extract_moments.py
```
