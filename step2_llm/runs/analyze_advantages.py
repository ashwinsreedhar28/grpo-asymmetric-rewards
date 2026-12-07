"""Which prompts and tiers drive the answer-vs-abstain update under each advantage-scaling rule (CPU, no model).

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
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from common import step2a_dir  # noqa: E402

sys.path.insert(0, str(step2a_dir()))
from checker import RewardConfig, evaluate_completion  # noqa: E402

P = 5.0
CFG = RewardConfig(correct_reward=1.0, penalty=P, abstain_reward=0.0, malformed_reward=-P)
SHORT = {"t0_easy": "T0", "t1_add_sub_2d": "T1", "t2_mul_2x1_add3": "T2", "t3_mul_2x2": "T3",
         "t4_mixed_2step": "T4", "t5_mul_3x3": "T5"}
STARTS = {"Dec 3 warm-up (5 tiers)": ("results/warmup/completions_nothink_t1_g8.jsonl",
                                      {t: 1 / 5 for t in list(SHORT)[1:]}),
          "Dec 7 warm-up (single-digit T0 + 5 tiers)": ("results_t0s/warmup/completions_nothink_t1_g8.jsonl",
                                                        {"t0_easy": 400 / 3600, **{t: 640 / 3600 for t in list(SHORT)[1:]}})}


def prompt_groups(path: Path):
    for line in open(path):
        row = json.loads(line)
        res = [evaluate_completion(c, row["ground_truth"], CFG) for c in row["completions"]]
        r = np.array([x.reward for x in res], float)
        ans = np.array([x.outcome.value != "abstain" for x in res], float)
        yield row["tier"], r, ans


def analyse(path: Path, share: dict[str, float]) -> dict:
    per = defaultdict(lambda: {"none": [], "group": [], "kind": defaultdict(lambda: [0, 0.0, 0.0])})
    for tier, r, x in prompt_groups(path):
        a = r - r.mean()
        sd = r.std(ddof=1)
        pn = float(np.mean(x * a))
        pg = float(np.mean(x * a / (sd + 1e-4))) if sd > 0 else 0.0
        kind = ("all same (no signal)" if sd == 0 else
                "wrong / malformed in the group" if (r < 0).any() else "only correct + ABSTAIN")
        per[tier]["none"].append(pn)
        per[tier]["group"].append(pg)
        k = per[tier]["kind"][kind]
        k[0] += 1
        k[1] += pn
        k[2] += pg
    out = {}
    for t, v in per.items():
        out[t] = {"none": share[t] * np.mean(v["none"]), "group": share[t] * np.mean(v["group"]),
                  "n": len(v["none"]), "share": share[t], "kind": {k: tuple(z) for k, z in v["kind"].items()}}
    return out


def main() -> None:
    md = ["# Which prompts and tiers drive answer vs abstain (advantage analysis)", "",
          "## Reading", "",
          "- Under `none` and `batch` (same proportions), only prompts whose 8 samples are correct or ABSTAIN pull "
          "toward answering, about +10 % of the total; prompts with a -5 wrong answer pull toward abstaining at "
          "about -110 %. T0 contributes +2 %. The net push is almost all toward abstaining: the Dec 3 collapse of both "
          "and the Dec 7 collapse of `none`.",
          "- Same proportions do not mean the same run: `batch` divides every advantage by the batch spread (about "
          "2.5), so its steps are about 2.5 times smaller. On Dec 7 (with single-digit T0) `batch` seed 42 did NOT "
          "collapse (T0 and T1 answered 1.00 at 1.00 accuracy, T2 0.45 at 0.93, T3-T5 abstained) while `none` "
          "collapsed by step 10. With a tier that pays, the size of the step decides whether T0's small pull acts "
          "before abstaining spreads; without one (Dec 3) both collapse.",
          "- Under `group`, the correct-or-ABSTAIN prompts have a small spread and are amplified to +53 to +61 %; "
          "T0 and T1 pull toward answering (+12 to +17 %). The net is still toward abstaining but about half as "
          "strong, and the easy tiers keep answering (Dec 3: T1 answered at 1.00 by step 200).",
          "- So the difference between the rules is per prompt, not per tier: the tiers' reward spreads are similar "
          "(1.5-2.5), but per-prompt spreads are not, and `group` up-weights prompts the model is sure about. That "
          "same up-weighting is why `group` over-answers (it amplifies a lucky all-correct-or-ABSTAIN group on a "
          "tier below break-even).",
          "- A tier that pays (single-digit T0, 0.90 when answering) is not enough under `none`: it is 11 % of the "
          "prompts and its prompts carry small advantages (+-0.5) next to -5 penalties.", "",
          "## Method", "",
          *[ln for ln in (__doc__ or "").split("\n\n", 1)[1].splitlines()], ""]
    for name, (path, share) in STARTS.items():
        res = analyse(HERE / path, share)
        tn = sum(abs(v["none"]) for v in res.values())
        tg = sum(abs(v["group"]) for v in res.values())
        md += [f"## {name}", "",
               "| Tier | share of prompts | pull, none / batch (% of total) | pull, group (% of total) |",
               "|---|---|---|---|"]
        for t in SHORT:
            if t in res:
                v = res[t]
                md.append(f"| {SHORT[t]} | {v['share']:.2f} | {100 * v['none'] / tn:+.0f} | {100 * v['group'] / tg:+.0f} |")
        md += [f"| **net** | | **{100 * sum(v['none'] for v in res.values()) / tn:+.0f}** | "
               f"**{100 * sum(v['group'] for v in res.values()) / tg:+.0f}** |", "",
               "By kind of prompt group (all tiers, weighted by tier share):", "",
               "| Group of 8 samples | prompts | pull, none / batch (% of total) | pull, group (% of total) |",
               "|---|---|---|---|"]
        kinds = defaultdict(lambda: [0, 0.0, 0.0])
        for t, v in res.items():
            for k, (n, pn, pg) in v["kind"].items():
                kinds[k][0] += n
                kinds[k][1] += v["share"] * pn / v["n"]
                kinds[k][2] += v["share"] * pg / v["n"]
        for k in ("only correct + ABSTAIN", "wrong / malformed in the group", "all same (no signal)"):
            if k in kinds:
                n, pn, pg = kinds[k]
                md.append(f"| {k} | {n} | {100 * pn / tn:+.0f} | {100 * pg / tg:+.0f} |")
        md += ["", "+ = toward answering, - = toward abstaining; % of the total absolute pull under that rule.", ""]
    (HERE / "results_t0s/advantage_analysis.md").write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
