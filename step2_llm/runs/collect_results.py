"""Gather every eval result into one table (CPU).

    python collect_results.py checkpoints/warmup runs_out/group runs_out/batch runs_out/none

Writes results/eval_by_step.csv: run, step, tier, answer / abstain / wrong / malformed rate, accuracy when
answering, mean reward. The warm-up model is step 0 of every run. Also writes results/train_by_step.csv from each
run's step_metrics.jsonl (training-batch rates per tier), and prints the final eval for each run.
"""
from __future__ import annotations

import csv
import json
import re
import sys
from pathlib import Path

FIELDS = ["answer_rate", "abstain_rate", "wrong_rate", "malformed_rate", "p_when_answering", "accuracy",
          "mean_reward"]


def eval_rows(model_dir: Path, run: str, step: int) -> list[dict]:
    f = model_dir / "eval" / "zero_shot_summary.json"
    if not f.exists():
        return []
    tiers = json.loads(f.read_text())["modes"]["nothink_t1_g8"]["tiers"]
    return [{"run": run, "step": step, "tier": t, **{k: v.get(k) for k in FIELDS}} for t, v in tiers.items()]


def main() -> None:
    out = Path("results")
    out.mkdir(exist_ok=True)
    ev, tr, warm = [], [], []
    for arg in sys.argv[1:]:
        d = Path(arg)
        if not list(d.glob("checkpoint-*")) and not (d / "step_metrics.jsonl").exists():
            warm = eval_rows(d, "warmup", 0)
            continue
        run = d.name
        for c in d.glob("checkpoint-*"):
            ev += eval_rows(c, run, int(re.findall(r"\d+", c.name)[-1]))
        if (d / "step_metrics.jsonl").exists():
            for line in open(d / "step_metrics.jsonl"):
                m = json.loads(line)
                for t, v in m["by_tier"].items():
                    tr.append({"run": run, "step": m["step"], "tier": t, **v})
    runs = sorted({r["run"] for r in ev})
    ev = [{**w, "run": r} for r in runs for w in warm] + ev
    ev.sort(key=lambda r: (r["run"], r["step"], r["tier"]))

    for name, rows in [("eval_by_step.csv", ev), ("train_by_step.csv", tr)]:
        if rows:
            with open(out / name, "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0]))
                w.writeheader()
                w.writerows(rows)
            print(f"wrote results/{name} ({len(rows)} rows)")

    for run in runs:
        last = max(r["step"] for r in ev if r["run"] == run)
        print(f"\n{run} at step {last}:  tier  answer  abstain  p|answer")
        for r in (r for r in ev if r["run"] == run and r["step"] == last):
            p = "  -  " if r["p_when_answering"] is None else f"{r['p_when_answering']:.2f}"
            print(f"  {r['tier']:16s} {r['answer_rate']:.2f}    {r['abstain_rate']:.2f}    {p}")


if __name__ == "__main__":
    main()
