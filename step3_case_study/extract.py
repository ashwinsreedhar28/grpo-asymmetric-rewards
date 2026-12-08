"""Step 3: pull the summary data for the case study out of an ft-lab checkout.

Usage:  python extract.py /path/to/ft-lab

ft-lab must be a git clone with the results branches fetched:
    git fetch origin '+refs/heads/results/*:refs/remotes/origin/results/*'

Writes small derived CSVs into data/ (the raw logs and completions stay in ft-lab):
    steps.csv        per-step TRL metrics for every code-review GRPO run
    sampled_adv.csv  the completions TRL printed during training, with their reward and advantage
    evals.csv        decision counts on the 61-task eval at each checkpoint (strict parser)
"""
import csv
import json
import re
import subprocess
import sys
from collections import Counter
from pathlib import Path

FT = Path(sys.argv[1]).resolve()
OUT = Path(__file__).resolve().parent / "data"
OUT.mkdir(exist_ok=True)
sys.path.insert(0, str(FT))
from ftlab.data import review as task  # noqa: E402  (ft-lab's strict parser, same as its scorer)


def git(*args):
    return subprocess.run(["git", "-C", str(FT), *args], capture_output=True, text=True).stdout


# Run table. v1 has no committed log in docs/, so it comes from the results branch history.
RUNS = {
    "4b_v1": dict(log=("git", "d913cb9c", "runs/review_grpo_4b/log_history.json")),
    "4b_v2": dict(log=("file", "docs/phase3b/review_grpo_4b_v2/log_history.json")),
    "4b_v3b": dict(log=("file", "docs/phase3b/review_grpo_4b_v3/log_history.json")),
    "8b_v5": dict(log=("file", "docs/phase3b/review_grpo_8b_v5/log_history.json")),
    "8b_v6": dict(log=("file", "docs/phase3b/review_grpo_8b_v6/log_history.json")),
}
KEYS = ["reward", "reward_std", "frac_reward_zero_std", "review/approve_bug_frac", "review/unparsable_frac",
        "review/escalate_frac", "completions/mean_length", "entropy", "kl", "learning_rate"]


def load_log(spec):
    if spec[0] == "file":
        return json.loads((FT / spec[1]).read_text())
    return json.loads(git("show", f"{spec[1]}:{spec[2]}"))


with open(OUT / "steps.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["run", "step"] + [k.split("/")[-1] for k in KEYS])
    for run, spec in RUNS.items():
        for r in load_log(spec["log"]):
            if "reward" in r:
                w.writerow([run, r["step"]] + [r.get(k, "") for k in KEYS])

# v3a (group-scaled, lr 2e-5) was overwritten by v3b under the same run name; only the per-step summary
# lines and completion tables that happened to be in a committed log tail survive.
ROW = re.compile(r"│ │ \S.*?│ ASSISTANT\s+│\s+(-?[0-9.]+)\s+│\s+(-?[0-9.]+)\s+│\s+(\S+)\s+│ │")
STEP_LINE = re.compile(r"step (\d+)\s+reward=(-?[0-9.]+)\s+reward_std=(-?[0-9.]+)\s+kl=(-?[0-9.]+)\s+mean_length=([0-9.]+)")
sampled, v3a_lines = [], {}
for run, path in [("4b_v1", "runs/review_grpo_4b/train.tail.log"), ("4b_v2", "runs/review_grpo_4b_v2/train.tail.log"),
                  ("4b_v3", "runs/review_grpo_4b_v3/train.tail.log")]:
    seen = set()
    for line in git("log", "--all", "--reverse", "--format=%h", "--", path).split():
        txt = git("show", f"{line}:{path}")
        lrs = re.findall(r"'learning_rate': '([0-9e.\-]+)'", txt)
        name = run
        if run == "4b_v3":  # v3a ran at lr 2e-5, v3b at 1e-5
            name = "4b_v3a" if "2e-05" in lrs else "4b_v3b"
        step, k = None, 0
        for ln in txt.splitlines():
            m = re.search(r"─ Step (\d+) ─", ln)
            if m:
                step, k = int(m.group(1)), 0
                continue
            m = ROW.search(ln)
            if m and step is not None:
                key = (name, step, k)
                k += 1
                if key not in seen:
                    seen.add(key)
                    sampled.append([name, step, float(m.group(1)), float(m.group(2)), m.group(3)])
            m = STEP_LINE.search(ln)
            if m and name == "4b_v3a":
                v3a_lines[int(m.group(1))] = [float(x) for x in m.groups()[1:]]
with open(OUT / "sampled_adv.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["run", "step", "reward", "advantage", "decision"])
    w.writerows(sorted(sampled))
with open(OUT / "v3a_steps.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["step", "reward", "reward_std", "kl", "mean_length"])
    for s, v in sorted(v3a_lines.items()):
        w.writerow([s] + v)


def decision(text):
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S)
    rev, ok = task.decision_of(text)
    return rev.decision if ok else "invalid"


def counts(rows, key=lambda r: decision(r["completion"])):
    c = Counter((r["kind"], key(r)) for r in rows)
    return [c[("bug", "approve")], c[("bug", "block")], c[("bug", "escalate")], c[("bug", "invalid")],
            c[("clean", "approve")], c[("clean", "block")], c[("clean", "escalate")], c[("clean", "invalid")]]


with open(OUT / "evals.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["run", "checkpoint", "seed", "bug_approve", "bug_block", "bug_escalate", "bug_invalid",
                "clean_approve", "clean_block", "clean_escalate", "clean_invalid"])
    for run, d in [("4b_v2", "review_grpo_4b_v2"), ("4b_v3b", "review_grpo_4b_v3")]:
        for ck, fn in [("sft_start", "eval_sft.json"), ("final", "eval_grpo.json")]:
            rows = json.loads((FT / "docs/phase3b" / d / fn).read_text())["rows"]
            w.writerow([run, ck, 0] + counts(rows))
    for p in sorted((FT / "docs/phase3b/review_grpo_8b_v5").glob("step00*.json")):
        d = json.loads(p.read_text())
        w.writerow(["8b_v5", f"step{d['step']}", 0] + counts(d["rows"], key=lambda r: r["decision"] if str(r["parsed"]) == "True" else "invalid"))
    for ln in (FT / "docs/phase3b/review_grpo_8b_v6/eval_curve.jsonl").read_text().splitlines():
        d = json.loads(ln)
        c = d["decisions"]
        w.writerow(["8b_v6", f"step{d['step']}", d["seed"]] +
                    [c.get(f"{k}->{x}", 0) for k in ("bug", "clean") for x in ("approve", "block", "escalate", "invalid")])

print("wrote", *(p.name for p in sorted(OUT.glob("*.csv"))))
