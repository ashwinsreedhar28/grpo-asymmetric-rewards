#!/usr/bin/env bash
# Score checkpoints on the held-out eval set with Vidhya's zero_shot_check.py
# (8 samples per problem at temperature 1.0, thinking off, 40 problems per tier).
#
#   bash eval_checkpoints.sh checkpoints/warmup                 # one model folder
#   bash eval_checkpoints.sh runs_out/group runs_out/batch ...  # every checkpoint-* inside each run folder
#                                                               # (the trainer also saves one at the last step)
#
# Results land in <model>/eval/zero_shot_summary.csv. Folders that already have one are skipped.
# Then: python collect_results.py runs_out/* checkpoints/warmup
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
STEP2A="${STEP2A_DIR:-$(python3 -c "import sys; sys.path.insert(0,'$HERE'); from common import step2a_dir; print(step2a_dir())")}"
PER_TIER="${PER_TIER:-40}"

score() {
  local m="$1"
  [ -f "$m/eval/zero_shot_summary.csv" ] && { echo "skip $m (done)"; return; }
  echo "== $m"
  python3 "$STEP2A/zero_shot_check.py" --model "$m" --data "$HERE/data/eval.jsonl" \
    --modes nothink_t1_g8 --limit-per-tier "$PER_TIER" --out "$m/eval"
}

for d in "$@"; do
  if ls -d "$d"/checkpoint-* >/dev/null 2>&1; then
    for c in $(ls -d "$d"/checkpoint-* | sort -t- -k2 -n); do score "$c"; done
  else
    score "$d"
  fi
done
