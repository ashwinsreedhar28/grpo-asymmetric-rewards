#!/usr/bin/env bash
# Steps 5-8 of step2_llm/runs/README.md with unchanged code, on the local venv (Windows: no python3, no Triton).
# Same as `STAGE=grpo bash run_all.sh`, with eval_checkpoints.sh's loop written out.
set -euo pipefail
cd "$(dirname "$0")/../.."
export USE_HUB_KERNELS=NO
export STEP2A_DIR="~/Downloads/MicroDoppler Error Correction/step2_for_team/step2-llmtaskanswerchecker"
PY=../../.venv/Scripts/python
score() {
  local m="$1"
  [ -f "$m/eval/zero_shot_summary.csv" ] && { echo "skip $m (done)"; return; }
  echo "== eval $m"; date
  $PY "$STEP2A_DIR/zero_shot_check.py" --model "$m" --data data/eval.jsonl --modes nothink_t1_g8 --limit-per-tier 40 --out "$m/eval"
}
for s in group batch none; do
  if [ ! -f "runs_out/$s/log_history.json" ]; then
    date; echo "== train $s"
    $PY train_grpo.py --scale "$s" --model checkpoints/warmup --out "runs_out/$s"
  fi
  for c in $(ls -d runs_out/$s/checkpoint-* | sort -t- -k2 -n); do score "$c"; done
done
date; echo "== collect"
$PY collect_results.py checkpoints/warmup runs_out/group runs_out/batch runs_out/none
date; echo GRPO_DONE
