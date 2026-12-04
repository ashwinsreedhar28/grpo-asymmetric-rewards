#!/usr/bin/env bash
# Whole Step 2b pipeline, in order. Run from step2_llm/runs/ on the GPU box (or put it under your sbatch header).
#   STAGE=all bash run_all.sh       # everything (about 4-5 hours on one V100)
#   STAGE=warmup bash run_all.sh    # stop after the warm-up and its eval, to check the abstain rate first
#   STAGE=grpo bash run_all.sh      # the three GRPO runs + their evals (needs checkpoints/warmup)
set -euo pipefail
cd "$(dirname "$0")"
STAGE="${STAGE:-all}"
BASE="${BASE_MODEL:-Qwen/Qwen3-0.6B}"

if [ "$STAGE" = all ] || [ "$STAGE" = warmup ]; then
  python3 prep_data.py
  python3 make_warmup.py --model "$BASE"
  python3 sft_warmup.py --model "$BASE" --out checkpoints/warmup
  bash eval_checkpoints.sh checkpoints/warmup
  echo; echo "Check abstain_rate in checkpoints/warmup/eval/zero_shot_summary.csv: want about 0.4-0.6 per tier."
  [ "$STAGE" = warmup ] && exit 0
fi

for s in group batch none; do
  python3 train_grpo.py --scale "$s" --model checkpoints/warmup --out "runs_out/$s"
  bash eval_checkpoints.sh "runs_out/$s"
done
python3 collect_results.py checkpoints/warmup runs_out/group runs_out/batch runs_out/none
