#!/usr/bin/env bash
# Step 2b rerun with the SINGLE-DIGIT T0 tier (prep_data.py --with-t0 --t0-kind single --t0-eval 40) and 2 GRPO
# seeds per rule. Same as results_t0/logs/run_t0.sh (Dec 6, stopped: mixed T0 only 0.81 when answering) except the
# T0 data, the folders (data_t0s/, checkpoints/warmup_t0s, runs_out/t0s/) and a gate that stops after the warm-up
# unless T0 accuracy when answering is above the 5/6 break-even.
# Same steps as run_all.sh, run with the local venv (Windows: no python3, no Triton). Differences from the Dec 3 run:
#   - data in data_t0s/ (single-digit T0), warm-up redone on it -> checkpoints/warmup_t0s
#   - GRPO seeds 42 and 43, --max-steps 200 (T0 makes the set 3,600 problems = 225 steps at 1 epoch; 200 keeps
#     the Dec 3 length), outputs runs_out/t0s/<rule>_s<seed>
#   - order seed by seed, so each finished seed is a complete group / batch / none comparison
set -euo pipefail
cd "$(dirname "$0")/../.."
export USE_HUB_KERNELS=NO
export STEP2A_DIR="${STEP2A_DIR:?set STEP2A_DIR to the unzipped step2_for_team folder}"
PY=../../.venv/Scripts/python
D=data_t0s
W=checkpoints/warmup_t0s
score() {
  local m="$1"
  [ -f "$m/eval/zero_shot_summary.csv" ] && { echo "skip $m (done)"; return; }
  echo "== eval $m"; date
  $PY "$STEP2A_DIR/zero_shot_check.py" --model "$m" --data $D/eval.jsonl --modes nothink_t1_g8 --limit-per-tier 40 --out "$m/eval"
}
[ -f $D/train.jsonl ] || { date; echo "== prep_data --with-t0"; $PY prep_data.py --with-t0 --t0-kind single --t0-eval 40 --out $D; }
[ -f $D/warmup_sft.jsonl ] || { date; echo "== make_warmup"; $PY make_warmup.py --model Qwen/Qwen3-0.6B --prompts $D/warmup_prompts.jsonl --out $D/warmup_sft.jsonl; }
[ -f $W/config.json ] || { date; echo "== sft_warmup"; $PY sft_warmup.py --model Qwen/Qwen3-0.6B --data $D/warmup_sft.jsonl --out $W; }
score $W
p0=$($PY -c "import csv; r=[x for x in csv.DictReader(open('$W/eval/zero_shot_summary.csv')) if x['tier']=='t0_easy'][0]; print(r['p_when_answering'])")
echo "T0 p_when_answering after warm-up: $p0"
$PY -c "import sys; sys.exit(0 if float('$p0') > 5/6 + 0.02 else 1)" || { echo "STOP: T0 not clearly above 5/6"; exit 1; }
date; echo WARMUP_DONE
for seed in 42 43; do
  for s in none batch group; do
    o=runs_out/t0s/${s}_s${seed}
    if [ ! -f "$o/log_history.json" ]; then
      free=$(df -BG --output=avail . | tail -1 | tr -dc 0-9)
      [ "$free" -ge 14 ] || { echo "STOP: only ${free} GB free, a run needs about 12"; exit 1; }
      date; echo "== train $s seed $seed"
      $PY train_grpo.py --scale "$s" --model $W --data $D/train.jsonl --out "$o" --seed $seed --max-steps 200
    fi
    for c in $(ls -d $o/checkpoint-* | sort -t- -k2 -n); do score "$c"; done
    # disk: final/ is a byte copy of checkpoint-200 (max-steps 200); drop its weights once that is confirmed
    if [ -f "$o/final/model.safetensors" ] && cmp -s "$o/final/model.safetensors" "$o/checkpoint-200/model.safetensors"; then
      rm "$o/final/model.safetensors"; echo "removed duplicate $o/final/model.safetensors"
    fi
    date; echo "RUN_DONE $s $seed"
  done
done
date; echo "== collect"
(cd runs_out/t0s && ../../$PY ../../collect_results.py ../../$W none_s42 batch_s42 group_s42 none_s43 batch_s43 group_s43)
date; echo ALL_DONE
