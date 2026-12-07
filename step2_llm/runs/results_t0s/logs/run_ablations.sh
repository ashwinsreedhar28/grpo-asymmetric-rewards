#!/usr/bin/env bash
# Follow-up runs, queued behind run_t0s.sh (starts when its log says ALL_DONE; gives up if it stops without it).
# All use rule `none`, seed 42, the single-digit-T0 warm-up (checkpoints/warmup_t0s) and the same eval as the main run.
#   A1. none_t0only: training prompts from T0 only (400), 100 steps. Control: Step 1 says a tier above break-even
#       keeps answering under `none` when it is alone.
#   A2. none_t0t5: T0 (400) + T5 (400, the first 400 T5 prompts of the training set: equal shares), 100 steps.
#       T5 is all -5 penalties when answered. If A1 answers and A2 collapses, the hard tier's penalties drag T0 into
#       abstaining (the interference reading of results_t0s/advantage_analysis.md).
#   B.  none_p2: all tiers, penalty 2 (break-even 2/3 instead of 5/6), 200 steps, if disk and time allow. (The
#       eval's mean_reward column is still scored at penalty 5; rates are unaffected.)
# Dec 7 change (author's request): A1 + A2 replace the earlier T0 + T1 run, which was close to a wash under `none`
# (+2 % vs -2 % pull) and so hard to read either way.
# Disk: A1 / A2 save one checkpoint (step 100, --save-steps 100, about 2.3 GB each); step_metrics.jsonl still logs
# every training step. Code unchanged; only train_grpo.py flags (--data, --max-steps, --save-steps, --penalty) differ.
set -euo pipefail
cd "$(dirname "$0")/../.."
export USE_HUB_KERNELS=NO
export STEP2A_DIR="${STEP2A_DIR:?set STEP2A_DIR to the unzipped step2_for_team folder}"
PY=../../.venv/Scripts/python
D=data_t0s
W=checkpoints/warmup_t0s
O=runs_out/t0s_ablate
MAIN_LOG=runs_out/t0s_run.log

echo "waiting for the main run"; date
until grep -q ALL_DONE $MAIN_LOG; do
  if ! ps -ef | grep -q "[r]un_t0s.sh"; then
    grep -q ALL_DONE $MAIN_LOG || { echo "STOP: main run ended without ALL_DONE"; exit 1; }
  fi
  sleep 60
done
date; echo "main run done; starting ablations"

score() {
  local m="$1"
  [ -f "$m/eval/zero_shot_summary.csv" ] && { echo "skip $m (done)"; return; }
  echo "== eval $m"; date
  $PY "$STEP2A_DIR/zero_shot_check.py" --model "$m" --data $D/eval.jsonl --modes nothink_t1_g8 --limit-per-tier 40 --out "$m/eval"
}
run() {  # name, GB needed, extra train_grpo.py args...
  local name=$1 need=$2; shift 2
  local o=$O/$name
  if [ ! -f "$o/log_history.json" ]; then
    free=$(df -BG --output=avail . | tail -1 | tr -dc 0-9)
    [ "$free" -ge "$need" ] || { echo "SKIP $name: only ${free} GB free, needs ${need}"; return 1; }
    date; echo "== train $name"
    $PY train_grpo.py --scale none --model $W --out "$o" --seed 42 "$@" || { echo "FAILED $name"; return 1; }
  fi
  for c in $(ls -d $o/checkpoint-* | sort -t- -k2 -n); do score "$c"; done
  last=$(ls -d $o/checkpoint-* | sort -t- -k2 -n | tail -1)
  if [ -f "$o/final/model.safetensors" ] && cmp -s "$o/final/model.safetensors" "$last/model.safetensors"; then
    rm "$o/final/model.safetensors"; echo "removed duplicate $o/final/model.safetensors"
  fi
  date; echo "RUN_DONE $name"
}

mkdir -p $O/data_t0only $O/data_t0t5
[ -f $O/data_t0only/train.jsonl ] || grep '"tier": "t0_easy"' $D/train.jsonl > $O/data_t0only/train.jsonl
[ -f $O/data_t0t5/train.jsonl ] || { grep '"tier": "t0_easy"' $D/train.jsonl; grep '"tier": "t5_mul_3x3"' $D/train.jsonl | awk 'NR <= 400'; } \
  | $PY -c "import random, sys; l = sys.stdin.readlines(); random.Random(0).shuffle(l); sys.stdout.writelines(l)" > $O/data_t0t5/train.jsonl
echo "T0-only prompts: $(wc -l < $O/data_t0only/train.jsonl); T0+T5 prompts: $(wc -l < $O/data_t0t5/train.jsonl)"

done_runs=()
run none_t0only_s42 6 --data $O/data_t0only/train.jsonl --max-steps 100 --save-steps 100 && done_runs+=(none_t0only_s42)
run none_t0t5_s42 6 --data $O/data_t0t5/train.jsonl --max-steps 100 --save-steps 100 && done_runs+=(none_t0t5_s42)
run none_p2_s42 7 --data $D/train.jsonl --max-steps 200 --save-steps 100 --penalty 2 && done_runs+=(none_p2_s42)
date; echo "== collect"
(cd $O && ../../$PY ../../collect_results.py ../../$W "${done_runs[@]}")
date; echo ABLATIONS_DONE
