#!/usr/bin/env bash
# Two follow-up runs, queued behind run_t0s.sh (starts when its log says ALL_DONE; gives up if it stops without it).
# Both use rule `none`, seed 42, the single-digit-T0 warm-up (checkpoints/warmup_t0s) and the same eval as the main run.
#   A. none_t01: training prompts from T0 + T1 only (no hard tiers), 100 steps. Tests the interference reading of
#      results_t0s/advantage_analysis.md: without the -5-heavy tiers, does `none` keep answering?
#   B. none_p2: all tiers, penalty 2 (break-even 2/3 instead of 5/6), 200 steps. Does the collapse depend on how
#      heavy the penalty is? (The eval's mean_reward column is still scored at penalty 5; rates are unaffected.)
# Code unchanged; only train_grpo.py flags (--data, --max-steps, --penalty) differ.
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
run() {  # name, extra train_grpo.py args...
  local name=$1; shift
  local o=$O/$name
  if [ ! -f "$o/log_history.json" ]; then
    free=$(df -BG --output=avail . | tail -1 | tr -dc 0-9)
    [ "$free" -ge 12 ] || { echo "STOP: only ${free} GB free"; exit 1; }
    date; echo "== train $name"
    $PY train_grpo.py --scale none --model $W --out "$o" --seed 42 "$@"
  fi
  for c in $(ls -d $o/checkpoint-* | sort -t- -k2 -n); do score "$c"; done
  last=$(ls -d $o/checkpoint-* | sort -t- -k2 -n | tail -1)
  if [ -f "$o/final/model.safetensors" ] && cmp -s "$o/final/model.safetensors" "$last/model.safetensors"; then
    rm "$o/final/model.safetensors"; echo "removed duplicate $o/final/model.safetensors"
  fi
  date; echo "RUN_DONE $name"
}

mkdir -p $O/data_t01
[ -f $O/data_t01/train.jsonl ] || grep -E '"tier": "(t0_easy|t1_add_sub_2d)"' $D/train.jsonl > $O/data_t01/train.jsonl
echo "T0+T1 training prompts: $(wc -l < $O/data_t01/train.jsonl)"
run none_t01_s42 --data $O/data_t01/train.jsonl --max-steps 100
run none_p2_s42 --data $D/train.jsonl --max-steps 200 --penalty 2
date; echo "== collect"
(cd $O && ../../$PY ../../collect_results.py ../../$W none_t01_s42 none_p2_s42)
date; echo ABLATIONS_DONE
