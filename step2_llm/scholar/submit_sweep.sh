#!/bin/bash
# Submit one GRPO job per (arm, seed).  Run from ~/grpo_step2 on the login node.
#   bash scholar/submit_sweep.sh "<seeds>" "<arms>" <steps> <lr> [<jobid to wait for>]
#   bash scholar/submit_sweep.sh "0 1 2" "group batch none" 300 5e-6          # the main sweep: 9 jobs
#   bash scholar/submit_sweep.sh "0 1 2" "fixed rloo" 300 5e-6                # optional extras: 6 jobs
#   bash scholar/submit_sweep.sh "0" "group none" 300 5e-6 123456             # wait for job 123456 (afterok)
# Shorter jobs start sooner: JOB_TIME=02:30:00 BUDGET_MIN=130 bash scholar/submit_sweep.sh ...
set -euo pipefail
SEEDS="${1:-0 1 2}"; ARMS="${2:-group batch none}"; STEPS="${3:-300}"; LR="${4:-5e-6}"; DEP="${5:-}"
cd "${STEP2_DIR:-$HOME/grpo_step2}"
mkdir -p logs
for seed in $SEEDS; do
  for arm in $ARMS; do
    id=$(sbatch --parsable ${DEP:+--dependency=afterok:$DEP} ${JOB_TIME:+--time=$JOB_TIME} \
         --job-name="${arm}_s${seed}" \
         --export="ALL,ARM=$arm,SEED=$seed,STEPS=$STEPS,LR=$LR,BUDGET_MIN=${BUDGET_MIN:-190}" scholar/run_arm.sub)
    echo "submitted ${arm}_s${seed}: job $id"
  done
done
squeue -u "${USER:-$(whoami)}" -o "%.10i %.14j %.8T %.10M %.12l %R"
