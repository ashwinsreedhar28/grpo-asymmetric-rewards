#!/bin/bash
# Unit tests: pure Python, about 10 seconds, no GPU and no model, so they are fine on the login node.
#   bash scholar/run_tests.sh
# Expect "Ran 85 tests" and "OK". Anything else: send me logs/unit_tests.txt.
module load conda
source activate grpo
cd "${STEP2_DIR:-$HOME/grpo_step2}"
mkdir -p logs
if python -m unittest test_checker test_warmup test_training test_trl_glue > logs/unit_tests.txt 2>&1; then
  grep -E '^(Ran |OK)' logs/unit_tests.txt
  echo "PASS"
else
  tail -n 60 logs/unit_tests.txt
  echo "FAIL"
  exit 1
fi
