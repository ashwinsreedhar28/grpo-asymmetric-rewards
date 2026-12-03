#!/usr/bin/env bash
# Steps 2-4 of step2_llm/runs/README.md, unchanged code, run with the local venv (python3 is not available on Windows)
set -euo pipefail
cd "$(dirname "$0")/../.."
# Transformers 5 loads Liger hub kernels on model.train(); they need Triton, which Windows lacks. Off = plain PyTorch ops.
export USE_HUB_KERNELS=NO
export STEP2A_DIR="~/Downloads/MicroDoppler Error Correction/step2_for_team/step2-llmtaskanswerchecker"
PY=../../.venv/Scripts/python
[ -f data/warmup_sft.jsonl ] || { date; echo "== make_warmup"; $PY make_warmup.py --model Qwen/Qwen3-0.6B; }
date; echo "== sft_warmup"; $PY sft_warmup.py --model Qwen/Qwen3-0.6B --out checkpoints/warmup
date; echo "== eval warmup"; $PY "$STEP2A_DIR/zero_shot_check.py" --model checkpoints/warmup --data data/eval.jsonl --modes nothink_t1_g8 --limit-per-tier 40 --out checkpoints/warmup/eval
date; echo WARMUP_DONE
