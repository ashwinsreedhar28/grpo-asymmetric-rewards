#!/bin/bash
# Bundle the small result files (logs, JSON, CSV, figures; no checkpoints) into one archive for download.
#   bash scholar/collect.sh        ->  ~/grpo_step2_results.tar.gz   (download it from the Gateway Files app)
set -euo pipefail
OUT="${STEP2_OUT:-$RCAC_SCRATCH/grpo_step2_out}"
LIST="$HOME/.collect_list"
cd "$OUT"
find "$PWD" -type f \( -name '*.json' -o -name '*.jsonl' -o -name '*.csv' -o -name '*.md' -o -name '*.png' -o -name '*.txt' \) \
  -not -path '*/warmup_ckpt/*' -not -path '*/trainer/*' -not -path '*/final_model/*' > "$LIST"
for f in "$HOME"/grpo_step2/logs/*.out "$HOME"/grpo_step2/requirements-lock.txt; do
  [ -f "$f" ] && echo "$f" >> "$LIST"
done
tar czf "$HOME/grpo_step2_results.tar.gz" -T "$LIST" 2>/dev/null
rm -f "$LIST"
ls -lh "$HOME/grpo_step2_results.tar.gz"
tar tzf "$HOME/grpo_step2_results.tar.gz" | wc -l | xargs echo "files in the archive:"
