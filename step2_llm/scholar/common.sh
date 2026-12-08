# Sourced by every job script (not run on its own): environment, offline model cache, working directory.
# Layout on Scholar:  code + data in $STEP2_DIR (~/grpo_step2); all outputs in $STEP2_OUT (scratch).
module load conda
source activate grpo
export HF_HOME="$RCAC_SCRATCH/hf"        # the Qwen3-0.6B download from the earlier guide (section 4)
export HF_HUB_OFFLINE=1                  # compute nodes have no internet; nothing is downloaded at run time
export TRANSFORMERS_OFFLINE=1
export USE_HUB_KERNELS=NO                # transformers 5 would fetch Liger kernels from the Hub on model.train(); nodes are offline and no remote code should run
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1
export STEP2_DIR="${STEP2_DIR:-$HOME/grpo_step2}"
export STEP2_OUT="${STEP2_OUT:-$RCAC_SCRATCH/grpo_step2_out}"
mkdir -p "$STEP2_OUT" "$STEP2_DIR/logs"
cd "$STEP2_DIR"
echo "host $(hostname) | job ${SLURM_JOB_ID:-none} | $(date)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null || echo "no GPU visible"
