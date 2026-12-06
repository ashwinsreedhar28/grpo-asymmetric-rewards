#!/bin/bash
# One-time, on the login node:  bash scholar/setup_env.sh
# Adds trl / datasets / accelerate / matplotlib to the existing `grpo` conda env without ever changing the CUDA 12.6 torch
# (the build that has V100 kernels). Nothing here touches your PC.
set -euo pipefail
module load conda
source activate grpo
cd "${STEP2_DIR:-$HOME/grpo_step2}"

python - <<'PY'
import torch
arch = torch.cuda.get_arch_list()
print("torch", torch.__version__, "| kernels for", arch)
assert "sm_70" in arch, "this torch build has no V100 kernels; reinstall the cu126 build first (guide, section 3)"
PY

# Pin whatever torch is installed, so pip fails loudly instead of swapping in a build without V100 kernels.
python -c "import torch; print('torch==' + torch.__version__)" > constraints.txt
echo "constraint: $(cat constraints.txt)"

# trl is pinned to 1.19.0, the version the Step 2b teammates ran GRPOConfig / GRPOTrainer against (step2_llm/runs/requirements.txt on their branch).
pip install -c constraints.txt "trl==1.19.0" datasets accelerate matplotlib
pip freeze > requirements-lock.txt
echo "wrote requirements-lock.txt ($(wc -l < requirements-lock.txt) packages); keep it with your results"

python - <<'PY'
import accelerate, datasets, torch, transformers, trl
print("OK:", {m.__name__: m.__version__ for m in (torch, transformers, trl, datasets, accelerate)})
PY
