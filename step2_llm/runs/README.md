# Step 2b: GRPO runs (`group` vs `batch` vs `none`)

Scripts for the three training runs on Qwen3-0.6B. They use Vidhya's Step 2a code (`checker.py`, `tasks.py`,
`trl_integration.py`, `zero_shot_check.py`) for the prompts, the +1 / −5 / 0 scoring and the eval.

## Setup

1. Put Vidhya's code where the scripts can find it: unzip `step2_for_team.zip` into `step2_llm/` (giving
   `step2_llm/step2-llmtaskanswerchecker/`), or set `STEP2A_DIR` to that folder. Once her PR lands in `step2_llm/`,
   no extra step is needed.
2. `pip install -r requirements.txt` (checked against TRL 1.19.0).
3. Run everything from `step2_llm/runs/`.

## Order

| # | Command | Where | Time on one V100 (rough) | What it does |
|---|---|---|---|---|
| 1 | `python prep_data.py` | CPU | seconds | Vidhya's train/eval + a T0 easy tier (400 train, 100 eval) + 1,200 fresh warm-up problems |
| 2 | `python make_warmup.py` | GPU | ~5 min | Greedy answers from the base model; a random half per tier relabeled `ABSTAIN` |
| 3 | `python sft_warmup.py --out checkpoints/warmup` | GPU | ~5 min | Warm-up fine-tune so the model abstains about half the time |
| 4 | `bash eval_checkpoints.sh checkpoints/warmup` | GPU | ~5 min | **Check before going on:** abstain rate should be about 0.4–0.6 on every tier |
| 5 | `python train_grpo.py --scale group --out runs_out/group` | GPU | ~1–1.5 h | One epoch, 225 steps of 16 prompts × 8 samples |
| 6 | same with `--scale batch` and `--scale none` | GPU | ~1–1.5 h each | Can run in parallel on separate GPUs |
| 7 | `bash eval_checkpoints.sh runs_out/group runs_out/batch runs_out/none` | GPU | ~30 min | Scores every saved checkpoint (every 50 steps) on 40 eval problems per tier |
| 8 | `python collect_results.py checkpoints/warmup runs_out/*` | CPU | seconds | `results/eval_by_step.csv` and `results/train_by_step.csv` for the report |

`STAGE=warmup bash run_all.sh` does steps 1–4 and stops. `STAGE=grpo bash run_all.sh` does 5–8.

## If something looks off

- **Abstain rate after step 4 is under ~0.3:** rerun step 3 with `--epochs 3`. **Over ~0.7:** use `--epochs 1`.
- **Answer rates barely move in the first 50 GRPO steps** (watch the printed `answer` / `abstain`): rerun with
  `--lr 5e-6`. Use the same learning rate for all three runs.
- **Out of memory:** `--per-device-batch 16` (it is the number of completions per forward pass; the step stays
  16 prompts × 8).
- **On an A100 or newer:** add `--dtype bfloat16` to `make_warmup.py`, `sft_warmup.py` and `train_grpo.py`.

## Fixed settings (same in all three runs)

G = 8, temperature 1.0, thinking off, 64-token answers, `beta=0`, `num_iterations=1`, `loss_type="dr_grpo"`,
learning rate 2e-6 constant, seed 42. Only `scale_rewards` changes. These match the Step 1 model: no KL term, no
clipping (the policy ratio is 1 with one update per batch), and no averaging over answer length.
