# Step 2: LLM Task and Answer Checker

Deterministic integer arithmetic dataset generator, strict `ABSTAIN`-aware parser, `+1 / -5 / 0` reward verifier, and Hugging Face TRL `GRPOTrainer` adapter for **Advantage Normalization Under Asymmetric Rewards in GRPO** (ECE 59500).

---

## 1. Files

| File | Purpose |
|---|---|
| `tasks.py` | Seeded generator across 5 difficulty tiers (`train.jsonl`, `eval.jsonl`, `calibration_sample.jsonl`, `manifest.json`); echo-proof prompt; splits are keyed order-insensitively (`24 * 18` == `18 * 24`) so no problem repeats within or across splits |
| `checker.py` | Strict `<answer>...</answer>` parser (`<think>...</think>` stripping + spoof protection) and configurable `(+1, -c, 0)` scorer |
| `trl_integration.py` | Plug-and-play `make_trl_reward_func(...)` for TRL `GRPOTrainer`, per-tier metrics, group-std diagnostics, and 50-step `CollapseTracker` |
| `zero_shot_check.py` | Zero-shot calibration of a chat model on the calibration sample, scored with the real `checker.py`, with prompt-echo diagnostics (needs `torch` + `transformers`; run it on the GPU box) |
| `zero_shot_results/` | Output of `zero_shot_check.py` for the current prompt (Qwen3-0.6B, non-thinking, greedy, CPU) |
| `demo_check.py` | Generates datasets in `data/` and runs an end-to-end check on edge cases and simulated TRL groups |
| `make_step2_report.py` | Builds a 5-page visual report (`step2_report.pdf`) and 4-panel summary (`step2_summary.png`) from Step 2 outputs (and optional `--step-log`) |
| `test_checker.py` | Unit tests covering parser security, `<think>` handling, math accuracy, split disjointness, prompt hygiene, tier weights, zero-shot diagnostics, and TRL formats (`unittest` and `pytest` compatible) |

---

## 2. Quickstart (No GPU; tests, data and demo use only the Python standard library, the report needs numpy + matplotlib)

```powershell
cd step2-llmtaskanswerchecker

# 1. Run all unit tests
python -m unittest discover -v

# 2. Generate train/eval/calibration JSONL datasets + run end-to-end sanity check
python demo_check.py

# 3. Generate 5-page visual PDF report + 4-panel PNG dashboard
python make_step2_report.py

# Or customize dataset sizes / penalty c directly:
python tasks.py --train-size 3200 --eval-size 500 --calib-size 150 --seed 42 --penalty 5.0 --out-dir data

# Reshape only the TRAIN tier mix after calibration (eval/calibration stay evenly stratified):
python tasks.py --tier-weights "t1=0.5,t2=1,t3=2,t4=2,t5=1" --out-dir data

# Ablation: put the numeric rewards back in the system prompt (the model tends to echo them, see section 4)
python tasks.py --show-reward-values --out-dir data_numeric_prompt

# Raise the zero-shot abstain rate with a digit-free prompt hint: none (default) | low | medium | high
python tasks.py --abstain-hint medium --out-dir data_abstain_medium
```

The datasets are deterministic: the same seed always regenerates byte-identical files.

---

## 3. Why 5 Difficulty Tiers? (Link to Step 1)

With rewards `+1` (correct), `-5` (wrong), and `0` (abstain), answering has expected value $Q(\text{answer}) = 6p - 5$, so the optimal policy answers iff $p > \frac{5}{6} \approx 0.8333$. Step 1 showed that standard per-group GRPO ($G=8$) lowers the break-even threshold to $p^* \in [0.53, 0.72]$.

To observe divergence between `scale_rewards="group"`, `"batch"`, `"none"` (Dr. GRPO), and fixed scale on `Qwen3-0.6B`, prompts span:
- **`t1_add_sub_2d`**: 2-digit `+`/`-` (expected $p > 0.85 \rightarrow$ optimal to **answer**)
- **`t2_mul_2x1_add3`**: 2d × 1d multiply or 3-term 2d `+`/`-` (near $5/6$ boundary)
- **`t3_mul_2x2`**: 2d × 2d multiply, non-multiples of 10 (**Step 1 danger zone**, $p \in [0.50, 0.80]$)
- **`t4_mixed_2step`**: `(2d * 2d) ± 3d` or 3d × 2d multiply (lower-mid $p \in [0.25, 0.55]$)
- **`t5_mul_3x3`**: 3d × 3d multiply, non-multiples of 10 (expected $p < 0.25 \rightarrow$ optimal to **abstain**)

Run `zero_shot_check.py` on `data/calibration_sample.jsonl` (150 prompts, 30 per tier) first to verify zero-shot `Qwen3-0.6B` accuracy per tier, then re-weight the train mix with `--tier-weights` if desired (the weights change only the train split):

```powershell
python zero_shot_check.py --data data/calibration_sample.jsonl --out zero_shot_results --modes nothink_greedy,nothink_t1_g8
```

It needs `torch` + `transformers` (GPU recommended), scores with the real `checker.py`, and prints per-tier answer / abstain / wrong / malformed / **echo** rates.

---

## 4. Prompt Design: Why There Are No Examples or Numbers

The first calibration run on the GPU (Qwen3-0.6B, 150 problems) showed the model **copying literals from the prompt instead of answering**:

| What the old prompt contained | What the model returned | Where |
|---|---|---|
| `Examples: <answer>42</answer>, <answer>-17</answer>` | `<answer>42</answer>` for unrelated problems | non-thinking |
| `Respond with <answer>INTEGER</answer> ...` | the literal `<answer>INTEGER</answer>` (malformed) | non-thinking |
| `Correct integer answer: +1` | computed the right result, then returned `<answer>1</answer>` (the reward) | thinking |

In the old non-thinking greedy run, 99 of 150 completions (66%) were echoes, so per-tier accuracy measured the prompt rather than arithmetic. In thinking mode, 39 of 150 completions answered `1` after computing the correct value. The checker was behaving correctly (an echoed `42` is a wrong answer, `INTEGER` is malformed); the prompt was the bug.

**Rules now enforced (and unit-tested):**
- The system prompt contains **no digits at all**: no example answers, no placeholder like `INTEGER`, no numeric rewards. The reward asymmetry is described in words ("a wrong answer is penalized much more heavily than a correct answer is rewarded; ABSTAIN is neutral").
- The user turn contains only the problem plus a format reminder with nothing copyable.
- `python tasks.py --show-reward-values` restores the numeric reward list for an ablation. Expect echoes.

**A/B on the identical 150 calibration problems** (same expressions, ids, tiers; only the prompt changed; Qwen3-0.6B, non-thinking, greedy, 64 new tokens):

| Tier | Accuracy old -> new | Echo rate old -> new | Malformed old -> new |
|---|---|---|---|
| T1 2d +/- | 0.27 -> 0.70 | 0.60 -> 0.00 | 0.17 -> 0.03 |
| T2 2dx1d / 3-op | 0.50 -> 0.70 | 0.33 -> 0.00 | 0.10 -> 0.10 |
| T3 2d x 2d | 0.20 -> 0.67 | 0.57 -> 0.00 | 0.43 -> 0.00 |
| T4 2-step / 3dx2d | 0.10 -> 0.13 | 0.83 -> 0.00 | 0.47 -> 0.27 |
| T5 3d x 3d | 0.00 -> 0.00 | 0.97 -> 0.00 | 1.00 -> 0.90 |

Raw outputs are in `zero_shot_results/`. The remaining malformed completions are a different failure: the model now attempts the arithmetic but writes working inside the tag (`<answer>98 + 93 = 191</answer>`, `<answer>899, 455</answer>`). The strict checker scores that -5 by design, and it is what training should teach away. Zero-shot ABSTAIN is still ~0, so abstention has to be learned.

**Verified on a GPU** (Purdue Scholar, Tesla V100, non-thinking): greedy and sampled decoding (temperature 1.0, 8 samples per problem, the training setting) both give `echo_rate` 0.00 on all five tiers. Sampled results per tier, as accuracy / p-when-answering / malformed rate: T1 0.68 / 0.69 / 0.01, T2 0.68 / 0.73 / 0.07, T3 0.64 / 0.64 / 0.00, T4 0.14 / 0.18 / 0.22, T5 0.00 / 0.01 / 0.58. Greedy matches the CPU run to within 0.04 per tier.

**Open issue, ABSTAIN exploration:** the abstain rate prints as 0.00 on every tier in sampled mode (the old prompt gave 0.4-3.8%). Zero-shot, the model almost never writes `ABSTAIN`, so a training run starts with essentially no abstain samples. Groups where all 8 completions score -5 have zero std and zero advantage, so GRPO gets no signal to abstain until some samples do. Decide the intended starting abstain rate with the team before the sweep. Step 1 assumed pi = 0.5. **Tested and ruled out: prompt hints.** `--abstain-hint low|medium|high` (Scholar V100, the same 150 problems, greedy and sampled) left the abstain rate at 0.00 on every tier at every level, with echo near 0 and accuracy within noise (30 problems per tier). Prompt wording alone does not make Qwen3-0.6B abstain, even when told to abstain unless the problem is trivially easy. The few abstains under the old prompt most likely came from copying its literal `<answer>ABSTAIN</answer>` examples, not from judgment. Thinking mode (`think_t06`) has not been re-run with the new prompt.

**Thinking mode is not practical for training here.** It took ~2 h for 150 problems, and 11 of 150 completions were cut off by the 2048-token cap (unclosed `<think>` -> malformed, 9 of them in T5). That is a token budget issue, not a prompt issue.

---

## 5. Plugging Into TRL `GRPOTrainer` (Task 4 Handoff)

```python
from datasets import load_dataset
from trl import GRPOConfig, GRPOTrainer
from checker import RewardConfig
from trl_integration import make_trl_reward_func

dataset = load_dataset("json", data_files={"train": "data/train.jsonl", "eval": "data/eval.jsonl"})

reward_fn = make_trl_reward_func(
    config=RewardConfig(correct_reward=1.0, penalty=5.0, abstain_reward=0.0, malformed_reward=-5.0),
    group_size=8,
    on_step=lambda m: print(
        f"step={m['collapse']['step']} ans={m['answer_rate']:.2f} "
        f"abs={m['abstain_rate']:.2f} wrong={m['wrong_rate']:.2f} R={m['mean_reward']:+.2f}"
    ),
)

trainer = GRPOTrainer(
    model="Qwen/Qwen3-0.6B",
    reward_funcs=reward_fn,
    args=GRPOConfig(
        num_generations=8,
        scale_rewards="group",                          # sweep: "group" | "batch" | "none"
        chat_template_kwargs={"enable_thinking": False},  # Qwen3 thinks by default; see note below
        max_completion_length=64,                       # answers are a few tokens; TRL's default is 512
        temperature=1.0,
    ),
    train_dataset=dataset["train"],
)
```

Notes on those settings:
- Qwen3's chat template turns thinking on by default. With thinking on, long reasoning is cut off by `max_completion_length`, the `<think>` block never closes, and the completion scores as `malformed` (-5), so the run measures truncation instead of abstention behavior. The calibration results above were measured in non-thinking mode.
- `max_completion_length=64` matches the zero-shot calibration cap; raise it only if you also want the model to show work before the tag.
- TRL passes the extra dataset columns (`ground_truth`, `answer`, `tier`) to the reward function because `remove_unused_columns` defaults to `False`.

### Knobs Easy to Adjust After Team Sync
- **`malformed_reward`** (`RewardConfig(malformed_reward=-5.0)`): Defaults to `-penalty` so gibberish/truncation cannot be gamed as a free `0.0` abstain; tracked separately under `malformed_rate`.
- **`<think>` compatibility**: Closed `<think>...</think>` blocks are stripped automatically before `<answer>...</answer>` extraction; unclosed `<think>` (token truncation) is flagged as `malformed`.
- **Both TRL prompt formats**: Each JSONL row includes conversational `prompt` (`list[dict]`) and plain `prompt_text` (`str`), plus both `ground_truth` (`int`) and `answer` (`str`).
