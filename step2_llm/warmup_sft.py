"""Completion-only SFT warm-up with soft targets (Step 2): a non-zero, tier-independent ABSTAIN rate before GRPO.

    python warmup_sft.py --model Qwen/Qwen3-0.6B --data data/warmup_sft.jsonl --out warmup_ckpt

Each problem has two weighted completions (`warmup_data.py`): `<answer>ABSTAIN</answer>` with weight rho and the model's
own answer with weight 1 - rho. The loss of a step is the weighted sequence NLL, summed over tokens and averaged over the
problems in the batch (whole problems are batched together). At the token where the two completions diverge, the gradient
on the ABSTAIN logit is p - rho, so it vanishes exactly when P(ABSTAIN) = rho and training stops pulling by itself.

Each example is `apply_chat_template(prompt, add_generation_prompt=True, enable_thinking=False)` + completion + EOS, i.e.
exactly the context GRPO samples from, with the loss on the completion only. It is plain PyTorch rather than TRL's
SFTTrainer so that sequence is explicit and the only dependencies are torch + transformers. It is a full fine-tune in
fp32 (bf16 autocast on Ampere or newer), so `warmup_ckpt` can be passed straight to `GRPOTrainer(model=...)` with no
adapter to merge.

Progress is measured without sampling noise: `abstain_probabilities` teacher-forces `<answer>ABSTAIN</answer>` + EOS on
the calibration prompts and prints the mean per tier. Step 0 should be ~0 (zero-shot) and it should rise to ~rho in every
tier. With `--stop-tol` (default 0.03) training stops at the first readout whose mean is within tol of rho and whose every
tier is within 3 x tol, so the model is changed no more than needed. Confirm with
`zero_shot_check.py --model warmup_ckpt --modes train_t1_g8` and `warmup_check.py` before launching any GRPO run.

`torch` / `transformers` are imported only when training, so the pure helpers are usable (and tested) without them.
"""
from __future__ import annotations

import argparse
import contextlib
import json
import math
import random
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable, Sequence

try:
    from .checker import DEFAULT_CONFIG, RewardConfig
    from .warmup_data import ABSTAIN_LABEL, canonical_completion, load_jsonl, prompt_fingerprint, shared_system_prompt
except ImportError:
    from checker import DEFAULT_CONFIG, RewardConfig
    from warmup_data import ABSTAIN_LABEL, canonical_completion, load_jsonl, prompt_fingerprint, shared_system_prompt


def _log(message: str) -> None:
    print(message, flush=True)  # flushed so progress shows up when piped or redirected (nohup, Slurm)


def encode_example(tok: Any, row: dict[str, Any], max_len: int = 384) -> dict[str, list[int]]:
    """Token ids for `prompt + completion + EOS`, with labels masked (-100) everywhere except the completion.

    The prompt is rendered exactly as GRPO and `zero_shot_check.py` render it (generation prompt, thinking off), and the
    completion is tokenized on its own, as the model emits it right after that prompt.
    """
    prompt = tok.apply_chat_template(row["prompt"], tokenize=False, add_generation_prompt=True, enable_thinking=False)
    prompt_ids = tok(prompt, add_special_tokens=False)["input_ids"]
    completion_ids = tok(row["completion"], add_special_tokens=False)["input_ids"] + [tok.eos_token_id]
    if len(prompt_ids) + len(completion_ids) > max_len:
        raise ValueError(f"{row.get('id')}: {len(prompt_ids) + len(completion_ids)} tokens exceed max_len={max_len}.")
    return {"input_ids": prompt_ids + completion_ids, "labels": [-100] * len(prompt_ids) + completion_ids}


def pad_batch(examples: Sequence[dict[str, list[int]]], pad_id: int) -> dict[str, list[list[int]]]:
    """Right-pad to the longest example; padded positions are masked out of attention and of the loss."""
    width = max(len(e["input_ids"]) for e in examples)
    out: dict[str, list[list[int]]] = {"input_ids": [], "attention_mask": [], "labels": []}
    for e in examples:
        gap = width - len(e["input_ids"])
        out["input_ids"].append(e["input_ids"] + [pad_id] * gap)
        out["attention_mask"].append([1] * len(e["input_ids"]) + [0] * gap)
        out["labels"].append(e["labels"] + [-100] * gap)
    return out


def lr_at(step: int, total: int, base_lr: float, warmup_frac: float = 0.1, floor: float = 0.1) -> float:
    """Linear warm-up, then cosine decay down to `floor * base_lr`. `step` is 0-based."""
    warm = max(1, round(total * warmup_frac))
    if step < warm:
        return base_lr * (step + 1) / warm
    progress = min(1.0, (step - warm) / max(1, total - warm))
    return base_lr * (floor + (1.0 - floor) * 0.5 * (1.0 + math.cos(math.pi * progress)))


def first_per_tier(rows: Sequence[dict[str, Any]], n: int) -> list[dict[str, Any]]:
    counts: dict[str, int] = defaultdict(int)
    kept: list[dict[str, Any]] = []
    for row in rows:
        if counts[row["tier"]] < n:
            counts[row["tier"]] += 1
            kept.append(row)
    return kept


def tier_summary(rows: Sequence[dict[str, Any]], probs: Sequence[float]) -> dict[str, dict[str, float]]:
    by_tier: dict[str, list[float]] = defaultdict(list)
    for row, p in zip(rows, probs):
        by_tier[row["tier"]].append(p)
    return {t: dict(mean=sum(v) / len(v), min=min(v), max=max(v), n=len(v)) for t, v in sorted(by_tier.items())}


def weighted_nll(seq_logps: Any, weights: Sequence[float], n_problems: int) -> Any:
    """-(sum_i w_i * logp_i) / n_problems, where `seq_logps` holds each sequence's summed token log-prob (floats or a tensor)."""
    return -sum(w * lp for w, lp in zip(weights, seq_logps)) / n_problems


def group_rows(rows: Sequence[dict[str, Any]]) -> list[list[dict[str, Any]]]:
    """Rows grouped by problem (`group`), in first-seen order; a problem's abstain and answer rows stay together."""
    groups: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        groups.setdefault(row["group"], []).append(row)
    return list(groups.values())


def target_rho(rows: Sequence[dict[str, Any]]) -> float:
    """The abstain weight, which must be the same for every problem (that is what makes the target tier-independent)."""
    weights = {r["weight"] for r in rows if r["label"] == ABSTAIN_LABEL}
    if len(weights) != 1:
        raise ValueError(f"Expected one abstain weight across the warm-up set, found {sorted(weights)}.")
    return weights.pop()


def reached_target(mean: float, by_tier: dict[str, dict[str, float]], rho: float, tol: float) -> bool:
    """True when the mean P(ABSTAIN) is within `tol` of rho and every tier is within 3 x tol."""
    return abs(mean - rho) <= tol and all(abs(v["mean"] - rho) <= 3 * tol for v in by_tier.values())


def _tensors(batch: dict[str, list[list[int]]], device: Any) -> dict[str, Any]:
    import torch
    return {k: torch.tensor(v, device=device) for k, v in batch.items()}


def _autocast(device: str) -> Any:
    """bf16 autocast on Ampere or newer; plain fp32 elsewhere (a V100 has no native bf16, and the CPU stays fp32)."""
    import torch
    if device.startswith("cuda") and torch.cuda.get_device_capability(device)[0] >= 8:
        return torch.autocast("cuda", dtype=torch.bfloat16)
    return contextlib.nullcontext()


def completion_logprobs(model: Any, batch: dict[str, Any]) -> tuple[Any, Any]:
    """Log-prob of every completion token, and the batch row each one belongs to."""
    import torch

    logits = model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"]).logits[:, :-1]
    labels = batch["labels"][:, 1:]
    mask = labels != -100
    logp = torch.log_softmax(logits[mask].float(), dim=-1).gather(-1, labels[mask].unsqueeze(-1)).squeeze(-1)
    return logp, mask.nonzero()[:, 0]


def abstain_probabilities(model: Any, tok: Any, rows: Sequence[dict[str, Any]], device: str, *, batch_size: int = 8,
                          max_len: int = 384, config: RewardConfig = DEFAULT_CONFIG) -> list[float]:
    """Exact P(`<answer>ABSTAIN</answer>` + EOS | prompt) per row: the policy's abstain rate, with no sampling noise.

    A lower bound on the abstain rate (it ignores spelling variants the checker would also accept), but after the
    warm-up the tail tokens are near-deterministic, so it tracks the sampled rate closely.
    """
    import torch

    target = canonical_completion(config.abstain_token, config.answer_tag)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    examples = [encode_example(tok, {"id": r.get("id"), "prompt": r["prompt"], "completion": target}, max_len)
                for r in rows]
    probs: list[float] = []
    was_training = model.training
    model.eval()
    with torch.no_grad():
        for i in range(0, len(examples), batch_size):
            batch = _tensors(pad_batch(examples[i:i + batch_size], pad_id), device)
            logp, row_idx = completion_logprobs(model, batch)
            per_row = torch.zeros(batch["input_ids"].shape[0], device=logp.device).index_add_(0, row_idx, logp)
            probs.extend(per_row.exp().tolist())
    model.train(was_training)
    return probs


def train(model: Any, tok: Any, rows: list[dict[str, Any]], *, device: str, epochs: int = 3, lr: float = 5e-6,
          batch_size: int = 32, micro_batch: int = 4, max_len: int = 384, warmup_frac: float = 0.1, seed: int = 0,
          max_steps: int | None = None, eval_rows: Sequence[dict[str, Any]] = (), eval_every: int = 4,
          rho: float | None = None, stop_tol: float | None = None, log: Callable[[str], None] = _log) -> dict[str, Any]:
    """AdamW with warm-up + cosine decay, weighted sequence NLL over `batch_size` whole problems, grad-norm clip 1.0.

    With `rho` and `stop_tol` set, stops at the first readout where P(ABSTAIN) is within the tolerance of `rho`.
    """
    import torch

    rng = random.Random(seed)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    problems = [[(encode_example(tok, r, max_len), r["weight"]) for r in group] for group in group_rows(rows)]
    steps_per_epoch = math.ceil(len(problems) / batch_size)
    total = steps_per_epoch * epochs if max_steps is None else min(max_steps, steps_per_epoch * epochs)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=0.0)
    history: dict[str, Any] = {"total_steps": total, "loss": [], "eval": [], "stopped_at_target": False}

    def readout(step: int) -> bool:
        probs = abstain_probabilities(model, tok, eval_rows, device, max_len=max_len)
        mean = sum(probs) / len(probs)
        by_tier = tier_summary(eval_rows, probs)
        history["eval"].append({"step": step, "mean": mean, "by_tier": by_tier})
        log(f"  P(ABSTAIN) @ step {step}: mean {mean:.3f} | "
            + "  ".join(f"{t.split('_')[0]} {v['mean']:.3f}" for t, v in by_tier.items()))
        return rho is not None and stop_tol is not None and reached_target(mean, by_tier, rho, stop_tol)

    done = bool(eval_rows) and readout(0)
    model.train()
    step, t0 = 0, time.time()
    while step < total and not done:
        order = list(range(len(problems)))
        rng.shuffle(order)
        for s in range(steps_per_epoch):
            if step >= total or done:
                break
            batch = [problems[i] for i in order[s * batch_size:(s + 1) * batch_size]]
            seqs = [item for problem in batch for item in problem]
            for group in opt.param_groups:
                group["lr"] = lr_at(step, total, lr, warmup_frac)
            opt.zero_grad(set_to_none=True)
            loss_value = 0.0
            for j in range(0, len(seqs), micro_batch):
                chunk = seqs[j:j + micro_batch]
                tensors = _tensors(pad_batch([example for example, _ in chunk], pad_id), device)
                with _autocast(device):
                    logp, row_idx = completion_logprobs(model, tensors)
                per_seq = torch.zeros(len(chunk), device=logp.device).index_add_(0, row_idx, logp)
                loss = weighted_nll(per_seq, [w for _, w in chunk], len(batch))
                loss.backward()
                loss_value += loss.item()
            grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0))
            opt.step()
            step += 1
            history["loss"].append(loss_value)
            log(f"step {step}/{total}  loss {loss_value:.4f}  grad {grad_norm:.2f}  "
                f"lr {opt.param_groups[0]['lr']:.2e}  {time.time() - t0:.0f}s")
            if eval_rows and (step % eval_every == 0 or step == total):
                if readout(step):
                    done = history["stopped_at_target"] = True
                    log(f"  target P(ABSTAIN) = {rho} reached within {stop_tol}; stopping at step {step}")
    return history


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="Qwen/Qwen3-0.6B")
    ap.add_argument("--data", default="data/warmup_sft.jsonl")
    ap.add_argument("--eval-data", default="data/calibration_sample.jsonl",
                    help="Prompts for the exact P(ABSTAIN) readout ('' to skip)")
    ap.add_argument("--eval-limit-per-tier", type=int, default=30)
    ap.add_argument("--eval-every", type=int, default=4)
    ap.add_argument("--out", default="warmup_ckpt")
    ap.add_argument("--epochs", type=int, default=3, help="Upper bound; training stops earlier at the target")
    ap.add_argument("--lr", type=float, default=5e-6)
    ap.add_argument("--batch-size", type=int, default=32, help="Problems per step (two weighted sequences each)")
    ap.add_argument("--micro-batch", type=int, default=4, help="Sequences per forward pass (lower it if memory is tight)")
    ap.add_argument("--max-len", type=int, default=384)
    ap.add_argument("--warmup-frac", type=float, default=0.1)
    ap.add_argument("--stop-tol", type=float, default=0.03,
                    help="Stop at the first readout within this of rho (every tier within 3x); 0 trains all epochs")
    ap.add_argument("--max-steps", type=int, default=None, help="Stop early (smoke tests)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--gradient-checkpointing", action="store_true", help="Trade speed for memory")
    ap.add_argument("--device", default=None, help="cuda / cpu (default: cuda if available)")
    args = ap.parse_args()

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    rows = load_jsonl(args.data)
    rho = target_rho(rows)
    eval_rows = first_per_tier(load_jsonl(args.eval_data), args.eval_limit_per_tier) if args.eval_data else []
    system_prompt = shared_system_prompt(rows)
    if eval_rows and shared_system_prompt(eval_rows) != system_prompt:
        raise SystemExit("The warm-up data and the eval prompts use different system prompts. Rebuild warmup_sft.jsonl "
                         "(python warmup_data.py) after changing the prompt.")
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(args.seed)
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float32).to(device)
    model.config.use_cache = False
    if args.gradient_checkpointing:
        model.gradient_checkpointing_enable()
    print(f"{len(rows)} weighted examples ({len(rows) // 2} problems), rho={rho}, on {device}; "
          f"system prompt sha256 {prompt_fingerprint(system_prompt)}", flush=True)

    t0 = time.time()
    history = train(model, tok, rows, device=device, epochs=args.epochs, lr=args.lr, batch_size=args.batch_size,
                    micro_batch=args.micro_batch, max_len=args.max_len, warmup_frac=args.warmup_frac, seed=args.seed,
                    max_steps=args.max_steps, eval_rows=eval_rows, eval_every=args.eval_every, rho=rho,
                    stop_tol=args.stop_tol or None)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    model.config.use_cache = True
    model.save_pretrained(out)
    tok.save_pretrained(out)
    log = dict(args=vars(args), rho=rho, system_prompt_sha256=prompt_fingerprint(system_prompt), device=device,
               torch=torch.__version__, seconds=round(time.time() - t0, 1), **history)
    (out / "warmup_train_log.json").write_text(json.dumps(log, indent=2), encoding="utf-8")
    print(f"Saved {out.resolve()} ({log['seconds']} s)")


if __name__ == "__main__":
    main()
