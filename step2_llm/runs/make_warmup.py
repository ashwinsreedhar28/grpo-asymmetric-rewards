"""Build the warm-up fine-tune data (GPU, a few minutes).

    python make_warmup.py --model Qwen/Qwen3-0.6B

Qwen3-0.6B almost never writes ABSTAIN, so GRPO would never see an abstain to reward. The warm-up teaches it to
abstain about half the time, like Step 1's starting point (pi = 0.5), without teaching it arithmetic:

1. Greedy-decode the base model on runs/data/warmup_prompts.jsonl (thinking off, 64 tokens, same prompt as GRPO).
2. Keep only well-formed integer answers, right or wrong (the checker's CORRECT or WRONG).
3. Within each tier, pick a random half of those problems and make the target <answer>ABSTAIN</answer>.
   The other half keeps the model's own answer.

So the abstain label is random within a tier (it does not depend on difficulty or on whether the model was right),
every tier is 50/50, and the answer half keeps the model's own accuracy.
"""
from __future__ import annotations

import argparse
import random
from collections import Counter, defaultdict

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from common import RUNS_DIR, chat_prompt, read_jsonl, write_jsonl

from checker import Outcome, evaluate_completion

ABSTAIN = "<answer>ABSTAIN</answer>"


def build_sft(rows: list[dict], prompts: list[str], outs: list[str], abstain_frac: float, seed: int) -> list[dict]:
    """Per tier: keep well-formed integer answers, then relabel a random `abstain_frac` of them as ABSTAIN."""
    by_tier: dict[str, list[tuple[dict, str, str]]] = defaultdict(list)
    stats: dict[str, Counter] = defaultdict(Counter)
    for r, p, o in zip(rows, prompts, outs):
        res = evaluate_completion(o, r["ground_truth"])
        stats[r["tier"]][res.outcome.value] += 1
        if res.outcome in (Outcome.CORRECT, Outcome.WRONG):
            by_tier[r["tier"]].append((r, p, o.strip()))

    rng = random.Random(seed)
    sft = []
    print("\ntier             base greedy: correct/wrong/malformed/abstain -> kept  abstain-targets")
    for tier in sorted(stats):
        items = by_tier[tier]
        rng.shuffle(items)
        n_abs = round(len(items) * abstain_frac)
        for j, (r, p, o) in enumerate(items):
            target = ABSTAIN if j < n_abs else o
            sft.append(dict(id=r["id"], tier=tier, kind="abstain" if j < n_abs else "answer",
                            prompt_text=p, completion=target, ground_truth=r["ground_truth"]))
        s = stats[tier]
        print(f"{tier:16s} {s['correct']:4d}/{s['wrong']:4d}/{s['malformed']:4d}/{s['abstain']:4d}"
              f"            -> {len(items):4d}  {n_abs:4d}")
    rng.shuffle(sft)
    return sft


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="Qwen/Qwen3-0.6B")
    ap.add_argument("--prompts", default=str(RUNS_DIR / "data/warmup_prompts.jsonl"))
    ap.add_argument("--out", default=str(RUNS_DIR / "data/warmup_sft.jsonl"))
    ap.add_argument("--abstain-frac", type=float, default=0.5)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--dtype", default="float32", help="float32 is safe on a V100; bfloat16 is faster on A100/H100")
    args = ap.parse_args()

    rows = read_jsonl(args.prompts)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(args.model, padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=getattr(torch, args.dtype)).to(device).eval()

    prompts = [chat_prompt(tok, r["prompt"]) for r in rows]
    outs: list[str] = []
    for i in range(0, len(prompts), args.batch):
        enc = tok(prompts[i:i + args.batch], return_tensors="pt", padding=True).to(device)
        with torch.no_grad():
            gen = model.generate(**enc, max_new_tokens=64, do_sample=False, temperature=None, top_p=None,
                                 top_k=None, pad_token_id=tok.pad_token_id)
        outs += tok.batch_decode(gen[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
        print(f"generated {len(outs)}/{len(prompts)}", flush=True)

    sft = build_sft(rows, prompts, outs, args.abstain_frac, args.seed)
    write_jsonl(args.out, sft)
    print(f"\nwrote {len(sft)} rows to {args.out}")


if __name__ == "__main__":
    main()
