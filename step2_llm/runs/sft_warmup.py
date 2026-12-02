"""Warm-up fine-tune so the model abstains about half the time (GPU, a few minutes).

    python sft_warmup.py --model Qwen/Qwen3-0.6B --out checkpoints/warmup

Plain supervised fine-tuning on runs/data/warmup_sft.jsonl (from make_warmup.py). Loss is on the completion only
(the <answer>...</answer> text plus the end-of-turn token); the prompt is the exact string GRPO will generate from.
Afterwards, check the abstain rate on eval with eval_checkpoints.sh: aim for roughly 0.4 to 0.6 on every tier.
Too low -> add an epoch. Too high -> lower --lr or use --epochs 1.
"""
from __future__ import annotations

import argparse
import math
import random

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from common import RUNS_DIR, read_jsonl


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="Qwen/Qwen3-0.6B")
    ap.add_argument("--data", default=str(RUNS_DIR / "data/warmup_sft.jsonl"))
    ap.add_argument("--out", default="checkpoints/warmup")
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--dtype", default="float32", help="training dtype; float32 is safe on a V100")
    args = ap.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=getattr(torch, args.dtype)).to(device)
    model.train()
    eot = tok.eos_token  # "<|im_end|>" for Qwen3 chat models

    rows = read_jsonl(args.data)
    examples = []
    for r in rows:
        p_ids = tok(r["prompt_text"], add_special_tokens=False)["input_ids"]
        c_ids = tok(r["completion"] + eot, add_special_tokens=False)["input_ids"]
        examples.append((p_ids + c_ids, [-100] * len(p_ids) + c_ids))

    steps = args.epochs * math.ceil(len(examples) / args.batch)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 10) * max(0.0, 1 - s / steps))
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id

    step = 0
    for ep in range(args.epochs):
        random.shuffle(examples)
        for i in range(0, len(examples), args.batch):
            chunk = examples[i:i + args.batch]
            L = max(len(x) for x, _ in chunk)
            ids = torch.full((len(chunk), L), pad)
            lab = torch.full((len(chunk), L), -100)
            att = torch.zeros((len(chunk), L), dtype=torch.long)
            for j, (x, y) in enumerate(chunk):  # right-pad
                ids[j, :len(x)], lab[j, :len(y)], att[j, :len(x)] = torch.tensor(x), torch.tensor(y), 1
            loss = model(input_ids=ids.to(device), attention_mask=att.to(device), labels=lab.to(device)).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
            step += 1
            if step % 10 == 0 or step == steps:
                print(f"epoch {ep + 1} step {step}/{steps} loss {loss.item():.4f}", flush=True)

    model.save_pretrained(args.out)
    tok.save_pretrained(args.out)
    print(f"saved to {args.out}")


if __name__ == "__main__":
    main()
