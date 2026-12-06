"""Zero-shot calibration of a chat model on the Step 2 calibration sample, scored with the real `checker.py`.

    python zero_shot_check.py --data data/calibration_sample.jsonl --out zero_shot_results

Modes (all use the sample's own chat prompt):
  nothink_greedy   enable_thinking=False, greedy, 1 completion per problem
  train_t1_g8      enable_thinking=False, T=1.0, top_p=1.0, top_k=0, 64 tokens, 8 completions per problem (= G).
                   This is exactly what TRL's GRPOTrainer samples with by default (its `top_k` default is 0 = off).
  nothink_t1_g8    as train_t1_g8 but `top_k` is not passed, so the model's own generation_config default applies
                   (top_k=20 for Qwen3). The first calibration used this one; it is kept for reproducibility only.
  think_t06        enable_thinking=True, temperature 0.6 / top_p 0.95 / top_k 20, 1 completion

Besides the per-tier rates it reports prompt-echo diagnostics: completions whose `<answer>` payload is a literal that
used to appear in the prompt (`42`, `-17`, `INTEGER`) or a reward value (`1`, `+1`, `-5`) instead of an answer. A healthy
prompt keeps these near 0; they inflate `wrong`/`malformed` and make per-tier accuracy a measure of the prompt.

`torch` / `transformers` are imported only when generating, so `summarize()` is usable (and tested) without them.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

try:
    from .checker import DEFAULT_CONFIG, Outcome, RewardConfig, evaluate_completion
except ImportError:
    from checker import DEFAULT_CONFIG, Outcome, RewardConfig, evaluate_completion

ECHO_LITERALS = frozenset({"42", "-17", "INTEGER", "1", "+1", "-5", "ANSWER"})
_ECHO_UPPER = frozenset(x.upper() for x in ECHO_LITERALS)
_THINK_CLOSED = re.compile(r"<think>.*?</think>", re.S | re.I)
_ANSWER = re.compile(r"<answer>(.*?)</answer>", re.S | re.I)

MODES: dict[str, dict[str, Any]] = {
    "nothink_greedy": dict(thinking=False, n=1, sample=False, max_new_tokens=64),
    "train_t1_g8": dict(thinking=False, n=8, sample=True, temperature=1.0, top_p=1.0, top_k=0, max_new_tokens=64),
    "nothink_t1_g8": dict(thinking=False, n=8, sample=True, temperature=1.0, top_p=1.0, max_new_tokens=64),
    "think_t06": dict(thinking=True, n=1, sample=True, temperature=0.6, top_p=0.95, top_k=20, max_new_tokens=2048),
}
DTYPES = ("auto", "bf16", "fp32")


def answer_payload(completion: str) -> str | None:
    """The stripped content of the single `<answer>` block (after removing closed `<think>` blocks), else None."""
    tags = _ANSWER.findall(_THINK_CLOSED.sub("", completion))
    return tags[0].strip() if len(tags) == 1 else None


def is_echo(completion: str, ground_truth: int) -> bool:
    """True if the payload is a prompt/reward literal rather than the answer (a payload equal to the truth is never an echo)."""
    payload = answer_payload(completion)
    if payload is None or payload.upper() not in _ECHO_UPPER:
        return False
    try:
        return int(payload) != ground_truth
    except ValueError:
        return True


def summarize(rows: list[dict[str, Any]], completions: list[list[str]],
              config: RewardConfig = DEFAULT_CONFIG) -> dict[str, dict[str, Any]]:
    """Per-tier rates for `completions[i]` (a list of samples for `rows[i]`)."""
    acc: dict[str, dict[str, float]] = defaultdict(lambda: defaultdict(float))
    for row, samples in zip(rows, completions):
        t = acc[row["tier"]]
        t["problems"] += 1
        for text in samples:
            res = evaluate_completion(text, row["ground_truth"], config)
            t["completions"] += 1
            t[res.outcome.value] += 1
            t["reward_sum"] += res.reward
            t["echo"] += is_echo(text, row["ground_truth"])
    tiers: dict[str, dict[str, Any]] = {}
    for name in sorted(acc):
        t, n = acc[name], acc[name]["completions"]
        answered = t["correct"] + t["wrong"]
        non_echo = n - t["echo"]
        tiers[name] = dict(
            problems=int(t["problems"]), completions=int(n),
            accuracy=t["correct"] / n,
            p_when_answering=(t["correct"] / answered) if answered else None,
            answer_rate=answered / n, abstain_rate=t["abstain"] / n, wrong_rate=t["wrong"] / n,
            malformed_rate=t["malformed"] / n, mean_reward=t["reward_sum"] / n,
            echo_rate=t["echo"] / n,
            accuracy_excluding_echoes=(t["correct"] / non_echo) if non_echo else None,
        )
    return tiers


def run_mode(model: Any, tok: Any, rows: list[dict[str, Any]], mode: str, batch: int, seed: int) -> list[list[str]]:
    import torch
    cfg = MODES[mode]
    torch.manual_seed(seed)
    prompts = [tok.apply_chat_template(r["prompt"], tokenize=False, add_generation_prompt=True,
                                       enable_thinking=cfg["thinking"]) for r in rows]
    outs: list[list[str]] = []
    for i in range(0, len(prompts), batch):
        enc = tok(prompts[i:i + batch], return_tensors="pt", padding=True).to(model.device)
        kw: dict[str, Any] = dict(max_new_tokens=cfg["max_new_tokens"], num_return_sequences=cfg["n"],
                                  pad_token_id=tok.pad_token_id)
        if cfg["sample"]:
            kw.update(do_sample=True, temperature=cfg["temperature"], top_p=cfg["top_p"])
            if "top_k" in cfg:
                kw["top_k"] = cfg["top_k"]
        else:
            kw.update(do_sample=False, temperature=None, top_p=None, top_k=None)
        with torch.no_grad():
            gen = model.generate(**enc, **kw)
        texts = tok.batch_decode(gen[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
        outs.extend(texts[j * cfg["n"]:(j + 1) * cfg["n"]] for j in range(len(texts) // cfg["n"]))
    return outs


def _select_rows(rows: list[dict[str, Any]], limit_per_tier: int | None, tiers: str | None) -> list[dict[str, Any]]:
    wanted = set(tiers.split(",")) if tiers else None
    kept: list[dict[str, Any]] = []
    counts: dict[str, int] = defaultdict(int)
    for r in rows:
        short = r["tier"].split("_")[0]
        if wanted and r["tier"] not in wanted and short not in wanted:
            continue
        if limit_per_tier is not None and counts[r["tier"]] >= limit_per_tier:
            continue
        counts[r["tier"]] += 1
        kept.append(r)
    return kept


def load_policy(model_name: str, device: str, dtype: str = "auto") -> tuple[Any, Any]:
    """`(model, tokenizer)` for generation. `fp32` matches the float32 policy TRL trains on a V100; `auto` is bf16 on CUDA."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if dtype not in DTYPES:
        raise ValueError(f"dtype must be one of {DTYPES} (got {dtype!r}).")
    torch_dtype = {"bf16": torch.bfloat16, "fp32": torch.float32}.get(
        dtype, torch.bfloat16 if device == "cuda" else torch.float32)
    tok = AutoTokenizer.from_pretrained(model_name, padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(model_name, dtype=torch_dtype).to(device).eval()
    return model, tok


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data/calibration_sample.jsonl")
    ap.add_argument("--out", default="zero_shot_results")
    ap.add_argument("--model", default="Qwen/Qwen3-0.6B", help="Hub id or a local checkpoint folder")
    ap.add_argument("--modes", default="nothink_greedy,train_t1_g8")
    ap.add_argument("--batch", type=int, default=30)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--limit-per-tier", type=int, default=None, help="Use only the first N problems of each tier")
    ap.add_argument("--tiers", default=None, help="Comma-separated tier names or t0..t5 shorthands")
    ap.add_argument("--max-new-tokens", type=int, default=None, help="Override the mode's generation cap")
    ap.add_argument("--device", default=None, help="cuda / cpu (default: cuda if available)")
    ap.add_argument("--dtype", choices=DTYPES, default="auto",
                    help="auto = bf16 on CUDA, fp32 on CPU (the original calibration); fp32 matches TRL training on a V100")
    args = ap.parse_args()

    import torch

    rows = _select_rows([json.loads(l) for l in open(args.data, encoding="utf-8") if l.strip()],
                        args.limit_per_tier, args.tiers)
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    model, tok = load_policy(args.model, device, args.dtype)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    summary: dict[str, Any] = dict(model=args.model, data=str(args.data), n_problems=len(rows), device=device,
                                   dtype=args.dtype, seed=args.seed, torch=torch.__version__,
                                   model_generation_top_k=model.generation_config.top_k, modes={})
    csv_rows: list[dict[str, Any]] = []
    for mode in args.modes.split(","):
        if args.max_new_tokens:
            MODES[mode] = {**MODES[mode], "max_new_tokens": args.max_new_tokens}
        t0 = time.time()
        batch = args.batch if MODES[mode]["n"] == 1 else max(1, args.batch // 4)
        comps = run_mode(model, tok, rows, mode, batch, args.seed)
        tiers = summarize(rows, comps)
        secs = time.time() - t0
        summary["modes"][mode] = dict(settings=MODES[mode], seconds=round(secs, 1), tiers=tiers)
        with open(out / f"completions_{mode}.jsonl", "w", encoding="utf-8") as f:
            for r, cs in zip(rows, comps):
                f.write(json.dumps(dict(id=r["id"], tier=r["tier"], expression=r["expression"],
                                        ground_truth=r["ground_truth"], completions=cs)) + "\n")
        print(f"{mode}: {secs:.1f} s", flush=True)
        for name, t in tiers.items():
            csv_rows.append(dict(mode=mode, tier=name, **t))
            pw = "  -  " if t["p_when_answering"] is None else f"{t['p_when_answering']:.2f}"
            print(f"  {name:16s} acc {t['accuracy']:.2f}  p|ans {pw}  answer {t['answer_rate']:.2f}  "
                  f"abstain {t['abstain_rate']:.2f}  malformed {t['malformed_rate']:.2f}  "
                  f"echo {t['echo_rate']:.2f}  reward {t['mean_reward']:+.2f}", flush=True)
    (out / "zero_shot_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    with open(out / "zero_shot_summary.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(csv_rows[0]))
        w.writeheader()
        w.writerows(csv_rows)


if __name__ == "__main__":
    main()
