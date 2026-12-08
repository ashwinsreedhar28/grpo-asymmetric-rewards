"""Pre-flight for the TRL training path. Run it on a GPU node (sbatch scholar/trl_check.sub) before any sweep.

    python check_trl_setup.py --model warmup_ckpt --data-dir data --out trl_check_run

The unit tests cover everything that does not need torch / transformers / trl. This script covers what does: that the
installed TRL accepts our `GRPOConfig` for every arm, keeps `scale_rewards`, samples with the intended settings, calls
our reward function with the dataset columns, and writes the logs the analysis reads. It then runs 3 real steps on a few
prompts per tier and projects the wall time of a full run.

Each line is PASS, FAIL (blocks the sweep), WARN (read it) or SKIP. Exit status is 1 if anything FAILed.
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
import traceback
from pathlib import Path
from typing import Any, Sequence

try:
    from .train_grpo import build_parser, config_kwargs, run, split_supported
    from .trl_integration import ARMS, arm_settings
    from .warmup_data import load_jsonl
except ImportError:
    from train_grpo import build_parser, config_kwargs, run, split_supported
    from trl_integration import ARMS, arm_settings
    from warmup_data import load_jsonl

THINKING_OFF_TAIL = "<think>\n\n</think>\n\n"
JOB_LIMIT_MIN = 210  # run_arm.sub asks for 03:30:00


def _norm_scale(value: Any) -> Any:
    return {True: "group", False: "none"}.get(value, value)


def project_minutes(step_seconds: Sequence[float], planned_steps: int) -> float | None:
    """Projected training minutes from the per-step wall times (median, so the slow first step does not dominate)."""
    return statistics.median(step_seconds) * planned_steps / 60 if step_seconds else None


def step_seconds_from_log(path: Path) -> list[float]:
    """Seconds between consecutive per-step records of TRL's log (the records that carry a `reward`)."""
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    stamps = [r["wall_time"] for r in rows if "reward" in r and "wall_time" in r]
    return [b - a for a, b in zip(stamps, stamps[1:])]


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="warmup_ckpt")
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--out", default="trl_check_run")
    ap.add_argument("--steps", type=int, default=3, help="Real GRPO steps to run")
    ap.add_argument("--plan-steps", type=int, default=300, help="Run length to project the wall time for")
    ap.add_argument("--micro-batch", type=int, default=4)
    cli = ap.parse_args(argv)

    checks: list[tuple[str, str, str]] = []

    def check(name: str, ok: bool, detail: str = "", required: bool = True) -> bool:
        checks.append(("PASS" if ok else ("FAIL" if required else "WARN"), name, detail))
        print(f"{checks[-1][0]:5s} {name}  {detail}", flush=True)
        return ok

    def skip(name: str, detail: str) -> None:
        checks.append(("SKIP", name, detail))
        print(f"SKIP  {name}  {detail}", flush=True)

    def finish() -> int:
        failed = [c for c in checks if c[0] == "FAIL"]
        print(f"\n{len(checks) - len(failed)}/{len(checks)} checks passed" + (f"; FAILED: {[c[1] for c in failed]}" if failed else ""))
        return 1 if failed else 0

    try:
        import torch
        import transformers
        import trl
        from trl import GRPOConfig
        import dataclasses
    except Exception as exc:  # noqa: BLE001
        check("import torch / transformers / trl", False, f"{type(exc).__name__}: {exc}")
        return finish()
    check("libraries import", True, f"torch {torch.__version__}, transformers {transformers.__version__}, trl {trl.__version__}")

    cuda = torch.cuda.is_available()
    if check("a CUDA device is visible", cuda, "run this through sbatch on a gpu node" if not cuda else ""):
        major, minor = torch.cuda.get_device_capability()
        arch = f"sm_{major}{minor}"
        props = torch.cuda.get_device_properties(0)
        check("torch build has kernels for this GPU", arch in torch.cuda.get_arch_list(),
              f"{props.name} is {arch}; build supports {torch.cuda.get_arch_list()}")
        try:
            check("a CUDA matmul runs", float((torch.ones(2, 2, device="cuda") @ torch.ones(2, 2, device="cuda")).sum()) == 8.0)
        except Exception as exc:  # noqa: BLE001
            check("a CUDA matmul runs", False, f"{type(exc).__name__}: {exc}")
        print(f"      GPU: {props.name}, {props.total_memory / 2**30:.0f} GB, bf16 {'on' if major >= 8 else 'off (fp32 training)'}",
              flush=True)

    base = ["--model", cli.model, "--train-data", f"{cli.data_dir}/train.jsonl", "--eval-data", f"{cli.data_dir}/eval.jsonl",
            "--micro-batch", str(cli.micro_batch)]
    fields = {f.name for f in dataclasses.fields(GRPOConfig)}
    for arm in ARMS:
        args = build_parser().parse_args(["--arm", arm, "--out", f"{cli.out}/cfg_{arm}", *base])
        try:
            kept, dropped = split_supported(config_kwargs(args, bf16=False), fields)
            cfg = GRPOConfig(**kept)
        except Exception as exc:  # noqa: BLE001
            hint = "  -> this TRL may need the per-device batch to be a multiple of G: rerun with MICRO_BATCH=8" \
                if "divisible" in str(exc) else ""
            check(f"GRPOConfig builds for arm '{arm}'", False, f"{type(exc).__name__}: {exc}{hint}")
            continue
        want = arm_settings(arm, penalty=args.penalty, group_size=args.num_generations)["scale_rewards"]
        problems = []
        if _norm_scale(cfg.scale_rewards) != want:
            problems.append(f"scale_rewards={cfg.scale_rewards!r}, wanted {want!r}")
        if cfg.top_k not in (0, None):
            problems.append(f"top_k={cfg.top_k!r}")
        if dict(cfg.chat_template_kwargs or {}) != {"enable_thinking": False}:
            problems.append(f"chat_template_kwargs={cfg.chat_template_kwargs!r}")
        gen_batch = getattr(cfg, "generation_batch_size", None)
        if gen_batch is not None and gen_batch != args.prompts_per_step * args.num_generations:
            problems.append(f"generation_batch_size={gen_batch} (one reward call per step needs "
                            f"{args.prompts_per_step * args.num_generations})")
        check(f"GRPOConfig for arm '{arm}' keeps the intended settings", not problems,
              "; ".join(problems) or (f"dropped optional fields: {dropped}" if dropped else ""))

    rows = load_jsonl(f"{cli.data_dir}/train.jsonl")
    try:
        tok = transformers.AutoTokenizer.from_pretrained(cli.model)
        rendered = tok.apply_chat_template(rows[0]["prompt"], tokenize=False, add_generation_prompt=True,
                                           enable_thinking=False)
        check("chat template with enable_thinking=False ends in an empty think block", rendered.endswith(THINKING_OFF_TAIL),
              repr(rendered[-40:]))
    except Exception as exc:  # noqa: BLE001
        check("chat template renders", False, f"{type(exc).__name__}: {exc}")

    out = Path(cli.out)
    run_args = build_parser().parse_args(["--arm", "group", "--out", str(out), "--steps", str(cli.steps), *base,
                                          "--train-limit-per-tier", "8", "--eval-limit-per-tier", "2"])
    try:
        result = run(run_args)
    except SystemExit as exc:
        check("a real GRPO run completes", False, str(exc))
        return finish()
    except Exception as exc:  # noqa: BLE001
        check("a real GRPO run completes", False, f"{type(exc).__name__}: {exc}")
        print(traceback.format_exc()[-2500:], flush=True)
        return finish()
    check("a real GRPO run completes", True, f"{result['status']['steps_done']} steps")

    trainer = result["trainer"]
    gk = getattr(trainer, "generation_kwargs", None)
    if gk is None:
        skip("the trainer samples with T=1.0, top_p=1.0, top_k=0, 64 new tokens", "this TRL has no `generation_kwargs`")
    else:
        got = {k: gk.get(k) for k in ("temperature", "top_p", "top_k", "max_new_tokens", "do_sample")}
        ok = (got["temperature"] == 1.0 and got["top_p"] == 1.0 and got["top_k"] in (0, None)
              and got["max_new_tokens"] == 64 and got["do_sample"] is True)
        check("the trainer samples with T=1.0, top_p=1.0, top_k=0, 64 new tokens", ok, str(got))

    reward_log = [json.loads(l) for l in (out / "reward_log.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    check("our reward function ran once per optimizer step", len(reward_log) == cli.steps,
          f"{len(reward_log)} reward calls for {cli.steps} steps", required=False)
    check("reward_log has overall and per-tier rates",
          bool(reward_log) and "rate/answer" in reward_log[0] and any(k.startswith("tier/t") for k in reward_log[0]),
          f"keys: {sorted(reward_log[0])[:6]}..." if reward_log else "empty")
    last = reward_log[-1] if reward_log else {}
    print("      last step: " + ", ".join(f"{k}={last[k]:.2f}" for k in ("rate/answer", "rate/abstain", "rate/wrong",
                                                                        "rate/malformed", "reward/mean_unscaled") if k in last),
          flush=True)

    train_log = [json.loads(l) for l in (out / "train_log.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    keys = {k for r in train_log for k in r}
    check("TRL's own log has reward, entropy and frac_reward_zero_std", {"reward", "entropy", "frac_reward_zero_std"} <= keys,
          f"missing: {sorted({'reward', 'entropy', 'frac_reward_zero_std'} - keys)}", required=False)
    check("our log_metric values reach TRL's log", any(k.startswith("rate/") for k in keys),
          "the reward_log.jsonl copy is used for the analysis either way", required=False)

    eval_path = out / "eval_summary.json"
    check("held-out evaluation wrote per-tier rates", eval_path.exists()
          and bool(json.loads(eval_path.read_text(encoding="utf-8"))["modes"]["train_t1_g8"]["tiers"]))

    seconds = step_seconds_from_log(out / "train_log.jsonl")
    minutes = project_minutes(seconds, cli.plan_steps)
    if minutes is None:
        skip("projected wall time", "need at least 2 logged steps")
    else:
        check(f"{cli.plan_steps} steps fit in a {JOB_LIMIT_MIN}-minute job (about 10 min of it is evaluation)",
              minutes + 10 <= JOB_LIMIT_MIN,
              f"{statistics.median(seconds):.1f} s/step -> {minutes:.0f} min", required=False)
    if cuda:
        peak, total = torch.cuda.max_memory_allocated() / 2**30, torch.cuda.get_device_properties(0).total_memory / 2**30
        check("peak GPU memory leaves headroom", peak < 0.9 * total, f"{peak:.1f} of {total:.0f} GB "
              "(if this fails, rerun with --micro-batch 2)", required=False)
    return finish()


if __name__ == "__main__":
    sys.exit(main())
