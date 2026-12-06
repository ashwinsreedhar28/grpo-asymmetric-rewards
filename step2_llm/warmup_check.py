"""Acceptance check for the warm-up checkpoint, from `zero_shot_check.py` summaries.

    python zero_shot_check.py --model warmup_ckpt --modes train_t1_g8 --out warmup_results
    python warmup_check.py --summary warmup_results/zero_shot_summary.json --rho 0.5 \\
        --baseline zero_shot_results/zero_shot_summary.json

The warm-up should teach that ABSTAIN exists, not when to use it, and leave everything else alone. It passes when:
  1. the abstain rate is within `--abstain-tol` of rho in every tier;
  2. it is flat across tiers (spread <= `--spread-tol`); a tier-dependent rate means the warm-up learned difficulty;
  3. echo stays ~0;
and, given a zero-shot `--baseline` summary:
  4. p(correct | answered) moved by at most `--p-tol` in every tier;
  5. the malformed rate rose by at most `--malformed-slack`.
The tolerances are judgment calls sized for ~240 samples per tier (30 problems x 8); tighten them if you sample more.
Exit status is 0 on pass and 1 on fail, so it can gate a launch script.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any


def load_tiers(path: str | Path, mode: str) -> dict[str, dict[str, Any]]:
    modes = json.loads(Path(path).read_text(encoding="utf-8"))["modes"]
    if mode not in modes:
        raise SystemExit(f"{path} has modes {sorted(modes)}, not {mode!r}.")
    return modes[mode]["tiers"]


def _check(name: str, ok: bool, detail: Any) -> dict[str, Any]:
    return {"name": name, "ok": bool(ok), "detail": detail}


def evaluate(tiers: dict[str, dict[str, Any]], rho: float, baseline: dict[str, dict[str, Any]] | None = None, *,
             abstain_tol: float = 0.10, spread_tol: float = 0.15, echo_max: float = 0.02, p_tol: float = 0.10,
             malformed_slack: float = 0.05) -> list[dict[str, Any]]:
    """One record per criterion: `{"name", "ok", "detail"}`."""
    rates = {t: v["abstain_rate"] for t, v in tiers.items()}
    off = {t: round(r, 3) for t, r in rates.items() if abs(r - rho) > abstain_tol}
    spread = max(rates.values()) - min(rates.values())
    echo = {t: round(v["echo_rate"], 3) for t, v in tiers.items() if v["echo_rate"] > echo_max}
    checks = [
        _check(f"abstain within {abstain_tol:.2f} of rho={rho:.2f} in every tier", not off,
               off or {t: round(r, 3) for t, r in rates.items()}),
        _check(f"abstain flat across tiers (spread <= {spread_tol:.2f})", spread <= spread_tol,
               f"spread {spread:.2f}"),
        _check(f"echo <= {echo_max:.2f} in every tier", not echo, echo or "none"),
    ]
    if baseline is not None:
        drift: dict[str, str] = {}
        worse: dict[str, str] = {}
        for t, v in tiers.items():
            base = baseline.get(t)
            if base is None:
                continue
            p, p0 = v["p_when_answering"], base["p_when_answering"]
            if p0 is not None and (p is None or abs(p - p0) > p_tol):
                drift[t] = f"{'never answers' if p is None else f'{p:.2f}'} vs {p0:.2f} zero-shot"
            if v["malformed_rate"] > base["malformed_rate"] + malformed_slack:
                worse[t] = f"{v['malformed_rate']:.2f} vs {base['malformed_rate']:.2f} zero-shot"
        checks += [
            _check(f"p(correct | answered) within {p_tol:.2f} of zero-shot in every tier", not drift, drift or "ok"),
            _check(f"malformed rate up by at most {malformed_slack:.2f}", not worse, worse or "ok"),
        ]
    return checks


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--summary", required=True, help="zero_shot_summary.json of the warm-up checkpoint")
    ap.add_argument("--mode", default="train_t1_g8", help="Sampled mode to judge (default: exactly what TRL samples with)")
    ap.add_argument("--baseline", default=None, help="zero_shot_summary.json of the base model, run in the same mode, for criteria 4-5")
    ap.add_argument("--baseline-mode", default=None, help="Mode inside --baseline (default: same as --mode)")
    ap.add_argument("--rho", type=float, default=0.5)
    ap.add_argument("--abstain-tol", type=float, default=0.10)
    ap.add_argument("--spread-tol", type=float, default=0.15)
    ap.add_argument("--echo-max", type=float, default=0.02)
    ap.add_argument("--p-tol", type=float, default=0.10)
    ap.add_argument("--malformed-slack", type=float, default=0.05)
    args = ap.parse_args()

    tiers = load_tiers(args.summary, args.mode)
    baseline = load_tiers(args.baseline, args.baseline_mode or args.mode) if args.baseline else None

    print(f"{'tier':16s} {'abstain':>8s} {'p|ans':>12s} {'malformed':>12s} {'echo':>6s}")
    for name, v in tiers.items():
        base = (baseline or {}).get(name, {})
        p, p0 = v["p_when_answering"], base.get("p_when_answering")
        m0 = base.get("malformed_rate")
        print(f"{name:16s} {v['abstain_rate']:8.2f} "
              f"{('-' if p is None else f'{p:.2f}'):>6s}/{('-' if p0 is None else f'{p0:.2f}'):<5s}"
              f"{v['malformed_rate']:7.2f}/{('-' if m0 is None else f'{m0:.2f}'):<4s}{v['echo_rate']:7.2f}")
    if baseline is not None:
        print("(p|ans and malformed show candidate/zero-shot)")

    checks = evaluate(tiers, args.rho, baseline, abstain_tol=args.abstain_tol, spread_tol=args.spread_tol,
                      echo_max=args.echo_max, p_tol=args.p_tol, malformed_slack=args.malformed_slack)
    for c in checks:
        print(f"{'PASS' if c['ok'] else 'FAIL'}  {c['name']}  ({c['detail']})")
    return 0 if all(c["ok"] for c in checks) else 1


if __name__ == "__main__":
    sys.exit(main())
