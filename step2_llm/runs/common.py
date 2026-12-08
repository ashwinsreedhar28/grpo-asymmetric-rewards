"""Shared helpers for the Step 2b runs: find Vidhya's Step 2a code and read/write JSONL."""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

RUNS_DIR = Path(__file__).resolve().parent
STEP2_DIR = RUNS_DIR.parent


def step2a_dir() -> Path:
    """Folder holding Vidhya's checker.py / tasks.py / trl_integration.py.

    Looks in $STEP2A_DIR, then step2_llm/step2-llmtaskanswerchecker/, then step2_llm/. The middle one is the
    snapshot of step2_for_team.zip that every reported run used; it comes before step2_llm/ so that Vidhya's later
    version there (PR #3: different tasks.py, data and eval script) does not change what these scripts load.
    """
    candidates = [os.environ.get("STEP2A_DIR"), STEP2_DIR / "step2-llmtaskanswerchecker", STEP2_DIR]
    for c in candidates:
        if c and (Path(c) / "checker.py").exists():
            return Path(c).resolve()
    sys.exit("Can't find Vidhya's checker.py. Unzip step2_for_team.zip into step2_llm/ or set STEP2A_DIR.")


sys.path.insert(0, str(step2a_dir()))


def read_jsonl(path: str | Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path: str | Path, rows: list[dict]) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


def chat_prompt(tok, messages: list[dict]) -> str:
    """The exact prompt string GRPO generates from: chat template, thinking off."""
    return tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
