"""Phase 3 smoke test: one easy task, one trial, per model.

Loads API keys from .env, runs T01 through the real agent + MCP server +
tracing stack, grades the outcome, and prints a compact report including
measured cost. Usage: uv run python scripts/smoke.py [model_key ...]
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
from pathlib import Path

REPO = Path(__file__).parent.parent
sys.path.insert(0, str(REPO))


def load_dotenv() -> None:
    env_file = REPO / ".env"
    if env_file.exists():
        for line in env_file.read_text().splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, _, v = line.partition("=")
                os.environ.setdefault(k.strip(), v.strip())


async def main(model_keys: list[str]) -> None:
    load_dotenv()
    from graders.outcome import grade_outcome
    from runner.core import run_trial
    from tasks.loader import load_tasks

    tasks = {t["id"]: t for t in load_tasks()}
    task = tasks["T01"]
    for key in model_keys:
        print(f"\n=== smoke: {task['id']} on {key} ===")
        record = await run_trial(task, key, trial=0)
        verdict = grade_outcome(
            task, record["seed_dump"], record["final_state"]["db_dump"],
            record["final_state"]["final_message"],
        )
        print(json.dumps({
            "run_id": record["run_id"],
            "stop_reason": record["stop_reason"],
            "error": record["error"],
            "llm_calls": record["llm_calls"],
            "usage": record["usage"],
            "duration_s": record["duration_s"],
            "final_message": record["final_state"]["final_message"][:200],
            "outcome_passed": verdict.passed,
            "outcome_failures": verdict.failures,
            "spans_file": record["spans_file"],
        }, indent=2))


if __name__ == "__main__":
    keys = sys.argv[1:] or ["haiku-5.5", "gpt-6-luna"]
    asyncio.run(main(keys))
