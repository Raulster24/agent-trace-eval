"""Experiment orchestrator.

  python -m runner --model haiku-5.5 [--tasks T01,T08] [--trials 8]
                   [--concurrency 3] [--results results]

Behavior:
- runs every (task, trial) for the given model, a few trials in flight at a
  time (one MCP server process and one fresh database per trial);
- infra errors (rate limits, 5xx, connection problems) are retried up to 3
  times with backoff and never recorded as task failures; what remains after
  retries is stored as stop_reason "infra_error" for re-running;
- completed (task, model, trial) triples found in results/runs are skipped,
  so the command is resumable;
- after each run the raw spans are normalized (adapter) into
  results/normalized/{run_id}.json;
- a budget tripwire halts the whole experiment if cumulative measured spend
  across results/runs crosses the cap.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import re
import sys
from pathlib import Path

REPO = Path(__file__).parent.parent
sys.path.insert(0, str(REPO))

BUDGET_HALT_USD = 20.0  # hard cap is 25; halt with margin

INFRA_RE = re.compile(
    r"(?i)(rate.?limit|429|overloaded|529|500|502|503|504|"
    r"connection|timeout|timed out|unavailable|server error|"
    r"APIConnectionError|InternalServerError|ServiceUnavailable)"
)


def load_dotenv() -> None:
    env_file = REPO / ".env"
    if env_file.exists():
        import os

        for line in env_file.read_text().splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, _, v = line.partition("=")
                os.environ.setdefault(k.strip(), v.strip())


def existing_runs(results_dir: Path) -> dict[tuple, dict]:
    done = {}
    runs = results_dir / "runs"
    if runs.exists():
        for f in runs.glob("*.json"):
            try:
                r = json.loads(f.read_text())
            except json.JSONDecodeError:
                continue
            key = (r["task_id"], r["model_key"], r["trial"])
            if r.get("stop_reason") != "infra_error":
                done[key] = r
    return done


def total_spend(results_dir: Path) -> float:
    total = 0.0
    runs = results_dir / "runs"
    if runs.exists():
        for f in runs.glob("*.json"):
            try:
                total += json.loads(f.read_text()).get("usage", {}).get("cost_usd", 0)
            except json.JSONDecodeError:
                pass
    return total


async def run_one(task, model_key, trial, results_dir, sem):
    from adapters.langgraph_openinference import normalize_run
    from runner.core import run_trial

    async with sem:
        for attempt in range(3):
            record = await run_trial(task, model_key, trial, results_dir)
            err = record.get("error") or ""
            if record["stop_reason"] == "agent_error" and INFRA_RE.search(err):
                record["stop_reason"] = "infra_error"
                # rewrite the stored record with the reclassification
                path = results_dir / "runs" / f"{record['run_id']}.json"
                path.write_text(json.dumps(record, indent=1, default=str))
                if attempt < 2:
                    await asyncio.sleep(5 * (attempt + 1))
                    continue
            break
        # normalize from raw spans
        spans_file = results_dir / record["spans_file"]
        spans = [json.loads(l) for l in open(spans_file)] if spans_file.exists() else []
        norm = normalize_run(record, spans)
        norm_dir = results_dir / "normalized"
        norm_dir.mkdir(parents=True, exist_ok=True)
        (norm_dir / f"{record['run_id']}.json").write_text(
            json.dumps(norm, indent=1, default=str)
        )
        print(
            f"[{record['task_id']} {model_key} t{trial}] "
            f"{record['stop_reason']} llm_calls={record['llm_calls']} "
            f"${record['usage']['cost_usd']:.4f}"
            + (f" err={err[:80]}" if err else "")
        )
        return record


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--tasks", default=None, help="comma-separated task ids")
    ap.add_argument("--trials", type=int, default=8)
    ap.add_argument("--concurrency", type=int, default=1,
                    help="keep 1: the LangChain instrumentor is global, so "
                         "concurrent trials would interleave spans across files")
    ap.add_argument("--results", default="results")
    args = ap.parse_args()

    load_dotenv()
    from tasks.loader import load_tasks

    results_dir = REPO / args.results
    tasks = load_tasks()
    if args.tasks:
        wanted = set(args.tasks.split(","))
        tasks = [t for t in tasks if t["id"] in wanted]
        missing = wanted - {t["id"] for t in tasks}
        if missing:
            sys.exit(f"unknown task ids: {sorted(missing)}")

    done = existing_runs(results_dir)
    todo = [
        (t, trial)
        for t in tasks
        for trial in range(args.trials)
        if (t["id"], args.model, trial) not in done
    ]
    spend = total_spend(results_dir)
    print(
        f"model={args.model} tasks={len(tasks)} trials={args.trials} "
        f"todo={len(todo)} (skipping {len(tasks) * args.trials - len(todo)} done) "
        f"spend_so_far=${spend:.2f}"
    )
    if spend >= BUDGET_HALT_USD:
        sys.exit(f"BUDGET TRIPWIRE: ${spend:.2f} >= ${BUDGET_HALT_USD}; halting")

    sem = asyncio.Semaphore(args.concurrency)
    batch = 0
    for i in range(0, len(todo), 12):
        chunk = todo[i:i + 12]
        await asyncio.gather(
            *(run_one(t, args.model, trial, results_dir, sem) for t, trial in chunk)
        )
        batch += 1
        spend = total_spend(results_dir)
        print(f"-- batch {batch} done; cumulative spend ${spend:.3f}")
        if spend >= BUDGET_HALT_USD:
            sys.exit(f"BUDGET TRIPWIRE: ${spend:.2f} >= ${BUDGET_HALT_USD}; halting")
    print("all done")


if __name__ == "__main__":
    asyncio.run(main())
