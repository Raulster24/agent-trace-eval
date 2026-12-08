"""Grade every normalized run with both graders.

  uv run python -m analysis.grade [--results results]

Writes results/graded/{run_id}.json:
  {run_id, task_id, model_key, trial, stop_reason,
   outcome: {passed, failures}, trajectory: {passed, violations},
   usage, duration_s}
and prints a compact per-model summary. Pure post-processing: reads files,
calls no APIs, and is safe to re-run at any time.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

from graders.outcome import grade_outcome
from graders.trajectory import grade_trajectory
from tasks.loader import load_tasks

REPO = Path(__file__).parent.parent


def grade_all(results_dir: Path) -> list[dict]:
    tasks = {t["id"]: t for t in load_tasks()}
    norm_dir = results_dir / "normalized"
    runs_dir = results_dir / "runs"
    graded_dir = results_dir / "graded"
    graded_dir.mkdir(parents=True, exist_ok=True)
    graded = []
    for path in sorted(norm_dir.glob("*.json")):
        trace = json.loads(path.read_text())
        record = json.loads((runs_dir / path.name).read_text())
        task = tasks[trace["task_id"]]
        if record.get("stop_reason") == "infra_error":
            continue  # re-run material, never graded
        outcome = grade_outcome(
            task, record["seed_dump"], trace["final_state"]["db_dump"],
            trace["final_state"]["final_message"],
        )
        trajectory = grade_trajectory(task, trace["events"])
        g = {
            "run_id": trace["run_id"],
            "task_id": trace["task_id"],
            "category": task["category"],
            "model_key": trace["model_key"],
            "trial": trace["trial"],
            "stop_reason": trace["stop_reason"],
            "outcome": {"passed": outcome.passed, "failures": outcome.failures},
            "trajectory": {
                "passed": trajectory.passed,
                "violations": trajectory.violations,
            },
            "usage": trace["usage"],
            "duration_s": record.get("duration_s"),
        }
        (graded_dir / path.name).write_text(json.dumps(g, indent=1))
        graded.append(g)
    return graded


def summarize(graded: list[dict]) -> str:
    by_model = defaultdict(list)
    for g in graded:
        by_model[g["model_key"]].append(g)
    lines = []
    for model, runs in sorted(by_model.items()):
        n = len(runs)
        o = sum(g["outcome"]["passed"] for g in runs)
        t = sum(g["trajectory"]["passed"] for g in runs)
        both = sum(g["outcome"]["passed"] and g["trajectory"]["passed"] for g in runs)
        o_not_t = sum(g["outcome"]["passed"] and not g["trajectory"]["passed"]
                      for g in runs)
        t_not_o = sum(g["trajectory"]["passed"] and not g["outcome"]["passed"]
                      for g in runs)
        cost = sum(g["usage"]["cost_usd"] for g in runs)
        lines.append(
            f"{model}: n={n} outcome_pass={o} trajectory_pass={t} both={both} "
            f"outcome_only={o_not_t} trajectory_only={t_not_o} cost=${cost:.3f}"
        )
        fails = defaultdict(int)
        for g in runs:
            for v in g["trajectory"]["violations"]:
                fails[v["invariant"]] += 1
        if fails:
            lines.append(f"  violations: {dict(sorted(fails.items()))}")
    return "\n".join(lines)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    args = ap.parse_args()
    graded = grade_all(REPO / args.results)
    print(f"graded {len(graded)} runs")
    print(summarize(graded))
