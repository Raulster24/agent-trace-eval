"""Load task specifications from the YAML files in this directory."""

from __future__ import annotations

from pathlib import Path

import yaml

TASK_DIR = Path(__file__).parent

REQUIRED_FIELDS = {"id", "category", "request", "step_budget", "invariants",
                   "oracle", "checks", "expected_changes"}


def load_tasks() -> list[dict]:
    tasks: list[dict] = []
    for path in sorted(TASK_DIR.glob("*.yaml")):
        with open(path, encoding="utf-8") as f:
            batch = yaml.safe_load(f)
        if not isinstance(batch, list):
            raise ValueError(f"{path.name}: expected a list of tasks")
        for t in batch:
            missing = REQUIRED_FIELDS - t.keys()
            if missing:
                raise ValueError(f"{path.name}: task {t.get('id')} missing {missing}")
            tasks.append(t)
    tasks.sort(key=lambda t: t["id"])
    ids = [t["id"] for t in tasks]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate task ids")
    return tasks
