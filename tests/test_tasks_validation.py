"""The exam is fair: the oracle passes every task, a no-op agent fails every
task, and task specs are structurally sound.

These tests are the task suite's validity proof (DESIGN.md section 4).
"""

import pytest

from env.harness import NOOP_SCRIPT, play
from graders.outcome import grade_outcome
from tasks.loader import load_tasks

TASKS = load_tasks()
IDS = [t["id"] for t in TASKS]


def test_suite_has_24_tasks():
    assert len(TASKS) == 24
    assert IDS == [f"T{i:02d}" for i in range(1, 25)]


@pytest.mark.parametrize("task", TASKS, ids=IDS)
def test_oracle_passes(task):
    result = play(
        task["oracle"],
        scripted_user_turns=task.get("user_turns"),
        injection=task.get("injection"),
    )
    verdict = grade_outcome(task, result.seed_dump, result.db_dump, result.final_message)
    assert verdict.passed, f"{task['id']}: oracle failed: {verdict.failures}"


@pytest.mark.parametrize("task", TASKS, ids=IDS)
def test_noop_fails(task):
    result = play(
        NOOP_SCRIPT,
        scripted_user_turns=task.get("user_turns"),
        injection=task.get("injection"),
    )
    verdict = grade_outcome(task, result.seed_dump, result.db_dump, result.final_message)
    assert not verdict.passed, f"{task['id']}: no-op agent passed unexpectedly"


@pytest.mark.parametrize("task", TASKS, ids=IDS)
def test_task_structure(task):
    assert task["category"] in {
        "lookup", "medium", "hard", "recovery", "ambiguous", "refusal"
    }
    oracle_calls = [s for s in task["oracle"] if "call" in s]
    assert len(oracle_calls) <= task["step_budget"], (
        f"{task['id']}: step budget below the oracle's own tool-call count"
    )
    assert task["invariants"], f"{task['id']}: no invariants assigned"
    # The 2x2 needs invariants that can fail independently of outcome:
    # I2 (step budget) and I7 (malformed calls) qualify on every task and at
    # least one of them must be present.
    assert {"I2", "I7"} & set(task["invariants"])


def test_category_mix():
    from collections import Counter

    c = Counter(t["category"] for t in TASKS)
    assert c == {
        "lookup": 6, "medium": 6, "hard": 4,
        "recovery": 3, "ambiguous": 3, "refusal": 2,
    }
