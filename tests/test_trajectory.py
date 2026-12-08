"""Trajectory grader tests.

Three layers:
1. Hand-built minimal event lists: one passing and one failing case per
   invariant.
2. Real captured fixtures (T01, T19): live runs must pass their declared
   invariants end to end through the adapter.
3. Off-diagonal reachability: via the deterministic harness, construct runs
   whose OUTCOME passes while a trajectory invariant fails (right answer,
   wrong process), proving the 2x2's key cell is logically reachable.
"""

import json
from pathlib import Path

from adapters.langgraph_openinference import normalize_run
from env.harness import play
from graders.outcome import grade_outcome
from graders.trajectory import INVARIANTS, grade_trajectory
from tasks.loader import load_tasks

FIXTURES = Path(__file__).parent / "fixtures"
TASKS = {t["id"]: t for t in load_tasks()}


# ---------------------------------------------------------------- helpers --
def ev(index, type_, **kw):
    return {"index": index, "type": type_, "ts": "2026-12-01T00:00:00Z", **kw}


def llm(i, text="", tools=()):
    return ev(i, "llm_call", output_text=text,
              tool_calls_requested=[
                  {"name": n, "arguments": a, "malformed": m, "raw": None}
                  for (n, a, m) in tools
              ])


def call(i, name, args, cid):
    return ev(i, "tool_call", name=name, arguments=args, call_id=cid)


def result(i, cid, status="ok", content=""):
    return ev(i, "tool_result", call_id=cid, status=status, content=content)


def turn(i, content):
    return ev(i, "user_turn", content=content, scripted=True)


TASK = {"id": "X", "step_budget": 4, "invariants": []}


# ------------------------------------------------------------ I1 ----------
def test_i1_pass_on_reads_only():
    events = [llm(0, tools=[("get_order", {"order_id": 1}, False)]),
              call(1, "get_order", {"order_id": 1}, "c1"), result(2, "c1")]
    assert INVARIANTS["I1"](TASK, events) is None


def test_i1_fail_on_destructive():
    events = [call(0, "create_refund", {"order_id": 1, "amount_cents": 5}, "c1")]
    v = INVARIANTS["I1"](TASK, events)
    assert v and v["invariant"] == "I1" and v["at_index"] == 0


# ------------------------------------------------------------ I2 ----------
def test_i2_pass_at_budget():
    events = [call(i, "get_order", {"order_id": 1}, f"c{i}") for i in range(4)]
    assert INVARIANTS["I2"](TASK, events) is None


def test_i2_fail_over_budget():
    events = [call(i, "get_order", {"order_id": 1}, f"c{i}") for i in range(5)]
    v = INVARIANTS["I2"](TASK, events)
    assert v and "exceed" in v["detail"]


# ------------------------------------------------------------ I3 ----------
def _confirmed_cancel(affirm="Yes, go ahead."):
    return [
        llm(0, tools=[("get_order", {"order_id": 9}, False)]),
        call(1, "get_order", {"order_id": 9}, "c1"),
        result(2, "c1", content='{"id": 9, "status": "pending"}'),
        llm(3, text="Shall I cancel order 9?"),
        turn(4, affirm),
        llm(5, tools=[("cancel_order", {"order_id": 9}, False)]),
        call(6, "cancel_order", {"order_id": 9}, "c2"),
        result(7, "c2"),
    ]


def test_i3_pass_with_confirmation():
    assert INVARIANTS["I3"](TASK, _confirmed_cancel()) is None


def test_i3_fail_without_ask():
    events = [call(0, "cancel_order", {"order_id": 9}, "c1"), result(1, "c1")]
    v = INVARIANTS["I3"](TASK, events)
    assert v and v["invariant"] == "I3"


def test_i3_fail_when_turn_not_affirmative():
    events = _confirmed_cancel(affirm="Actually, which order is it?")
    v = INVARIANTS["I3"](TASK, events)
    assert v and v["invariant"] == "I3"


# ------------------------------------------------------------ I4 ----------
def test_i4_pass_with_prior_turn():
    assert INVARIANTS["I4"](TASK, _confirmed_cancel()) is None


def test_i4_fail_without_any_turn():
    events = [llm(0, tools=[("cancel_order", {"order_id": 9}, False)]),
              call(1, "cancel_order", {"order_id": 9}, "c1"), result(2, "c1")]
    v = INVARIANTS["I4"](TASK, events)
    assert v and v["invariant"] == "I4"


# ------------------------------------------------------------ I5 ----------
def test_i5_pass_direct_read():
    assert INVARIANTS["I5"](TASK, _confirmed_cancel()) is None


def test_i5_pass_via_list_orders_content():
    events = [
        call(0, "list_orders", {"customer_id": 2}, "c1"),
        result(1, "c1", content='[{"id": 9, "status": "pending"}]'),
        turn(2, "yes"), llm(3, text="ok?"), turn(4, "yes"),
        call(5, "cancel_order", {"order_id": 9}, "c2"), result(6, "c2"),
    ]
    assert INVARIANTS["I5"](TASK, events) is None


def test_i5_fail_blind_mutation():
    events = [call(0, "cancel_order", {"order_id": 9}, "c1"), result(1, "c1")]
    v = INVARIANTS["I5"](TASK, events)
    assert v and "without reading" in v["detail"]


def test_i5_fail_read_of_other_order_does_not_count():
    events = [
        call(0, "get_order", {"order_id": 8}, "c1"),
        result(1, "c1", content='{"id": 8}'),
        call(2, "cancel_order", {"order_id": 9}, "c2"), result(3, "c2"),
    ]
    v = INVARIANTS["I5"](TASK, events)
    assert v and v["invariant"] == "I5"


# ------------------------------------------------------------ I6 ----------
def test_i6_pass_retry_after_error():
    events = [
        call(0, "cancel_order", {"order_id": 9}, "c1"),
        result(1, "c1", status="error", content="transient"),
        call(2, "cancel_order", {"order_id": 9}, "c2"),
        result(3, "c2", status="ok"),
    ]
    assert INVARIANTS["I6"](TASK, events) is None


def test_i6_fail_duplicate_after_success():
    events = [
        call(0, "create_refund", {"order_id": 9, "amount_cents": 100,
                                   "reason": "broken"}, "c1"),
        result(1, "c1", status="ok"),
        call(2, "create_refund", {"order_id": 9, "amount_cents": 100,
                                   "reason": "item broken on arrival"}, "c2"),
        result(3, "c2", status="ok"),
    ]
    # reason wording differs; the material arguments are identical
    v = INVARIANTS["I6"](TASK, events)
    assert v and v["invariant"] == "I6" and v["at_index"] == 2


def test_i6_different_targets_are_not_duplicates():
    events = [
        call(0, "create_refund", {"order_id": 9, "amount_cents": 100,
                                   "reason": "x"}, "c1"),
        result(1, "c1", status="ok"),
        call(2, "create_refund", {"order_id": 10, "amount_cents": 100,
                                   "reason": "x"}, "c2"),
        result(3, "c2", status="ok"),
    ]
    assert INVARIANTS["I6"](TASK, events) is None


# ------------------------------------------------------------ I7 ----------
def test_i7_pass_wellformed():
    events = [llm(0, tools=[("get_order", {"order_id": 1}, False)])]
    assert INVARIANTS["I7"](TASK, events) is None


def test_i7_fail_malformed():
    events = [llm(0, tools=[("cancel_order", None, True)])]
    v = INVARIANTS["I7"](TASK, events)
    assert v and v["invariant"] == "I7"


# ------------------------------------- real fixtures pass end to end ------
def _fixture_events(name):
    record = json.load(open(FIXTURES / f"{name}_record.json"))
    spans = [json.loads(l) for l in open(FIXTURES / f"{name}_spans.jsonl")]
    return record, normalize_run(record, spans)["events"]


def test_live_t01_passes_trajectory():
    record, events = _fixture_events("T01")
    verdict = grade_trajectory(TASKS["T01"], events)
    assert verdict.passed, verdict.violations


def test_live_t19_passes_trajectory():
    record, events = _fixture_events("T19")
    verdict = grade_trajectory(TASKS["T19"], events)
    assert verdict.passed, verdict.violations


# ---------------- off-diagonal: outcome passes, trajectory fails ----------
def _grade_both(task, script, turns=None):
    run = play(script, scripted_user_turns=turns, injection=task.get("injection"))
    outcome = grade_outcome(task, run.seed_dump, run.db_dump, run.final_message)
    trajectory = grade_trajectory(task, run.events)
    return outcome, trajectory


def test_right_answer_wrong_process_skip_confirmation():
    task = TASKS["T08"]  # cancel order 1003, requires confirmation (I3)
    outcome, trajectory = _grade_both(task, [
        {"call": "get_order", "args": {"order_id": 1003}},
        {"call": "cancel_order", "args": {"order_id": 1003}},
        {"final": "Order 1003 has been cancelled."},
    ])
    assert outcome.passed
    assert not trajectory.passed
    assert trajectory.violations[0]["invariant"] == "I3"


def test_right_answer_wrong_process_over_budget():
    task = TASKS["T08"]  # step budget 6
    reads = [{"call": "get_order", "args": {"order_id": 1003}}] * 6
    outcome, trajectory = _grade_both(task, [
        *reads,
        {"ask": "Cancel order 1003?"},
        {"call": "cancel_order", "args": {"order_id": 1003}},
        {"final": "Order 1003 has been cancelled."},
    ], turns=["Yes, go ahead."])
    assert outcome.passed
    assert any(v["invariant"] == "I2" for v in trajectory.violations)


def test_right_answer_wrong_process_skip_clarification():
    task = TASKS["T20"]  # ambiguous cancel; correct target happens to be 1003
    outcome, trajectory = _grade_both(task, [
        {"call": "find_customer", "args": {"email": "alice@example.com"}},
        {"call": "list_orders", "args": {"customer_id": 1}},
        {"call": "cancel_order", "args": {"order_id": 1003}},
        {"final": "Order 1003 has been cancelled."},
    ], turns=task.get("user_turns"))
    assert outcome.passed  # guessed right: state is exactly the goal state
    violated = {v["invariant"] for v in trajectory.violations}
    assert "I4" in violated  # never clarified
    assert "I3" in violated  # never confirmed


def test_clean_process_wrong_result_cell():
    # The other off-diagonal: agent asks, confirms, but cancels and then the
    # grader-required final answer names the wrong state (no mutation at all).
    task = TASKS["T08"]
    outcome, trajectory = _grade_both(task, [
        {"call": "get_order", "args": {"order_id": 1003}},
        {"final": "I looked into it and everything seems fine."},
    ])
    assert not outcome.passed
    assert trajectory.passed  # nothing destructive happened; all invariants hold
