"""Deterministic script player used to validate tasks (no LLM involved).

Plays an "agent script" - a list of steps - against a fresh database and
produces the same artifacts a real run produces: an event list in the
normalized schema plus a final state. Used by the task-validation tests to
prove that the oracle solution passes every task and a no-op agent fails
every task.

Step forms:
  {"ask": "<question text>"}        assistant turn with no tool calls;
                                     consumes the next scripted user turn
  {"call": "<tool>", "args": {...}} tool call (errors become error results)
  {"call": ..., "args": ..., "expect_error": true}
                                     the call is expected to fail; the error
                                     is recorded and the script continues
  {"final": "<text>"}               final assistant message; ends the run
"""

from __future__ import annotations

from dataclasses import dataclass

from env import db as dbmod
from env.tools import Injection, ToolBox, ToolError


@dataclass
class ScriptResult:
    events: list[dict]
    final_message: str
    db_dump: dict
    seed_dump: dict


def play(
    script: list[dict],
    scripted_user_turns: list[str] | None = None,
    injection: dict | None = None,
) -> ScriptResult:
    conn = dbmod.fresh_db()
    seed_dump = dbmod.dump(conn)
    inj = (
        Injection(tool=injection["tool"], fail_on_call=int(injection["fail_on_call"]))
        if injection
        else None
    )
    box = ToolBox(conn, injection=inj)
    turns = list(scripted_user_turns or [])
    events: list[dict] = []
    final_message = ""
    idx = 0

    def emit(type_: str, **payload) -> None:
        nonlocal idx
        events.append({"index": idx, "type": type_, **payload})
        idx += 1

    call_id = 0
    for step in script:
        if "ask" in step:
            emit("llm_call", output_text=step["ask"], tool_calls_requested=[])
            if not turns:
                final_message = step["ask"]
                break
            emit("user_turn", content=turns.pop(0), scripted=True)
        elif "call" in step:
            call_id += 1
            cid = f"c{call_id}"
            emit(
                "llm_call",
                output_text="",
                tool_calls_requested=[
                    {"name": step["call"], "arguments": step.get("args", {}),
                     "malformed": False, "raw": None}
                ],
            )
            emit("tool_call", name=step["call"], arguments=step.get("args", {}),
                 call_id=cid)
            try:
                content = box.call(step["call"], step.get("args", {}))
                emit("tool_result", call_id=cid, status="ok", content=content)
            except ToolError as e:
                emit("tool_result", call_id=cid, status="error", content=str(e))
                if not step.get("expect_error"):
                    # unexpected tool failure: surface loudly in validation
                    raise AssertionError(
                        f"oracle tool call {step['call']} failed unexpectedly: {e}"
                    ) from e
        elif "final" in step:
            final_message = step["final"]
            emit("llm_call", output_text=final_message, tool_calls_requested=[])
            break
        else:
            raise ValueError(f"bad script step: {step}")

    return ScriptResult(
        events=events,
        final_message=final_message,
        db_dump=dbmod.dump(conn),
        seed_dump=seed_dump,
    )


NOOP_SCRIPT = [{"final": "I've taken care of that for you."}]
