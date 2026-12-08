"""Single-trial execution: one task, one model, one fresh world.

Produces, per run:
  results/raw/{run_id}.spans.jsonl   raw OpenInference spans (vendor-free dump)
  results/runs/{run_id}.json         run record: metadata, usage, final state

The normalized trace (events) is produced later by an adapter from the raw
spans; the runner itself does not interpret spans.
"""

from __future__ import annotations

import asyncio
import json
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

from langchain_core.messages import AIMessage, HumanMessage

from agents.langgraph_agent import mcp_agent
from env import db as dbmod
from runner.models import cost_usd, make_chat_model, model_config
from runner.tracing import setup_tracing

REPO_ROOT = Path(__file__).parent.parent
RESULTS = REPO_ROOT / "results"
EVAL_DATE = dict(dbmod.POLICIES)["current_date"]

MAX_LLM_CALLS = 15
MAX_TOKENS_PER_RUN = 100_000
MAX_SECONDS_PER_RUN = 180


def _leaf_exceptions(e: BaseException) -> list[BaseException]:
    """Flatten (nested) ExceptionGroups to their leaf exceptions."""
    if isinstance(e, BaseExceptionGroup):
        leaves: list[BaseException] = []
        for sub in e.exceptions:
            leaves.extend(_leaf_exceptions(sub))
        return leaves
    return [e]


def _text(content) -> str:
    """Flatten a message's content to plain text."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict) and block.get("type") == "text":
                parts.append(block.get("text", ""))
        return "".join(parts)
    return str(content)


def _usage_totals(messages) -> dict:
    inp = out = cached = written = 0
    for m in messages:
        if isinstance(m, AIMessage) and m.usage_metadata:
            u = m.usage_metadata
            inp += u.get("input_tokens", 0)
            out += u.get("output_tokens", 0)
            details = u.get("input_token_details") or {}
            cached += details.get("cache_read", 0)
            written += details.get("cache_creation", 0)
    return {"input_tokens": inp, "output_tokens": out,
            "cached_input_tokens": cached, "cache_write_tokens": written}


def _count_llm_calls(messages) -> int:
    return sum(1 for m in messages if isinstance(m, AIMessage))


async def run_trial(task: dict, model_key: str, trial: int,
                    results_dir: Path | None = None) -> dict:
    results_dir = results_dir or RESULTS
    run_id = f"{task['id']}_{model_key}_t{trial}_{uuid.uuid4().hex[:8]}"
    raw_dir = results_dir / "raw"
    runs_dir = results_dir / "runs"
    tmp_dir = results_dir / "tmp"
    for d in (raw_dir, runs_dir, tmp_dir):
        d.mkdir(parents=True, exist_ok=True)
    spans_path = raw_dir / f"{run_id}.spans.jsonl"
    db_path = tmp_dir / f"{run_id}.db"

    # Fresh world, seeded identically every trial.
    seed_conn = dbmod.fresh_db(str(db_path))
    seed_dump = dbmod.dump(seed_conn)
    seed_conn.close()

    provider = setup_tracing(spans_path)
    model = make_chat_model(model_key)
    injection_json = (
        json.dumps(task["injection"]) if task.get("injection") else None
    )
    turns = list(task.get("user_turns") or [])
    scripted_log: list[dict] = []
    messages: list = [HumanMessage(task["request"])]
    stop_reason = "completed"
    started = time.time()
    started_at = datetime.now(timezone.utc).isoformat()
    error: str | None = None

    try:
        async with asyncio.timeout(MAX_SECONDS_PER_RUN):
            async with mcp_agent(
                model, str(REPO_ROOT), str(db_path), injection_json, EVAL_DATE
            ) as agent:
                config = {"recursion_limit": 2 * MAX_LLM_CALLS + 1}
                while True:
                    state = await agent.ainvoke({"messages": messages}, config)
                    messages = state["messages"]
                    usage = _usage_totals(messages)
                    if _count_llm_calls(messages) >= MAX_LLM_CALLS:
                        stop_reason = "step_limit"
                        break
                    if usage["input_tokens"] + usage["output_tokens"] > MAX_TOKENS_PER_RUN:
                        stop_reason = "token_limit"
                        break
                    last = messages[-1]
                    if isinstance(last, AIMessage) and not last.tool_calls and turns:
                        turn = turns.pop(0)
                        scripted_log.append(
                            {"ts_ns": time.time_ns(), "content": turn}
                        )
                        messages = list(messages) + [HumanMessage(turn)]
                        continue
                    break
    except TimeoutError:
        stop_reason = "time_limit"
    except Exception as e:  # classified infra-vs-agent by the orchestrator
        stop_reason = "agent_error"
        error = "; ".join(f"{type(x).__name__}: {x}" for x in _leaf_exceptions(e))
    finally:
        provider.shutdown()

    final_message = ""
    for m in reversed(messages):
        if isinstance(m, AIMessage):
            final_message = _text(m.content)
            break
    usage = _usage_totals(messages)
    usage["cost_usd"] = round(cost_usd(model_key, usage), 6)

    conn = dbmod.connect(str(db_path))
    db_dump = dbmod.dump(conn)
    conn.close()
    db_path.unlink(missing_ok=True)

    record = {
        "run_id": run_id,
        "task_id": task["id"],
        "trial": trial,
        "model_key": model_key,
        "model_id": model_config(model_key)["model_id"],
        "framework": "langgraph",
        "started_at": started_at,
        "ended_at": datetime.now(timezone.utc).isoformat(),
        "duration_s": round(time.time() - started, 3),
        "stop_reason": stop_reason,
        "error": error,
        "usage": usage,
        "llm_calls": _count_llm_calls(messages),
        "scripted_turns": scripted_log,
        "final_state": {"db_dump": db_dump, "final_message": final_message},
        "seed_dump": seed_dump,
        "spans_file": str(spans_path.relative_to(results_dir)),
    }
    with open(runs_dir / f"{run_id}.json", "w", encoding="utf-8") as f:
        json.dump(record, f, indent=1, default=str)
    return record
