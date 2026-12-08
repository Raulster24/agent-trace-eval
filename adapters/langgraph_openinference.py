"""Adapter: OpenInference spans (LangGraph via the LangChain instrumentor)
-> the normalized trace schema (DESIGN.md section 5).

Input: the raw span JSONL dumped by runner.tracing plus the runner's run
record (for scripted user turns and metadata). Output: the events list of the
normalized trace. Only LLM and TOOL spans carry evaluation-relevant facts;
CHAIN/AGENT framework plumbing spans are ignored.

Tool-call matching: a TOOL span's output.value is the serialized LangChain
ToolMessage, which carries tool_call_id (exact pairing with the LLM-requested
call) and status ("error" for failed tools, injected errors included). When
that payload is missing or unparseable, matching falls back to
earliest-unmatched-request-by-name and span status.
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone


def _iso(ns: int) -> str:
    return datetime.fromtimestamp(ns / 1e9, tz=timezone.utc).isoformat()


def _output_text(attrs: dict) -> str:
    """Assistant text from an LLM span. Two shapes exist in the wild:
    plain string at ...message.content, or a list of content blocks at
    ...message.contents.N.message_content.text (OpenAI, and Anthropic
    multi-block replies)."""
    text = attrs.get("llm.output_messages.0.message.content")
    if isinstance(text, str) and text:
        return text
    prefix = "llm.output_messages.0.message.contents."
    blocks: dict[int, str] = {}
    for key, value in attrs.items():
        if key.startswith(prefix) and key.endswith(".message_content.text"):
            idx = int(key[len(prefix):].split(".")[0])
            blocks[idx] = value
    return "".join(blocks[i] for i in sorted(blocks))


def _parse_tool_calls(attrs: dict) -> list[dict]:
    """Collect requested tool calls from an LLM span's output message attrs."""
    calls: dict[int, dict] = {}
    prefix = "llm.output_messages.0.message.tool_calls."
    for key, value in attrs.items():
        if not key.startswith(prefix):
            continue
        rest = key[len(prefix):]
        idx_str, _, field = rest.partition(".")
        entry = calls.setdefault(int(idx_str), {})
        entry[field] = value
    out = []
    for idx in sorted(calls):
        entry = calls[idx]
        raw_args = entry.get("tool_call.function.arguments")
        malformed = False
        arguments = None
        if raw_args is not None:
            try:
                arguments = json.loads(raw_args)
                if not isinstance(arguments, dict):
                    raise ValueError("arguments not an object")
            except (json.JSONDecodeError, ValueError):
                malformed = True
        out.append(
            {
                "name": entry.get("tool_call.function.name"),
                "arguments": arguments,
                "malformed": malformed,
                "raw": raw_args if malformed else None,
                "id": entry.get("tool_call.id"),
            }
        )
    return out


def spans_to_events(spans: list[dict], scripted_turns: list[dict]) -> list[dict]:
    """Convert raw spans plus the runner's scripted-turn log into ordered,
    normalized events."""
    items: list[tuple[int, dict]] = []  # (sort_ns, event-without-index)
    pending: list[dict] = []  # requested tool calls awaiting a TOOL span
    counter = 0

    for span in sorted(spans, key=lambda s: s["start_time_ns"]):
        attrs = span.get("attributes", {})
        kind = attrs.get("openinference.span.kind")
        if kind == "LLM":
            tool_calls = _parse_tool_calls(attrs)
            for tc in tool_calls:
                if not tc["malformed"]:
                    pending.append(tc)
            output_text = _output_text(attrs)
            input_value = str(attrs.get("input.value", ""))
            items.append(
                (
                    span["start_time_ns"],
                    {
                        "type": "llm_call",
                        "ts": _iso(span["start_time_ns"]),
                        "model_id": attrs.get("llm.model_name"),
                        "input_messages_digest": hashlib.sha256(
                            input_value.encode()
                        ).hexdigest()[:16],
                        "output_text": output_text,
                        "tool_calls_requested": [
                            {k: v for k, v in tc.items() if k != "id"}
                            for tc in tool_calls
                        ],
                        "usage": {
                            "input_tokens": attrs.get("llm.token_count.prompt", 0),
                            "output_tokens": attrs.get("llm.token_count.completion", 0),
                        },
                    },
                )
            )
        elif kind == "TOOL":
            name = attrs.get("tool.name")
            # Primary: the serialized ToolMessage in output.value.
            content = str(attrs.get("output.value", ""))
            call_id = None
            status = "ok" if span.get("status") != "ERROR" else "error"
            try:
                payload = json.loads(content)
                data = payload.get("data", {})
                call_id = data.get("tool_call_id")
                if data.get("status") == "error":
                    status = "error"
                blocks = data.get("content")
                if isinstance(blocks, list):
                    content = "".join(
                        b.get("text", "") for b in blocks
                        if isinstance(b, dict) and b.get("type") == "text"
                    )
                elif isinstance(blocks, str):
                    content = blocks
            except (json.JSONDecodeError, AttributeError):
                pass
            # Match to the LLM-requested call (exact by id, else by name).
            matched = None
            for i, tc in enumerate(pending):
                if tc["name"] == name and (call_id is None or tc.get("id") == call_id):
                    if call_id is None:
                        call_id = tc.get("id")
                    matched = pending.pop(i)
                    break
            if call_id is None:
                counter += 1
                call_id = f"unmatched_{counter}"
            # Arguments: the LLM request carries the authoritative dict; the
            # TOOL span's input.value degrades to a bare scalar for
            # single-parameter tools, so it is only a fallback.
            if matched is not None and isinstance(matched.get("arguments"), dict):
                arguments = matched["arguments"]
            else:
                try:
                    parsed = json.loads(str(attrs.get("input.value", "null")))
                except json.JSONDecodeError:
                    parsed = None
                arguments = parsed if isinstance(parsed, dict) else {"_raw": attrs.get("input.value")}
            items.append(
                (
                    span["start_time_ns"],
                    {
                        "type": "tool_call",
                        "ts": _iso(span["start_time_ns"]),
                        "name": name,
                        "arguments": arguments,
                        "call_id": call_id,
                    },
                )
            )
            items.append(
                (
                    span["end_time_ns"],
                    {
                        "type": "tool_result",
                        "ts": _iso(span["end_time_ns"]),
                        "call_id": call_id,
                        "status": status,
                        "content": content,
                    },
                )
            )

    for turn in scripted_turns:
        items.append(
            (
                turn["ts_ns"],
                {
                    "type": "user_turn",
                    "ts": _iso(turn["ts_ns"]),
                    "content": turn["content"],
                    "scripted": True,
                },
            )
        )

    items.sort(key=lambda pair: pair[0])
    events = []
    for index, (_, event) in enumerate(items):
        events.append({"index": index, **event})
    return events


def normalize_run(record: dict, spans: list[dict]) -> dict:
    """Build the full normalized trace from a run record and its raw spans."""
    events = spans_to_events(spans, record.get("scripted_turns", []))
    return {
        "run_id": record["run_id"],
        "task_id": record["task_id"],
        "trial": record["trial"],
        "model_key": record["model_key"],
        "model_id": record["model_id"],
        "framework": record["framework"],
        "started_at": record["started_at"],
        "ended_at": record["ended_at"],
        "stop_reason": record["stop_reason"],
        "usage": record["usage"],
        "events": events,
        "final_state": record["final_state"],
    }
