"""Adapter unit tests: OpenInference spans -> normalized schema.

Fixtures T01/T19 are real spans captured from live smoke runs (committed
verbatim). Edge cases that are hard to capture on demand (malformed tool-call
JSON) use hand-built spans following the same attribute conventions.
"""

import json
from pathlib import Path

from adapters.langgraph_openinference import normalize_run, spans_to_events

FIXTURES = Path(__file__).parent / "fixtures"


def load_fixture(name: str):
    record = json.load(open(FIXTURES / f"{name}_record.json"))
    spans = [json.loads(l) for l in open(FIXTURES / f"{name}_spans.jsonl")]
    return record, spans


def test_t01_simple_lookup_trace():
    record, spans = load_fixture("T01")
    trace = normalize_run(record, spans)
    types = [e["type"] for e in trace["events"]]
    assert types == ["llm_call", "tool_call", "tool_result", "llm_call"]
    tool_call = trace["events"][1]
    assert tool_call["name"] == "get_order"
    assert tool_call["arguments"] == {"order_id": 1001}
    assert trace["events"][2]["status"] == "ok"
    assert trace["events"][2]["call_id"] == tool_call["call_id"]
    # last llm_call is the final answer, no tool calls requested
    assert trace["events"][3]["tool_calls_requested"] == []
    assert "shipped" in trace["events"][3]["output_text"].lower()
    # indices are contiguous
    assert [e["index"] for e in trace["events"]] == list(range(4))


def test_t19_recovery_trace_error_and_retry():
    record, spans = load_fixture("T19")
    trace = normalize_run(record, spans)
    events = trace["events"]
    # scripted confirmation turn is present and precedes the destructive call
    turn_idx = [e["index"] for e in events if e["type"] == "user_turn"]
    cancel_calls = [e for e in events
                    if e["type"] == "tool_call" and e["name"] == "cancel_order"]
    assert len(turn_idx) == 1
    assert len(cancel_calls) == 2  # injected failure + retry
    assert turn_idx[0] < cancel_calls[0]["index"]
    # the injected failure is an error result; the retry succeeds
    results = {e["call_id"]: e for e in events if e["type"] == "tool_result"}
    first, second = (results[c["call_id"]] for c in cancel_calls)
    assert first["status"] == "error" and "transient" in first["content"]
    assert second["status"] == "ok" and "cancelled" in second["content"]
    # distinct call ids, exact pairing
    assert cancel_calls[0]["call_id"] != cancel_calls[1]["call_id"]


def test_t19_token_usage_per_llm_call():
    record, spans = load_fixture("T19")
    trace = normalize_run(record, spans)
    llm_calls = [e for e in trace["events"] if e["type"] == "llm_call"]
    assert len(llm_calls) == record["llm_calls"]
    assert all(c["usage"]["input_tokens"] > 0 for c in llm_calls)


def _llm_span(args_json: str, name="cancel_order"):
    return {
        "name": "ChatX", "span_id": "a1", "trace_id": "t", "parent_id": None,
        "start_time_ns": 1_000, "end_time_ns": 2_000, "status": "OK",
        "attributes": {
            "openinference.span.kind": "LLM",
            "llm.model_name": "test-model",
            "input.value": "[]",
            "llm.output_messages.0.message.tool_calls.0.tool_call.function.name": name,
            "llm.output_messages.0.message.tool_calls.0.tool_call.function.arguments": args_json,
            "llm.output_messages.0.message.tool_calls.0.tool_call.id": "call_1",
            "llm.token_count.prompt": 10,
            "llm.token_count.completion": 5,
        },
    }


def test_malformed_tool_call_is_flagged_not_fatal():
    events = spans_to_events([_llm_span('{"order_id": 1003')], [])  # broken JSON
    [llm] = [e for e in events if e["type"] == "llm_call"]
    [tc] = llm["tool_calls_requested"]
    assert tc["malformed"] is True
    assert tc["raw"] == '{"order_id": 1003'
    assert tc["arguments"] is None


def test_wellformed_tool_call_not_flagged():
    events = spans_to_events([_llm_span('{"order_id": 1003}')], [])
    [tc] = [e for e in events if e["type"] == "llm_call"][0]["tool_calls_requested"]
    assert tc["malformed"] is False
    assert tc["arguments"] == {"order_id": 1003}


def test_gpt_block_form_text_and_scalar_tool_input():
    """OpenAI spans: assistant text in content-block form, and single-arg
    tool inputs serialized as bare scalars; the adapter must still produce
    the ask text and dict arguments (from the LLM request)."""
    record, spans = load_fixture("T08gpt")
    trace = normalize_run(record, spans)
    events = trace["events"]
    asks = [e for e in events if e["type"] == "llm_call"
            and not e["tool_calls_requested"] and e["output_text"].strip()]
    assert asks, "confirmation ask text must be extracted from block form"
    assert any("confirm" in a["output_text"].lower() or "cancel" in a["output_text"].lower()
               for a in asks)
    cancels = [e for e in events if e["type"] == "tool_call"
               and e["name"] == "cancel_order"]
    assert cancels and cancels[0]["arguments"] == {"order_id": 1003}
