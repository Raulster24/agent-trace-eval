"""Tracing setup: OpenInference spans from LangChain/LangGraph.

Every run always dumps raw spans to a JSONL file (one span per line), so the
analysis never depends on a tracing vendor. Optionally, the same spans are
exported to:
  - a local Phoenix instance, if PHOENIX_COLLECTOR_ENDPOINT is set
    (e.g. http://localhost:6006/v1/traces), and/or
  - Arize AX, if ARIZE_SPACE_ID and ARIZE_API_KEY are set.
"""

from __future__ import annotations

import json
import os
import threading
from pathlib import Path

from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import ReadableSpan, TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor, SpanExporter, SpanExportResult


class JsonlSpanExporter(SpanExporter):
    """Writes every finished span as one JSON line, attributes verbatim."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._f = open(self.path, "a", encoding="utf-8")

    def export(self, spans: list[ReadableSpan]) -> SpanExportResult:
        with self._lock:
            for span in spans:
                ctx = span.get_span_context()
                parent = span.parent
                record = {
                    "name": span.name,
                    "span_id": format(ctx.span_id, "016x"),
                    "trace_id": format(ctx.trace_id, "032x"),
                    "parent_id": format(parent.span_id, "016x") if parent else None,
                    "start_time_ns": span.start_time,
                    "end_time_ns": span.end_time,
                    "status": span.status.status_code.name,
                    "attributes": dict(span.attributes or {}),
                }
                self._f.write(json.dumps(record, default=str) + "\n")
            self._f.flush()
        return SpanExportResult.SUCCESS

    def shutdown(self) -> None:
        with self._lock:
            self._f.close()


_INSTRUMENTED = False


def setup_tracing(spans_path: str | Path) -> TracerProvider:
    """Create a TracerProvider dumping to `spans_path`, with optional
    Phoenix / Arize AX exporters, and instrument LangChain once."""
    global _INSTRUMENTED
    provider = TracerProvider(
        resource=Resource.create({"service.name": "agent-trace-eval"})
    )
    provider.add_span_processor(SimpleSpanProcessor(JsonlSpanExporter(spans_path)))

    phoenix = os.environ.get("PHOENIX_COLLECTOR_ENDPOINT")
    if phoenix:
        from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter

        provider.add_span_processor(
            SimpleSpanProcessor(OTLPSpanExporter(endpoint=phoenix))
        )
    if os.environ.get("ARIZE_SPACE_ID") and os.environ.get("ARIZE_API_KEY"):
        from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter

        provider.add_span_processor(
            SimpleSpanProcessor(
                OTLPSpanExporter(
                    endpoint="https://otlp.arize.com/v1/traces",
                    headers={
                        "space_id": os.environ["ARIZE_SPACE_ID"],
                        "api_key": os.environ["ARIZE_API_KEY"],
                    },
                )
            )
        )

    from openinference.instrumentation.langchain import LangChainInstrumentor

    if _INSTRUMENTED:
        LangChainInstrumentor().uninstrument()
    LangChainInstrumentor().instrument(tracer_provider=provider)
    _INSTRUMENTED = True
    return provider
