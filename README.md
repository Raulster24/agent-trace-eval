# agent-trace-eval

Right answer, wrong process: measuring where outcome grading and trajectory
grading disagree on tool-using agents, with pass^k reliability and a
framework-agnostic grading method (working title).

**Status: design phase.** See [DESIGN.md](DESIGN.md) for the experiment design
and [related_work.md](related_work.md) for positioning. No experiments have
been run yet; nothing in this repository reports results.

## Layout

```
env/        MCP server + SQLite seed (order-management domain)
tasks/      24 task definitions: request, success checks, negative assertions, invariants
agents/     agent implementations (LangGraph; Microsoft Agent Framework for portability)
adapters/   native trace formats -> normalized schema
graders/    outcome + trajectory graders (import nothing from any agent framework)
runner/     python -m runner --model <key>
analysis/   pass^k, bootstrap CIs, 2x2 table, failure taxonomy, cost/latency
results/    raw spans, normalized traces, graded output, analysis products
article/    the article, built from results/
tests/      task validation, adapter and grader unit tests
```

## Evaluate your own model

(Will be written in Phase 2; models are configured in `models.yaml` only, and
any OpenAI-compatible endpoint is supported through `base_url`.)

## Secrets

API keys live in `.env` (gitignored, chmod 600). Nothing in this repository
contains credentials.
