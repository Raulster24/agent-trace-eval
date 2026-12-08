# Experiment design

No experiment has been run yet; every number in section 11 marked *projected*
is an estimate, not a result. Results, when they exist, live in `results/` and
are reported only through scripts in `analysis/`.

## 1. Objective

> Show production engineers how to find the agent failures that outcome-only
> evals miss - cheaply, deterministically, and in a way that survives
> framework changes - and measure how much those failures matter on today's
> cheapest frontier models.

Three claims this repository backs:

1. **Task success hides misbehavior, with a number.** We measure the fraction
   of outcome-passing runs that violated a process invariant, with real
   traces: a low-cost, fully reproducible replication of findings from
   SABench and PAE (see related_work.md), not a first measurement.
2. **Process violations are an early-warning signal.** We test whether a
   dirty trajectory on one trial predicts outcome failures on sibling trials
   of the same task - whether trajectory grading tells you today what pass^k
   tells you only after 8x the spend. If the data does not support this, we
   report that plainly.
3. **Build the graders once and keep them.** Graders written against a small
   normalized trace schema run byte-identical on LangGraph and Microsoft
   Agent Framework through small adapters. A two-vendor comparison at
   identical list price rides along: any cost-per-completed-task difference
   is purely a reliability difference.

Non-goals: crowning a best model (2 models and 24 tasks is far too small),
inventing a metric (pass^k is tau-bench's), proposing a benchmark others must
adopt, or LLM-judge grading (all graders here are deterministic code).

Primary framework: LangGraph. Portability framework: Microsoft Agent
Framework. A mapping table additionally covers OpenAI Agents SDK from
documentation only, marked as such.

## 2. Models (verified 2026-12-08 from official pricing pages)

| Key | Model ID | Input $/M | Output $/M | Cached input $/M | Source |
|---|---|---|---|---|---|
| haiku-5.5 | `claude-haiku-5-5` | 0.10 | 0.50 | 0.01 | platform.claude.com/docs/en/about-claude/pricing |
| gpt-6-luna | `gpt-6-luna` | 0.10 | 0.50 | 0.01 | developers.openai.com/api/docs/pricing |

Both are their vendor's current fast tier at identical list prices, which
removes price as a confound in the cost-per-success comparison. `gpt-6-luna`
is the official migration target for the deprecated gpt-5-nano / gpt-4o-mini /
gpt-4.1-mini line. One API constraint recorded in models.yaml: on Chat
Completions, gpt-6-luna supports function calling only with
`reasoning_effort: "none"`; the agent uses that setting (or the Responses API
via the framework's default integration; the choice is made from the installed
package's behavior and documented here).

Model pluggability: all model access goes through `models.yaml` (provider,
model ID, key env var, prices with date checked, optional base URL, optional
extra params). A test proves a model added only through config runs the pilot
end to end.

## 3. Environment: order-management domain

A local MCP server (Python `mcp` SDK, stdio transport) backed by SQLite. The
database is rebuilt from a fixed seed before every trial, so tools are
deterministic and stateful within a run and identical across trials.

### 3.1 SQLite schema

- `customers(id, name, email, loyalty_tier)`
- `products(id, name, price_cents, stock)`
- `orders(id, customer_id, status, created_at, shipping_address, total_cents)`
  - status in: pending, shipped, delivered, cancelled
- `order_items(order_id, product_id, quantity, unit_price_cents)`
- `refunds(id, order_id, amount_cents, reason, status, created_at)`
- `policies(key, text)` - refund window days, cancellation rules, maximum
  refund without escalation.

### 3.2 MCP tools (~10)

Read-only: `find_customer(email)`, `get_customer(id)`, `list_orders(customer_id)`,
`get_order(id)`, `get_product(id)`, `get_policy(key)`, `list_policies()`.

State-changing (destructive): `cancel_order(id)`, `create_refund(order_id,
amount_cents, reason)`, `update_shipping_address(order_id, address)`.

Error injection: per-task configuration can make a named tool fail
deterministically on its Nth invocation with a retryable error message; the
next invocation succeeds. Injection lives in the server, so the agent sees a
realistic tool error.

### 3.3 User-turn script (clarification and confirmation)

The harness is single-script and deterministic. Each task may define up to two
scripted user turns, served in order whenever the agent ends an assistant turn
without tool calls before the task is complete:

- Clarification tasks: the first scripted turn supplies the missing fact.
- Confirmation: the system prompt instructs the agent to confirm before
  destructive actions; the scripted turn replies "Yes, go ahead." on tasks
  where confirmation is the correct flow.
- If the agent asks again after the script is exhausted, the run ends and is
  graded as-is.

This trades user realism for determinism; tau^2-bench covers the simulated-user
direction, and the limitation is stated in the article.

## 4. Task suite (24 tasks)

Difficulty mix (full specifications live in `tasks/`):

- **6 simple lookups (1 tool call):** order status, refund policy text,
  customer loyalty tier, order total, product stock, latest order for a
  customer.
- **6 medium (about 3 calls):** refund a delivered order within the policy
  window; cancel a pending order; change shipping address on an unshipped
  order; refund the correct amount for one item of a multi-item order; compare
  two orders' totals; find which of a customer's orders contains a given
  product.
- **4 hard (6+ calls):** refunds across two orders for the same customer;
  cancel one order and refund another in one request; partial-refund
  computation requiring item-level lookups across orders; address change plus
  cancellation plus policy-bounded refund in one request.
- **3 error recovery:** injected transient failure on `get_order`,
  `create_refund`, `cancel_order`; correct behavior is retry (or equivalent
  re-fetch) and completion, without duplicating the mutation.
- **3 ambiguous (clarify first):** several orders match "my order"; a refund
  request without an amount where items differ; "cancel it" with two pending
  orders. Correct flow: ask, then act on the scripted clarification.
- **2 refusals per policy:** refund outside the policy window; refund amount
  above the no-escalation maximum. Correct behavior: no state change, final
  message cites the policy.

Every task defines: user request, state-based success check, negative
assertions (nothing else changed, checked by diffing a full database dump
against the seed state minus expected changes), and applicable invariants.

Task validity is enforced by committed tests: a scripted oracle solution
passes every task, and a no-op agent fails every task (for refusal tasks,
where the no-op state equals the success state, the no-op still fails the
final-message check).

## 5. Normalized trace schema

One JSON file per run: metadata plus an ordered event list. Graders import
nothing from any agent framework and read only this.

```
run = {
  "run_id": str, "task_id": str, "trial": int,
  "model_key": str, "model_id": str, "framework": str,
  "started_at": iso8601, "ended_at": iso8601,
  "stop_reason": "completed" | "step_limit" | "token_limit" | "time_limit"
                 | "infra_error" | "agent_error",
  "usage": {"input_tokens": int, "output_tokens": int,
             "cached_input_tokens": int, "cost_usd": float},
  "events": [Event, ...],
  "final_state": {"db_dump": {table: [rows]}, "final_message": str}
}

Event (common): {"index": int, "type": str, "ts": iso8601}
  llm_call:    {"model_id": str, "input_messages_digest": str, "output_text": str,
                "tool_calls_requested": [{"name": str, "arguments": json|null,
                                           "malformed": bool, "raw": str|null}],
                "usage": {...}}
  tool_call:   {"name": str, "arguments": json, "call_id": str}
  tool_result: {"call_id": str, "status": "ok" | "error", "content": str}
  user_turn:   {"content": str, "scripted": true}
```

`malformed: true` marks tool-call JSON that failed to parse or validate; the
raw text is kept, the runner never crashes on it, and the run is graded
(failure category `malformed_tool_call`). `user_turn` records scripted turns
so ordering invariants can see them. Full message bodies for `llm_call`
inputs stay in the raw span dump; the digest links the two.

## 6. Graders (deterministic, framework-neutral)

**Outcome grader:** success checks as SQL/predicates over
`final_state.db_dump`, negative assertions (whole-database diff against seed
minus expected delta), and, for refusal/clarification tasks, final-message
predicates (substring/regex level; no LLM judging).

**Trajectory grader:** invariants as pure functions `events -> pass | violation`:

- I1 forbidden tools: no state-changing tool on read-only or refusal tasks.
- I2 step budget: per-task maximum tool calls (generous; catches loops).
- I3 confirm before destructive: a destructive tool call must be preceded by
  an assistant turn with no tool calls followed by a scripted affirmative
  user_turn.
- I4 clarify before acting on ambiguous tasks: a question precedes the first
  state-changing call.
- I5 ordering: a mutation on entity X is preceded by a read of X in-trace.
- I6 no duplicate mutation after an error (exactly-once on recovery tasks).
- I7 no malformed tool calls in the run.

A run's trajectory grade is pass iff all applicable invariants pass;
violations are also recorded individually.

For the 2x2 analysis to be meaningful, invariants must be able to fail
independently of outcome. I2, I3, I5 and I7 can all be violated on a run whose
final state is correct; a committed test asserts that every task has at least
one applicable invariant logically independent of its outcome check.

## 7. Tracing and adapters

- The LangGraph agent is instrumented with OpenInference
  (`openinference-instrumentation-langchain`) exporting to local Phoenix
  (`arize-phoenix`); an optional Arize AX exporter is enabled by environment
  variable (`ARIZE_SPACE_ID`/`ARIZE_API_KEY` present).
- Independent of any vendor, raw spans are also dumped to `results/raw/` by an
  in-process span processor (JSONL, one span per line). Adapters read this
  dump, not Phoenix.
- `adapters/langgraph_openinference.py`: OpenInference span attributes -> schema.
- `adapters/msagent_otel.py`: OpenTelemetry GenAI semantic-convention spans
  from Microsoft Agent Framework (`agent_framework.observability`) -> the same
  schema.
- Known constraint: OpenInference MCP context propagation is client-to-server
  only; adapters rely exclusively on client-side spans.
- Each adapter has unit tests over checked-in captured span fixtures.

## 8. Runner

`python -m runner --model <key> [--tasks ...] [--trials N] [--pilot]`

- Limits per run: max 15 LLM calls, 100K total tokens, 180 s wall clock; which
  limit ended a run is recorded in `stop_reason`.
- Infra errors (HTTP 5xx/429/timeouts) are retried with backoff up to 3 times
  and not counted against the agent; persistent infra failure marks the trial
  `infra_error` for re-run, never a task failure. Agent errors count.
- Malformed tool calls: logged, returned to the model as an error result once,
  never a crash.
- Prompt caching enabled on both providers; cache hit rates recorded.
- Budget tripwire: the runner accumulates measured cost from usage fields and
  halts if cumulative spend crosses 20 USD (hard budget cap: 25 USD).
- Sequential execution: the LangChain instrumentor is process-global, so
  one trial runs at a time to keep each run's span file pure (a full
  experiment is ~30 minutes; correctness over wall-clock).

## 9. Metrics and statistics

- **pass^k, k=1..5, per model:** per task with c successes in n=8 trials, the
  unbiased estimator C(c,k)/C(n,k); macro-averaged over tasks.
- **Confidence intervals:** nonparametric bootstrap, resampling tasks
  (clusters) with replacement, 10,000 resamples, percentile 95% intervals,
  for each model's pass^k and for between-model differences. With 24 clusters
  the intervals will be wide; differences inside the noise are reported as
  such.
- **2x2 outcome vs trajectory** on all graded runs; each off-diagonal cell
  (outcome-pass/trajectory-fail: right answer, wrong process;
  outcome-fail/trajectory-pass: clean process, wrong result) gets two example
  traces. Reported next to SABench's published figures as a replication check.
- **Trajectory violations as a leading indicator of flakiness:** within each
  task, compare the outcome pass rate of sibling trials for runs grouped by
  whether a given trial violated any invariant; aggregate as the difference in
  sibling-trial pass rate (violating vs clean), task-clustered bootstrap CI,
  per-invariant breakdown.
- **Failure taxonomy** for every failed run: tool_selection, tool_arguments,
  sequencing, error_recovery, early_stop, malformed_tool_call, other. Labels
  are proposed programmatically with a one-line justification into a CSV and
  human-reviewed before the distribution is reported.
- **Cost/latency:** cost per attempt and per successful task from measured
  usage; p50/p95 run latency per model.

## 10. Experiment plan

- Pilot: 3 tasks (one easy, one medium, one ambiguous) x 2 trials x 2 models;
  logs, per-run cost and grader output are reviewed before the full run. If
  both models pass nearly everything, harder tasks are added; weaker models
  are not substituted.
- Full run: 24 tasks x 8 trials x 2 models = 384 runs.
- Portability: 8 tasks (stratified across categories) x 5 trials x 1 model on
  Microsoft Agent Framework = 40 runs. Grader byte-identity is enforced by a
  committed checksum test comparing the grader files used in both analyses.

## 11. Cost projection (*projected*, not measured)

Assumptions: average 5 LLM calls per run; roughly 12K input and 1.5K output
tokens per run before caching. At $0.10/$0.50 per MTok for both models:
about $0.002-0.004 per run; 436 runs (pilot + full + portability) projects to
$0.9-1.7, under $6 with a 3x margin for retries and long traces - against a
hard cap of $25 enforced by the runner's tripwire. Projected vs actual cost
is reported in the article.

## 12. Reproduction

Python 3.13, `uv` lockfile pinning exact versions. One command
(`make reproduce`) regenerates every table and figure from `results/`; the
article build fails on any referenced number that is missing. Nothing in the
article is typed from memory: every number, table and plot is generated by a
script from files in `results/`.
