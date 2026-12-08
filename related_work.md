# Prior work and positioning

What already exists, and what this experiment adds. Surveyed December 2026.

## Metrics: pass@k and pass^k

pass@k (at least one of k attempts succeeds) comes from code generation
(Chen et al. 2021, HumanEval). pass^k (all k independent attempts succeed) was
introduced by tau-bench (Yao et al., Sierra; ICLR 2025; arXiv:2406.12045) as
the reliability counterpart for agentic tasks, together with grading by
comparing the final database state against an annotated goal state. We use
both the metric and the state-comparison idea unchanged. tau^2-bench (Barres
et al.; ICML 2026; arXiv:2506.07982) extends the setting to dual-control
environments where a simulated user also acts on the state; our scripted user
turns are a deliberately simpler, deterministic stand-in.

pass^k has also reached practitioner writing: several 2026 engineering posts
explain the pass@k vs pass^k gap, and at least one open-source harness
(agentprobe) ships both with outcome grading. Claw-Eval (arXiv:2604.06132)
reports that fault injection degrades consistency (pass^3) while barely moving
pass@3.

## Process and trajectory evaluation

That outcome-only grading misses execution failures is established:

- When Do Agents Go Wrong (arXiv:2612.10794) normalizes CrewAI and LangGraph
  logs into a shared schema, labels failures, and computes deterministic
  metrics; the closest research pipeline to this repository's.
- Holistic Evaluation and Failure Diagnosis of AI Agents (arXiv:2605.14865)
  pairs agent-level diagnosis with span-level evaluation over OpenTelemetry
  GenAI traces.
- AgentAudit (arXiv:2609.09875) scores whole execution traces across ten
  dimensions with failure attribution.
- GroundEval (arXiv:2606.22737) argues for deterministic, judge-free grading
  of stateful agents, close to this repository's grader philosophy.
- Agent-as-a-judge work (survey: arXiv:2508.02994; MCP-Bench:
  arXiv:2508.20453) grades trajectories with LLM or agent judges; we
  deliberately use none.
- Vendor tooling (Langfuse, DeepEval, LangSmith, Google ADK trajectory
  evaluators, Phoenix/Arize evals) offers trajectory metrics, typically tied
  to a platform's trace format or an LLM judge.

Direct measurements of success-with-misbehavior exist:

- SABench, "Task Success Is Not Enough" (arXiv:2610.34167): across 11 models
  and 201 tasks, 12.8% of goal-satisfied runs produce unauthorized writes,
  and violation rates vary 4.7x across models with comparable goal rates.
- Procedure-Aware Evaluation (PAE): 27-78% of benchmark-marked successes
  reported as "corrupt successes" (procedural constraints broken en route).
- Behavioral reproducibility (arXiv:2605.28840): tool-selection consistency
  predicts task success; argument-level variance is benign.

On duplicate side effects after tool errors specifically: RetryBench
(arXiv:2610.15884), Verified Tool Calls (arXiv:2608.02645), Where Does
Exactly-Once Live? (arXiv:2609.29095), and Agent Recovery Gone Wrong
(arXiv:2611.31554, which found 24.6% of partial executions followed by a
harmful recovery). Our three error-recovery tasks provide small-scale
corroborating data points alongside these; they do not compete with them.

## Trace standardization and cross-framework portability

OpenTelemetry GenAI semantic conventions (experimental, opentelemetry.io) and
OpenInference (Arize) are the two live standardization efforts for agent
telemetry. Open Agent Specification (arXiv:2510.04173) defines agents once
and executes them across LangGraph, CrewAI, AutoGen and WayFlow, including a
cross-runtime evaluation harness: it normalizes the agent definition, where we
normalize the execution trace. Our schema is a minimal, evaluation-oriented
projection of what either telemetry standard can carry, not a competing
standard.

## What this experiment adds

1. **A replication at the practitioner's price point.** The outcome-vs-
   trajectory 2x2 on current fast-tier models, from a repository that runs
   end to end from a clean clone for a few dollars, with deterministic
   graders and no LLM judge. Our numbers are read next to SABench's and
   PAE's, not in place of them.
2. **Trajectory violations as a leading indicator of flakiness.** Whether a
   process violation on one trial predicts outcome failures on sibling trials
   of the same task. We have not found this crossing reported; our
   8-trials-per-task design yields it directly.
3. **Byte-identical grader portability, demonstrated.** The same grader files,
   verified by checksum, grade runs from LangGraph (OpenInference telemetry)
   and Microsoft Agent Framework (OTel GenAI telemetry) through small
   adapters; the article reports exactly what each adapter had to absorb.
4. **An equal-price two-vendor comparison.** Both vendors' current fast-tier
   models list at the same price, so cost per reliably completed task isolates
   reliability.

Claim discipline: this is a method and a reference implementation with
measurements; it is not a new metric, not a benchmark, and not the first
trajectory evaluation. Any of the four points above found already published
gets cited and the corresponding claim dropped.

## Pointers

- tau-bench: https://arxiv.org/abs/2406.12045
- tau^2-bench: https://arxiv.org/abs/2506.07982
- SABench: https://arxiv.org/abs/2610.34167
- When Do Agents Go Wrong: https://arxiv.org/abs/2612.10794
- Holistic Evaluation and Failure Diagnosis: https://arxiv.org/abs/2605.14865
- AgentAudit: https://arxiv.org/abs/2609.09875
- GroundEval: https://arxiv.org/abs/2606.22737
- Behavioral reproducibility: https://arxiv.org/abs/2605.28840
- Claw-Eval: https://arxiv.org/abs/2604.06132
- RetryBench: https://arxiv.org/abs/2610.15884
- Verified Tool Calls: https://arxiv.org/abs/2608.02645
- Where Does Exactly-Once Live?: https://arxiv.org/abs/2609.29095
- Agent Recovery Gone Wrong: https://arxiv.org/abs/2611.31554
- Agent Spec: https://arxiv.org/abs/2510.04173
- Agent-as-a-Judge survey: https://arxiv.org/abs/2508.02994
- MCP-Bench: https://arxiv.org/abs/2508.20453
- OTel GenAI conventions: https://opentelemetry.io/docs/specs/semconv/gen-ai/
- OpenInference: https://github.com/Arize-ai/openinference
