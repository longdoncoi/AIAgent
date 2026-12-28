# Trace one request

- Correlate a sanitized request ID and `traceparent` across API, A2A and MCP. Apply `redact_trace_payload` before LangSmith exports or dataset sync.
- For latency compare the same route, step and load against [SLOs](../../docs/slos.md). Separate fast path, queue delay, time to first token and completion.
- For inference inspect `agent_tokens_total` and `agent_model_proxy_fallback_total` against the actual returned model. Separate bounded allocation metrics from verified billing identities.
- For approvals compare durable pending records with the exposed gauge after interruption, replay and completion. Replays must not inflate counts.
- Keep `deploy/monitoring/alerts.yaml` aligned with `deploy/k8s/monitoring.yaml`. Exercise the alert expression and its recovery condition.
- For quality regressions use [eval gates](../../.agents/skills/eval-quality-gates/SKILL.md). Include empty retrieval, valid abstention and benign controls. Use [PRR](../reviews/REVIEW.md) only for release evidence.
