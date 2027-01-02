"""Bounded-cardinality Prometheus metrics registry for AIAgent v2."""

from __future__ import annotations

import hashlib

from prometheus_client import CollectorRegistry, Counter, Gauge, Histogram

_MAX_CARDINALITY_VALUES: dict[str, set[str]] = {}
_CARDINALITY_CAP = 64


def bound_label(dimension: str, raw_value: str, *, cap: int = _CARDINALITY_CAP) -> str:
    """Cap Prometheus label cardinality so dynamic tenant/user IDs cannot OOM Prometheus."""
    cleaned = str(raw_value).strip().lower()[:64] or "unknown"
    seen = _MAX_CARDINALITY_VALUES.setdefault(dimension, set())
    if cleaned in seen:
        return cleaned
    if len(seen) < cap:
        seen.add(cleaned)
        return cleaned
    bucket = int(hashlib.sha256(cleaned.encode("utf-8")).hexdigest()[:4], 16) % 8
    return f"other_{bucket}"


def reset_label_bounds() -> None:
    _MAX_CARDINALITY_VALUES.clear()


REGISTRY = CollectorRegistry(auto_describe=True)

HTTP_REQUEST_DURATION = Histogram(
    "agent_request_duration_seconds",
    "HTTP request latency",
    labelnames=("method", "route", "status"),
    registry=REGISTRY,
)
TTFT_DURATION = Histogram(
    "agent_time_to_first_token_seconds",
    "Time to first streamed token",
    labelnames=("model_alias",),
    registry=REGISTRY,
)
NODE_DURATION = Histogram(
    "agent_node_duration_seconds",
    "Orchestration node latency",
    labelnames=("node_name",),
    registry=REGISTRY,
)
TOKENS_TOTAL = Counter(
    "agent_tokens_total",
    "LLM tokens processed",
    labelnames=("model_alias", "token_type"),
    registry=REGISTRY,
)
TOKEN_COST_TOTAL = Counter(
    "agent_token_cost_total",
    "Indicative LLM token cost in USD (dashboard trend only)",
    labelnames=("model_alias", "token_type"),
    registry=REGISTRY,
)
COST_ALLOCATION_TOTAL = Counter(
    "agent_cost_allocation_total",
    "Estimated cost allocated per bounded client/department/env",
    labelnames=("client_id", "department", "env"),
    registry=REGISTRY,
)
COST_BILLING_TOTAL = Counter(
    "agent_cost_billing_total",
    "Authoritative provider/tariff cost in USD (bounded tenant label; full detail in Postgres)",
    labelnames=("client_id", "department", "env"),
    registry=REGISTRY,
)
MODEL_PROXY_FALLBACK_TOTAL = Counter(
    "agent_model_proxy_fallback_total",
    "LLM failover invocations to backup alias",
    labelnames=("model_alias", "fallback_alias"),
    registry=REGISTRY,
)
LLM_CLIENT_CACHE_TOTAL = Counter(
    "agent_llm_client_cache_total",
    "LLM router client cache outcomes",
    labelnames=("outcome",),
    registry=REGISTRY,
)
BUDGET_REJECTIONS_TOTAL = Counter(
    "agent_budget_rejections_total",
    "LLM calls rejected by BudgetGuard",
    labelnames=("scope",),
    registry=REGISTRY,
)
AGENT_REQUESTS_TOTAL = Counter(
    "agent_a2a_requests_total",
    "Sub-agent invocations by transport mode",
    labelnames=("agent", "mode", "status"),
    registry=REGISTRY,
)
A2A_SSE_PARSE_ERRORS_TOTAL = Counter(
    "agent_a2a_sse_parse_errors_total",
    "Malformed SSE frames received from remote A2A agents",
    labelnames=("agent",),
    registry=REGISTRY,
)
TOOL_EXECUTIONS_TOTAL = Counter(
    "agent_tool_executions_total",
    "Tool calls executed",
    labelnames=("tool_name", "risk_level", "status"),
    registry=REGISTRY,
)
HITL_DECISIONS_TOTAL = Counter(
    "agent_hitl_approvals_total",
    "HITL approval decisions",
    labelnames=("decision",),
    registry=REGISTRY,
)
APPROVAL_GRANTS_TOTAL = Counter(
    "agent_approval_grants_total",
    "Ed25519 HITL approval grants issued/verified",
    labelnames=("outcome",),
    registry=REGISTRY,
)
MANUAL_REVIEW_REQUIRED_TOTAL = Counter(
    "agent_manual_review_required_total",
    "Responses flagged for manual review",
    labelnames=("reason",),
    registry=REGISTRY,
)
REFLECTION_FALLBACK_TOTAL = Counter(
    "agent_reflection_fallback_total",
    "Reflector fallback escalations",
    labelnames=("reason",),
    registry=REGISTRY,
)
HITL_PENDING_GAUGE = Gauge(
    "agent_hitl_pending_approvals",
    "Cached count of pending HITL approvals (updated asynchronously)",
    registry=REGISTRY,
)
GUARDRAIL_DECISIONS_TOTAL = Counter(
    "agent_guardrail_semantic_decisions_total",
    "Guardrail outcomes",
    labelnames=("stage", "decision"),
    registry=REGISTRY,
)
GUARDRAIL_SEMANTIC_FALLBACK_TOTAL = Counter(
    "agent_guardrail_semantic_fallback_total",
    "Semantic guardrail fallback activations",
    labelnames=("reason",),
    registry=REGISTRY,
)
GUARDRAIL_SEMANTIC_DURATION = Histogram(
    "agent_guardrail_semantic_duration_seconds",
    "Semantic guardrail evaluation latency",
    registry=REGISTRY,
)
CACHE_OPERATIONS_TOTAL = Counter(
    "agent_cache_operations_total",
    "Cache lookups across prompt/semantic/rag tiers",
    labelnames=("cache", "tier", "outcome"),
    registry=REGISTRY,
)
RAG_CACHE_HITS_TOTAL = Counter("agent_rag_cache_hits_total", "RAG cache hits", registry=REGISTRY)
RAG_CACHE_MISSES_TOTAL = Counter("agent_rag_cache_misses_total", "RAG cache misses", registry=REGISTRY)
RAG_CACHE_TIER_HITS_TOTAL = Counter("agent_rag_cache_tier_hits_total", "RAG cache tier hits", labelnames=("tier",), registry=REGISTRY)
PROMPT_CACHE_HITS_TOTAL = Counter("agent_prompt_cache_hits_total", "Prompt cache hits", registry=REGISTRY)
PROMPT_CACHE_MISSES_TOTAL = Counter("agent_prompt_cache_misses_total", "Prompt cache misses", registry=REGISTRY)
PROMPT_CACHE_TIER_HITS_TOTAL = Counter("agent_prompt_cache_tier_hits_total", "Prompt cache tier hits", labelnames=("tier",), registry=REGISTRY)
RAG_RETRIEVAL_DEGRADED_TOTAL = Counter("agent_rag_retrieval_degraded_total", "RAG degraded retrievals", labelnames=("reason",), registry=REGISTRY)
RAG_DENSE_RETRIEVAL_ERRORS_TOTAL = Counter("agent_rag_dense_retrieval_errors_total", "Dense retrieval errors", registry=REGISTRY)
RAG_RERANKER_FALLBACK_TOTAL = Counter("agent_rag_reranker_fallback_total", "Reranker lexical fallback count", registry=REGISTRY)
RAG_EMBED_PROBE_ERRORS_TOTAL = Counter("agent_rag_embed_probe_errors_total", "Embedding probe failures", registry=REGISTRY)
RAG_BM25_TRUNCATIONS_TOTAL = Counter("agent_rag_bm25_truncations_total", "Lexical index truncations", registry=REGISTRY)
CHECKPOINT_PERSIST_ERRORS_TOTAL = Counter("agent_checkpoint_persist_errors_total", "Checkpointer persistence errors", registry=REGISTRY)
LTM_WRITE_ERRORS_TOTAL = Counter("agent_ltm_write_errors_total", "LTM write errors", registry=REGISTRY)
LTM_RECALL_ERRORS_TOTAL = Counter("agent_ltm_recall_errors_total", "LTM recall errors", registry=REGISTRY)
JOB_QUEUE_DEPTH = Gauge(
    "agent_chat_queue_depth",
    "Redis Streams job queue depth",
    registry=REGISTRY,
)
JOB_QUEUE_DLQ_DEPTH = Gauge(
    "agent_chat_queue_dlq_depth",
    "Redis Streams dead-letter queue depth",
    registry=REGISTRY,
)
CHAT_ACTIVE_EXECUTIONS = Gauge("agent_chat_active_executions", "Active chat executions", registry=REGISTRY)
CHAT_ASYNC_WORKERS_ALIVE = Gauge("agent_chat_async_workers_alive", "Live async queue workers", registry=REGISTRY)
CHAT_QUEUE_REJECTIONS_TOTAL = Counter("agent_chat_queue_rejections_total", "Queue rejections", labelnames=("reason",), registry=REGISTRY)
CHAT_QUEUE_WAIT_DURATION = Histogram("agent_chat_queue_wait_duration_seconds", "Admission queue wait duration", registry=REGISTRY)
RATE_LIMIT_REJECTIONS_TOTAL = Counter(
    "agent_rate_limit_rejections_total",
    "Requests rejected by rate limiter",
    labelnames=("scope",),
    registry=REGISTRY,
)
NOTIFICATION_DELIVERIES_TOTAL = Counter(
    "agent_notification_deliveries_total",
    "Outbound notification delivery outcomes",
    labelnames=("channel", "status"),
    registry=REGISTRY,
)
NOTIFICATION_DLQ_DEPTH = Gauge(
    "agent_notification_dlq_depth",
    "Current depth of the outbound notification dead-letter queue",
    registry=REGISTRY,
)
CIRCUIT_OPEN_GAUGE = Gauge(
    "agent_circuit_breaker_open",
    "Circuit breaker open state (1=open, 0=closed)",
    labelnames=("subsystem", "target"),
    registry=REGISTRY,
)
OBSERVABILITY_ERRORS_TOTAL = Counter(
    "agent_observability_errors_total",
    "Internal observability/persistence pipeline failures",
    labelnames=("component",),
    registry=REGISTRY,
)
