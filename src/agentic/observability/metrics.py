"""Prometheus metrics for Agentic Platform monitoring."""

import hashlib
import threading

from prometheus_client import Counter, Gauge, Histogram

_LABEL_LOCK = threading.Lock()
_SEEN_LABELS: dict[str, set[str]] = {}


def bound_metric_label(
    label_name: str,
    value: str | None,
    *,
    max_distinct: int = 64,
    max_len: int = 48,
    default: str = "unattributed",
) -> str:
    """Bound Prometheus label cardinality and length to prevent metric explosion."""
    cleaned = str(value or default).strip().lower()[:max_len] or default
    stable = {"unattributed", "public", "development", "test", "staging", "production"}
    if cleaned in stable:
        return cleaned
    # Dynamic IDs must map to the same bounded bucket on every replica.  A
    # process-local first-seen allowlist makes cost allocation depend on pod
    # traffic order and causes label drift across the fleet.
    bucket_count = max(1, max_distinct - len(stable))
    digest = hashlib.sha256(cleaned.encode("utf-8")).hexdigest()
    return f"bucket-{int(digest[:12], 16) % bucket_count:02d}"

REQUEST_DURATION = Histogram(
    "agent_request_duration_seconds",
    "Time spent processing agent requests",
    ["component", "status"],
    buckets=(0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0, 60.0),
)

TTFT_DURATION = Histogram(
    "agent_time_to_first_token_seconds",
    "Time from request start to first streamed token (TTFT)",
    ["endpoint"],
    buckets=(0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0),
)

NODE_DURATION = Histogram(
    "agent_node_duration_seconds",
    "Time spent processing individual graph nodes",
    ["node_name"],
    buckets=(0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0),
)

TOKENS_TOTAL = Counter(
    "agent_tokens_total",
    "Total tokens consumed by agent components",
    ["model_alias", "token_type"],
)

HITL_APPROVALS_TOTAL = Counter(
    "agent_hitl_approvals_total",
    "Human-in-the-loop approval actions",
    ["decision", "risk_level"],
)

HITL_PENDING_APPROVALS = Gauge(
    "agent_hitl_pending_approvals",
    "Number of executions currently paused waiting for human approval",
)

A2A_REQUESTS_TOTAL = Counter(
    "agent_a2a_requests_total",
    "Total A2A RPC requests dispatched",
    ["caller", "target_agent", "status"],
)

TOOL_EXECUTION_TOTAL = Counter(
    "agent_tool_executions_total",
    "Total MCP tool invocations",
    ["tool_name", "status"],
)

# Caching Metrics
RAG_CACHE_HITS_TOTAL = Counter(
    "agent_rag_cache_hits_total",
    "Total cache hits for RAG queries",
)

RAG_CACHE_TIER_HITS_TOTAL = Counter(
    "agent_rag_cache_tier_hits_total",
    "Total cache hits for RAG queries broken down by cache tier",
    ["tier"],
)

RAG_CACHE_MISSES_TOTAL = Counter(
    "agent_rag_cache_misses_total",
    "Total cache misses for RAG queries",
)

PROMPT_CACHE_HITS_TOTAL = Counter(
    "agent_prompt_cache_hits_total",
    "Total cache hits for Prompt completions",
    ["model_alias"],
)

PROMPT_CACHE_TIER_HITS_TOTAL = Counter(
    "agent_prompt_cache_tier_hits_total",
    "Total cache hits for Prompt completions broken down by cache tier",
    ["model_alias", "tier"],
)

PROMPT_CACHE_MISSES_TOTAL = Counter(
    "agent_prompt_cache_misses_total",
    "Total cache misses for Prompt completions",
    ["model_alias"],
)

LTM_WRITE_ERRORS_TOTAL = Counter(
    "agent_ltm_write_errors_total",
    "Total write errors encountered in Long Term Store",
    ["backend"],
)

LTM_RECALL_ERRORS_TOTAL = Counter(
    "agent_ltm_recall_errors_total",
    "Optional long-term-memory recall failures surfaced during planning",
    ["reason"],
)

# --- Guardrail, fallback, persistence, cost, and approval metrics ----------

GUARDRAIL_SEMANTIC_FALLBACK_TOTAL = Counter(
    "agent_guardrail_semantic_fallback_total",
    "Semantic guardrail evaluations that fell back because the judge was unavailable",
    ["mode"],
)

GUARDRAIL_SEMANTIC_DECISIONS_TOTAL = Counter(
    "agent_guardrail_semantic_decisions_total",
    "Semantic guardrail decisions by execution path and outcome",
    ["path", "outcome"],
)

GUARDRAIL_SEMANTIC_DURATION = Histogram(
    "agent_guardrail_semantic_duration_seconds",
    "Wall-clock latency of semantic guardrail checks",
    ["path"],
    buckets=(0.01, 0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0),
)

LLM_CLIENT_CACHE_TOTAL = Counter(
    "agent_llm_client_cache_total",
    "Per-alias LLM client lookups served from cache (hit) or rebuilt (miss)",
    ["result"],
)

REFLECTION_FALLBACK_TOTAL = Counter(
    "agent_reflection_fallback_total",
    "Reflector evaluations that could not use the LLM judge",
    ["reason"],
)

MANUAL_REVIEW_REQUIRED_TOTAL = Counter(
    "agent_manual_review_required_total",
    "Runs routed to manual review because outputs could not be verified",
    ["reason"],
)

CHECKPOINT_PERSIST_ERRORS_TOTAL = Counter(
    "agent_checkpoint_persist_errors_total",
    "Checkpoint persistence failures",
    ["backend", "operation"],
)

RAG_EMBED_PROVIDER = Gauge(
    "agent_rag_embed_provider_info",
    "Embedding provider selected at retriever construction (1 = selected)",
    ["type"],
)

RAG_RERANKER_MODE = Gauge(
    "agent_rag_reranker_mode_info",
    "Reranker mode selected (1 = selected)",
    ["mode"],
)

TOKEN_COST_TOTAL = Counter(
    "agent_token_cost_total",
    "Estimated token cost in USD",
    ["model_alias", "token_type"],
)

COST_ALLOCATION_TOTAL = Counter(
    "agent_cost_allocation_total",
    "Estimated token cost attributed to client, department and environment",
    ["client_id", "department", "env"],
)

COST_BILLING_TOTAL = Counter(
    "agent_cost_billing_total",
    "Billing-grade token cost (LiteLLM reported or tariff) for the verified billing identity",
    ["client_id", "department", "env"],
)

APPROVAL_GRANTS_TOTAL = Counter(
    "agent_approval_grants_total",
    "Signed HITL approval grants issued, verified or rejected",
    ["outcome"],
)

RATE_LIMIT_REJECTIONS_TOTAL = Counter(
    "agent_rate_limit_rejections_total",
    "Requests rejected by rate or token quota limits",
    ["layer"],
)

OBSERVABILITY_ERRORS_TOTAL = Counter(
    "agent_observability_errors_total",
    "Self-failures of observability subsystems",
    ["component"],
)

MODEL_PROXY_FALLBACK_TOTAL = Counter(
    "agent_model_proxy_fallback_total",
    "Requests transparently routed to a fallback model by LiteLLM proxy",
    ["requested_alias", "observed_model"],
)

CHAT_QUEUE_DEPTH = Gauge(
    "agent_chat_queue_depth",
    "Number of chat requests currently waiting in the execution queue",
)

CHAT_ACTIVE_EXECUTIONS = Gauge(
    "agent_chat_active_executions",
    "Number of chat graph executions currently active",
)

CHAT_QUEUE_WAIT_DURATION = Histogram(
    "agent_chat_queue_wait_duration_seconds",
    "Time spent waiting in the chat execution queue before running",
    buckets=(0.01, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0, 60.0),
)

CHAT_QUEUE_REJECTIONS_TOTAL = Counter(
    "agent_chat_queue_rejections_total",
    "Chat requests rejected by queue admission control or wait timeout",
    ["reason"],
)

CHAT_ASYNC_WORKERS_ALIVE = Gauge(
    "agent_chat_async_workers_alive",
    "Number of live async chat worker tasks",
)

# --- Outbound notification & webhook alerting metrics -----------------------

NOTIFICATION_ENQUEUED_TOTAL = Counter(
    "agent_notification_enqueued_total",
    "Total notification events accepted into the outbound queue",
    ["event_type", "severity"],
)

NOTIFICATION_DELIVERIES_TOTAL = Counter(
    "agent_notification_deliveries_total",
    "Outbound notification delivery outcomes per channel and event type",
    ["channel", "status", "event_type"],
)

NOTIFICATION_DELIVERY_DURATION = Histogram(
    "agent_notification_delivery_duration_seconds",
    "Wall-clock latency of outbound notification webhook requests",
    ["channel", "status"],
    buckets=(0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0),
)

NOTIFICATION_QUEUE_DEPTH = Gauge(
    "agent_notification_queue_depth",
    "Number of pending notifications waiting in the outbound stream",
)

NOTIFICATION_DLQ_DEPTH = Gauge(
    "agent_notification_dlq_depth",
    "Number of failed notifications stored in the dead-letter stream",
)

NOTIFICATION_CHANNEL_CIRCUIT_OPEN = Gauge(
    "agent_notification_channel_circuit_open",
    "Whether a notification channel circuit breaker is currently open (1=open, 0=closed)",
    ["channel"],
)
