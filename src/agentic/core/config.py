"""Application configuration using Pydantic Settings."""

import base64
import hashlib
import os
import secrets
from contextlib import suppress
from functools import lru_cache
from ipaddress import ip_address
from pathlib import Path
from typing import Annotated, Any, Literal
from urllib.parse import urlparse

from pydantic import Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict

Environment = Literal["development", "test", "staging", "production"]
ServiceRole = Literal["all", "api", "worker", "agent", "mcp", "maintenance"]


class Settings(BaseSettings):
    """Centralized environment and configuration settings."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Base Paths
    project_root: Path = Field(default_factory=lambda: Path(__file__).resolve().parents[3])
    # All mutable runtime data belongs on the mounted volume, never beside the
    # source tree.  Development keeps the historical project-relative default.
    data_root: Path | None = None

    # API Configuration
    host: str = "0.0.0.0"
    port: int = 8000
    # Required: a missing ENVIRONMENT must never silently downgrade production
    # guards to development defaults. Test/CI entrypoints set ENVIRONMENT=test.
    environment: Environment
    # Workload-aware validation prevents broad, shared production Secrets.
    service_role: ServiceRole = "all"
    log_level: str = "INFO"
    debug: bool = True
    allowed_origins: list[str] = Field(
        default_factory=lambda: [
            "http://localhost:3000",
            "http://localhost:8000",
            "http://127.0.0.1:3000",
            "http://127.0.0.1:8000",
        ]
    )

    # Model Serving & Gateway
    litellm_base_url: str = "http://localhost:4000/v1"
    litellm_api_key: str = "sk-dummy-key"
    default_reasoning_model: str = "reasoning-llm"
    default_fast_model: str = "fast-llm"
    default_coding_model: str = "coding-llm"
    default_embedding_model: str = "text-embedding-bge"
    default_embedding_dim: int = 1024
    embedding_request_timeout_seconds: float = Field(default=10.0, ge=0.1, le=120.0)
    embedding_max_retries: int = Field(default=2, ge=0, le=10)

    # Direct Inference Endpoints (fallback / standalone)
    vllm_base_url: str = "http://localhost:8001/v1"
    llama_chat_base_url: str = "http://localhost:8080/v1"
    llama_embed_base_url: str = "http://localhost:8081/v1"

    # A2A Sub-Agents Endpoints & Resilience
    a2a_chat_agent_url: str = "http://localhost:9100/a2a"
    a2a_rag_agent_url: str = "http://localhost:9101/a2a"
    a2a_coding_agent_url: str = "http://localhost:9102/a2a"
    a2a_max_retries: int = 3
    a2a_retry_backoff_base_seconds: float = 0.5
    a2a_retry_backoff_max_seconds: float = 4.0
    a2a_max_concurrent_requests: int = 100
    # Per-step streaming deadline. A single hardcoded value forced every
    # deployment to the same budget; long-running coding steps need a knob.
    a2a_call_timeout_seconds: float = Field(default=60.0, gt=0.0, le=1800.0)
    # Coding steps can legitimately spend the full sandbox execution budget
    # (60s+) inside one step. Per-agent overrides avoid a single global
    # deadline that cuts long-running code execution off mid-flight.
    a2a_step_timeout_overrides: dict[str, float] = Field(
        default_factory=lambda: {"coding": 300.0}
    )

    # MCP Tool Servers
    mcp_code_exec_url: str = "http://localhost:9001/mcp"
    mcp_repo_url: str = "http://localhost:9002/mcp"
    mcp_web_search_url: str = "http://localhost:9003/mcp"
    mcp_transport: Literal["sse", "streamable-http"] = "streamable-http"
    # Short-lived managers (unit/integration harnesses) must keep the AnyIO
    # cancel scope in the task that opened it. Production managers use the
    # pooled session lifecycle and are closed by the application lifespan.
    mcp_ephemeral_sessions: bool = False
    # Extra Host headers accepted by the MCP DNS-rebinding guard. Service URLs
    # below are always included automatically; set MCP_ALLOWED_HOSTS as a
    # comma-separated list for additional ingress/service names.
    mcp_allowed_hosts: Annotated[list[str], NoDecode] = Field(default_factory=list)

    # Storage & Checkpointing
    postgres_uri: str = "postgresql://postgres:postgres@localhost:5432/agentic_db"
    postgres_migration_uri: str | None = None
    auto_run_migrations: bool = False
    # Billing ledger: Postgres for chargeback; "local" is a dev/test buffer only.
    billing_ledger_backend: Literal["auto", "postgres", "local"] = "auto"
    billing_ledger_batch_size: int = Field(default=200, ge=1, le=5000)
    billing_ledger_flush_interval_seconds: float = Field(default=5.0, gt=0.0, le=300.0)
    llm_billing_price_table_path: Path | None = None
    enforce_rag_rbac: bool = False
    use_postgres_checkpoint: bool = False  # Set true if postgres is active; fallback to MemorySaver
    use_redis_checkpoint: bool = False  # Set true if Redis checkpointer is active
    redis_checkpoint_ttl_seconds: int = 86400 * 7  # 7 days
    thread_registry_ttl_seconds: int = Field(default=86400 * 30, ge=60)
    # Explicit backend selection avoids pytest-runtime test seams: tests and
    # local development select ``local``; strict environments must use Redis.
    thread_registry_backend: Literal["auto", "redis", "local"] = "auto"
    # Distributed per-thread execution lease. The lease prevents two API pods
    # from advancing the same LangGraph checkpoint concurrently; it is renewed
    # in the background for the lifetime of the request/stream.
    thread_lease_ttl_seconds: int = Field(default=90, ge=10)
    thread_lease_renew_interval_seconds: float = Field(default=30.0, ge=1.0)
    checkpoint_hmac_secret: str | None = None
    checkpoint_hmac_previous_secrets: list[str] = Field(default_factory=list)
    allow_legacy_unsigned_checkpoints: bool = False
    qdrant_host: str = "localhost"
    qdrant_port: int = 6333
    qdrant_api_key: str | None = None
    enable_qdrant: bool = False
    qdrant_collection_name: str = "agentic_knowledge"
    qdrant_shard_number: int = 1
    qdrant_replication_factor: int = 1
    qdrant_write_consistency_factor: int = 1

    # Knowledge Graph (Neo4j / NetworkX)
    enable_knowledge_graph: bool = False
    # Persist the NetworkX fallback graph in state Redis instead of a pod-local
    # JSON file. ``auto`` tries Redis and falls back to local outside strict envs.
    rag_kg_persist_backend: Literal["auto", "redis", "local"] = "auto"
    neo4j_url: str = "bolt://localhost:7687"
    neo4j_user: str = "neo4j"
    neo4j_password: str = "agentic_neo4j_password"

    # Temporal Orchestration
    temporal_host: str = "localhost:7233"
    temporal_namespace: str = "default"
    temporal_task_queue: str = "agentic-tasks"
    temporal_tls_enabled: bool = False
    # Optional dedicated secret for Temporal payload encryption. When unset the
    # codec derives a stable key from ``checkpoint_signing_key``.
    temporal_payload_encryption_key: str | None = None
    use_temporal_dispatch: bool = False
    temporal_max_concurrent_activities: int = Field(default=100, ge=1, le=2000)
    temporal_max_concurrent_workflow_tasks: int = Field(default=100, ge=1, le=2000)

    # Chat Concurrency Queue & Connection Pooling
    chat_queue_enabled: bool = True
    chat_queue_backend: Literal["auto", "redis", "local"] = "auto"
    chat_max_concurrent_executions: int = Field(default=100, ge=1, le=2000)
    chat_max_queue_depth: int = Field(default=1000, ge=1, le=50000)
    chat_queue_wait_timeout_seconds: float = Field(default=60.0, gt=0.0, le=600.0)
    # A HITL resume can collide with another worker holding the thread lease or
    # with a momentarily full queue. Retry those transient conditions instead
    # of failing the approval permanently.
    approval_resume_max_retries: int = Field(default=3, ge=0, le=10)
    approval_resume_retry_base_seconds: float = Field(default=2.0, gt=0.0, le=60.0)
    chat_queue_heartbeat_interval_seconds: float = Field(default=2.0, ge=0.1, le=30.0)
    chat_async_job_ttl_seconds: int = Field(default=3600, ge=60, le=86400 * 7)
    # Pending HITL approvals must outlive the checkpoint TTL. Reusing the
    # one-hour async-job TTL erased the reviewer's queue while the paused graph
    # (7-day checkpoint) was still resumable.
    approval_pending_ttl_seconds: int = Field(
        default=86400 * 7, ge=300, le=86400 * 30
    )
    chat_async_worker_concurrency: int = Field(default=20, ge=1, le=500)
    pg_checkpointer_pool_max_size: int = Field(default=50, ge=2, le=500)
    # Harnesses that create a checkpointer per test need a client bound to the
    # current event loop; production keeps the shared async pool.
    checkpoint_async_force_new: bool = False
    # Hermetic harnesses run migrations against an ephemeral local database
    # that may not answer a TCP probe; production keeps verification enabled.
    migration_skip_reachability_check: bool = False
    redis_pool_max_connections: int = Field(default=300, ge=10, le=5000)
    llm_http_max_connections: int = Field(default=400, ge=10, le=5000)

    # Authentication & Security
    # Never ship a known HMAC/JWT secret. When unset (local development only),
    # generate a per-process random value so forged tokens cannot outlive the
    # process. Strict environments verify JWTs exclusively through JWKS.
    # Explicit opt-in for hardcoded test principals; production/staging reject it.
    enable_test_auth_tokens: bool = False
    jwt_secret_key: str = Field(default_factory=lambda: secrets.token_urlsafe(48))
    jwt_algorithm: str = "HS256"
    jwt_jwks_url: str | None = None
    jwt_allowed_algorithms: list[str] = Field(default_factory=lambda: ["HS256", "RS256", "ES256"])
    jwt_revocation_check: bool = True
    require_authentication: bool = True
    enable_docker_sandbox: bool = True
    s2s_internal_token: str = "agentic-internal-s2s-token-2026"
    s2s_accepted_tokens: list[str] = Field(default_factory=list)
    s2s_service_tokens: dict[str, str] = Field(default_factory=dict)
    s2s_service_name: str = "supervisor"
    mcp_allowed_callers: list[str] = Field(
        default_factory=lambda: ["supervisor", "chat-agent", "rag-agent", "coding-agent", "temporal-worker"]
    )
    # Per-service tenant binding for the MCP trust boundary. When configured,
    # a caller may only assert tenants listed for its authenticated service
    # identity; the header alone is never trusted.
    mcp_service_tenants: dict[str, list[str]] = Field(default_factory=dict)
    # Optional explicit service->agent mapping. When unset, a service identity
    # such as ``coding-agent``/``coding_agent`` is normalized to the matching
    # entry in ``policies.yaml`` ``agent_allowlist`` and enforced server-side.
    mcp_service_agents: dict[str, str] = Field(default_factory=dict)
    require_tool_call_approval: bool = False
    web_search_api_url: str | None = None
    web_search_api_key: str | None = None
    # Legacy development-only seed. Production uses an asymmetric keypair:
    # private key only in the API/supervisor, public key in agents and MCP.
    approval_signing_key: str | None = None
    approval_private_key: str | None = None
    approval_public_key: str | None = None
    approval_key_id: str | None = None
    approval_previous_public_keys: dict[str, str] = Field(default_factory=dict)
    # Narrowly scoped key for delegated workers (Temporal maintenance) that
    # must sign a fresh envelope on every retry. Never accepted as an approval
    # grant; verifiers trust it only for A2A transport identity.
    delegated_worker_private_key: str | None = None
    delegated_worker_public_key: str | None = None
    delegated_worker_key_id: str | None = None
    # Must exceed the longest normal sub-agent/Temporal activity timeout (180s).
    approval_grant_ttl_seconds: int = 300
    jwt_audience: str = "agentic-api"
    jwt_issuer: str = "agentic-platform"
    # CIDRs of trusted reverse proxies. X-Forwarded-For is ignored entirely
    # unless the direct peer is in this list.
    trusted_proxies: list[str] = Field(default_factory=list)
    enable_mtls: bool = False
    mtls_cert_path: str | None = None
    mtls_key_path: str | None = None
    mtls_ca_cert_path: str | None = None
    rate_limit_per_minute: int = 120
    ip_rate_limit_per_minute: int = 1200
    token_rate_limit_per_minute: int = 100_000
    enable_token_rate_limit: bool = True
    rate_limit_degraded_local_fallback: bool = False
    redis_url: str = "redis://localhost:6379/0"
    # Dedicated Redis for durable/security state (nonces, thread registry, checkpoints)
    # configured with noeviction; defaults to redis_url when unset.
    redis_state_url: str | None = None
    enable_redis_rate_limit: bool = False
    enable_redis_cache: bool = False
    enable_k8s_sandbox: bool = False
    allow_host_code_execution: bool = False
    allow_local_agent_fallback: bool = False
    use_remote_mcp: bool = True
    k8s_sandbox_namespace: str = "agentic-sandbox"
    k8s_sandbox_runtime_class: str = "gvisor"

    # Caching Architecture (RAG, Prompt, KV Prefix)
    enable_rag_cache: bool = True
    rag_min_score_threshold: float = Field(default=0.05, ge=0.0, le=1.0)
    rag_min_keep_threshold: float = Field(default=0.02, ge=0.0, le=1.0)
    rag_cache_ttl_seconds: int = 3600
    ingestion_batch_size: int = Field(default=64, ge=1, le=1024)
    # Cross-pod ingestion lock acquisition and TTL are deployment-dependent:
    # a large re-embedding job needs a longer lease than a small corpus.
    rag_ingestion_lock_timeout_seconds: float = Field(default=60.0, gt=0.0, le=3600.0)
    rag_ingestion_lock_ttl_seconds: int = Field(default=120, ge=30, le=86_400)
    enable_prompt_cache: bool = True
    prompt_cache_ttl_seconds: int = 3600
    enable_kv_cache_prefix_optimization: bool = True
    cache_max_entries: int = 2048
    enable_semantic_cache: bool = True
    semantic_cache_default_threshold: float = 0.92
    # Hybrid retrieval fusion weights (vector / lexical / knowledge graph)
    rag_vector_weight: float = 0.40
    rag_lexical_weight: float = 0.30
    rag_kg_weight: float = 0.30
    # Bound lexical-index memory per tenant.  Qdrant remains the authoritative
    # large-corpus retrieval path; BM25 is a bounded lexical accelerator.
    rag_bm25_max_nodes: int = Field(default=10_000, ge=100, le=1_000_000)
    rag_bm25_max_tenant_cache_entries: int = Field(default=8, ge=1, le=128)
    # Bound the stateless Qdrant scroll used as a lexical fallback. Without a
    # cap, a payloadless collection could scan every point on each query.
    rag_lexical_scan_max_points: int = Field(default=10_000, ge=500, le=1_000_000)
    # Hard ceiling for generation; also used by the token quota estimator.
    max_output_tokens: int = 4096
    # Explicit provider timeouts/retries replace environment-based heuristics:
    # tests set short values in their fixture, operators tune production.
    llm_request_timeout_seconds: float = Field(default=60.0, gt=0.0, le=600.0)
    llm_max_retries: int = Field(default=2, ge=0, le=10)
    # Embedding service is a required dependency in production.
    require_embedding_service: bool = False
    require_neural_reranker: bool = False
    # Multilingual cross-encoder: bge-reranker-base is English-centric and
    # scored Vietnamese short words poorly. Operators can pin a comparable
    # model, but the default must be multilingual.
    rag_reranker_model: str = "BAAI/bge-reranker-v2-m3"
    rag_default_tenant_id: str = "public"
    rag_include_public_corpus: bool = False
    allow_sample_rag_data: bool = False
    semantic_cache_domain_thresholds: dict[str, float] = {
        "legal": 0.96,
        "finance": 0.96,
        "compliance": 0.96,
        "security": 0.97,
        "medical": 0.97,
        "coding": 0.94,
        "technical": 0.93,
        "general": 0.93,
        "chat": 0.90,
    }

    # Safety & Guardrails
    enable_guardrails: bool = True
    data_retention_interval_seconds: int = Field(default=3600, ge=60, le=86400)
    ltm_retention_days: int = Field(default=90, ge=1, le=3650)
    checkpoint_retention_seconds: int = Field(default=7 * 24 * 3600, ge=3600, le=365 * 24 * 3600)
    pii_redaction_enabled: bool = True
    tenant_input_pii_masking_disabled: list[str] = Field(
        default_factory=list,
        description="Tenant IDs permitted to pass raw PII (e.g. email) in input for lookup tasks.",
    )
    stream_hold_chars: int = (
        48  # Sliding window chars to prevent sliced PII/secrets across SSE chunks
    )
    max_execution_timeout_seconds: int = 60
    # Wall-clock budget for one full supervisor graph run (planner + all steps).
    # Individual tool calls are bounded by ``max_execution_timeout_seconds``;
    # this bound stops a stalled provider call from pinning a worker slot and
    # the thread lease forever.
    graph_execution_timeout_seconds: int = Field(default=600, ge=10, le=3600)
    # Semantic safety is fail-closed, so the judge timeout must stay above
    # normal gateway latency or strict environments reject healthy requests.
    semantic_guardrail_timeout_seconds: float = Field(default=8.0, ge=0.1, le=10.0)
    semantic_guardrail_cache_ttl_seconds: int = Field(default=60, ge=0, le=3600)
    semantic_guardrail_cache_max_entries: int = Field(default=2048, ge=64, le=100_000)
    # Dedicated LiteLLM alias so the judge has its own token budget/quota and
    # does not compete with the user-facing fast model at peak load.
    semantic_guardrail_model_alias: str = "guardrail-llm"
    # Optional secondary judge alias used when the primary alias is failing.
    semantic_guardrail_fallback_alias: str | None = None
    semantic_guardrail_suspicious_only: bool = Field(
        default=True,
        description="Skip the semantic judge LLM hop for clearly benign queries when True.",
    )
    # Open the judge circuit after this many consecutive failures and skip the
    # LLM for the cooldown; this prevents one dead alias from adding its full
    # timeout to every request in the pod.
    semantic_guardrail_failure_threshold: int = Field(default=3, ge=1, le=100)
    semantic_guardrail_circuit_cooldown_seconds: float = Field(
        default=30.0, ge=1.0, le=600.0
    )
    # LangGraph supersteps per request. A 12-step sequential plan can consume
    # ~2 supersteps per step (HITL + dispatch), so the LangGraph default of 25
    # raises GraphRecursionError before MAX_PLAN_STEPS is exhausted.
    graph_recursion_limit: int = Field(default=64, ge=25, le=512)
    require_model_gateway_ready: bool = False
    fast_heuristic_planner: bool = False
    enable_chat_fast_path: bool = True

    # DeepEval & Advanced Quality Benchmarking
    eval_generator_model: str = "fast-llm"
    eval_judge_model: str = "reasoning-llm"
    eval_require_distinct_judge: bool = True
    eval_profile: Literal["core", "full"] = "full"
    eval_max_concurrency: int = Field(default=4, ge=1, le=32)
    eval_max_retries: int = Field(default=3, ge=0, le=10)
    eval_groundedness_threshold: float = 0.85
    eval_faithfulness_threshold: float = 0.85
    eval_routing_threshold: float = 0.95
    # Hard runtime ceilings for quality evaluation. A release gate must never
    # wait forever on a half-open model endpoint or a stalled evaluator.
    eval_smoke_sample_timeout_seconds: float = Field(default=15.0, gt=0.0, le=120.0)
    eval_release_sample_timeout_seconds: float = Field(default=180.0, gt=0.0, le=600.0)
    eval_release_stage_timeout_seconds: float = Field(default=1800.0, ge=30.0, le=7200.0)

    # Promptfoo CLI / container integration (isolated from runtime images)
    promptfoo_bin: str = ""
    promptfoo_docker_image: str = ""
    promptfoo_enabled_in_release: bool = True

    # RAGAS Framework Quality Gate Thresholds
    ragas_faithfulness_threshold: float = 0.80
    ragas_answer_relevance_threshold: float = 0.80
    ragas_context_precision_threshold: float = 0.75
    ragas_context_recall_threshold: float = 0.75

    # Observability, OpenTelemetry, Langfuse & LangSmith
    # Development/test tracing is opt-in to avoid retrying a nonexistent local
    # collector. Production forces this on and K8s supplies the OTLP endpoint.
    enable_tracing: bool = False
    otel_service_name: str = "agentic-platform"
    otel_service_version: str = "0.1.0"
    otel_resource_attributes: str = ""
    otel_logs_exporter_enabled: bool = False
    otel_metrics_exporter_enabled: bool = False
    # Never attach raw prompts/completions to OTel spans in strict environments.
    otel_hide_llm_io: bool = True
    langchain_tracing_v2: bool = False
    langchain_api_key: str | None = None
    langchain_project: str = "agentic-platform"
    langchain_endpoint: str = "https://api.smith.langchain.com"
    langsmith_otel_endpoint: str = "https://api.smith.langchain.com/otel"
    langfuse_enabled: bool = False
    langfuse_public_key: str | None = None
    langfuse_secret_key: str | None = None
    langfuse_otel_endpoint: str = "https://cloud.langfuse.com/api/public/otel"
    otel_exporter_otlp_endpoint: str = "http://localhost:4317"
    otel_exporter_insecure: bool = True
    enable_prometheus: bool = True
    prometheus_port: int = 9090
    # Optional bearer token for the /metrics scrape endpoints. Strict
    # environments fail closed when neither this token nor a mesh-level
    # NetworkPolicy/AuthorizationPolicy protects the scrape surface.
    metrics_auth_token: str | None = None

    # Notifications & Alerting Webhooks (Slack, Telegram, Zalo)
    notifications_enabled: bool = False
    notifications_consumer_enabled: bool = True
    notification_locale: Literal["vi", "en"] = "vi"
    notification_default_min_severity: Literal["info", "warning", "critical"] = "warning"
    notification_dedup_ttl_seconds: int = Field(default=300, ge=0, le=86400)
    notification_max_retries: int = Field(default=5, ge=0, le=10)
    notification_http_timeout_seconds: float = Field(default=8.0, gt=0.5, le=30.0)
    notification_stream_key: str = "agentic:notifications:stream"
    notification_dlq_key: str = "agentic:notifications:dlq"
    notification_dlq_maxlen: int = Field(default=5000, ge=100, le=100_000)
    notification_stream_maxlen: int = Field(default=10_000, ge=100, le=200_000)
    notification_public_app_url: str | None = None

    # Alertmanager inbound webhook bridge (internal-only)
    alertmanager_webhook_enabled: bool = False
    alertmanager_webhook_token: SecretStr | None = None

    # Slack Incoming Webhook
    slack_notifications_enabled: bool = False
    slack_webhook_url: SecretStr | None = None
    slack_min_severity: Literal["info", "warning", "critical"] = "info"
    slack_rate_limit_per_second: float = Field(default=1.0, gt=0.05, le=5.0)
    slack_allowed_hosts: list[str] = Field(
        default_factory=lambda: ["hooks.slack.com", "hooks.slack-gov.com"]
    )

    # Telegram Bot API
    telegram_notifications_enabled: bool = False
    telegram_bot_token: SecretStr | None = None
    telegram_chat_id: str | None = None
    telegram_message_thread_id: int | None = None
    telegram_api_base_url: str = "https://api.telegram.org"
    telegram_min_severity: Literal["info", "warning", "critical"] = "warning"
    telegram_rate_limit_per_minute: int = Field(default=20, ge=1, le=600)

    # Zalo (Bot API or Official Account v3)
    zalo_notifications_enabled: bool = False
    zalo_mode: Literal["bot", "oa_v3"] = "bot"
    zalo_bot_token: SecretStr | None = None
    zalo_chat_id: str | None = None
    zalo_bot_api_base_url: str = "https://bot-api.zaloplatforms.com"
    zalo_oa_access_token: SecretStr | None = None
    zalo_oa_refresh_token: SecretStr | None = None
    zalo_oa_app_id: str | None = None
    zalo_oa_app_secret: SecretStr | None = None
    zalo_oa_recipient_id: str | None = None
    zalo_oa_api_base_url: str = "https://openapi.zalo.me"
    zalo_oa_oauth_url: str = "https://oauth.zaloapp.com/v4/oa/access_token"
    zalo_min_severity: Literal["info", "warning", "critical"] = "critical"
    zalo_rate_limit_per_second: float = Field(default=1.0, gt=0.05, le=10.0)

    @field_validator("environment", mode="before")
    @classmethod
    def normalize_environment(cls, value: Any) -> Any:
        """Normalize the environment label so a typo cannot disable prod guards."""
        if isinstance(value, str):
            return value.strip().lower()
        return value

    @field_validator("mcp_allowed_hosts", mode="before")
    @classmethod
    def split_mcp_allowed_hosts(cls, value: object) -> object:
        """Accept comma-separated MCP_ALLOWED_HOSTS values from the environment."""
        if isinstance(value, str):
            return [item.strip() for item in value.split(",") if item.strip()]
        return value

    @field_validator(
        "approval_private_key",
        "approval_public_key",
        "delegated_worker_private_key",
        "delegated_worker_public_key",
    )
    @classmethod
    def validate_approval_key_encoding(cls, value: str | None) -> str | None:
        """Reject malformed Ed25519 material during process startup."""
        if value is None:
            return None
        encoded = value.removeprefix("base64:").strip()
        try:
            raw = base64.urlsafe_b64decode(encoded + "=" * (-len(encoded) % 4))
        except Exception as exc:
            raise ValueError("approval Ed25519 keys must be URL-safe base64") from exc
        if len(raw) != 32:
            raise ValueError("approval Ed25519 keys must encode exactly 32 bytes")
        return encoded

    @field_validator("approval_previous_public_keys")
    @classmethod
    def validate_previous_approval_keys(cls, value: dict[str, str]) -> dict[str, str]:
        """Validate rotated Ed25519 previous public keys keyed by kid."""
        normalized: dict[str, str] = {}
        for kid, key_val in (value or {}).items():
            clean_kid = str(kid).strip()
            if not clean_kid:
                raise ValueError("approval_previous_public_keys cannot contain an empty key id")
            cleaned = cls.validate_approval_key_encoding(key_val)
            if cleaned is None:
                raise ValueError(f"approval_previous_public_keys[{clean_kid!r}] cannot be empty")
            normalized[clean_kid] = cleaned
        return normalized

    @field_validator("metrics_auth_token")
    @classmethod
    def validate_metrics_auth_token(cls, value: str | None) -> str | None:
        """Reject blank or trivially guessable metrics scrape tokens."""
        if value is None:
            return None
        token = value.strip()
        if not token:
            raise ValueError("metrics_auth_token cannot be blank when set")
        if len(token) < 16:
            raise ValueError("metrics_auth_token must be at least 16 characters")
        return token

    @property
    def is_production(self) -> bool:
        """Single authoritative production flag derived from a validated label."""
        return self.environment == "production"

    @property
    def is_strict_environment(self) -> bool:
        """True for both production and staging where zero-trust invariants apply."""
        return self.environment in ("production", "staging")

    @property
    def policies_path(self) -> Path:
        return self.project_root / "configs" / "policies.yaml"

    @property
    def litellm_config_path(self) -> Path:
        return self.project_root / "configs" / "litellm_config.yaml"

    @property
    def prompts_dir(self) -> Path:
        return self.project_root / "configs" / "prompts"

    @property
    def data_dir(self) -> Path:
        return self.data_root or (self.project_root / "data")

    @property
    def rag_rbac_strict(self) -> bool:
        """True when RAG tenant/role/department/ACL isolation must fail closed."""
        return bool(
            self.is_production
            or self.environment == "staging"
            or self.require_embedding_service
            or self.enforce_rag_rbac
        )

    @property
    def checkpoint_signing_key(self) -> str:
        """Return a dedicated domain-separated key for checkpoint signatures."""
        if self.checkpoint_hmac_secret:
            return self.checkpoint_hmac_secret
        material = f"agentic-chkpt-isolated\x00{self.s2s_internal_token}"
        return hashlib.sha256(material.encode("utf-8")).hexdigest()

    @property
    def checkpoint_signing_keys(self) -> tuple[str, ...]:
        """Return active signing key followed by configured previous rotation keys."""
        keys = [self.checkpoint_signing_key]
        for prev in self.checkpoint_hmac_previous_secrets:
            candidate = str(prev).strip()
            if candidate and candidate not in keys:
                keys.append(candidate)
        return tuple(keys)

    @property
    def approval_key(self) -> str:
        """Return the deprecated local-only seed used by development tests."""
        if self.approval_signing_key:
            return self.approval_signing_key
        if not self.is_strict_environment:
            # Local development and test workers construct independent
            # Settings objects. Keep their local-only compatibility key stable
            # without making production approval material deterministic.
            return "agentic-approval-dev-seed-v1"
        material = f"agentic-approval-prod-only\x00{self.jwt_secret_key}"
        return hashlib.sha256(material.encode("utf-8")).hexdigest()

    @model_validator(mode="after")
    def validate_production_inviolables(self) -> "Settings":
        """Enforces zero-trust production and staging security invariants."""
        # Sample RAG data is a local-development convenience, not an
        # environment-name check. Operators can still override it explicitly.
        if (
            "allow_sample_rag_data" not in self.model_fields_set
            and not self.is_strict_environment
        ):
            self.allow_sample_rag_data = True
        # When JWKS is configured, never keep HS256 in the default allowlist
        # even in non-strict environments. Explicit overrides remain untouched
        # so strict validation and decode_bearer_jwt still fail closed.
        if (
            self.jwt_jwks_url
            and "jwt_allowed_algorithms" not in self.model_fields_set
        ):
            self.jwt_allowed_algorithms = ["RS256", "ES256"]
        # Fail-closed: Never auto-enable host code execution even in development
        if self.is_strict_environment:
            _apply_strict_defaults(self)
            _validate_strict_secrets(self)
            api_roles = {"all", "api"}
            authenticated_roles = {"all", "api", "worker", "agent", "mcp"}
            model_roles = {"all", "api", "worker", "agent"}
            database_roles = {"all", "api", "worker", "maintenance"}
            if self.service_role in api_roles:
                if not self.allowed_origins:
                    raise ValueError(
                        "Production Inviolable Violated: allowed_origins must contain at least one HTTPS origin."
                    )
                for origin in self.allowed_origins:
                    if origin == "*":
                        raise ValueError(
                            "Production Inviolable Violated: allowed_origins cannot contain wildcard '*' when allow_credentials is True in production."
                        )
                    parsed_origin = urlparse(origin)
                    hostname = parsed_origin.hostname
                    is_loopback = hostname == "localhost"
                    if hostname and not is_loopback:
                        with suppress(ValueError):
                            is_loopback = ip_address(hostname).is_loopback
                    if is_loopback:
                        raise ValueError(
                            "Production Inviolable Violated: loopback CORS origins are forbidden."
                        )
                    if (
                        parsed_origin.scheme.lower() != "https"
                        or not hostname
                        or parsed_origin.username is not None
                        or parsed_origin.password is not None
                        or parsed_origin.path not in ("", "/")
                        or bool(parsed_origin.params)
                        or bool(parsed_origin.query)
                        or bool(parsed_origin.fragment)
                    ):
                        raise ValueError(
                            "Production Inviolable Violated: allowed_origins must contain only HTTPS origins without credentials, paths, queries, or fragments."
                        )
                allowed_jwt_algorithms = {
                    str(algorithm).strip().upper()
                    for algorithm in self.jwt_allowed_algorithms
                    if str(algorithm).strip()
                }
                supported_asymmetric_algorithms = {"RS256", "ES256"}
                if (
                    not allowed_jwt_algorithms
                    or not allowed_jwt_algorithms.issubset(
                        supported_asymmetric_algorithms
                    )
                ):
                    raise ValueError(
                        "Production Inviolable Violated: symmetric JWT algorithms are forbidden; jwt_allowed_algorithms must contain only RS256 or ES256."
                    )
                jwt_algorithm = self.jwt_algorithm.strip().upper()
                if jwt_algorithm not in allowed_jwt_algorithms:
                    raise ValueError(
                        "Production Inviolable Violated: jwt_algorithm must be an asymmetric algorithm present in jwt_allowed_algorithms."
                    )
                if not self.jwt_jwks_url:
                    raise ValueError(
                        "Production Inviolable Violated: jwt_jwks_url is required for API authentication."
                    )
                parsed_jwks_url = urlparse(self.jwt_jwks_url)
                if (
                    parsed_jwks_url.scheme.lower() != "https"
                    or not parsed_jwks_url.hostname
                    or parsed_jwks_url.username is not None
                    or parsed_jwks_url.password is not None
                    or bool(parsed_jwks_url.fragment)
                ):
                    raise ValueError(
                        "Production Inviolable Violated: jwt_jwks_url must be an HTTPS URL without credentials or fragments."
                    )
                self.jwt_algorithm = jwt_algorithm
                self.jwt_allowed_algorithms = sorted(allowed_jwt_algorithms)
            if self.service_role in {"all", "api", "worker", "maintenance"}:
                insecure_keys = {
                    "agentic-secret-key-change-in-production-2026",
                    "secret",
                    "changeme",
                    "default",
                }
                if (
                    not self.checkpoint_hmac_secret
                    or self.checkpoint_hmac_secret in insecure_keys
                    or self.checkpoint_hmac_secret == self.s2s_internal_token
                ):
                    raise ValueError(
                        "Production Inviolable Violated: checkpoint_hmac_secret must be explicitly configured and distinct from s2s_internal_token in production."
                    )
                for prev_secret in self.checkpoint_hmac_previous_secrets:
                    if prev_secret in insecure_keys or prev_secret == self.s2s_internal_token:
                        raise ValueError(
                            "Production Inviolable Violated: checkpoint_hmac_previous_secrets cannot use insecure placeholders or match s2s_internal_token."
                        )
            if self.service_role in {"all", "api", "worker"} and not self.approval_private_key:
                raise ValueError(
                    "Production Inviolable Violated: approval_private_key must be explicitly configured for the API/supervisor."
                )
            if self.service_role in {"agent", "mcp", "maintenance"} and self.approval_private_key:
                raise ValueError(
                    "Production Inviolable Violated: approval_private_key is forbidden outside the API/supervisor."
                )
            if self.service_role in {"agent", "mcp"} and not self.approval_public_key:
                raise ValueError(
                    "Production Inviolable Violated: approval_public_key must be explicitly configured for verifier workloads."
                )
            if (
                self.delegated_worker_private_key
                and self.service_role not in {"maintenance"}
            ):
                raise ValueError(
                    "Production Inviolable Violated: delegated_worker_private_key is "
                    "restricted to the maintenance/Temporal worker role."
                )
            if (
                self.use_temporal_dispatch
                and self.service_role == "maintenance"
                and not self.delegated_worker_private_key
            ):
                raise ValueError(
                    "Production Inviolable Violated: Temporal dispatch requires a "
                    "delegated_worker_private_key so retries can be re-signed."
                )
            if self.service_role in {"agent", "mcp"} and not (
                self.delegated_worker_public_key or self.approval_public_key
            ):
                raise ValueError(
                    "Production Inviolable Violated: delegated_worker_public_key "
                    "must be configured for verifier workloads using Temporal dispatch."
                )
            if self.service_role in authenticated_roles:
                allowed_callers = {str(item).strip().lower() for item in self.mcp_allowed_callers if str(item).strip()}
                configured_services = {str(item).strip().lower() for item in self.s2s_service_tokens}
                if not allowed_callers or configured_services - allowed_callers:
                    raise ValueError(
                        "Production Inviolable Violated: MCP callers must be explicitly allowlisted."
                    )
                if self.service_role == "mcp" and self.mcp_allowed_callers and not self.mcp_service_tenants:
                    raise ValueError(
                        "Production Inviolable Violated: MCP tenant isolation requires "
                        "mcp_service_tenants so a caller cannot assert an arbitrary tenant."
                    )
                if self.mcp_service_tenants:
                    bound_services = {
                        str(service).strip().lower()
                        for service in self.mcp_service_tenants
                        if str(service).strip()
                    }
                    unbound = (configured_services & allowed_callers) - bound_services
                    if unbound:
                        raise ValueError(
                            "Production Inviolable Violated: every MCP caller service "
                            "must declare its allowed tenants in mcp_service_tenants."
                        )
                    for service, tenants in self.mcp_service_tenants.items():
                        if not str(service).strip() or not tenants:
                            raise ValueError(
                                "Production Inviolable Violated: mcp_service_tenants "
                                "entries require a service name and at least one tenant."
                            )
                        for tenant in tenants:
                            if not str(tenant).strip() or " " in str(tenant).strip():
                                raise ValueError(
                                    "Production Inviolable Violated: mcp_service_tenants "
                                    "contains an invalid tenant identifier."
                                )
            if (
                self.enable_qdrant
                and self.service_role in {"all", "api", "worker", "agent"}
                and not self.qdrant_api_key
            ):
                raise ValueError(
                    "Production Inviolable Violated: qdrant_api_key is required when Qdrant is enabled."
                )
            placeholder_secrets = {
                "litellm_api_key": (
                    self.litellm_api_key,
                    {"sk-dummy-key"},
                    self.service_role in model_roles,
                ),
                "neo4j_password": (
                    self.neo4j_password,
                    {"agentic_neo4j_password"},
                    self.enable_knowledge_graph
                    and self.service_role in {"all", "agent"},
                ),
                "postgres_uri": (
                    self.postgres_uri,
                    {"postgresql://postgres:postgres@localhost:5432/agentic_db"},
                    self.service_role in database_roles,
                ),
                "postgres_migration_uri": (
                    self.postgres_migration_uri,
                    {"postgresql://postgres:postgres@localhost:5432/agentic_db"},
                    self.service_role == "maintenance" and bool(self.postgres_migration_uri),
                ),
            }
            for name, (value, placeholders, required) in placeholder_secrets.items():
                if required and value in placeholders:
                    raise ValueError(
                        f"Production Inviolable Violated: {name} uses an insecure placeholder in production."
                    )
            if self.service_role in {"all", "api"}:
                if not self.trusted_proxies:
                    import logging
                    logging.getLogger(__name__).warning(
                        "trusted_proxies is empty in %s mode; API startup will fail closed.",
                        self.environment,
                    )
                if self.ip_rate_limit_per_minute <= self.rate_limit_per_minute:
                    raise ValueError(
                        "Production Inviolable Violated: ip_rate_limit_per_minute must exceed "
                        "rate_limit_per_minute."
                    )
            # Durable security state (HITL nonces, thread ownership, checkpoints)
            # must live on a dedicated noeviction Redis. Sharing the evictable
            # cache instance silently destroys approvals and data-purge indexes.
            if not self.redis_state_url:
                raise ValueError(
                    "Production Inviolable Violated: redis_state_url must be explicitly configured in production/staging."
                )
            if self.redis_state_url.strip() == self.redis_url.strip():
                raise ValueError(
                    "Production Inviolable Violated: redis_state_url must be distinct from redis_url (state Redis requires noeviction)."
                )
            cache_redis = urlparse(self.redis_url.strip())
            state_redis = urlparse(self.redis_state_url.strip())
            cache_host, cache_port = cache_redis.hostname, cache_redis.port or 6379
            state_host, state_port = state_redis.hostname, state_redis.port or 6379
            if (
                cache_host
                and state_host
                and (cache_host, cache_port) == (state_host, state_port)
            ):
                # Same host/port means the same server (TLS or not), hence the
                # same maxmemory policy: eviction can destroy durable state.
                raise ValueError(
                    "Production Inviolable Violated: redis_state_url must be distinct from redis_url (state Redis requires noeviction)."
                )
            # Auto-resolve internal Kubernetes cluster DNS service names if unchanged from default localhost
            mcp_suffix = "mcp" if self.mcp_transport == "streamable-http" else "sse"
            if self.a2a_chat_agent_url == "http://localhost:9100/a2a":
                self.a2a_chat_agent_url = "http://agentic-chat-svc:9100/a2a"
            if self.a2a_rag_agent_url == "http://localhost:9101/a2a":
                self.a2a_rag_agent_url = "http://agentic-rag-svc:9101/a2a"
            if self.a2a_coding_agent_url == "http://localhost:9102/a2a":
                self.a2a_coding_agent_url = "http://agentic-coding-svc:9102/a2a"
            if self.mcp_code_exec_url in {"http://localhost:9001/sse", "http://localhost:9001/mcp"}:
                self.mcp_code_exec_url = f"http://agentic-mcp-code-exec-svc:9001/{mcp_suffix}"
            if self.mcp_repo_url in {"http://localhost:9002/sse", "http://localhost:9002/mcp"}:
                self.mcp_repo_url = f"http://agentic-mcp-repo-svc:9002/{mcp_suffix}"
            if self.mcp_web_search_url in {"http://localhost:9003/sse", "http://localhost:9003/mcp"}:
                self.mcp_web_search_url = f"http://agentic-mcp-web-search-svc:9003/{mcp_suffix}"
            if self.enable_qdrant and self.qdrant_host == "localhost":
                self.qdrant_host = "qdrant-svc"
            if self.otel_exporter_otlp_endpoint in {
                "http://localhost:4317",
                "http://127.0.0.1:4317",
            }:
                # The image default is development-friendly; strict K8s
                # workloads resolve it to the in-cluster collector service.
                self.otel_exporter_otlp_endpoint = "http://otel-collector-svc:4317"
            otel_host = urlparse(self.otel_exporter_otlp_endpoint).hostname
            if not self.otel_exporter_otlp_endpoint or otel_host in {"localhost", "127.0.0.1", "::1"}:
                raise ValueError(
                    "Production Inviolable Violated: OTLP endpoint must be an explicit non-loopback collector."
                )
            if self.service_role in api_roles:
                _validate_strict_notifications(self)
        return self

    def _view(self, *fields: str) -> dict[str, object]:
        return {name: getattr(self, name) for name in fields}

    @property
    def auth_config(self) -> dict[str, object]:
        """Grouped authentication & JWT settings view."""
        return self._view("require_authentication", "jwt_algorithm", "jwt_allowed_algorithms", "jwt_jwks_url", "jwt_revocation_check")

    @property
    def rag_config(self) -> dict[str, object]:
        """Grouped RAG & vector store settings view."""
        cfg = self._view("enable_qdrant", "qdrant_host", "qdrant_port", "enable_knowledge_graph", "rag_kg_persist_backend")
        cfg["qdrant_collection"] = self.qdrant_collection_name
        return cfg

    @property
    def queue_config(self) -> dict[str, object]:
        """Grouped chat execution queue & worker pool settings view."""
        return self._view("chat_queue_enabled", "chat_queue_backend", "chat_max_concurrent_executions", "chat_max_queue_depth", "chat_async_worker_concurrency")

    @property
    def security_config(self) -> dict[str, object]:
        """Grouped guardrails, sandbox, and HITL settings view."""
        return self._view("enable_guardrails", "pii_redaction_enabled", "enable_docker_sandbox", "require_tool_call_approval")


def is_strict_env(settings: object) -> bool:
    """Safely determine whether strict security invariants apply (production or staging)."""
    env = getattr(settings, "environment", None)
    if env in ("production", "staging"):
        return True
    return getattr(settings, "is_production", False) is True or (
        getattr(settings, "is_strict_environment", False) is True
    )


def _apply_strict_defaults(settings: "Settings") -> None:
    """Force fail-closed safety defaults for staging and production."""
    settings.allow_host_code_execution = False
    settings.allow_local_agent_fallback = False
    settings.debug = False
    settings.enable_redis_rate_limit = True
    settings.enable_redis_cache = True
    settings.enable_tracing = True
    settings.otel_hide_llm_io = True
    settings.require_embedding_service = True
    settings.require_neural_reranker = True
    settings.require_model_gateway_ready = True
    settings.require_tool_call_approval = True
    settings.allow_sample_rag_data = False
    # Safety and revocation controls are not operator-optional in
    # strict environments: leave them enabled even if a config file
    # (or environment variable) turned them off.
    settings.enable_guardrails = True
    settings.pii_redaction_enabled = True
    # The suspicious-only fast path keys off English cues and skips the LLM
    # judge for short non-English jailbreaks; strict environments must always
    # run the semantic judge.
    settings.semantic_guardrail_suspicious_only = False
    settings.jwt_revocation_check = True
    settings.enable_test_auth_tokens = False
    # Host Docker is not a trusted isolation boundary; strict
    # environments must use the Kubernetes sandbox (or fail closed).
    settings.enable_docker_sandbox = False
    # Production/staging must never use the pod-local disk index. If a Qdrant
    # API key is configured, force Qdrant on even when an override attempted to
    # disable it; ingestion additionally fails closed in strict environments
    # when Qdrant is unavailable.
    if settings.qdrant_api_key:
        settings.enable_qdrant = True


def _validate_strict_secrets(settings: "Settings") -> None:
    """Reject insecure secrets and unsafe deployment switches in strict envs."""
    if settings.billing_ledger_backend == "local":
        raise ValueError(
            "Production Inviolable Violated: billing_ledger_backend cannot be "
            "'local' in production/staging; billing events must be durable."
        )
    insecure_keys = [
        "agentic-secret-key-change-in-production-2026",
        "secret",
        "changeme",
        "default",
    ]
    api_roles = {"all", "api"}
    authenticated_roles = {"all", "api", "worker", "agent", "mcp"}

    if settings.service_role in api_roles and settings.jwt_secret_key in insecure_keys:
        raise ValueError(
            "Production Inviolable Violated: jwt_secret_key cannot be the default insecure placeholder in production."
        )
    insecure_s2s = [
        "agentic-internal-s2s-token-2026",
        "secret",
        "changeme",
        "default",
    ]
    if (
        settings.service_role in authenticated_roles
        and settings.s2s_internal_token in insecure_s2s
    ):
        raise ValueError(
            "Production Inviolable Violated: s2s_internal_token cannot be the default insecure placeholder in production."
        )
    if settings.service_role in authenticated_roles and not settings.require_authentication:
        raise ValueError(
            "Production Inviolable Violated: require_authentication must be True in production environment."
        )
    if (
        settings.service_role in {"all", "api", "worker"}
        and not settings.use_postgres_checkpoint
        and not settings.use_redis_checkpoint
    ):
        raise ValueError(
            "Production Inviolable Violated: use_postgres_checkpoint must be True (or use_redis_checkpoint must be True) in production to prevent state loss across replicas."
        )
    if settings.allow_legacy_unsigned_checkpoints:
        raise ValueError(
            "Production Inviolable Violated: unsigned legacy checkpoints are forbidden."
        )
    if settings.allow_host_code_execution:
        raise ValueError(
            "Production Inviolable Violated: host code execution is forbidden."
        )
    if settings.allow_local_agent_fallback:
        raise ValueError(
            "Production Inviolable Violated: local A2A fallback must be disabled."
        )
    if (
        settings.fast_heuristic_planner
        or os.environ.get("FAST_HEURISTIC_PLANNER", "").strip().lower() == "true"
    ):
        raise ValueError(
            "Production Inviolable Violated: fast_heuristic_planner is forbidden in production."
        )
    if settings.service_role in {"all", "api", "worker", "agent"} and not settings.use_remote_mcp:
        raise ValueError(
            "Production Inviolable Violated: MCP tools must use remote protocol servers."
        )


def _secret_value(secret: SecretStr | None) -> str:
    return secret.get_secret_value().strip() if secret is not None else ""


def _validate_https_public_url(
    raw_url: str,
    *,
    field_name: str,
    allowed_hosts: set[str] | None = None,
    required_path_prefix: str | None = None,
) -> None:
    parsed = urlparse(raw_url.strip())
    host = (parsed.hostname or "").strip().lower()
    if (
        parsed.scheme.lower() != "https"
        or not host
        or parsed.username is not None
        or parsed.password is not None
        or bool(parsed.fragment)
    ):
        raise ValueError(
            f"Production Inviolable Violated: {field_name} must be an HTTPS URL without credentials or fragments."
        )
    if host == "localhost":
        raise ValueError(
            f"Production Inviolable Violated: {field_name} cannot target loopback host."
        )
    parsed_ip = None
    with suppress(ValueError):
        parsed_ip = ip_address(host)
    if parsed_ip is not None and (
        parsed_ip.is_private
        or parsed_ip.is_loopback
        or parsed_ip.is_link_local
        or parsed_ip.is_reserved
    ):
        raise ValueError(
            f"Production Inviolable Violated: {field_name} cannot target a private or link-local IP."
        )
    if allowed_hosts is not None and host not in allowed_hosts:
        raise ValueError(
            f"Production Inviolable Violated: {field_name} host '{host}' is not allowlisted."
        )
    if required_path_prefix and not parsed.path.startswith(required_path_prefix):
        raise ValueError(
            f"Production Inviolable Violated: {field_name} path must start with '{required_path_prefix}'."
        )


def _validate_strict_notifications(settings: "Settings") -> None:
    """Validate notification webhook configuration fail-closed in strict envs."""
    if settings.alertmanager_webhook_enabled:
        token = _secret_value(settings.alertmanager_webhook_token)
        if len(token) < 32 or token.lower() in {"changeme", "secret", "default", "replace_me"}:
            raise ValueError(
                "Production Inviolable Violated: alertmanager_webhook_token must be at least 32 characters and non-placeholder."
            )
    if not settings.notifications_enabled:
        return
    if settings.notification_public_app_url:
        _validate_https_public_url(
            settings.notification_public_app_url,
            field_name="notification_public_app_url",
        )
    if settings.slack_notifications_enabled:
        webhook_url = _secret_value(settings.slack_webhook_url)
        if not webhook_url:
            raise ValueError(
                "Production Inviolable Violated: slack_webhook_url is required when Slack notifications are enabled."
            )
        allowed = {h.strip().lower() for h in settings.slack_allowed_hosts if h.strip()}
        _validate_https_public_url(
            webhook_url,
            field_name="slack_webhook_url",
            allowed_hosts=allowed,
            required_path_prefix="/services/",
        )
    if settings.telegram_notifications_enabled:
        if not _secret_value(settings.telegram_bot_token) or not (
            settings.telegram_chat_id or ""
        ).strip():
            raise ValueError(
                "Production Inviolable Violated: telegram_bot_token and telegram_chat_id are required when Telegram notifications are enabled."
            )
        _validate_https_public_url(
            settings.telegram_api_base_url,
            field_name="telegram_api_base_url",
        )
    if settings.zalo_notifications_enabled:
        if settings.zalo_mode == "bot":
            if not _secret_value(settings.zalo_bot_token) or not (
                settings.zalo_chat_id or ""
            ).strip():
                raise ValueError(
                    "Production Inviolable Violated: zalo_bot_token and zalo_chat_id are required when zalo_mode='bot'."
                )
            _validate_https_public_url(
                settings.zalo_bot_api_base_url,
                field_name="zalo_bot_api_base_url",
            )
        else:
            missing_oa = (
                not _secret_value(settings.zalo_oa_access_token)
                or not _secret_value(settings.zalo_oa_refresh_token)
                or not (settings.zalo_oa_app_id or "").strip()
                or not _secret_value(settings.zalo_oa_app_secret)
                or not (settings.zalo_oa_recipient_id or "").strip()
            )
            if missing_oa:
                raise ValueError(
                    "Production Inviolable Violated: Zalo OA v3 requires access token, refresh token, app_id, app_secret, and recipient_id."
                )
            _validate_https_public_url(
                settings.zalo_oa_api_base_url,
                field_name="zalo_oa_api_base_url",
            )
            _validate_https_public_url(
                settings.zalo_oa_oauth_url,
                field_name="zalo_oa_oauth_url",
            )


@lru_cache
def get_settings() -> Settings:
    """Return a cached singleton instance of Settings."""
    # ``environment`` is required at runtime (no insecure default); it is
    # populated from the process environment / .env file here. ``model_validate``
    # keeps the generated signature (and mypy) satisfied while still loading
    # every configured settings source.
    return Settings.model_validate({})
