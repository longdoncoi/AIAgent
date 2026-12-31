"""Composable, role-aware Pydantic v2 configuration for AIAgent v2."""

from __future__ import annotations

import base64
import secrets
from contextlib import suppress
from ipaddress import ip_address
from pathlib import Path
from typing import Literal
from urllib.parse import urlparse

from pydantic import BaseModel, Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

Environment = Literal["development", "test", "staging", "production"]
ServiceRole = Literal["all", "api", "worker", "temporal", "agent", "mcp", "maintenance"]


class RoleCapabilities(BaseModel, frozen=True):
    """Explicit matrix of resources/secrets required by each runtime role."""

    needs_http: bool = False
    needs_postgres: bool = False
    needs_redis_state: bool = False
    needs_redis_cache: bool = False
    needs_qdrant: bool = False
    needs_llm: bool = False
    needs_approval_signing: bool = False
    needs_approval_verify: bool = False


ROLE_CAPABILITIES: dict[ServiceRole, RoleCapabilities] = {
    "all": RoleCapabilities(
        needs_http=True,
        needs_postgres=True,
        needs_redis_state=True,
        needs_redis_cache=True,
        needs_qdrant=True,
        needs_llm=True,
        needs_approval_signing=True,
        needs_approval_verify=True,
    ),
    "api": RoleCapabilities(
        needs_http=True,
        needs_postgres=True,
        needs_redis_state=True,
        needs_redis_cache=True,
        needs_qdrant=True,
        needs_llm=True,
        needs_approval_signing=True,
        needs_approval_verify=True,
    ),
    "worker": RoleCapabilities(
        needs_postgres=True,
        needs_redis_state=True,
        needs_redis_cache=True,
        needs_qdrant=True,
        needs_llm=True,
        needs_approval_signing=True,
        needs_approval_verify=True,
    ),
    "temporal": RoleCapabilities(
        needs_postgres=True,
        needs_redis_state=True,
        needs_redis_cache=True,
        needs_qdrant=True,
        needs_llm=True,
        needs_approval_verify=True,
    ),
    "agent": RoleCapabilities(
        needs_redis_state=True,
        needs_redis_cache=True,
        needs_qdrant=True,
        needs_llm=True,
        needs_approval_verify=True,
    ),
    "mcp": RoleCapabilities(
        needs_redis_state=True,
        needs_approval_verify=True,
    ),
    "maintenance": RoleCapabilities(
        needs_postgres=True,
        needs_redis_state=True,
        needs_qdrant=True,
        needs_llm=True,
    ),
}


def _validate_ed25519_b64(value: str | None) -> str | None:
    if value is None:
        return None
    encoded = value.removeprefix("base64:").strip()
    if not encoded:
        return None
    raw = base64.urlsafe_b64decode(encoded + "=" * (-len(encoded) % 4))
    if len(raw) != 32:
        raise ValueError("Ed25519 key must encode exactly 32 bytes")
    return encoded


def _validate_https_url(url: str, *, field_name: str, allow_private: bool = False) -> None:
    parsed = urlparse(url.strip())
    host = (parsed.hostname or "").strip().lower()
    if parsed.scheme.lower() != "https" or not host or parsed.username or parsed.password or parsed.fragment:
        raise ValueError(f"{field_name} must be an HTTPS URL without credentials or fragments")
    if not allow_private:
        if host == "localhost":
            raise ValueError(f"{field_name} must not target localhost in strict mode")
        with suppress(ValueError):
            ip = ip_address(host)
            if ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved:
                raise ValueError(f"{field_name} must not target private/loopback IP in strict mode")


class AuthConfig(BaseModel):
    require_auth: bool = True
    jwt_secret_key: SecretStr = Field(default_factory=lambda: SecretStr(secrets.token_urlsafe(48)))
    jwt_algorithm: str = "HS256"
    jwt_allowed_algorithms: list[str] = Field(default_factory=lambda: ["HS256", "RS256", "ES256"])
    jwt_jwks_url: str | None = None
    jwt_issuer: str = "agentic-platform"
    jwt_audience: str = "agentic-api"
    jwt_revocation_check: bool = True
    s2s_service_name: str = "supervisor"
    s2s_service_token: SecretStr = Field(default_factory=lambda: SecretStr(secrets.token_urlsafe(32)))
    s2s_accepted_tokens: dict[str, str] = Field(default_factory=dict)
    allowed_origins: list[str] = Field(default_factory=lambda: ["http://localhost:3000", "http://localhost:8000"])
    trusted_proxies: list[str] = Field(default_factory=list)
    approval_private_key: SecretStr | None = None
    approval_public_key: str | None = None
    approval_key_id: str = "k1"
    approval_previous_public_keys: dict[str, str] = Field(default_factory=dict)
    approval_grant_ttl_seconds: int = Field(default=300, ge=30, le=3600)
    delegated_worker_private_key: SecretStr | None = None
    delegated_worker_public_key: str | None = None
    delegated_worker_key_id: str = "dw1"
    metrics_auth_token: SecretStr | None = None

    @field_validator("approval_public_key", "delegated_worker_public_key")
    @classmethod
    def _check_pub_key(cls, value: str | None) -> str | None:
        return _validate_ed25519_b64(value)


class DatabaseConfig(BaseModel):
    postgres_uri: SecretStr = Field(
        default_factory=lambda: SecretStr("postgresql://postgres:postgres@localhost:5432/agentic_db")
    )
    pool_min_size: int = Field(default=2, ge=1, le=50)
    pool_max_size: int = Field(default=32, ge=2, le=500)
    auto_run_migrations: bool = False
    checkpointer_backend: Literal["postgres", "redis", "memory"] = "memory"
    redis_checkpoint_serializer: Literal["jsonplus", "pickle_hmac"] = "jsonplus"
    ltm_backend: Literal["postgres", "sqlite"] = "sqlite"
    checkpoint_hmac_secret: SecretStr = Field(default_factory=lambda: SecretStr(secrets.token_urlsafe(32)))
    checkpoint_hmac_previous_secrets: list[str] = Field(default_factory=list)
    checkpoint_retention_seconds: int = Field(default=7 * 86400, ge=3600)
    ltm_retention_days: int = Field(default=90, ge=1, le=3650)
    retention_interval_seconds: int = Field(default=3600, ge=60, le=86400)


class RedisConfig(BaseModel):
    cache_url: str = "redis://localhost:6379/0"
    state_url: str | None = None
    pool_max_connections: int = Field(default=200, ge=10, le=5000)
    enable_cache: bool = False
    enable_rate_limit: bool = False
    rate_limit_per_minute: int = Field(default=120, ge=1)
    ip_rate_limit_per_minute: int = Field(default=1200, ge=1)
    token_rate_limit_per_minute: int = Field(default=100_000, ge=100)
    thread_lease_ttl_seconds: int = Field(default=90, ge=10, le=600)
    thread_lease_renew_interval_seconds: float = Field(default=30.0, ge=1.0, le=120.0)
    job_stream_key: str = "agentic:jobs:stream"
    job_dlq_key: str = "agentic:jobs:dlq"
    job_max_attempts: int = Field(default=3, ge=1, le=20)
    job_claim_idle_ms: int = Field(default=60_000, ge=1000)
    max_concurrent_executions: int = Field(default=100, ge=1, le=2000)
    max_queue_depth: int = Field(default=1000, ge=1, le=50_000)
    wait_timeout_seconds: float = Field(default=60.0, gt=0.0, le=600.0)


class LLMConfig(BaseModel):
    config_path: Path = Path("configs/litellm_config.yaml")
    default_reasoning_model: str = "reasoning-llm"
    default_fast_model: str = "fast-llm"
    default_coding_model: str = "coding-llm"
    guardrail_model: str = "guardrail-llm"
    fallback_model: str = "llama-chat-backup"
    default_embedding_model: str = "text-embedding-bge"
    embedding_dim: int = Field(default=1024, ge=64, le=8192)
    request_timeout_seconds: float = Field(default=60.0, gt=0.0, le=600.0)
    max_retries: int = Field(default=2, ge=0, le=10)
    max_output_tokens: int = Field(default=4096, ge=64, le=128_000)
    router_redis_enabled: bool = False
    enable_prompt_cache: bool = True
    enable_semantic_cache: bool = True
    enable_kv_prefix_headers: bool = True
    cache_ttl_seconds: int = Field(default=3600, ge=10)
    semantic_cache_domain_thresholds: dict[str, float] = Field(
        default_factory=lambda: {
            "legal": 0.96,
            "finance": 0.96,
            "medical": 0.97,
            "security": 0.97,
            "coding": 0.94,
            "general": 0.93,
            "chat": 0.90,
        }
    )
    enforce_budget_caps: bool = True
    billing_backend: Literal["auto", "postgres", "memory"] = "auto"
    billing_tariff_path: Path | None = None
    billing_batch_size: int = Field(default=200, ge=1, le=5000)
    billing_flush_interval_seconds: float = Field(default=5.0, gt=0.1, le=300.0)


class RAGConfig(BaseModel):
    enable_qdrant: bool = False
    qdrant_host: str = "localhost"
    qdrant_port: int = Field(default=6333, ge=1, le=65535)
    qdrant_api_key: SecretStr | None = None
    qdrant_collection: str = "agentic_knowledge"
    qdrant_use_memory: bool = True
    enable_kg: bool = False
    kg_backend: Literal["networkx", "neo4j"] = "networkx"
    neo4j_url: str = "bolt://localhost:7687"
    neo4j_user: str = "neo4j"
    neo4j_password: SecretStr = Field(default_factory=lambda: SecretStr(""))
    chunk_parent_size: int = Field(default=1024, ge=128, le=8192)
    chunk_child_size: int = Field(default=256, ge=64, le=2048)
    chunk_overlap: int = Field(default=32, ge=0, le=512)
    vector_weight: float = Field(default=0.45, ge=0.0, le=1.0)
    lexical_weight: float = Field(default=0.35, ge=0.0, le=1.0)
    kg_weight: float = Field(default=0.20, ge=0.0, le=1.0)
    reranker_model: str = "BAAI/bge-reranker-v2-m3"
    reranker_revision: str = "953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e"
    require_neural_reranker: bool = False
    require_embedding_service: bool = False
    enforce_rbac: bool = False
    include_public_corpus: bool = False
    min_score_threshold: float = Field(default=0.05, ge=0.0, le=1.0)
    cache_ttl_seconds: int = Field(default=3600, ge=10)
    cache_max_entries: int = Field(default=2048, ge=16)


class ProtocolsConfig(BaseModel):
    a2a_mode: Literal["inprocess", "remote"] = "inprocess"
    a2a_chat_url: str = "http://localhost:9100"
    a2a_rag_url: str = "http://localhost:9101"
    a2a_coding_url: str = "http://localhost:9102"
    a2a_call_timeout_seconds: float = Field(default=60.0, gt=0.0, le=1800.0)
    a2a_coding_timeout_seconds: float = Field(default=300.0, gt=0.0, le=1800.0)
    mcp_transport: Literal["streamable-http", "sse"] = "streamable-http"
    mcp_code_exec_url: str = "http://localhost:9001/mcp"
    mcp_repo_url: str = "http://localhost:9002/mcp"
    mcp_web_search_url: str = "http://localhost:9003/mcp"
    mcp_allowed_callers: list[str] = Field(
        default_factory=lambda: ["supervisor", "chat-agent", "rag-agent", "coding-agent", "temporal-worker"]
    )
    mcp_service_tenants: dict[str, list[str]] = Field(default_factory=dict)
    mcp_service_agents: dict[str, str] = Field(default_factory=dict)
    use_remote_mcp: bool = False
    temporal_enabled: bool = False
    temporal_host: str = "localhost:7233"
    temporal_namespace: str = "default"
    temporal_task_queue: str = "agentic-tasks"
    temporal_tls_enabled: bool = False
    temporal_payload_key: SecretStr | None = None
    temporal_heartbeat_timeout_seconds: int = Field(default=60, ge=10, le=600)
    temporal_continue_as_new_events: int = Field(default=500, ge=50, le=10_000)


class SandboxConfig(BaseModel):
    backend: Literal["k8s", "docker", "disabled"] = "disabled"
    k8s_namespace: str = "agentic-sandbox"
    k8s_runtime_class: str = "gvisor"
    execution_timeout_seconds: int = Field(default=30, ge=1, le=300)
    max_log_bytes: int = Field(default=131_072, ge=1024, le=1_048_576)
    allow_host_exec: bool = False


class SafetyConfig(BaseModel):
    enable_guardrails: bool = True
    pii_redaction_enabled: bool = True
    semantic_guardrail_enabled: bool = True
    semantic_guardrail_timeout_seconds: float = Field(default=8.0, ge=0.5, le=30.0)
    semantic_guardrail_suspicious_only: bool = False
    stream_hold_chars: int = Field(default=64, ge=16, le=512)
    policies_path: Path = Path("configs/policies.yaml")
    require_tool_approval: bool = True
    enable_chat_fast_path: bool = True
    fast_heuristic_planner: bool = False
    graph_recursion_limit: int = Field(default=64, ge=25, le=512)
    graph_execution_timeout_seconds: int = Field(default=600, ge=10, le=3600)


class ObservabilityConfig(BaseModel):
    enable_tracing: bool = False
    otel_service_name: str = "agentic-platform"
    otel_service_version: str = "2.0.0"
    otel_endpoint: str = "http://localhost:4317"
    otel_insecure: bool = True
    otel_logs_enabled: bool = False
    otel_metrics_enabled: bool = False
    otel_hide_llm_io: bool = True
    langfuse_enabled: bool = False
    langsmith_api_key: SecretStr | None = None
    langsmith_project: str = "agentic-platform"
    langsmith_endpoint: str = "https://api.smith.langchain.com"
    log_level: str = "INFO"


class NotificationConfig(BaseModel):
    enabled: bool = False
    locale: Literal["vi", "en"] = "vi"
    stream_key: str = "agentic:notifications:stream"
    dlq_key: str = "agentic:notifications:dlq"
    dedup_ttl_seconds: int = Field(default=300, ge=0, le=86400)
    max_retries: int = Field(default=5, ge=0, le=10)
    http_timeout_seconds: float = Field(default=8.0, gt=0.5, le=30.0)
    alertmanager_webhook_enabled: bool = False
    alertmanager_webhook_token: SecretStr | None = None
    slack_enabled: bool = False
    slack_webhook_url: SecretStr | None = None
    slack_allowed_hosts: list[str] = Field(default_factory=lambda: ["hooks.slack.com", "hooks.slack-gov.com"])
    telegram_enabled: bool = False
    telegram_bot_token: SecretStr | None = None
    telegram_chat_id: str | None = None
    zalo_enabled: bool = False
    zalo_mode: Literal["bot", "oa_v3"] = "bot"
    zalo_bot_token: SecretStr | None = None
    zalo_chat_id: str | None = None
    zalo_oa_access_token: SecretStr | None = None
    zalo_oa_refresh_token: SecretStr | None = None
    zalo_oa_app_id: str | None = None
    zalo_oa_app_secret: SecretStr | None = None
    zalo_oa_recipient_id: str | None = None


class Settings(BaseSettings):
    """Root application settings composed from cohesive domain sub-configs."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        env_nested_delimiter="__",
        extra="ignore",
    )

    environment: Environment = "development"
    service_role: ServiceRole = "all"
    host: str = "0.0.0.0"
    port: int = Field(default=8000, ge=1, le=65535)
    debug: bool = False
    project_root: Path = Field(default_factory=lambda: Path(__file__).resolve().parents[3])
    data_root: Path | None = None

    auth: AuthConfig = Field(default_factory=AuthConfig)
    db: DatabaseConfig = Field(default_factory=DatabaseConfig)
    redis: RedisConfig = Field(default_factory=RedisConfig)
    llm: LLMConfig = Field(default_factory=LLMConfig)
    rag: RAGConfig = Field(default_factory=RAGConfig)
    protocols: ProtocolsConfig = Field(default_factory=ProtocolsConfig)
    sandbox: SandboxConfig = Field(default_factory=SandboxConfig)
    safety: SafetyConfig = Field(default_factory=SafetyConfig)
    obs: ObservabilityConfig = Field(default_factory=ObservabilityConfig)
    notifications: NotificationConfig = Field(default_factory=NotificationConfig)

    @property
    def is_strict(self) -> bool:
        return self.environment in {"staging", "production"}

    @property
    def capabilities(self) -> RoleCapabilities:
        return ROLE_CAPABILITIES[self.service_role]

    @property
    def data_dir(self) -> Path:
        return self.data_root or (self.project_root / "data")

    @property
    def policies_path(self) -> Path:
        p = self.safety.policies_path
        return p if p.is_absolute() else self.project_root / p

    @property
    def litellm_config_path(self) -> Path:
        p = self.llm.config_path
        return p if p.is_absolute() else self.project_root / p

    @model_validator(mode="after")
    def enforce_strict_invariants(self) -> Settings:
        if not self.is_strict:
            return self
        caps = self.capabilities
        self.debug = False
        self.safety.enable_guardrails = True
        self.safety.pii_redaction_enabled = True
        self.safety.semantic_guardrail_enabled = True
        self.safety.semantic_guardrail_suspicious_only = False
        self.safety.require_tool_approval = True
        self.sandbox.allow_host_exec = False
        if self.sandbox.backend == "docker":
            raise ValueError("Docker sandbox is forbidden in strict environments; use 'k8s' (gVisor).")
        if self.safety.fast_heuristic_planner:
            raise ValueError("fast_heuristic_planner is forbidden in strict environments.")
        self.obs.enable_tracing = True
        self.obs.otel_hide_llm_io = True
        self.redis.enable_cache = True
        self.redis.enable_rate_limit = True
        self.rag.qdrant_use_memory = False
        self.rag.enforce_rbac = True
        self.rag.require_embedding_service = True
        self.rag.require_neural_reranker = True

        if caps.needs_http:
            if not self.auth.require_auth:
                raise ValueError("auth.require_auth must be True in strict environments.")
            if not self.auth.jwt_jwks_url:
                raise ValueError("auth.jwt_jwks_url is required in strict environments.")
            _validate_https_url(self.auth.jwt_jwks_url, field_name="auth.jwt_jwks_url", allow_private=True)
            allowed_algs = {a.upper() for a in self.auth.jwt_allowed_algorithms}
            if not allowed_algs or not allowed_algs.issubset({"RS256", "ES256"}):
                raise ValueError("Only RS256/ES256 JWT algorithms are allowed in strict environments.")
            if self.auth.jwt_algorithm.upper() not in allowed_algs:
                raise ValueError("auth.jwt_algorithm must be present in auth.jwt_allowed_algorithms.")
            for origin in self.auth.allowed_origins:
                if origin == "*":
                    raise ValueError("Wildcard CORS origin '*' is forbidden in strict environments.")
                _validate_https_url(origin, field_name="auth.allowed_origins")
            if self.redis.ip_rate_limit_per_minute <= self.redis.rate_limit_per_minute:
                raise ValueError("ip_rate_limit_per_minute must exceed rate_limit_per_minute.")

        if caps.needs_redis_state:
            if not self.redis.state_url:
                raise ValueError("redis.state_url (noeviction) is required in strict environments.")
            c_url = urlparse(self.redis.cache_url)
            s_url = urlparse(self.redis.state_url)
            if (c_url.hostname, c_url.port or 6379) == (s_url.hostname, s_url.port or 6379):
                raise ValueError("redis.state_url must point to a distinct Redis instance from redis.cache_url.")

        if caps.needs_postgres:
            if self.db.checkpointer_backend == "memory":
                raise ValueError("In-memory checkpointer is forbidden in strict environments.")
            if self.db.redis_checkpoint_serializer == "pickle_hmac":
                raise ValueError("pickle_hmac serializer is forbidden in strict environments.")
            if self.db.ltm_backend == "sqlite":
                raise ValueError("SQLite LTM backend is forbidden in strict environments.")
            if self.db.auto_run_migrations:
                raise ValueError("db.auto_run_migrations must be False in strict environments.")

        if caps.needs_approval_signing and not self.auth.approval_private_key:
            raise ValueError("auth.approval_private_key is required for signing workloads.")
        if not caps.needs_approval_signing and self.auth.approval_private_key:
            raise ValueError("auth.approval_private_key is forbidden on non-signing workloads.")
        if caps.needs_approval_verify and not self.auth.approval_public_key:
            raise ValueError("auth.approval_public_key is required for verifier workloads.")
        if self.rag.enable_qdrant and caps.needs_qdrant and not self.rag.qdrant_api_key:
            raise ValueError("rag.qdrant_api_key is required when Qdrant is enabled in strict environments.")
        if self.notifications.enabled and self.notifications.slack_enabled:
            url = self.notifications.slack_webhook_url
            if not url or not url.get_secret_value().strip():
                raise ValueError("notifications.slack_webhook_url is required when Slack is enabled.")
            _validate_https_url(url.get_secret_value(), field_name="notifications.slack_webhook_url")
        return self


def load_settings(**overrides: object) -> Settings:
    """Explicit settings loader (no hidden mutable singleton)."""
    return Settings.model_validate(overrides)
