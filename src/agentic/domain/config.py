"""Composable, role-aware Pydantic v2 configuration for AIAgent v2."""

from __future__ import annotations

import base64
import hashlib
import json
import os
import secrets
from collections.abc import Mapping
from ipaddress import ip_address
from pathlib import Path
from typing import Any, Literal
from urllib.parse import urlparse

from pydantic import BaseModel, Field, SecretStr, field_validator, model_validator
from pydantic_settings import (
    BaseSettings,
    PydanticBaseSettingsSource,
    SettingsConfigDict,
)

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
        needs_http=True, needs_postgres=True, needs_redis_state=True, needs_redis_cache=True,
        needs_qdrant=True, needs_llm=True, needs_approval_signing=True, needs_approval_verify=True,
    ),
    "api": RoleCapabilities(
        needs_http=True, needs_postgres=True, needs_redis_state=True, needs_redis_cache=True,
        needs_qdrant=True, needs_llm=True, needs_approval_signing=True, needs_approval_verify=True,
    ),
    "worker": RoleCapabilities(
        needs_postgres=True, needs_redis_state=True, needs_redis_cache=True,
        needs_qdrant=True, needs_llm=True, needs_approval_signing=True, needs_approval_verify=True,
    ),
    "temporal": RoleCapabilities(
        needs_postgres=True, needs_redis_state=True, needs_redis_cache=True,
        needs_qdrant=True, needs_llm=True, needs_approval_verify=True,
    ),
    "agent": RoleCapabilities(
        needs_redis_state=True, needs_redis_cache=True, needs_qdrant=True, needs_llm=True, needs_approval_verify=True,
    ),
    "mcp": RoleCapabilities(needs_redis_state=True, needs_approval_verify=True),
    "maintenance": RoleCapabilities(
        needs_postgres=True, needs_redis_state=True, needs_qdrant=True, needs_llm=True,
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


def _ed25519_public_from_private(private_b64: str) -> str:
    """Derive the raw Ed25519 public key from a 32-byte seed (stdlib only)."""
    encoded = private_b64.removeprefix("base64:").strip()
    seed = base64.urlsafe_b64decode(encoded + "=" * (-len(encoded) % 4))
    if len(seed) != 32:
        raise ValueError("Ed25519 private key must encode exactly 32 bytes")
    digest = hashlib.sha512(seed).digest()
    scalar = bytearray(digest[:32])
    scalar[0] &= 248
    scalar[31] &= 63
    scalar[31] |= 64
    secret = int.from_bytes(scalar, "little")

    prime = 2**255 - 19
    d = -121665 * pow(121666, prime - 2, prime) % prime
    base_y = 4 * pow(5, prime - 2, prime) % prime
    base_x = 15112221349535400772501151409588531511454012693041857206046113283949847762202

    def add(
        p: tuple[int, int, int, int], q: tuple[int, int, int, int]
    ) -> tuple[int, int, int, int]:
        x1, y1, z1, t1 = p
        x2, y2, z2, t2 = q
        a = (y1 - x1) * (y2 - x2) % prime
        b = (y1 + x1) * (y2 + x2) % prime
        c = 2 * d * t1 * t2 % prime
        dd = 2 * z1 * z2 % prime
        e = (b - a) % prime
        f = (dd - c) % prime
        g = (dd + c) % prime
        h = (b + a) % prime
        return (e * f % prime, g * h % prime, f * g % prime, e * h % prime)

    result = (0, 1, 1, 0)
    point = (base_x, base_y, 1, base_x * base_y % prime)
    exponent = secret
    while exponent:
        if exponent & 1:
            result = add(result, point)
        point = add(point, point)
        exponent >>= 1
    x_num, y_num, z, _ = result
    z_inv = pow(z, prime - 2, prime)
    x = x_num * z_inv % prime
    y = y_num * z_inv % prime
    raw = bytearray(y.to_bytes(32, "little"))
    if x & 1:
        raw[31] |= 0x80
    return base64.urlsafe_b64encode(bytes(raw)).decode("ascii").rstrip("=")


def _normalize_ed25519_b64(value: str) -> str:
    encoded = value.removeprefix("base64:").strip().rstrip("=")
    return encoded


def _validate_keypair_alignment(
    private_key: SecretStr | None, public_key: str | None, *, label: str
) -> None:
    if private_key is None or not public_key:
        return
    private_raw = private_key.get_secret_value()
    if not private_raw.strip():
        return
    _validate_ed25519_b64(private_raw)
    public_norm = _normalize_ed25519_b64(_validate_ed25519_b64(public_key) or "")
    derived = _normalize_ed25519_b64(_ed25519_public_from_private(private_raw))
    if derived != public_norm:
        raise ValueError(f"{label} private/public Ed25519 keys do not match")


def _validate_https_url(url: str, *, field_name: str, allow_private: bool = False) -> None:
    parsed = urlparse(url.strip())
    host = (parsed.hostname or "").strip().lower()
    if parsed.scheme.lower() != "https" or not host or parsed.username or parsed.password or parsed.fragment:
        raise ValueError(f"{field_name} must be an HTTPS URL without credentials or fragments")
    if not allow_private:
        if host == "localhost":
            raise ValueError(f"{field_name} must not target localhost in strict mode")
        try:
            ip = ip_address(host)
        except ValueError:
            ip = None
        if ip is not None and (ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved):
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

    @field_validator("approval_private_key", "delegated_worker_private_key")
    @classmethod
    def _check_private_key(cls, value: SecretStr | None) -> SecretStr | None:
        if value is None:
            return None
        raw = value.get_secret_value()
        if not raw.strip():
            raise ValueError("Ed25519 private key must not be empty")
        _validate_ed25519_b64(raw)
        return value

    @model_validator(mode="after")
    def _validate_key_alignment(self) -> AuthConfig:
        _validate_keypair_alignment(
            self.approval_private_key, self.approval_public_key, label="approval"
        )
        _validate_keypair_alignment(
            self.delegated_worker_private_key,
            self.delegated_worker_public_key,
            label="delegated_worker",
        )
        return self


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
    rate_limit_degraded_local_fallback: bool = False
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
    embedding_api_base: str = "http://localhost:8081/v1"
    embedding_api_key: SecretStr | None = None
    litellm_api_key: SecretStr | None = None
    vllm_api_key: SecretStr | None = None
    llama_api_key: SecretStr | None = None
    reasoning_llm_api_base: str = "http://localhost:8001/v1"
    fast_llm_api_base: str = "http://localhost:8080/v1"
    coding_llm_api_base: str = "http://localhost:8002/v1"
    llama_backup_api_base: str = "http://localhost:8080/v1"
    litellm_local_model_cost_map: bool = True
    litellm_telemetry: bool = False
    litellm_log: str = "ERROR"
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
    qdrant_shard_number: int = Field(default=1, ge=1, le=64)
    qdrant_replication_factor: int = Field(default=1, ge=1, le=16)
    qdrant_write_consistency_factor: int = Field(default=1, ge=1, le=16)
    enable_cache: bool = True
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
    a2a_max_retries: int = Field(default=3, ge=0, le=10)
    a2a_max_concurrent_requests: int = Field(default=100, ge=1, le=5000)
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
    allow_local_agent_fallback: bool = True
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
    max_execution_timeout_seconds: int = Field(default=60, ge=1, le=3600)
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
    otel_resource_attributes: str = ""
    langfuse_enabled: bool = False
    langsmith_api_key: SecretStr | None = None
    langsmith_project: str = "agentic-platform"
    langsmith_endpoint: str = "https://api.smith.langchain.com"
    log_level: str = "INFO"


class NotificationConfig(BaseModel):
    enabled: bool = False
    consumer_enabled: bool = True
    locale: Literal["vi", "en"] = "vi"
    default_min_severity: Literal["info", "warning", "critical"] = "warning"
    public_app_url: str | None = None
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
    slack_min_severity: Literal["info", "warning", "critical"] = "info"
    slack_rate_limit_per_second: float = Field(default=1.0, gt=0.0, le=100.0)
    telegram_enabled: bool = False
    telegram_bot_token: SecretStr | None = None
    telegram_chat_id: str | None = None
    telegram_message_thread_id: str | None = None
    telegram_api_base_url: str = "https://api.telegram.org"
    telegram_min_severity: Literal["info", "warning", "critical"] = "warning"
    telegram_rate_limit_per_minute: int = Field(default=20, ge=1, le=1000)
    zalo_enabled: bool = False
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
    zalo_rate_limit_per_second: float = Field(default=1.0, gt=0.0, le=100.0)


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

    @field_validator("data_root", mode="before")
    @classmethod
    def _blank_data_root_is_none(cls, value: object) -> object:
        if isinstance(value, str) and not value.strip():
            return None
        return value

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: type[BaseSettings],
        init_settings: PydanticBaseSettingsSource,
        env_settings: PydanticBaseSettingsSource,
        dotenv_settings: PydanticBaseSettingsSource,
        file_secret_settings: PydanticBaseSettingsSource,
    ) -> tuple[PydanticBaseSettingsSource, ...]:
        # Priority (highest first): init overrides > nested env > legacy flat
        # ConfigMap/ESO env aliases > dotenv file > secrets files.
        return (
            init_settings,
            env_settings,
            _LegacyFlatEnvSource(settings_cls),
            dotenv_settings,
            file_secret_settings,
        )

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

        if caps.needs_http or self.service_role == "agent":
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
            metrics_token = self.auth.metrics_auth_token
            if metrics_token is None or not metrics_token.get_secret_value().strip():
                raise ValueError("auth.metrics_auth_token is required for HTTP/A2A workloads in strict environments.")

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
        _validate_keypair_alignment(
            self.auth.approval_private_key, self.auth.approval_public_key, label="approval"
        )
        _validate_keypair_alignment(
            self.auth.delegated_worker_private_key,
            self.auth.delegated_worker_public_key,
            label="delegated_worker",
        )
        if self.rag.enable_qdrant and caps.needs_qdrant and not self.rag.qdrant_api_key:
            raise ValueError("rag.qdrant_api_key is required when Qdrant is enabled in strict environments.")
        if self.rag.enable_kg and self.rag.kg_backend == "neo4j" and not self.rag.neo4j_password.get_secret_value().strip():
            raise ValueError("rag.neo4j_password is required when Neo4j KG is enabled in strict environments.")
        if self.service_role == "temporal" and self.protocols.temporal_enabled and not (
            self.protocols.temporal_payload_key and self.protocols.temporal_payload_key.get_secret_value().strip()
        ):
            raise ValueError("protocols.temporal_payload_key is required for Temporal workers in strict environments.")
        if self.service_role == "mcp" and not self.auth.s2s_accepted_tokens:
            raise ValueError("auth.s2s_accepted_tokens is required for MCP servers in strict environments.")
        if self.notifications.enabled:
            n = self.notifications
            if n.slack_enabled:
                url = n.slack_webhook_url
                if not url or not url.get_secret_value().strip():
                    raise ValueError("notifications.slack_webhook_url is required when Slack is enabled.")
                _validate_https_url(url.get_secret_value(), field_name="notifications.slack_webhook_url")
            checks = [
                *([("telegram_api_base_url", n.telegram_api_base_url)] if n.telegram_enabled else []),
                *(
                    [
                        ("zalo_bot_api_base_url", n.zalo_bot_api_base_url),
                        ("zalo_oa_api_base_url", n.zalo_oa_api_base_url),
                        ("zalo_oa_oauth_url", n.zalo_oa_oauth_url),
                    ]
                    if n.zalo_enabled
                    else []
                ),
            ]
            for name, value in checks:
                _validate_https_url(value, field_name=f"notifications.{name}")
        return self


_SKIP = object()


def _parse_bool(raw: str, *, env_key: str) -> bool:
    normalized = raw.strip().lower()
    if normalized in {"1", "true", "yes", "on"}:
        return True
    if normalized in {"0", "false", "no", "off"}:
        return False
    raise ValueError(f"{env_key} must be a boolean value")


def _parse_json(raw: str, *, env_key: str) -> Any:
    try:
        return json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ValueError(f"{env_key} must contain valid JSON") from exc


def _parse_flat_value(raw: str, kind: str, env_key: str) -> Any:
    if kind == "optional":
        stripped = raw.strip()
        return stripped or None
    if not raw.strip():
        return _SKIP
    if kind == "bool":
        return _parse_bool(raw, env_key=env_key)
    if kind == "json":
        return _parse_json(raw, env_key=env_key)
    return raw.strip()


# Flat ConfigMap / ESO / .env aliases -> (nested Settings path, value kind).
# Default value kind is a plain string; Pydantic handles int/float coercion.
_FLAT_ENV_MAP: dict[str, tuple[str, str]] = {
    # Root
    "ENVIRONMENT": ("environment", "str"),
    "SERVICE_ROLE": ("service_role", "str"),
    "HOST": ("host", "str"),
    "PORT": ("port", "str"),
    "DEBUG": ("debug", "bool"),
    "DATA_ROOT": ("data_root", "optional"),
    "PROJECT_ROOT": ("project_root", "optional"),
    # Auth / security
    "REQUIRE_AUTHENTICATION": ("auth.require_auth", "bool"),
    "JWT_SECRET_KEY": ("auth.jwt_secret_key", "str"),
    "JWT_ALGORITHM": ("auth.jwt_algorithm", "str"),
    "JWT_ALLOWED_ALGORITHMS": ("auth.jwt_allowed_algorithms", "json"),
    "JWT_JWKS_URL": ("auth.jwt_jwks_url", "optional"),
    "JWT_ISSUER": ("auth.jwt_issuer", "str"),
    "JWT_AUDIENCE": ("auth.jwt_audience", "str"),
    "JWT_REVOCATION_CHECK": ("auth.jwt_revocation_check", "bool"),
    "ALLOWED_ORIGINS": ("auth.allowed_origins", "json"),
    "TRUSTED_PROXIES": ("auth.trusted_proxies", "json"),
    "S2S_INTERNAL_TOKEN": ("auth.s2s_service_token", "str"),
    "S2S_SERVICE_TOKENS": ("auth.s2s_accepted_tokens", "json"),
    "S2S_SERVICE_NAME": ("auth.s2s_service_name", "str"),
    "APPROVAL_PRIVATE_KEY": ("auth.approval_private_key", "optional"),
    "APPROVAL_PUBLIC_KEY": ("auth.approval_public_key", "optional"),
    "APPROVAL_KEY_ID": ("auth.approval_key_id", "str"),
    "APPROVAL_PREVIOUS_PUBLIC_KEYS": ("auth.approval_previous_public_keys", "json"),
    "APPROVAL_GRANT_TTL_SECONDS": ("auth.approval_grant_ttl_seconds", "str"),
    "DELEGATED_WORKER_PRIVATE_KEY": ("auth.delegated_worker_private_key", "optional"),
    "DELEGATED_WORKER_PUBLIC_KEY": ("auth.delegated_worker_public_key", "optional"),
    "DELEGATED_WORKER_KEY_ID": ("auth.delegated_worker_key_id", "str"),
    "METRICS_AUTH_TOKEN": ("auth.metrics_auth_token", "optional"),
    # Database / persistence
    "POSTGRES_URI": ("db.postgres_uri", "str"),
    "POSTGRES_POOL_MIN_SIZE": ("db.pool_min_size", "str"),
    "POSTGRES_POOL_MAX_SIZE": ("db.pool_max_size", "str"),
    "AUTO_RUN_MIGRATIONS": ("db.auto_run_migrations", "bool"),
    "CHECKPOINTER_BACKEND": ("db.checkpointer_backend", "str"),
    "CHECKPOINT_HMAC_SECRET": ("db.checkpoint_hmac_secret", "str"),
    "CHECKPOINT_HMAC_PREVIOUS_SECRETS": ("db.checkpoint_hmac_previous_secrets", "json"),
    "REDIS_CHECKPOINT_SERIALIZER": ("db.redis_checkpoint_serializer", "str"),
    "LTM_BACKEND": ("db.ltm_backend", "str"),
    "CHECKPOINT_RETENTION_SECONDS": ("db.checkpoint_retention_seconds", "str"),
    "LTM_RETENTION_DAYS": ("db.ltm_retention_days", "str"),
    "RETENTION_INTERVAL_SECONDS": ("db.retention_interval_seconds", "str"),
    # Redis / queue / rate limits
    "REDIS_URL": ("redis.cache_url", "str"),
    "REDIS_STATE_URL": ("redis.state_url", "optional"),
    "ENABLE_REDIS_CACHE": ("redis.enable_cache", "bool"),
    "ENABLE_REDIS_RATE_LIMIT": ("redis.enable_rate_limit", "bool"),
    "RATE_LIMIT_PER_MINUTE": ("redis.rate_limit_per_minute", "str"),
    "IP_RATE_LIMIT_PER_MINUTE": ("redis.ip_rate_limit_per_minute", "str"),
    "TOKEN_RATE_LIMIT_PER_MINUTE": ("redis.token_rate_limit_per_minute", "str"),
    "RATE_LIMIT_DEGRADED_LOCAL_FALLBACK": ("redis.rate_limit_degraded_local_fallback", "bool"),
    "REDIS_POOL_MAX_CONNECTIONS": ("redis.pool_max_connections", "str"),
    "THREAD_LEASE_TTL_SECONDS": ("redis.thread_lease_ttl_seconds", "str"),
    "THREAD_LEASE_RENEW_INTERVAL_SECONDS": ("redis.thread_lease_renew_interval_seconds", "str"),
    "JOB_STREAM_KEY": ("redis.job_stream_key", "str"),
    "JOB_DLQ_KEY": ("redis.job_dlq_key", "str"),
    "JOB_MAX_ATTEMPTS": ("redis.job_max_attempts", "str"),
    "JOB_CLAIM_IDLE_MS": ("redis.job_claim_idle_ms", "str"),
    "MAX_CONCURRENT_EXECUTIONS": ("redis.max_concurrent_executions", "str"),
    "MAX_QUEUE_DEPTH": ("redis.max_queue_depth", "str"),
    "WAIT_TIMEOUT_SECONDS": ("redis.wait_timeout_seconds", "str"),
    # LLM / embeddings / caches
    "DEFAULT_REASONING_MODEL": ("llm.default_reasoning_model", "str"),
    "DEFAULT_FAST_MODEL": ("llm.default_fast_model", "str"),
    "DEFAULT_CODING_MODEL": ("llm.default_coding_model", "str"),
    "DEFAULT_EMBEDDING_MODEL": ("llm.default_embedding_model", "str"),
    "GUARDRAIL_MODEL": ("llm.guardrail_model", "str"),
    "FALLBACK_MODEL": ("llm.fallback_model", "str"),
    "EMBEDDING_DIM": ("llm.embedding_dim", "str"),
    "EMBEDDING_API_BASE": ("llm.embedding_api_base", "str"),
    "EMBEDDING_API_KEY": ("llm.embedding_api_key", "optional"),
    "LITELLM_API_KEY": ("llm.litellm_api_key", "optional"),
    "VLLM_API_KEY": ("llm.vllm_api_key", "optional"),
    "LLAMA_API_KEY": ("llm.llama_api_key", "optional"),
    "REASONING_LLM_API_BASE": ("llm.reasoning_llm_api_base", "str"),
    "FAST_LLM_API_BASE": ("llm.fast_llm_api_base", "str"),
    "CODING_LLM_API_BASE": ("llm.coding_llm_api_base", "str"),
    "LLAMA_BACKUP_API_BASE": ("llm.llama_backup_api_base", "str"),
    "LLM_CONFIG_PATH": ("llm.config_path", "str"),
    "LITELLM_ROUTER_REDIS_ENABLED": ("llm.router_redis_enabled", "bool"),
    "LITELLM_LOCAL_MODEL_COST_MAP": ("llm.litellm_local_model_cost_map", "bool"),
    "LITELLM_TELEMETRY": ("llm.litellm_telemetry", "bool"),
    "LITELLM_LOG": ("llm.litellm_log", "str"),
    "ENABLE_PROMPT_CACHE": ("llm.enable_prompt_cache", "bool"),
    "ENABLE_SEMANTIC_CACHE": ("llm.enable_semantic_cache", "bool"),
    "ENABLE_KV_CACHE_PREFIX_OPTIMIZATION": ("llm.enable_kv_prefix_headers", "bool"),
    "LLM_REQUEST_TIMEOUT_SECONDS": ("llm.request_timeout_seconds", "str"),
    "LLM_MAX_RETRIES": ("llm.max_retries", "str"),
    "LLM_MAX_OUTPUT_TOKENS": ("llm.max_output_tokens", "str"),
    "LLM_CACHE_TTL_SECONDS": ("llm.cache_ttl_seconds", "str"),
    "ENFORCE_BUDGET_CAPS": ("llm.enforce_budget_caps", "bool"),
    "BILLING_BACKEND": ("llm.billing_backend", "str"),
    "BILLING_TARIFF_PATH": ("llm.billing_tariff_path", "optional"),
    "BILLING_BATCH_SIZE": ("llm.billing_batch_size", "str"),
    "BILLING_FLUSH_INTERVAL_SECONDS": ("llm.billing_flush_interval_seconds", "str"),
    # RAG / knowledge graph
    "ENABLE_QDRANT": ("rag.enable_qdrant", "bool"),
    "QDRANT_HOST": ("rag.qdrant_host", "str"),
    "QDRANT_PORT": ("rag.qdrant_port", "str"),
    "QDRANT_API_KEY": ("rag.qdrant_api_key", "optional"),
    "QDRANT_COLLECTION": ("rag.qdrant_collection", "str"),
    "QDRANT_USE_MEMORY": ("rag.qdrant_use_memory", "bool"),
    "QDRANT_SHARD_NUMBER": ("rag.qdrant_shard_number", "str"),
    "QDRANT_REPLICATION_FACTOR": ("rag.qdrant_replication_factor", "str"),
    "QDRANT_WRITE_CONSISTENCY_FACTOR": ("rag.qdrant_write_consistency_factor", "str"),
    "ENABLE_RAG_CACHE": ("rag.enable_cache", "bool"),
    "ENABLE_KNOWLEDGE_GRAPH": ("rag.enable_kg", "bool"),
    "KG_BACKEND": ("rag.kg_backend", "str"),
    "NEO4J_URL": ("rag.neo4j_url", "str"),
    "NEO4J_USER": ("rag.neo4j_user", "str"),
    "NEO4J_PASSWORD": ("rag.neo4j_password", "str"),
    "REQUIRE_EMBEDDING_SERVICE": ("rag.require_embedding_service", "bool"),
    "REQUIRE_NEURAL_RERANKER": ("rag.require_neural_reranker", "bool"),
    "ENFORCE_RAG_RBAC": ("rag.enforce_rbac", "bool"),
    "INCLUDE_PUBLIC_CORPUS": ("rag.include_public_corpus", "bool"),
    "RERANKER_MODEL": ("rag.reranker_model", "str"),
    "RERANKER_REVISION": ("rag.reranker_revision", "str"),
    "RAG_CHUNK_PARENT_SIZE": ("rag.chunk_parent_size", "str"),
    "RAG_CHUNK_CHILD_SIZE": ("rag.chunk_child_size", "str"),
    "RAG_CHUNK_OVERLAP": ("rag.chunk_overlap", "str"),
    "RAG_CACHE_TTL_SECONDS": ("rag.cache_ttl_seconds", "str"),
    "RAG_CACHE_MAX_ENTRIES": ("rag.cache_max_entries", "str"),
    # Protocols / A2A / MCP / Temporal
    "A2A_MODE": ("protocols.a2a_mode", "str"),
    "A2A_CHAT_AGENT_URL": ("protocols.a2a_chat_url", "str"),
    "A2A_RAG_AGENT_URL": ("protocols.a2a_rag_url", "str"),
    "A2A_CODING_AGENT_URL": ("protocols.a2a_coding_url", "str"),
    "A2A_CALL_TIMEOUT_SECONDS": ("protocols.a2a_call_timeout_seconds", "str"),
    "A2A_CODING_TIMEOUT_SECONDS": ("protocols.a2a_coding_timeout_seconds", "str"),
    "A2A_MAX_RETRIES": ("protocols.a2a_max_retries", "str"),
    "A2A_MAX_CONCURRENT_REQUESTS": ("protocols.a2a_max_concurrent_requests", "str"),
    "MCP_TRANSPORT": ("protocols.mcp_transport", "str"),
    "MCP_CODE_EXEC_URL": ("protocols.mcp_code_exec_url", "str"),
    "MCP_REPO_URL": ("protocols.mcp_repo_url", "str"),
    "MCP_WEB_SEARCH_URL": ("protocols.mcp_web_search_url", "str"),
    "MCP_ALLOWED_CALLERS": ("protocols.mcp_allowed_callers", "json"),
    "MCP_SERVICE_TENANTS": ("protocols.mcp_service_tenants", "json"),
    "MCP_SERVICE_AGENTS": ("protocols.mcp_service_agents", "json"),
    "USE_REMOTE_MCP": ("protocols.use_remote_mcp", "bool"),
    "ALLOW_LOCAL_AGENT_FALLBACK": ("protocols.allow_local_agent_fallback", "bool"),
    "TEMPORAL_ENABLED": ("protocols.temporal_enabled", "bool"),
    "TEMPORAL_HOST": ("protocols.temporal_host", "str"),
    "TEMPORAL_NAMESPACE": ("protocols.temporal_namespace", "str"),
    "TEMPORAL_TASK_QUEUE": ("protocols.temporal_task_queue", "str"),
    "TEMPORAL_TLS_ENABLED": ("protocols.temporal_tls_enabled", "bool"),
    "TEMPORAL_PAYLOAD_KEY": ("protocols.temporal_payload_key", "optional"),
    "TEMPORAL_HEARTBEAT_TIMEOUT_SECONDS": ("protocols.temporal_heartbeat_timeout_seconds", "str"),
    "TEMPORAL_CONTINUE_AS_NEW_EVENTS": ("protocols.temporal_continue_as_new_events", "str"),
    # Sandbox
    "K8S_SANDBOX_NAMESPACE": ("sandbox.k8s_namespace", "str"),
    "K8S_RUNTIME_CLASS": ("sandbox.k8s_runtime_class", "str"),
    "ALLOW_HOST_CODE_EXECUTION": ("sandbox.allow_host_exec", "bool"),
    "SANDBOX_EXECUTION_TIMEOUT_SECONDS": ("sandbox.execution_timeout_seconds", "str"),
    "SANDBOX_MAX_LOG_BYTES": ("sandbox.max_log_bytes", "str"),
    # Safety / guardrails
    "ENABLE_GUARDRAILS": ("safety.enable_guardrails", "bool"),
    "PII_REDACTION_ENABLED": ("safety.pii_redaction_enabled", "bool"),
    "SEMANTIC_GUARDRAIL_ENABLED": ("safety.semantic_guardrail_enabled", "bool"),
    "SEMANTIC_GUARDRAIL_TIMEOUT_SECONDS": ("safety.semantic_guardrail_timeout_seconds", "str"),
    "SEMANTIC_GUARDRAIL_SUSPICIOUS_ONLY": ("safety.semantic_guardrail_suspicious_only", "bool"),
    "STREAM_HOLD_CHARS": ("safety.stream_hold_chars", "str"),
    "POLICIES_PATH": ("safety.policies_path", "str"),
    "REQUIRE_TOOL_CALL_APPROVAL": ("safety.require_tool_approval", "bool"),
    "ENABLE_CHAT_FAST_PATH": ("safety.enable_chat_fast_path", "bool"),
    "FAST_HEURISTIC_PLANNER": ("safety.fast_heuristic_planner", "bool"),
    "MAX_EXECUTION_TIMEOUT_SECONDS": ("safety.max_execution_timeout_seconds", "str"),
    "GRAPH_RECURSION_LIMIT": ("safety.graph_recursion_limit", "str"),
    "GRAPH_EXECUTION_TIMEOUT_SECONDS": ("safety.graph_execution_timeout_seconds", "str"),
    # Observability
    "ENABLE_TRACING": ("obs.enable_tracing", "bool"),
    "OTEL_SERVICE_NAME": ("obs.otel_service_name", "str"),
    "OTEL_SERVICE_VERSION": ("obs.otel_service_version", "str"),
    "OTEL_EXPORTER_OTLP_ENDPOINT": ("obs.otel_endpoint", "str"),
    "OTEL_INSECURE": ("obs.otel_insecure", "bool"),
    "OTEL_LOGS_EXPORTER_ENABLED": ("obs.otel_logs_enabled", "bool"),
    "OTEL_METRICS_EXPORTER_ENABLED": ("obs.otel_metrics_enabled", "bool"),
    "OTEL_HIDE_LLM_IO": ("obs.otel_hide_llm_io", "bool"),
    "OTEL_RESOURCE_ATTRIBUTES": ("obs.otel_resource_attributes", "str"),
    "LANGFUSE_ENABLED": ("obs.langfuse_enabled", "bool"),
    "LANGCHAIN_API_KEY": ("obs.langsmith_api_key", "optional"),
    "LANGSMITH_API_KEY": ("obs.langsmith_api_key", "optional"),
    "LANGCHAIN_PROJECT": ("obs.langsmith_project", "str"),
    "LANGSMITH_PROJECT": ("obs.langsmith_project", "str"),
    "LANGCHAIN_ENDPOINT": ("obs.langsmith_endpoint", "str"),
    "LANGSMITH_ENDPOINT": ("obs.langsmith_endpoint", "str"),
    "LOG_LEVEL": ("obs.log_level", "str"),
    # Notifications
    "NOTIFICATIONS_ENABLED": ("notifications.enabled", "bool"),
    "NOTIFICATIONS_CONSUMER_ENABLED": ("notifications.consumer_enabled", "bool"),
    "NOTIFICATION_LOCALE": ("notifications.locale", "str"),
    "NOTIFICATION_DEFAULT_MIN_SEVERITY": ("notifications.default_min_severity", "str"),
    "NOTIFICATION_PUBLIC_APP_URL": ("notifications.public_app_url", "optional"),
    "NOTIFICATION_STREAM_KEY": ("notifications.stream_key", "str"),
    "NOTIFICATION_DLQ_KEY": ("notifications.dlq_key", "str"),
    "NOTIFICATION_DEDUP_TTL_SECONDS": ("notifications.dedup_ttl_seconds", "str"),
    "NOTIFICATION_MAX_RETRIES": ("notifications.max_retries", "str"),
    "NOTIFICATION_HTTP_TIMEOUT_SECONDS": ("notifications.http_timeout_seconds", "str"),
    "ALERTMANAGER_WEBHOOK_ENABLED": ("notifications.alertmanager_webhook_enabled", "bool"),
    "ALERTMANAGER_WEBHOOK_TOKEN": ("notifications.alertmanager_webhook_token", "optional"),
    "SLACK_NOTIFICATIONS_ENABLED": ("notifications.slack_enabled", "bool"),
    "SLACK_ENABLED": ("notifications.slack_enabled", "bool"),
    "SLACK_WEBHOOK_URL": ("notifications.slack_webhook_url", "optional"),
    "SLACK_ALLOWED_HOSTS": ("notifications.slack_allowed_hosts", "json"),
    "SLACK_MIN_SEVERITY": ("notifications.slack_min_severity", "str"),
    "SLACK_RATE_LIMIT_PER_SECOND": ("notifications.slack_rate_limit_per_second", "str"),
    "TELEGRAM_NOTIFICATIONS_ENABLED": ("notifications.telegram_enabled", "bool"),
    "TELEGRAM_ENABLED": ("notifications.telegram_enabled", "bool"),
    "TELEGRAM_BOT_TOKEN": ("notifications.telegram_bot_token", "optional"),
    "TELEGRAM_CHAT_ID": ("notifications.telegram_chat_id", "optional"),
    "TELEGRAM_MESSAGE_THREAD_ID": ("notifications.telegram_message_thread_id", "optional"),
    "TELEGRAM_API_BASE_URL": ("notifications.telegram_api_base_url", "str"),
    "TELEGRAM_MIN_SEVERITY": ("notifications.telegram_min_severity", "str"),
    "TELEGRAM_RATE_LIMIT_PER_MINUTE": ("notifications.telegram_rate_limit_per_minute", "str"),
    "ZALO_NOTIFICATIONS_ENABLED": ("notifications.zalo_enabled", "bool"),
    "ZALO_ENABLED": ("notifications.zalo_enabled", "bool"),
    "ZALO_MODE": ("notifications.zalo_mode", "str"),
    "ZALO_BOT_TOKEN": ("notifications.zalo_bot_token", "optional"),
    "ZALO_CHAT_ID": ("notifications.zalo_chat_id", "optional"),
    "ZALO_BOT_API_BASE_URL": ("notifications.zalo_bot_api_base_url", "str"),
    "ZALO_OA_ACCESS_TOKEN": ("notifications.zalo_oa_access_token", "optional"),
    "ZALO_OA_REFRESH_TOKEN": ("notifications.zalo_oa_refresh_token", "optional"),
    "ZALO_OA_APP_ID": ("notifications.zalo_oa_app_id", "optional"),
    "ZALO_OA_APP_SECRET": ("notifications.zalo_oa_app_secret", "optional"),
    "ZALO_OA_RECIPIENT_ID": ("notifications.zalo_oa_recipient_id", "optional"),
    "ZALO_OA_API_BASE_URL": ("notifications.zalo_oa_api_base_url", "str"),
    "ZALO_OA_OAUTH_URL": ("notifications.zalo_oa_oauth_url", "str"),
    "ZALO_MIN_SEVERITY": ("notifications.zalo_min_severity", "str"),
    "ZALO_RATE_LIMIT_PER_SECOND": ("notifications.zalo_rate_limit_per_second", "str"),
}


def _set_nested(target: dict[str, Any], path: str, value: Any) -> None:
    parts = path.split(".")
    cursor = target
    for part in parts[:-1]:
        existing = cursor.get(part)
        if not isinstance(existing, dict):
            existing = {}
            cursor[part] = existing
        cursor = existing
    cursor[parts[-1]] = value


class _LegacyFlatEnvSource(PydanticBaseSettingsSource):
    """Maps legacy flat ConfigMap/ESO env vars into nested Settings models."""

    def __init__(self, settings_cls: type[BaseSettings]) -> None:
        super().__init__(settings_cls)
        self._env: Mapping[str, str] = os.environ

    def get_field_value(self, field: Any, field_name: str) -> tuple[Any, str, bool]:
        return None, field_name, False

    def __call__(self) -> dict[str, Any]:
        values: dict[str, Any] = {}
        for env_key, (path, kind) in _FLAT_ENV_MAP.items():
            if env_key not in self._env:
                continue
            parsed = _parse_flat_value(self._env[env_key], kind, env_key)
            if parsed is _SKIP:
                continue
            _set_nested(values, path, parsed)

        db_values = values.get("db")
        has_explicit_checkpointer = isinstance(db_values, dict) and "checkpointer_backend" in db_values
        if "USE_POSTGRES_CHECKPOINT" in self._env and not has_explicit_checkpointer:
            enabled = _parse_bool(self._env["USE_POSTGRES_CHECKPOINT"], env_key="USE_POSTGRES_CHECKPOINT")
            _set_nested(values, "db.checkpointer_backend", "postgres" if enabled else "memory")

        k8s_sandbox = (
            _parse_bool(self._env["ENABLE_K8S_SANDBOX"], env_key="ENABLE_K8S_SANDBOX")
            if "ENABLE_K8S_SANDBOX" in self._env
            else False
        )
        docker_sandbox = (
            _parse_bool(self._env["ENABLE_DOCKER_SANDBOX"], env_key="ENABLE_DOCKER_SANDBOX")
            if "ENABLE_DOCKER_SANDBOX" in self._env
            else False
        )
        if k8s_sandbox:
            _set_nested(values, "sandbox.backend", "k8s")
        elif docker_sandbox:
            _set_nested(values, "sandbox.backend", "docker")
        return values


def load_settings(**overrides: object) -> Settings:
    """Explicit settings loader (no hidden mutable singleton)."""
    return Settings(**overrides)  # type: ignore[arg-type]
