"""Typed Pydantic v2 configuration for the standalone PEFT microservice."""

from __future__ import annotations

import secrets
from ipaddress import ip_address, ip_network
from pathlib import Path
from typing import Literal
from urllib.parse import urlparse

from pydantic import BaseModel, Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

Environment = Literal["development", "test", "staging", "production"]
StorageBackend = Literal["sqlite", "memory"]


def _validate_https_url(url: str, *, field_name: str, permit_internal_host: bool = False) -> None:
    parsed = urlparse(url.strip())
    host = (parsed.hostname or "").strip().lower()
    if (
        parsed.scheme.lower() != "https"
        or not host
        or parsed.username
        or parsed.password
        or parsed.fragment
    ):
        raise ValueError(f"{field_name} must be an HTTPS URL without credentials or fragments")
    if not permit_internal_host:
        if host == "localhost":
            raise ValueError(f"{field_name} must not target localhost in strict mode")
        try:
            ip = ip_address(host)
        except ValueError:
            ip = None
        if ip is not None and (
            ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved
        ):
            raise ValueError(f"{field_name} must not target private/loopback IP in strict mode")


class AuthSettings(BaseModel):
    """Authentication & authorization configuration (fail-closed in strict envs)."""

    require_auth: bool = True
    jwt_secret_key: SecretStr = Field(default_factory=lambda: SecretStr(secrets.token_urlsafe(48)))
    jwt_algorithm: str = "HS256"
    jwt_allowed_algorithms: list[str] = Field(default_factory=lambda: ["HS256", "RS256", "ES256"])
    jwt_jwks_url: str | None = None
    jwt_issuer: str = "agentic-platform"
    jwt_audience: str = "peft-service"
    api_keys: dict[str, list[str]] = Field(
        default_factory=dict,
        description="Optional dev/service bearer API keys mapping key -> list of scopes. Forbidden in strict mode without JWT.",
    )
    revoked_jtis: list[str] = Field(default_factory=list)
    metrics_auth_token: SecretStr | None = None
    allowed_origins: list[str] = Field(
        default_factory=lambda: ["http://localhost:3000", "http://localhost:8090"]
    )


class RateLimitSettings(BaseModel):
    """Per-tenant and pre-auth IP request rate limiting."""

    enabled: bool = False
    requests_per_minute: int = Field(default=120, ge=1, le=100_000)
    pre_auth_requests_per_minute: int = Field(default=300, ge=1, le=100_000)
    window_seconds: float = Field(default=60.0, gt=0.0, le=3600.0)
    max_tracked_keys: int = Field(default=4096, ge=64, le=100_000)
    trusted_proxies: list[str] = Field(
        default_factory=list,
        description="Trusted reverse-proxy IPs or CIDRs allowed to supply X-Forwarded-For.",
    )

    @field_validator("trusted_proxies")
    @classmethod
    def _validate_trusted_proxies(cls, values: list[str]) -> list[str]:
        normalized: list[str] = []
        for entry in values:
            cleaned = entry.strip()
            if not cleaned:
                continue
            # Raises ValueError if invalid IP or CIDR.
            normalized.append(str(ip_network(cleaned, strict=False)))
        return normalized


class StorageSettings(BaseModel):
    """Artifact storage & metadata persistence configuration."""

    backend: StorageBackend = "sqlite"
    root_dir: Path = Field(default_factory=lambda: Path("./data/peft"))
    database_filename: str = "peft_registry.sqlite3"
    adapters_subdir: str = "adapters"
    checkpoints_subdir: str = "checkpoints"
    exports_subdir: str = "exports"
    datasets_subdir: str = "datasets"
    enforce_safetensors: bool = True
    max_dataset_file_bytes: int = Field(default=512 * 1024 * 1024, ge=1024)
    min_free_disk_bytes: int = Field(default=1024 * 1024 * 1024, ge=0)


class TrainingSettings(BaseModel):
    """Execution limits, queueing, and security guardrails for fine-tuning jobs."""

    execution_backend: Literal["subprocess", "thread"] = "subprocess"
    max_concurrent_jobs: int = Field(default=2, ge=1, le=64)
    max_queue_depth: int = Field(default=64, ge=1, le=10_000)
    max_jobs_per_tenant: int = Field(default=8, ge=1, le=1000)
    max_job_runtime_seconds: int = Field(default=14_400, ge=60, le=604_800)
    cancel_grace_seconds: float = Field(default=15.0, gt=0.5, le=300.0)
    max_steps_limit: int = Field(default=100_000, ge=1, le=1_000_000)
    max_epochs_limit: float = Field(default=20.0, gt=0.0, le=100.0)
    max_lora_rank: int = Field(default=256, ge=1, le=2048)
    max_seq_length: int = Field(default=32_768, ge=64, le=262_144)
    allow_remote_code: bool = False
    require_pinned_revision: bool = False
    allowed_model_prefixes: list[str] = Field(
        default_factory=list,
        description="When non-empty, restricts base models to listed HF org/repo prefixes.",
    )
    allowed_dataset_prefixes: list[str] = Field(
        default_factory=list,
        description="When non-empty, restricts remote HF dataset IDs to listed prefixes.",
    )
    allow_simulated_fallback: bool = False
    require_gpu: bool = False
    heartbeat_interval_seconds: float = Field(default=15.0, ge=1.0, le=300.0)
    job_retry_attempts: int = Field(default=1, ge=0, le=5)
    job_retry_backoff_seconds: float = Field(default=5.0, ge=0.0, le=300.0)
    default_device_map: str = "auto"
    default_seed: int = Field(default=42, ge=0)
    max_request_body_bytes: int = Field(default=4 * 1024 * 1024, ge=4096)


class ObservabilitySettings(BaseModel):
    """Structured logging, Prometheus, and optional OpenTelemetry settings."""

    service_name: str = "agentic-peft-service"
    service_version: str = "1.0.0"
    log_level: str = "INFO"
    enable_otel: bool = False
    otel_endpoint: str = "http://localhost:4317"
    otel_insecure: bool = True
    hide_dataset_samples: bool = True


class PEFTServiceSettings(BaseSettings):
    """Root settings for the standalone PEFT microservice.

    Environment variables use the `PEFT_` prefix with `__` nested delimiter,
    for example `PEFT_AUTH__REQUIRE_AUTH=true` or `PEFT_TRAINING__MAX_CONCURRENT_JOBS=4`.
    """

    model_config = SettingsConfigDict(
        env_prefix="PEFT_",
        env_nested_delimiter="__",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    environment: Environment = "development"
    host: str = "127.0.0.1"
    port: int = Field(default=8090, ge=1, le=65535)
    debug: bool = False

    auth: AuthSettings = Field(default_factory=AuthSettings)
    rate_limit: RateLimitSettings = Field(default_factory=RateLimitSettings)
    storage: StorageSettings = Field(default_factory=StorageSettings)
    training: TrainingSettings = Field(default_factory=TrainingSettings)
    obs: ObservabilitySettings = Field(default_factory=ObservabilitySettings)

    @property
    def is_strict(self) -> bool:
        return self.environment in {"staging", "production"}

    @property
    def db_path(self) -> Path:
        return self.storage.root_dir / self.storage.database_filename

    @property
    def adapters_dir(self) -> Path:
        return self.storage.root_dir / self.storage.adapters_subdir

    @property
    def checkpoints_dir(self) -> Path:
        return self.storage.root_dir / self.storage.checkpoints_subdir

    @property
    def exports_dir(self) -> Path:
        return self.storage.root_dir / self.storage.exports_subdir

    @property
    def datasets_dir(self) -> Path:
        return self.storage.root_dir / self.storage.datasets_subdir

    def ensure_directories(self) -> None:
        if self.storage.backend == "memory":
            return
        for path in (
            self.storage.root_dir,
            self.adapters_dir,
            self.checkpoints_dir,
            self.exports_dir,
            self.datasets_dir,
        ):
            path.mkdir(parents=True, exist_ok=True)

    @model_validator(mode="after")
    def enforce_strict_invariants(self) -> PEFTServiceSettings:
        if not self.is_strict:
            return self
        self.debug = False
        self.storage.enforce_safetensors = True
        self.obs.hide_dataset_samples = True
        self.rate_limit.enabled = True
        if self.storage.backend == "memory":
            raise ValueError("In-memory storage backend is forbidden in strict environments.")
        if self.training.execution_backend != "subprocess":
            raise ValueError(
                "training.execution_backend must be 'subprocess' in strict environments for reliable GPU reclaim."
            )
        if self.training.allow_remote_code:
            raise ValueError("trust_remote_code is forbidden in strict environments.")
        if self.training.allow_simulated_fallback:
            raise ValueError("Simulated training fallback is forbidden in strict environments.")
        if not self.training.require_pinned_revision:
            raise ValueError("training.require_pinned_revision must be True in strict environments.")
        if not self.auth.require_auth:
            raise ValueError("auth.require_auth must be True in strict environments.")
        if self.auth.api_keys:
            raise ValueError("Static auth.api_keys are forbidden in strict environments; use OIDC/JWKS.")
        if not self.auth.jwt_jwks_url:
            raise ValueError("auth.jwt_jwks_url is required in strict environments.")
        _validate_https_url(
            self.auth.jwt_jwks_url,
            field_name="auth.jwt_jwks_url",
            permit_internal_host=True,
        )
        allowed_algs = {a.upper() for a in self.auth.jwt_allowed_algorithms}
        if not allowed_algs or not allowed_algs.issubset({"RS256", "ES256"}):
            raise ValueError("Only RS256/ES256 JWT algorithms are allowed in strict environments.")
        if self.auth.jwt_algorithm.upper() not in allowed_algs:
            raise ValueError("auth.jwt_algorithm must be included in auth.jwt_allowed_algorithms.")
        for origin in self.auth.allowed_origins:
            if origin == "*":
                raise ValueError("Wildcard CORS origin '*' is forbidden in strict environments.")
            _validate_https_url(origin, field_name="auth.allowed_origins")
        metrics_token = self.auth.metrics_auth_token
        if metrics_token is None or not metrics_token.get_secret_value().strip():
            raise ValueError("auth.metrics_auth_token is required in strict environments.")
        return self


def load_settings() -> PEFTServiceSettings:
    """Load PEFT microservice settings from environment and optional `.env`."""
    return PEFTServiceSettings()
