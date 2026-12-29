"""Cohesive settings mixins and strict notification validation helpers."""

from __future__ import annotations

from contextlib import suppress
from ipaddress import ip_address
from typing import Literal
from urllib.parse import urlparse

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings


class SettingsExtensions(BaseSettings):
    """Evaluation, observability, and outbound notification settings groups."""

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


def secret_value(secret: SecretStr | None) -> str:
    """Extract and strip a SecretStr value, returning '' when unset."""
    return secret.get_secret_value().strip() if secret is not None else ""


def validate_https_public_url(
    raw_url: str,
    *,
    field_name: str,
    allowed_hosts: set[str] | None = None,
    required_path_prefix: str | None = None,
) -> None:
    """Validate that a strict-environment outbound URL is public HTTPS."""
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


def validate_strict_notifications(settings: SettingsExtensions) -> None:
    """Validate notification webhook configuration fail-closed in strict envs."""
    if settings.alertmanager_webhook_enabled:
        token = secret_value(settings.alertmanager_webhook_token)
        if len(token) < 32 or token.lower() in {"changeme", "secret", "default", "replace_me"}:
            raise ValueError(
                "Production Inviolable Violated: alertmanager_webhook_token must be at least 32 characters and non-placeholder."
            )
    if not settings.notifications_enabled:
        return
    if settings.notification_public_app_url:
        validate_https_public_url(
            settings.notification_public_app_url,
            field_name="notification_public_app_url",
        )
    if settings.slack_notifications_enabled:
        webhook_url = secret_value(settings.slack_webhook_url)
        if not webhook_url:
            raise ValueError(
                "Production Inviolable Violated: slack_webhook_url is required when Slack notifications are enabled."
            )
        allowed = {h.strip().lower() for h in settings.slack_allowed_hosts if h.strip()}
        validate_https_public_url(
            webhook_url,
            field_name="slack_webhook_url",
            allowed_hosts=allowed,
            required_path_prefix="/services/",
        )
    if settings.telegram_notifications_enabled:
        if not secret_value(settings.telegram_bot_token) or not (
            settings.telegram_chat_id or ""
        ).strip():
            raise ValueError(
                "Production Inviolable Violated: telegram_bot_token and telegram_chat_id are required when Telegram notifications are enabled."
            )
        validate_https_public_url(
            settings.telegram_api_base_url,
            field_name="telegram_api_base_url",
        )
    if settings.zalo_notifications_enabled:
        if settings.zalo_mode == "bot":
            if not secret_value(settings.zalo_bot_token) or not (
                settings.zalo_chat_id or ""
            ).strip():
                raise ValueError(
                    "Production Inviolable Violated: zalo_bot_token and zalo_chat_id are required when zalo_mode='bot'."
                )
            validate_https_public_url(
                settings.zalo_bot_api_base_url,
                field_name="zalo_bot_api_base_url",
            )
        else:
            missing_oa = (
                not secret_value(settings.zalo_oa_access_token)
                or not secret_value(settings.zalo_oa_refresh_token)
                or not (settings.zalo_oa_app_id or "").strip()
                or not secret_value(settings.zalo_oa_app_secret)
                or not (settings.zalo_oa_recipient_id or "").strip()
            )
            if missing_oa:
                raise ValueError(
                    "Production Inviolable Violated: Zalo OA v3 requires access token, refresh token, app_id, app_secret, and recipient_id."
                )
            validate_https_public_url(
                settings.zalo_oa_api_base_url,
                field_name="zalo_oa_api_base_url",
            )
            validate_https_public_url(
                settings.zalo_oa_oauth_url,
                field_name="zalo_oa_oauth_url",
            )
