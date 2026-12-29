"""Facade service owning notification queue, channel adapters, and dispatcher lifecycle."""

from __future__ import annotations

import logging
import socket
import uuid
from collections.abc import Callable
from typing import cast

from pydantic import SecretStr
from redis.exceptions import RedisError

from src.agentic.core.config import Settings, get_settings, is_strict_env
from src.agentic.core.context import get_request_id
from src.agentic.notifications.channels.base import NotificationChannel
from src.agentic.notifications.channels.slack import SlackChannel
from src.agentic.notifications.channels.telegram import TelegramChannel
from src.agentic.notifications.channels.zalo_bot import ZaloBotChannel
from src.agentic.notifications.channels.zalo_oa import ZaloOAChannel
from src.agentic.notifications.circuit_breaker import ChannelCircuitBreaker
from src.agentic.notifications.dispatcher import NotificationDispatcher
from src.agentic.notifications.models import (
    ALL_CHANNELS,
    ChannelDeliveryResult,
    NotificationChannelName,
    NotificationEvent,
    NotificationSeverity,
    NotificationStatus,
)
from src.agentic.notifications.queue import NotificationQueue, NotificationRedisClient
from src.agentic.notifications.rate_limit import ChannelRateLimiter, rate_spec_from_rps
from src.agentic.notifications.security import sanitize_notification_event
from src.agentic.observability.metrics import (
    NOTIFICATION_DELIVERIES_TOTAL,
    NOTIFICATION_ENQUEUED_TOTAL,
    OBSERVABILITY_ERRORS_TOTAL,
)

logger = logging.getLogger(__name__)


def _secret_str(value: SecretStr | str | None) -> str:
    if value is None:
        return ""
    if isinstance(value, SecretStr):
        return value.get_secret_value().strip()
    return value.strip()


def _state_redis_getter(settings: Settings) -> Callable[[], NotificationRedisClient | None]:
    def _getter() -> NotificationRedisClient | None:
        if not settings.redis_state_url:
            return None
        from src.agentic.core.redis import get_async_redis_client

        return cast(
            NotificationRedisClient | None,
            get_async_redis_client(settings.redis_state_url),
        )

    return _getter


def _build_channels(
    settings: Settings,
    *,
    redis_getter: Callable[[], NotificationRedisClient | None],
) -> dict[NotificationChannelName, NotificationChannel]:
    allow_http = not is_strict_env(settings)
    channels: dict[NotificationChannelName, NotificationChannel] = {}

    if settings.slack_notifications_enabled and _secret_str(settings.slack_webhook_url):
        allowed_hosts = {h.strip().lower() for h in settings.slack_allowed_hosts if h.strip()}
        channels["slack"] = SlackChannel(
            webhook_url=_secret_str(settings.slack_webhook_url),
            min_severity=settings.slack_min_severity,
            locale=settings.notification_locale,
            timeout_seconds=settings.notification_http_timeout_seconds,
            allowed_hosts=None if allow_http and not allowed_hosts else allowed_hosts,
            allow_http=allow_http,
        )

    if (
        settings.telegram_notifications_enabled
        and _secret_str(settings.telegram_bot_token)
        and (settings.telegram_chat_id or "").strip()
    ):
        channels["telegram"] = TelegramChannel(
            bot_token=_secret_str(settings.telegram_bot_token),
            chat_id=(settings.telegram_chat_id or "").strip(),
            message_thread_id=settings.telegram_message_thread_id,
            api_base_url=settings.telegram_api_base_url,
            min_severity=settings.telegram_min_severity,
            locale=settings.notification_locale,
            timeout_seconds=settings.notification_http_timeout_seconds,
            allow_http=allow_http,
        )

    if settings.zalo_notifications_enabled:
        if (
            settings.zalo_mode == "bot"
            and _secret_str(settings.zalo_bot_token)
            and (settings.zalo_chat_id or "").strip()
        ):
            channels["zalo"] = ZaloBotChannel(
                bot_token=_secret_str(settings.zalo_bot_token),
                chat_id=(settings.zalo_chat_id or "").strip(),
                api_base_url=settings.zalo_bot_api_base_url,
                min_severity=settings.zalo_min_severity,
                locale=settings.notification_locale,
                timeout_seconds=settings.notification_http_timeout_seconds,
                allow_http=allow_http,
            )
        elif (
            settings.zalo_mode == "oa_v3"
            and _secret_str(settings.zalo_oa_access_token)
            and _secret_str(settings.zalo_oa_refresh_token)
            and (settings.zalo_oa_app_id or "").strip()
            and _secret_str(settings.zalo_oa_app_secret)
            and (settings.zalo_oa_recipient_id or "").strip()
        ):
            channels["zalo"] = ZaloOAChannel(
                access_token=_secret_str(settings.zalo_oa_access_token),
                refresh_token=_secret_str(settings.zalo_oa_refresh_token),
                app_id=(settings.zalo_oa_app_id or "").strip(),
                app_secret=_secret_str(settings.zalo_oa_app_secret),
                recipient_id=(settings.zalo_oa_recipient_id or "").strip(),
                api_base_url=settings.zalo_oa_api_base_url,
                oauth_url=settings.zalo_oa_oauth_url,
                min_severity=settings.zalo_min_severity,
                locale=settings.notification_locale,
                timeout_seconds=settings.notification_http_timeout_seconds,
                allow_http=allow_http,
                redis_client_getter=redis_getter,
            )
    return channels


class NotificationService:
    """High-level notification entry point used by API routes and runtime hooks."""

    def __init__(
        self,
        settings: Settings | None = None,
        *,
        channels: dict[NotificationChannelName, NotificationChannel] | None = None,
        queue: NotificationQueue | None = None,
        rate_limiter: ChannelRateLimiter | None = None,
        circuit_breaker: ChannelCircuitBreaker | None = None,
    ) -> None:
        self._settings = settings or get_settings()
        redis_getter = _state_redis_getter(self._settings)
        consumer_name = f"{socket.gethostname()}-{uuid.uuid4().hex[:6]}"
        self._queue = queue or NotificationQueue(
            self._settings,
            redis_client_getter=redis_getter,
            consumer_name=consumer_name,
        )
        self._channels: dict[NotificationChannelName, NotificationChannel] = (
            dict(channels)
            if channels is not None
            else _build_channels(self._settings, redis_getter=redis_getter)
        )
        self._rate_limiter = rate_limiter or ChannelRateLimiter(
            limits={
                "slack": rate_spec_from_rps(self._settings.slack_rate_limit_per_second),
                "telegram": (self._settings.telegram_rate_limit_per_minute, 60.0),
                "zalo": rate_spec_from_rps(self._settings.zalo_rate_limit_per_second),
            },
            redis_client_getter=redis_getter,
        )
        self._circuit_breaker = circuit_breaker or ChannelCircuitBreaker()
        self._dispatcher = NotificationDispatcher(
            queue=self._queue,
            channels=self._channels,
            rate_limiter=self._rate_limiter,
            circuit_breaker=self._circuit_breaker,
            max_retries=self._settings.notification_max_retries,
        )

    @property
    def enabled(self) -> bool:
        return bool(self._settings.notifications_enabled)

    @property
    def queue(self) -> NotificationQueue:
        return self._queue

    @property
    def dispatcher(self) -> NotificationDispatcher:
        return self._dispatcher

    async def start_consumer(self) -> None:
        if (
            self._settings.notifications_enabled
            and self._settings.notifications_consumer_enabled
            and self._channels
        ):
            await self._dispatcher.start()

    async def stop_consumer(self) -> None:
        await self._dispatcher.stop()

    async def enqueue_event(
        self,
        event: NotificationEvent,
        *,
        bypass_dedup: bool = False,
    ) -> str:
        """Sanitize and enqueue an event without breaking callers on failure."""
        if not self._settings.notifications_enabled:
            return "disabled"
        sanitized = sanitize_notification_event(
            event,
            public_app_url=self._settings.notification_public_app_url,
            strict=is_strict_env(self._settings),
        )
        try:
            outcome = await self._queue.enqueue(
                sanitized,
                channels=ALL_CHANNELS,
                bypass_dedup=bypass_dedup,
            )
            if outcome == "queued":
                NOTIFICATION_ENQUEUED_TOTAL.labels(
                    event_type=sanitized.event_type,
                    severity=sanitized.severity,
                ).inc()
            else:
                NOTIFICATION_DELIVERIES_TOTAL.labels(
                    channel="all",
                    status="deduplicated",
                    event_type=sanitized.event_type,
                ).inc()
            return outcome
        except (RedisError, OSError, RuntimeError, ValueError, TypeError) as exc:
            OBSERVABILITY_ERRORS_TOTAL.labels(component="notifications").inc()
            logger.error("Failed to enqueue notification event '%s': %s", sanitized.event_type, exc)
            return "error"

    async def emit(
        self,
        *,
        event_type: str,
        title: str,
        summary: str,
        severity: NotificationSeverity = "warning",
        status: NotificationStatus = "event",
        source: str = "agentic-platform",
        fingerprint: str = "",
        correlation_id: str | None = None,
        tenant_id: str | None = None,
        thread_id: str | None = None,
        step_id: str | None = None,
        action_url: str | None = None,
        metadata: dict[str, str] | None = None,
        target_channels: tuple[NotificationChannelName, ...] | None = None,
        bypass_dedup: bool = False,
    ) -> bool:
        """Build, sanitize, and enqueue a runtime notification event."""
        if not self._settings.notifications_enabled:
            return False
        event = NotificationEvent(
            event_type=event_type,
            severity=severity,
            status=status,
            title=title,
            summary=summary,
            source=source,
            fingerprint=fingerprint,
            correlation_id=correlation_id or get_request_id(),
            tenant_id=tenant_id,
            thread_id=thread_id,
            step_id=step_id,
            action_url=action_url,
            metadata=metadata or {},
            target_channels=target_channels,
        )
        return (await self.enqueue_event(event, bypass_dedup=bypass_dedup)) == "queued"

    async def send_direct_test(
        self,
        channel_name: NotificationChannelName,
        *,
        message: str | None = None,
        actor_id: str = "platform_admin",
    ) -> ChannelDeliveryResult:
        """Send an immediate test notification directly to one configured channel."""
        channel = self._channels.get(channel_name)
        if channel is None:
            return ChannelDeliveryResult(
                outcome="permanent_error",
                error_code="channel_not_configured",
                error_message=f"Channel '{channel_name}' is not enabled or configured.",
            )
        event = sanitize_notification_event(
            NotificationEvent(
                event_type="test_ping",
                severity="critical",
                status="event",
                title="AIAgent Webhook Test",
                summary=message or f"Kiểm tra kết nối webhook từ AIAgent (actor={actor_id}).",
                source="api.admin.notifications",
                correlation_id=get_request_id(),
                metadata={"channel": channel_name, "actor": actor_id},
            ),
            public_app_url=self._settings.notification_public_app_url,
            strict=is_strict_env(self._settings),
        )
        return await channel.send(event)

    async def status_snapshot(self) -> dict[str, object]:
        """Return redacted operational status for admin inspection."""
        channels_status: dict[str, dict[str, object]] = {}
        for name in ALL_CHANNELS:
            channel = self._channels.get(name)
            if channel is None:
                channels_status[name] = {"channel": name, "enabled": False}
            else:
                channels_status[name] = {
                    **channel.status_snapshot(),
                    "circuit": self._circuit_breaker.snapshot(name),
                }
        q_depth, dlq_depth = 0, 0
        try:
            q_depth, dlq_depth = await self._queue.depths()
        except (RedisError, OSError, RuntimeError, ValueError, TypeError) as exc:
            logger.warning("Failed to inspect notification queue depth: %s", exc)
        return {
            "enabled": self._settings.notifications_enabled,
            "consumer_enabled": self._settings.notifications_consumer_enabled,
            "locale": self._settings.notification_locale,
            "queue_depth": q_depth,
            "dlq_depth": dlq_depth,
            "channels": channels_status,
        }

    async def aclose(self) -> None:
        await self._dispatcher.stop()
        for channel in self._channels.values():
            await channel.aclose()


_service_instance: NotificationService | None = None


def get_notification_service() -> NotificationService:
    """Return the lazy process-wide NotificationService singleton."""
    global _service_instance
    if _service_instance is None:
        _service_instance = NotificationService()
    return _service_instance


def reset_notification_service() -> None:
    """Reset the singleton (used in tests and config reloads)."""
    global _service_instance
    _service_instance = None


async def aclose_notification_clients() -> None:
    """Gracefully stop the dispatcher and close all outbound webhook HTTP pools."""
    global _service_instance
    if _service_instance is not None:
        await _service_instance.aclose()
        _service_instance = None
