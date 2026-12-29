"""Zalo Official Account (OA) API v3 adapter with distributed OAuth token rotation."""

from __future__ import annotations

import asyncio
import json
import logging
import uuid
from collections.abc import Awaitable, Callable
from contextlib import suppress
from typing import Protocol

import httpx
from redis.exceptions import RedisError

from src.agentic.notifications.channels.base import build_async_client, parse_retry_after
from src.agentic.notifications.formatting import Locale, build_zalo_messages
from src.agentic.notifications.models import (
    ChannelDeliveryResult,
    NotificationChannelName,
    NotificationEvent,
    NotificationSeverity,
)
from src.agentic.notifications.security import mask_secret_url, validate_outbound_url

logger = logging.getLogger(__name__)

_TOKEN_EXPIRED_CODE = -216
_PERMANENT_OA_CODES = frozenset({-201, -204, -205, -213, -214, -230})
_RETRYABLE_OA_CODES = frozenset({-203, -222})
_TOKEN_REDIS_KEY = "agentic:notifications:zalo_oa:tokens"
_LOCK_REDIS_KEY = "agentic:notifications:zalo_oa:refresh_lock"
_RELEASE_LOCK_LUA = """
if redis.call('GET', KEYS[1]) == ARGV[1] then
    return redis.call('DEL', KEYS[1])
end
return 0
"""


class _ZaloRedisClient(Protocol):
    def get(self, key: str) -> Awaitable[str | bytes | None]: ...
    def set(
        self,
        key: str,
        value: str,
        *,
        nx: bool = False,
        ex: int | None = None,
    ) -> Awaitable[object]: ...
    def eval(
        self,
        script: str,
        numkeys: int,
        *args: str | float | int,
    ) -> Awaitable[object]: ...


class ZaloOAChannel:
    """Delivers CS messages via Zalo OA API v3 with safe single-use refresh rotation."""

    name: NotificationChannelName = "zalo"

    def __init__(
        self,
        *,
        access_token: str,
        refresh_token: str,
        app_id: str,
        app_secret: str,
        recipient_id: str,
        api_base_url: str = "https://openapi.zalo.me",
        oauth_url: str = "https://oauth.zaloapp.com/v4/oa/access_token",
        min_severity: NotificationSeverity = "critical",
        locale: Locale = "vi",
        timeout_seconds: float = 8.0,
        allow_http: bool = False,
        redis_client_getter: Callable[[], _ZaloRedisClient | None] | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self._access_token = access_token.strip()
        self._refresh_token = refresh_token.strip()
        self._app_id = app_id.strip()
        self._app_secret = app_secret.strip()
        self._recipient_id = recipient_id.strip()
        if not all(
            (
                self._access_token,
                self._refresh_token,
                self._app_id,
                self._app_secret,
                self._recipient_id,
            )
        ):
            raise ValueError("Zalo OA v3 requires access token, refresh token, app credentials, and recipient_id.")
        self._api_base_url = validate_outbound_url(api_base_url, allow_http=allow_http).rstrip("/")
        self._oauth_url = validate_outbound_url(oauth_url, allow_http=allow_http)
        self._endpoint = f"{self._api_base_url}/v3.0/oa/message/cs"
        self.min_severity = min_severity
        self._locale = locale
        self._timeout_seconds = timeout_seconds
        self._redis_client_getter = redis_client_getter
        self._transport = transport
        self._client: httpx.AsyncClient | None = None
        self._refresh_lock = asyncio.Lock()

    def _get_client(self) -> httpx.AsyncClient:
        if self._client is None or self._client.is_closed:
            self._client = build_async_client(
                timeout_seconds=self._timeout_seconds,
                transport=self._transport,
            )
        return self._client

    def _mask(self, text: str) -> str:
        return mask_secret_url(
            text,
            (self._access_token, self._refresh_token, self._app_secret),
        )

    def _redis(self) -> _ZaloRedisClient | None:
        return self._redis_client_getter() if callable(self._redis_client_getter) else None

    async def _load_tokens(self) -> tuple[str, str]:
        redis_cli = self._redis()
        if redis_cli is not None:
            try:
                raw = await redis_cli.get(_TOKEN_REDIS_KEY)
                if raw:
                    data = json.loads(raw.decode("utf-8") if isinstance(raw, bytes) else str(raw))
                    access = str(data.get("access_token") or "").strip()
                    refresh = str(data.get("refresh_token") or "").strip()
                    if access and refresh:
                        self._access_token = access
                        self._refresh_token = refresh
            except (RedisError, OSError, RuntimeError, ValueError, TypeError) as exc:
                logger.warning("Could not read Zalo OA tokens from Redis: %s", self._mask(str(exc)))
        return self._access_token, self._refresh_token

    async def _store_tokens(self, access_token: str, refresh_token: str) -> None:
        self._access_token = access_token
        self._refresh_token = refresh_token
        redis_cli = self._redis()
        if redis_cli is not None:
            try:
                await redis_cli.set(
                    _TOKEN_REDIS_KEY,
                    json.dumps(
                        {"access_token": access_token, "refresh_token": refresh_token}
                    ),
                )
            except (RedisError, OSError, RuntimeError, ValueError, TypeError) as exc:
                logger.warning("Could not persist rotated Zalo OA tokens to Redis: %s", self._mask(str(exc)))

    async def _refresh_access_token(self, stale_access_token: str) -> bool:
        """Rotate single-use Zalo OA refresh token under in-process + Redis lock."""
        async with self._refresh_lock:
            redis_cli = self._redis()
            lock_token = uuid.uuid4().hex
            acquired_redis_lock = False
            if redis_cli is not None:
                try:
                    acquired_redis_lock = bool(
                        await redis_cli.set(_LOCK_REDIS_KEY, lock_token, nx=True, ex=15)
                    )
                    if not acquired_redis_lock:
                        await asyncio.sleep(0.3)
                        new_access, _ = await self._load_tokens()
                        return bool(new_access and new_access != stale_access_token)
                except (RedisError, OSError, RuntimeError, ValueError, TypeError) as exc:
                    logger.warning("Zalo OA Redis lock failed: %s", self._mask(str(exc)))
            try:
                current_access, current_refresh = await self._load_tokens()
                if current_access and current_access != stale_access_token:
                    return True
                resp = await self._get_client().post(
                    self._oauth_url,
                    headers={
                        "secret_key": self._app_secret,
                        "Content-Type": "application/x-www-form-urlencoded",
                    },
                    data={
                        "app_id": self._app_id,
                        "refresh_token": current_refresh,
                        "grant_type": "refresh_token",
                    },
                )
                if resp.status_code != 200:
                    return False
                data = resp.json()
                new_access = str(data.get("access_token") or "").strip()
                new_refresh = str(data.get("refresh_token") or current_refresh).strip()
                if not new_access:
                    return False
                await self._store_tokens(new_access, new_refresh)
                return True
            except (httpx.HTTPError, RedisError, OSError, RuntimeError, ValueError, TypeError) as exc:
                logger.warning("Zalo OA token refresh failed: %s", self._mask(str(exc)))
                return False
            finally:
                if redis_cli is not None and acquired_redis_lock:
                    with suppress(Exception):
                        await redis_cli.eval(_RELEASE_LOCK_LUA, 1, _LOCK_REDIS_KEY, lock_token)

    async def _post_chunk(self, chunk: str, *, allow_refresh: bool) -> ChannelDeliveryResult:
        access_token, _ = await self._load_tokens()
        try:
            resp = await self._get_client().post(
                self._endpoint,
                headers={"access_token": access_token, "Content-Type": "application/json"},
                json={
                    "recipient": {"user_id": self._recipient_id},
                    "message": {"text": chunk},
                },
            )
        except httpx.TimeoutException as exc:
            return ChannelDeliveryResult(
                outcome="retryable_error",
                error_code="timeout",
                error_message=self._mask(str(exc) or "Zalo OA timeout"),
            )
        except httpx.HTTPError as exc:
            return ChannelDeliveryResult(
                outcome="retryable_error",
                error_code="network_error",
                error_message=self._mask(str(exc) or "Zalo OA transport error"),
            )

        data: dict[str, object] = {}
        try:
            parsed = resp.json()
            if isinstance(parsed, dict):
                data = parsed
        except ValueError:
            data = {}

        zalo_error = data.get("error")
        if resp.status_code == 200 and zalo_error in (0, None):
            return ChannelDeliveryResult(outcome="sent", status_code=200)

        if zalo_error == _TOKEN_EXPIRED_CODE and allow_refresh:
            refreshed = await self._refresh_access_token(access_token)
            if refreshed:
                return await self._post_chunk(chunk, allow_refresh=False)
            return ChannelDeliveryResult(
                outcome="permanent_error",
                status_code=resp.status_code,
                error_code=str(_TOKEN_EXPIRED_CODE),
                error_message="Zalo OA access token expired and refresh failed",
            )

        description = self._mask(str(data.get("message") or resp.text)[:240])
        if resp.status_code == 429 or zalo_error in _RETRYABLE_OA_CODES:
            return ChannelDeliveryResult(
                outcome="retryable_error",
                status_code=resp.status_code,
                retry_after_seconds=parse_retry_after(resp.headers.get("Retry-After")),
                error_code=str(zalo_error or "rate_limited"),
                error_message=description or "Zalo OA rate limited",
            )
        if resp.status_code >= 500:
            return ChannelDeliveryResult(
                outcome="retryable_error",
                status_code=resp.status_code,
                error_code=f"http_{resp.status_code}",
                error_message=description or "Zalo OA upstream error",
            )
        if zalo_error in _PERMANENT_OA_CODES or 400 <= resp.status_code < 500:
            return ChannelDeliveryResult(
                outcome="permanent_error",
                status_code=resp.status_code,
                error_code=str(zalo_error or resp.status_code),
                error_message=description or "Zalo OA rejected message",
            )
        return ChannelDeliveryResult(
            outcome="permanent_error",
            status_code=resp.status_code,
            error_code=str(zalo_error or "unknown"),
            error_message=description or "Zalo OA delivery failed",
        )

    async def send(self, event: NotificationEvent) -> ChannelDeliveryResult:
        chunks = build_zalo_messages(event, locale=self._locale, max_chars=2000)
        last_result = ChannelDeliveryResult(outcome="sent", status_code=200)
        for chunk in chunks:
            res = await self._post_chunk(chunk, allow_refresh=True)
            if res.outcome != "sent":
                return res
            last_result = res
        return last_result

    def status_snapshot(self) -> dict[str, object]:
        suffix = self._recipient_id[-4:] if len(self._recipient_id) > 4 else "****"
        return {
            "channel": self.name,
            "enabled": True,
            "mode": "oa_v3",
            "min_severity": self.min_severity,
            "destination": f"oa_user:***{suffix}",
        }

    async def aclose(self) -> None:
        if self._client is not None and not self._client.is_closed:
            await self._client.aclose()
        self._client = None
