"""FastAPI middlewares for distributed tracing, metrics, request-id, and rate limiting."""

import asyncio
import ipaddress
import logging
import threading
import time
import uuid
from collections import defaultdict
from typing import Any, cast

from fastapi import Request
from fastapi.responses import JSONResponse
from opentelemetry import trace
from opentelemetry.trace.propagation.tracecontext import TraceContextTextMapPropagator
from starlette.datastructures import MutableHeaders
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from src.agentic.core.config import Settings, get_settings, is_strict_env
from src.agentic.core.context import REQUEST_ID_VAR
from src.agentic.core.redaction import redact_credentials
from src.agentic.observability.metrics import RATE_LIMIT_REJECTIONS_TOTAL, REQUEST_DURATION
from src.agentic.safety.policy import get_policy_manager

logger = logging.getLogger(__name__)

# REQUEST_ID_VAR is defined in core/context and re-exported here.

_MAX_BODY_BYTES = 2 * 1024 * 1024
_RATE_LIMIT_SCRIPT = """
redis.call('ZREMRANGEBYSCORE', KEYS[1], 0, ARGV[1])
local count = redis.call('ZCARD', KEYS[1])
if count >= tonumber(ARGV[2]) then
    local oldest = redis.call('ZRANGE', KEYS[1], 0, 0, 'WITHSCORES')
    local retry = 60
    if oldest[2] then
        retry = math.ceil(tonumber(oldest[2]) + 60 - tonumber(ARGV[3]))
    end
    if retry < 1 then retry = 1 end
    return -retry
end
redis.call('ZADD', KEYS[1], ARGV[3], ARGV[4])
redis.call('EXPIRE', KEYS[1], 65)
return 1
"""
_TOKEN_LIMIT_SCRIPT = """
redis.call('ZREMRANGEBYSCORE', KEYS[1], 0, ARGV[1])
local entries = redis.call('ZRANGE', KEYS[1], 0, -1, 'WITHSCORES')
local total = 0
local oldest_score = nil
for i = 1, #entries, 2 do
    local match = string.match(entries[i], ":(%d+):")
    if match then total = total + tonumber(match) end
    if not oldest_score then oldest_score = tonumber(entries[i + 1]) end
end
if total + tonumber(ARGV[2]) > tonumber(ARGV[3]) then
    local retry = 60
    if oldest_score then
        retry = math.ceil(oldest_score + 60 - tonumber(ARGV[4]))
    end
    if retry < 1 then retry = 1 end
    return -retry
end
redis.call('ZADD', KEYS[1], ARGV[4], ARGV[5])
redis.call('EXPIRE', KEYS[1], 65)
return 1
"""
_TOKEN_REFUND_SCRIPT = """
local refund = tonumber(ARGV[1])
if not refund or refund <= 0 then return 0 end
local entries = redis.call('ZREVRANGE', KEYS[1], 0, 0, 'WITHSCORES')
if #entries < 2 then return 0 end
local member = entries[1]
local score = entries[2]
local ts, tok_str, nonce = string.match(member, "^([^:]+):(%d+):(.*)$")
if not tok_str then return 0 end
local tok = tonumber(tok_str)
local remaining = math.max(0, tok - refund)
redis.call('ZREM', KEYS[1], member)
if remaining > 0 then
    redis.call('ZADD', KEYS[1], score, ts .. ':' .. tostring(remaining) .. ':' .. nonce)
end
return tok - remaining
"""


class RateLimiterUnavailable(RuntimeError):
    """Raised when the authoritative distributed limiter cannot be reached."""


def _parse_content_length(request: Request) -> int:
    """Parse a client-supplied Content-Length without ever raising."""
    raw = request.headers.get("content-length")
    if not raw:
        return 0
    try:
        value = int(raw)
    except (TypeError, ValueError):
        return 0
    return value if value >= 0 else 0


def _parse_retry(result: Any) -> tuple[bool, int]:
    """Translate a Lua result into (allowed, retry_after)."""
    if isinstance(result, (int, float)):
        value = int(result)
        return (True, 0) if value == 1 else (False, abs(value) or 1)
    return True, 0


class SlidingWindowRateLimiter:
    """Thread-safe sliding window rate limiter supporting Redis and in-memory fallback,
    with dual enforcement for Request Limits and Token Tier Quotas.
    """

    def __init__(
        self,
        limit_per_minute: int = 120,
        ip_limit_per_minute: int | None = None,
        token_limit_per_minute: int = 100_000,
        redis_url: str | None = None,
        enable_redis: bool = False,
        enable_token_limit: bool = True,
    ) -> None:
        if limit_per_minute < 1:
            raise ValueError("limit_per_minute must be >= 1")
        if token_limit_per_minute < 1:
            raise ValueError("token_limit_per_minute must be >= 1")
        if ip_limit_per_minute is not None and ip_limit_per_minute < 1:
            raise ValueError("ip_limit_per_minute must be >= 1")
        self.limit = limit_per_minute
        self.ip_limit = ip_limit_per_minute or limit_per_minute
        self.token_limit = token_limit_per_minute
        self.enable_token_limit = enable_token_limit
        self.requests: dict[str, list[float]] = defaultdict(list)
        self.token_requests: dict[str, list[tuple[float, int]]] = defaultdict(list)
        self._lock = threading.Lock()
        self._redis_client: Any = None
        self.enable_redis = enable_redis

        if enable_redis and redis_url:
            try:
                from src.agentic.core.redis import get_redis_client

                client = get_redis_client(redis_url)
                if client is None:
                    import redis

                    client = redis.Redis.from_url(
                        redis_url, socket_timeout=0.5, decode_responses=True
                    )
                client.ping()
                self._redis_client = client
                logger.info(
                    "Initialized Distributed Redis Rate Limiter at %s",
                    redact_credentials(redis_url),
                )
            except Exception as e:
                # Redis is the authoritative limiter in production: fail fast
                # instead of silently degrading to per-process memory.
                logger.error("Could not connect to Redis for rate limiting: %s", e)
                raise RateLimiterUnavailable(
                    "Redis rate limiter is enabled but unreachable"
                ) from e

    def _limit_for_key(self, client_key: str) -> int:
        """Use a larger aggregate guard for IPs than for authenticated users."""
        return self.ip_limit if client_key.startswith("ip:") else self.limit

    def _eval(self, script: str, key: str, args: list[Any]) -> tuple[bool, int]:
        """Execute an atomic Lua script. The non-atomic pipeline fallback was removed."""
        if self._redis_client is None:
            raise RateLimiterUnavailable("No Redis client configured")
        try:
            result = self._redis_client.eval(script, 1, key, *args)
        except Exception as ex:
            logger.error("Redis rate limiter evaluation failed: %s", ex)
            if self.enable_redis:
                raise RateLimiterUnavailable("Redis rate limiter unavailable") from ex
            raise
        return _parse_retry(result)

    async def ais_allowed(self, client_key: str, cost: int = 1) -> tuple[bool, int]:
        """Async rate limit check using pooled ``redis.asyncio`` when active."""
        if self._redis_client is not None:
            from src.agentic.core.redis import get_async_redis_client

            async_cli = get_async_redis_client(get_settings().redis_url)
            if async_cli is not None:
                now = time.time()
                window_start = now - 60.0
                redis_key = f"rl:{client_key}"
                member = f"{now}:{uuid.uuid4().hex[:6]}"
                try:
                    effective_limit = self._limit_for_key(client_key)
                    res = await async_cli.eval(
                        _RATE_LIMIT_SCRIPT, 1, redis_key, window_start, effective_limit, now, member
                    )
                    return _parse_retry(res)
                except Exception as ex:
                    logger.error("Async Redis rate limiter evaluation failed: %s", ex)
                    if self.enable_redis:
                        raise RateLimiterUnavailable("Redis rate limiter unavailable") from ex
                    raise
        return self.is_allowed(client_key, cost=cost)

    def is_allowed(self, client_key: str, cost: int = 1) -> tuple[bool, int]:
        """Checks if request count is within limit_per_minute."""
        now = time.time()
        window_start = now - 60.0

        if self._redis_client is not None:
            redis_key = f"rl:{client_key}"
            member = f"{now}:{uuid.uuid4().hex[:6]}"
            return self._eval(
                _RATE_LIMIT_SCRIPT,
                redis_key,
                [window_start, self._limit_for_key(client_key), now, member],
            )

        with self._lock:
            if len(self.requests) > 500:
                stale_keys = [
                    k for k, v in self.requests.items() if not v or v[-1] <= window_start
                ]
                for k in stale_keys:
                    del self.requests[k]
                while len(self.requests) > 1000:
                    self.requests.pop(next(iter(self.requests)))

            valid_times = [t for t in self.requests[client_key] if t > window_start]
            if len(valid_times) >= self._limit_for_key(client_key):
                retry_after = max(1, int(60.0 - (now - valid_times[0]))) if valid_times else 60
                self.requests[client_key] = valid_times
                return False, retry_after
            valid_times.append(now)
            self.requests[client_key] = valid_times
            return True, 0

    async def ais_token_allowed(self, client_key: str, tokens: int) -> tuple[bool, int]:
        """Async token quota check using pooled ``redis.asyncio`` when active."""
        if not self.enable_token_limit:
            return True, 0
        if self._redis_client is not None:
            from src.agentic.core.redis import get_async_redis_client

            async_cli = get_async_redis_client(get_settings().redis_url)
            if async_cli is not None:
                now = time.time()
                window_start = now - 60.0
                redis_key = f"rl:tokens:{client_key}"
                member = f"{now}:{tokens}:{uuid.uuid4().hex[:6]}"
                try:
                    res = await async_cli.eval(
                        _TOKEN_LIMIT_SCRIPT,
                        1,
                        redis_key,
                        window_start,
                        tokens,
                        self.token_limit,
                        now,
                        member,
                    )
                    return _parse_retry(res)
                except Exception as ex:
                    logger.error("Async Redis token limiter evaluation failed: %s", ex)
                    if self.enable_redis:
                        raise RateLimiterUnavailable("Redis rate limiter unavailable") from ex
                    raise
        return self.is_token_allowed(client_key, tokens)

    def is_token_allowed(self, client_key: str, tokens: int) -> tuple[bool, int]:
        """Checks if token consumption is within token_limit_per_minute."""
        if not self.enable_token_limit:
            return True, 0

        now = time.time()
        window_start = now - 60.0

        if self._redis_client is not None:
            redis_key = f"rl:tokens:{client_key}"
            member = f"{now}:{tokens}:{uuid.uuid4().hex[:6]}"
            return self._eval(
                _TOKEN_LIMIT_SCRIPT,
                redis_key,
                [window_start, tokens, self.token_limit, now, member],
            )

        with self._lock:
            if len(self.token_requests) > 500:
                stale_keys = [
                    k for k, v in self.token_requests.items() if not v or v[-1][0] <= window_start
                ]
                for k in stale_keys:
                    del self.token_requests[k]
                while len(self.token_requests) > 1000:
                    self.token_requests.pop(next(iter(self.token_requests)))

            valid_entries = [e for e in self.token_requests[client_key] if e[0] > window_start]
            total_tokens = sum(e[1] for e in valid_entries)
            if total_tokens + tokens > self.token_limit:
                oldest_t = valid_entries[0][0] if valid_entries else now
                retry_after = max(1, int(60.0 - (now - oldest_t)))
                self.token_requests[client_key] = valid_entries
                return False, retry_after
            valid_entries.append((now, tokens))
            self.token_requests[client_key] = valid_entries
            return True, 0

    def refund_tokens(self, client_key: str, tokens: int) -> None:
        """Refund unused pre-reserved output tokens in the current sliding window."""
        if not self.enable_token_limit or tokens <= 0:
            return
        if self._redis_client is not None:
            try:
                self._redis_client.eval(_TOKEN_REFUND_SCRIPT, 1, f"rl:tokens:{client_key}", tokens)
            except Exception as ex:
                logger.debug("Sync Redis token refund skipped: %s", ex)
            return
        with self._lock:
            entries = self.token_requests.get(client_key)
            if not entries:
                return
            ts, last_tokens = entries[-1]
            remaining = max(0, last_tokens - tokens)
            if remaining == 0:
                entries.pop()
            else:
                entries[-1] = (ts, remaining)

    async def arefund_tokens(self, client_key: str, tokens: int) -> None:
        """Async counterpart of :meth:`refund_tokens`."""
        if not self.enable_token_limit or tokens <= 0:
            return
        if self._redis_client is not None:
            from src.agentic.core.redis import get_async_redis_client

            async_cli = get_async_redis_client(get_settings().redis_url)
            if async_cli is not None:
                try:
                    await async_cli.eval(_TOKEN_REFUND_SCRIPT, 1, f"rl:tokens:{client_key}", tokens)
                except Exception as ex:
                    logger.debug("Async Redis token refund skipped: %s", ex)
                return
        self.refund_tokens(client_key, tokens)


class FailClosedRateLimiter:
    """Sentinel used when the authoritative production limiter is unavailable.

    When constructed with ``settings`` at startup, it periodically attempts to
    reconnect to Redis so a transient Redis startup race recovers automatically
    without requiring a pod restart. Until Redis recovers, every check fails
    closed by raising :class:`RateLimiterUnavailable`.
    """

    def __init__(
        self,
        settings: Settings | None = None,
        retry_interval_seconds: float = 2.0,
    ) -> None:
        self._settings = settings
        self._retry_interval = retry_interval_seconds
        self._last_attempt = 0.0
        self._lock = threading.Lock()
        self._recovered: SlidingWindowRateLimiter | None = None
        self._degraded_local: SlidingWindowRateLimiter | None = None

    def _get_degraded_local(self) -> SlidingWindowRateLimiter | None:
        if self._settings is None or not getattr(
            self._settings, "rate_limit_degraded_local_fallback", False
        ):
            return None
        if self._degraded_local is None:
            self._degraded_local = SlidingWindowRateLimiter(
                limit_per_minute=max(1, self._settings.rate_limit_per_minute // 4),
                ip_limit_per_minute=max(1, getattr(self._settings, "ip_rate_limit_per_minute", self._settings.rate_limit_per_minute) // 4),
                token_limit_per_minute=max(1, self._settings.token_rate_limit_per_minute // 4),
                enable_redis=False,
                enable_token_limit=self._settings.enable_token_rate_limit,
            )
        return self._degraded_local

    def try_recover(self) -> SlidingWindowRateLimiter | None:
        """Attempt bounded-rate recovery of the Redis-backed rate limiter."""
        if self._recovered is not None:
            return self._recovered
        if self._settings is None:
            return None
        now = time.monotonic()
        with self._lock:
            if self._recovered is not None:
                return self._recovered
            if now - self._last_attempt < self._retry_interval:
                return None
            self._last_attempt = now
            try:
                limiter = SlidingWindowRateLimiter(
                    limit_per_minute=self._settings.rate_limit_per_minute,
                    ip_limit_per_minute=getattr(self._settings, "ip_rate_limit_per_minute", self._settings.rate_limit_per_minute),
                    token_limit_per_minute=self._settings.token_rate_limit_per_minute,
                    redis_url=self._settings.redis_url,
                    enable_redis=self._settings.enable_redis_rate_limit,
                    enable_token_limit=self._settings.enable_token_rate_limit,
                )
            except RateLimiterUnavailable:
                return None
            self._recovered = limiter
            logger.info("Redis rate limiter recovered; leaving fail-closed mode.")
            return limiter

    def is_ready(self) -> bool:
        """Return True once a Redis-backed limiter is active."""
        return self.try_recover() is not None

    async def ais_allowed(self, client_key: str, cost: int = 1) -> tuple[bool, int]:
        recovered = self.try_recover()
        if recovered is not None:
            return await recovered.ais_allowed(client_key, cost=cost)
        local_limiter = self._get_degraded_local()
        if local_limiter is not None:
            return local_limiter.is_allowed(client_key, cost=cost)
        raise RateLimiterUnavailable("Authoritative Redis rate limiter is unavailable")

    async def ais_token_allowed(self, client_key: str, tokens: int) -> tuple[bool, int]:
        recovered = self.try_recover()
        if recovered is not None:
            return await recovered.ais_token_allowed(client_key, tokens)
        local_limiter = self._get_degraded_local()
        if local_limiter is not None:
            return local_limiter.is_token_allowed(client_key, tokens)
        raise RateLimiterUnavailable("Authoritative Redis rate limiter is unavailable")

    def is_allowed(self, client_key: str, cost: int = 1) -> tuple[bool, int]:
        recovered = self.try_recover()
        if recovered is not None:
            return recovered.is_allowed(client_key, cost=cost)
        local_limiter = self._get_degraded_local()
        if local_limiter is not None:
            return local_limiter.is_allowed(client_key, cost=cost)
        raise RateLimiterUnavailable("Authoritative Redis rate limiter is unavailable")

    def is_token_allowed(self, client_key: str, tokens: int) -> tuple[bool, int]:
        recovered = self.try_recover()
        if recovered is not None:
            return recovered.is_token_allowed(client_key, tokens)
        local_limiter = self._get_degraded_local()
        if local_limiter is not None:
            return local_limiter.is_token_allowed(client_key, tokens)
        raise RateLimiterUnavailable("Authoritative Redis rate limiter is unavailable")

    def refund_tokens(self, client_key: str, tokens: int) -> None:
        recovered = self.try_recover()
        if recovered is not None:
            recovered.refund_tokens(client_key, tokens)
            return
        local_limiter = self._get_degraded_local()
        if local_limiter is not None:
            local_limiter.refund_tokens(client_key, tokens)

    async def arefund_tokens(self, client_key: str, tokens: int) -> None:
        recovered = self.try_recover()
        if recovered is not None:
            await recovered.arefund_tokens(client_key, tokens)
            return
        local_limiter = self._get_degraded_local()
        if local_limiter is not None:
            await local_limiter.arefund_tokens(client_key, tokens)


class _LazySettingsProxy:
    """Defer ``get_settings()`` until attribute access so importing middleware has no side effects."""

    def __getattr__(self, name: str) -> object:
        return getattr(get_settings(), name)


_settings: Settings = cast(Settings, _LazySettingsProxy())


def _validate_trusted_proxies(settings: Settings) -> None:
    if is_strict_env(settings) and settings.service_role in {"all", "api"}:
        if not settings.trusted_proxies:
            raise RuntimeError(
                "Strict API startup requires trusted_proxies; refusing to share one IP rate-limit bucket."
            )
        try:
            for proxy in settings.trusted_proxies:
                ipaddress.ip_network(proxy.strip(), strict=False)
        except ValueError as exc:
            raise RuntimeError("Strict API startup requires valid trusted_proxies CIDRs.") from exc


_rate_limiter: SlidingWindowRateLimiter | FailClosedRateLimiter | None = None


def _build_rate_limiter() -> SlidingWindowRateLimiter | FailClosedRateLimiter:
    """Construct the limiter on first use, never as an import side effect."""
    settings = get_settings()
    _validate_trusted_proxies(settings)
    try:
        return SlidingWindowRateLimiter(
            limit_per_minute=settings.rate_limit_per_minute,
            ip_limit_per_minute=getattr(
                settings,
                "ip_rate_limit_per_minute",
                settings.rate_limit_per_minute,
            ),
            token_limit_per_minute=settings.token_rate_limit_per_minute,
            redis_url=settings.redis_url,
            enable_redis=settings.enable_redis_rate_limit,
            enable_token_limit=settings.enable_token_rate_limit,
        )
    except RateLimiterUnavailable:
        # Only reachable if an operator enabled Redis but the service is down.
        # Degrade to a local limiter with a loud warning rather than crashing
        # module import; production readiness checks catch this configuration.
        if is_strict_env(settings):
            logger.critical(
                "Redis rate limiter unavailable at startup; failing closed with auto-recovery"
            )
            return FailClosedRateLimiter(settings=settings)
        logger.error("Redis rate limiter unavailable at startup; using in-memory limiter")
        return SlidingWindowRateLimiter(
            limit_per_minute=settings.rate_limit_per_minute,
            ip_limit_per_minute=getattr(
                settings, "ip_rate_limit_per_minute", settings.rate_limit_per_minute
            ),
            token_limit_per_minute=settings.token_rate_limit_per_minute,
            enable_redis=False,
            enable_token_limit=settings.enable_token_rate_limit,
        )


def get_rate_limiter() -> SlidingWindowRateLimiter | FailClosedRateLimiter:
    """Return the process limiter, building it once on first use."""
    global _rate_limiter
    if _rate_limiter is None:
        _rate_limiter = _build_rate_limiter()
    return _rate_limiter


def is_rate_limiter_ready() -> bool:
    """Return whether the configured rate limiter is operational (and attempt recovery)."""
    limiter = get_rate_limiter()
    if isinstance(limiter, FailClosedRateLimiter):
        return limiter.is_ready()
    return True

def _trusted_proxies() -> tuple[ipaddress.IPv4Network | ipaddress.IPv6Network, ...]:
    return tuple(
        ipaddress.ip_network(cidr, strict=False)
        for cidr in get_settings().trusted_proxies
        if cidr.strip()
    )


def _is_trusted_proxy(ip: str) -> bool:
    try:
        address = ipaddress.ip_address(ip)
    except ValueError:
        return False
    return any(address in network for network in _trusted_proxies())


def resolve_client_ip(request: Request) -> str:
    """Resolve the client IP, trusting X-Forwarded-For only behind known proxies."""
    peer = request.client.host if request.client else "unknown"
    forwarded = request.headers.get("x-forwarded-for")
    if not forwarded or not _is_trusted_proxy(peer):
        return peer
    for candidate in reversed([p.strip() for p in forwarded.split(",") if p.strip()]):
        try:
            address = ipaddress.ip_address(candidate)
        except ValueError:
            continue
        if not _is_trusted_proxy(str(address)):
            return str(address)
    return peer


def estimate_tokens_from_request(
    content_length: int,
    content_type: str = "",
    is_chunked: bool = False,
    actual_bytes: int | None = None,
) -> int:
    """Estimate request tokens from measured payload bytes.

    ``Content-Length`` and ``Transfer-Encoding`` are client-controlled, so the
    middleware passes the actual number of bytes read from the body when
    available. Chunked requests no longer receive a free 50-token allowance.
    """
    size = actual_bytes if actual_bytes is not None else content_length
    if size <= 0:
        # Preserve the legacy floor for callers that only pass a header value;
        # an actually measured empty body legitimately costs zero prompt tokens.
        return 10 if actual_bytes is None else 0
    if actual_bytes is None and is_chunked:
        # Backward-compatible fallback only when we cannot measure the body.
        return max(10, int(size / 3.2))
    effective_bytes = max(1, size - 30) if size > 40 else size
    floor = 10 if actual_bytes is None else 1
    return max(floor, int(effective_bytes / 3.2))


async def _read_asgi_body_with_cap(request: Request, receive: Receive) -> tuple[int, Receive]:
    """Read and replay a size-capped ASGI HTTP request body without BaseHTTPMiddleware buffering."""
    declared = _parse_content_length(request)
    if declared > _MAX_BODY_BYTES:
        raise ValueError("Request body exceeds maximum permitted size")
    buffered_events: list[Message] = []
    total_bytes = 0
    while True:
        event = await receive()
        buffered_events.append(event)
        if event.get("type") == "http.request":
            chunk = event.get("body", b"")
            total_bytes += len(chunk)
            if total_bytes > _MAX_BODY_BYTES:
                raise ValueError("Request body exceeds maximum permitted size")
            if not event.get("more_body", False):
                break
        elif event.get("type") == "http.disconnect":
            break

    idx = 0

    async def replay_receive() -> Message:
        nonlocal idx
        if idx < len(buffered_events):
            ev = buffered_events[idx]
            idx += 1
            return ev
        return await receive()

    return total_bytes, replay_receive


def resolve_rate_limit_key(
    request: Request,
    verified_payload_sink: dict[str, Any] | None = None,
) -> str:
    """Derive a per-tenant/subject rate-limit key from a verified Bearer JWT, falling back to client IP."""
    auth_header = request.headers.get("Authorization", "")
    if auth_header.startswith("Bearer "):
        token = auth_header[7:].strip()
        if token:
            try:
                from src.agentic.api.deps import decode_bearer_jwt
                from src.agentic.core.config import get_settings

                settings = get_settings()
                if settings.jwt_jwks_url or settings.jwt_secret_key:
                    payload = decode_bearer_jwt(token, settings)
                    if verified_payload_sink is not None:
                        verified_payload_sink["token"] = token
                        verified_payload_sink["payload"] = payload
                    sub = str(payload.get("sub") or "").strip()
                    tenant = str(payload.get("tenant_id") or payload.get("client_id") or "default").strip()
                    if sub:
                        return f"tenant:{tenant}:{sub}"
            except Exception:
                # Fall back to IP bucket on invalid/expired tokens rather than 500 or polluting tenant keys.
                pass
    return f"ip:{resolve_client_ip(request)}"


class RequestIDAndMetricsMiddleware:
    """Pure ASGI middleware for Rate Limiting, OTel Tracing, and end-to-end Prometheus latency."""

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope.get("type") != "http":
            await self.app(scope, receive, send)
            return

        from src.agentic.api.deps import reset_verified_jwt_context, set_verified_jwt_context

        request = Request(scope, receive=receive)
        raw_request_id = request.headers.get("X-Request-ID", "").strip()
        if raw_request_id and len(raw_request_id) <= 64 and all(
            c.isalnum() or c in "-_." for c in raw_request_id
        ):
            request_id = raw_request_id
        else:
            request_id = str(uuid.uuid4())
        token = REQUEST_ID_VAR.set(request_id)
        jwt_ctx_token: object | None = None
        path = request.url.path
        start_time = time.perf_counter()
        effective_receive = receive
        reserved_output_tokens = 0

        try:
            # Preflight and health/metrics endpoints bypass rate limits.
            if request.method != "OPTIONS" and not path.startswith(("/health", "/ready", "/metrics")):
                rate_limiter = get_rate_limiter()
                # Cheap unauthenticated IP guard *before* JWT/JWKS parsing. An
                # attacker cannot force per-request signature/JWKS work unless
                # the source IP is already within its request budget.
                ip_key = f"ip:{resolve_client_ip(request)}"
                try:
                    if isinstance(rate_limiter, (SlidingWindowRateLimiter, FailClosedRateLimiter)):
                        ip_allowed, ip_retry = await rate_limiter.ais_allowed(ip_key)
                    else:
                        ip_allowed, ip_retry = await asyncio.to_thread(
                            rate_limiter.is_allowed, ip_key
                        )
                except RateLimiterUnavailable:
                    RATE_LIMIT_REJECTIONS_TOTAL.labels(layer="unavailable").inc()
                    resp = self._error_response(
                        request_id, 503, "Rate limiter unavailable", None, start_time
                    )
                    await resp(scope, receive, send)
                    return
                if not ip_allowed:
                    RATE_LIMIT_REJECTIONS_TOTAL.labels(layer="request").inc()
                    logger.warning("Rate limit exceeded for key: %s", ip_key)
                    resp = self._error_response(
                        request_id,
                        429,
                        "Rate limit exceeded. Please slow down.",
                        {"Retry-After": str(ip_retry)},
                        start_time,
                    )
                    await resp(scope, receive, send)
                    return

                verified_sink: dict[str, Any] = {}
                rate_key = await asyncio.to_thread(resolve_rate_limit_key, request, verified_sink)
                if "payload" in verified_sink:
                    jwt_ctx_token = set_verified_jwt_context(
                        verified_sink["token"], verified_sink["payload"]
                    )
                if rate_key != ip_key:
                    try:
                        if isinstance(
                            rate_limiter, (SlidingWindowRateLimiter, FailClosedRateLimiter)
                        ):
                            allowed, retry_after = await rate_limiter.ais_allowed(rate_key)
                        else:
                            allowed, retry_after = await asyncio.to_thread(
                                rate_limiter.is_allowed, rate_key
                            )
                    except RateLimiterUnavailable:
                        RATE_LIMIT_REJECTIONS_TOTAL.labels(layer="unavailable").inc()
                        resp = self._error_response(
                            request_id, 503, "Rate limiter unavailable", None, start_time
                        )
                        await resp(scope, receive, send)
                        return
                    if not allowed:
                        RATE_LIMIT_REJECTIONS_TOTAL.labels(layer="request").inc()
                        logger.warning("Rate limit exceeded for key: %s", rate_key)
                        resp = self._error_response(
                            request_id,
                            429,
                            "Rate limit exceeded. Please slow down.",
                            {"Retry-After": str(retry_after)},
                            start_time,
                        )
                        await resp(scope, receive, send)
                        return

                actual_bytes: int | None = None
                if request.method in {"POST", "PUT", "PATCH"}:
                    # Enforce the body ceiling for *every* mutating endpoint,
                    # not only the token-limited chat routes.
                    try:
                        actual_bytes, effective_receive = await _read_asgi_body_with_cap(
                            request, receive
                        )
                    except ValueError:
                        resp = self._error_response(
                            request_id, 413, "Payload too large", None, start_time
                        )
                        await resp(scope, receive, send)
                        return

                reserved_output_tokens = 0
                if (
                    _settings.enable_token_rate_limit
                    and request.method == "POST"
                    and path.startswith(
                    ("/api/v1/chat", "/a2a/tasks", "/tasks")
                    )
                ):
                    estimated_tokens = estimate_tokens_from_request(
                        _parse_content_length(request),
                        request.headers.get("content-type", ""),
                        is_chunked=request.headers.get("transfer-encoding", "").lower() == "chunked",
                        actual_bytes=actual_bytes,
                    )
                    max_output = int(
                        get_policy_manager().get_guardrails_config().get("max_output_tokens", 4096)
                    )
                    estimated_tokens += max_output
                    try:
                        if isinstance(
                            rate_limiter, (SlidingWindowRateLimiter, FailClosedRateLimiter)
                        ):
                            tok_allowed, tok_retry = await rate_limiter.ais_token_allowed(
                                rate_key, estimated_tokens
                            )
                        else:
                            tok_allowed, tok_retry = await asyncio.to_thread(
                                rate_limiter.is_token_allowed, rate_key, estimated_tokens
                            )
                    except RateLimiterUnavailable:
                        RATE_LIMIT_REJECTIONS_TOTAL.labels(layer="unavailable").inc()
                        resp = self._error_response(
                            request_id, 503, "Rate limiter unavailable", None, start_time
                        )
                        await resp(scope, receive, send)
                        return
                    if not tok_allowed:
                        RATE_LIMIT_REJECTIONS_TOTAL.labels(layer="token").inc()
                        logger.warning(
                            "Token tier rate limit exceeded for key %s (estimated=%d)",
                            rate_key,
                            estimated_tokens,
                        )
                        resp = self._error_response(
                            request_id,
                            429,
                            f"Token tier rate limit exceeded ({_settings.token_rate_limit_per_minute} tokens/min).",
                            {"Retry-After": str(tok_retry)},
                            start_time,
                        )
                        await resp(scope, receive, send)
                        return
                    reserved_output_tokens = max_output

            tracer = trace.get_tracer("agentic-api")
            extracted_context = TraceContextTextMapPropagator().extract(carrier=request.headers)
            span_name = f"HTTP {request.method} {path}"
            with tracer.start_as_current_span(span_name, context=extracted_context) as span:
                span.set_attribute("http.method", request.method)
                span.set_attribute("http.url", str(request.url))
                span.set_attribute("http.request_id", request_id)
                trace_id = format(span.get_span_context().trace_id, "032x")

                status_label = "error"
                started_response = False
                observed = False
                response_body_bytes = 0
                response_status = 200

                def _observe_once() -> None:
                    nonlocal observed
                    if not observed:
                        observed = True
                        REQUEST_DURATION.labels(
                            component="api", status=status_label
                        ).observe(time.perf_counter() - start_time)

                async def send_wrapper(message: Message) -> None:
                    nonlocal status_label, started_response, response_body_bytes, response_status
                    msg_type = message.get("type")
                    if msg_type == "http.response.start":
                        started_response = True
                        status_code = int(message.get("status", 200))
                        response_status = status_code
                        status_label = "success" if status_code < 500 else "error"
                        headers = MutableHeaders(scope=message)
                        headers["X-Request-ID"] = request_id
                        headers["X-Trace-ID"] = trace_id
                        headers["X-Response-Time"] = f"{time.perf_counter() - start_time:.4f}s"
                    elif msg_type == "http.response.body":
                        response_body_bytes += len(message.get("body", b""))
                    await send(message)
                    if msg_type == "http.response.body" and not message.get("more_body", False):
                        _observe_once()

                try:
                    await self.app(scope, effective_receive, send_wrapper)
                except Exception as exc:
                    logger.error(
                        "Unhandled exception on %s %s: %s",
                        request.method,
                        path,
                        exc,
                        exc_info=True,
                    )
                    span.record_exception(exc)
                    span.set_status(trace.StatusCode.ERROR, str(exc))
                    status_label = "error"
                    if not started_response:
                        err_resp = self._error_response(
                            request_id, 500, "Internal Server Error", None, start_time
                        )
                        err_resp.headers["X-Trace-ID"] = trace_id
                        err_resp.headers["X-Response-Time"] = (
                            f"{time.perf_counter() - start_time:.4f}s"
                        )
                        observed = True
                        await err_resp(scope, effective_receive, send)
                        return
                finally:
                    matched_route = scope.get("route")
                    route_path = getattr(matched_route, "path", None)
                    if isinstance(route_path, str) and route_path:
                        span.update_name(f"HTTP {request.method} {route_path}")
                        span.set_attribute("http.route", route_path)
                    if started_response and not observed:
                        _observe_once()
                    # Async job submission (202) only acknowledges enqueueing;
                    # the output tokens are produced later by the worker, which
                    # does not meter completion usage. Keep the full reservation
                    # charged instead of refunding against the tiny 202 body.
                    if reserved_output_tokens > 0 and response_status != 202:
                        actual_output = (
                            min(reserved_output_tokens, max(1, response_body_bytes // 4))
                            if response_body_bytes > 0
                            else 0
                        )
                        refund_amount = reserved_output_tokens - actual_output
                        if refund_amount > 0:
                            try:
                                if hasattr(rate_limiter, "arefund_tokens"):
                                    await rate_limiter.arefund_tokens(rate_key, refund_amount)
                                elif hasattr(rate_limiter, "refund_tokens"):
                                    await asyncio.to_thread(
                                        rate_limiter.refund_tokens, rate_key, refund_amount
                                    )
                            except Exception as exc:
                                logger.debug("Token refund failed: %s", exc)
        finally:
            if jwt_ctx_token is not None:
                reset_verified_jwt_context(jwt_ctx_token)
            REQUEST_ID_VAR.reset(token)

    @staticmethod
    def _error_response(
        request_id: str,
        status_code: int,
        detail: str,
        extra_headers: dict[str, str] | None,
        start_time: float | None = None,
    ) -> JSONResponse:
        response = JSONResponse(
            status_code=status_code,
            content={"error": "Request rejected", "detail": detail},
        )
        if extra_headers:
            response.headers.update(extra_headers)
        response.headers["X-Request-ID"] = request_id
        if start_time is not None:
            REQUEST_DURATION.labels(
                component="api", status="success" if status_code < 500 else "error"
            ).observe(time.perf_counter() - start_time)
        return response
