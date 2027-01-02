"""Async-only atomic Redis Lua rate limiter (user, IP, and LLM token budgets)."""

from __future__ import annotations

import logging
import time
from ipaddress import IPv4Network, IPv6Network, ip_address, ip_network

from redis.asyncio import Redis
from redis.exceptions import RedisError

from src.agentic.domain.config import RedisConfig
from src.agentic.infrastructure.observability.metrics import RATE_LIMIT_REJECTIONS_TOTAL
from src.agentic.ports.queue import RateLimitResult

logger = logging.getLogger(__name__)

# Atomic sliding-window counter (interpolates previous window to prevent 2x boundary bursts).
_SLIDING_WINDOW_LUA = """
local cur_key = KEYS[1]
local prev_key = KEYS[2]
local amount = tonumber(ARGV[1])
local window = tonumber(ARGV[2])
local limit = tonumber(ARGV[3])
local elapsed = tonumber(ARGV[4])

local prev_count = tonumber(redis.call('GET', prev_key) or '0')
local cur_count = tonumber(redis.call('GET', cur_key) or '0')
local weight = (window - elapsed) / window
local projected = (prev_count * weight) + cur_count + amount

if projected > limit then
    local retry = math.max(1, window - elapsed)
    return {0, 0, retry}
end

local updated = redis.call('INCRBY', cur_key, amount)
if updated == amount then
    redis.call('EXPIRE', cur_key, window * 2 + 5)
end
local remaining = math.max(0, math.floor(limit - ((prev_count * weight) + updated)))
return {1, remaining, 0}
"""

_REFUND_LUA = """
local current = tonumber(redis.call('GET', KEYS[1]) or '0')
local refund = tonumber(ARGV[1])
local updated = math.max(0, current - refund)
if updated == 0 then
    redis.call('DEL', KEYS[1])
else
    local ttl = redis.call('TTL', KEYS[1])
    if ttl > 0 then
        redis.call('SET', KEYS[1], tostring(updated), 'EX', ttl)
    end
end
return updated
"""

Network = IPv4Network | IPv6Network


def parse_trusted_proxies(cidrs: list[str]) -> tuple[Network, ...]:
    """Parse trusted proxy CIDRs ONCE at startup (fixes per-request parsing)."""
    parsed: list[Network] = []
    for raw in cidrs:
        cleaned = raw.strip()
        if cleaned:
            parsed.append(ip_network(cleaned, strict=False))
    return tuple(parsed)


def _is_trusted(addr: str, trusted_proxies: tuple[Network, ...]) -> bool:
    try:
        ip_obj = ip_address(addr)
    except ValueError:
        return False
    return any(ip_obj in net for net in trusted_proxies)


def resolve_client_ip(
    direct_peer: str,
    x_forwarded_for: str | None,
    trusted_proxies: tuple[Network, ...],
) -> str:
    """Walk X-Forwarded-For from RIGHT to LEFT stripping trusted proxies (anti-spoofing)."""
    if not trusted_proxies or not x_forwarded_for:
        return direct_peer or "unknown"
    if not _is_trusted(direct_peer, trusted_proxies):
        return direct_peer
    hops = [part.strip() for part in x_forwarded_for.split(",") if part.strip()]
    for hop in reversed(hops):
        try:
            ip_address(hop)
        except ValueError:
            return direct_peer
        if not _is_trusted(hop, trusted_proxies):
            return hop
    return hops[0] if hops else direct_peer


class RedisRateLimiter:
    """Fail-closed async sliding-window rate limiter with zero sync Redis calls."""

    def __init__(self, redis: Redis | None, config: RedisConfig, *, strict: bool) -> None:
        self._redis = redis
        self._config = config
        self._strict = strict
        self._window_seconds = 60

    async def _consume(
        self, key: str, amount: int, limit: int, scope: str, *, bucket: int | None = None
    ) -> RateLimitResult:
        if self._redis is None:
            if self._strict:
                RATE_LIMIT_REJECTIONS_TOTAL.labels(scope=f"{scope}_unavailable").inc()
                return RateLimitResult(False, 0, 5.0, "rate_limiter_unavailable")
            return RateLimitResult(True, limit)
        now = time.time()
        cur_bucket = int(now) // self._window_seconds if bucket is None else bucket
        elapsed = int(now) % self._window_seconds
        cur_key = f"rl:{scope}:{key}:{cur_bucket}"
        prev_key = f"rl:{scope}:{key}:{cur_bucket - 1}"
        try:
            raw = await self._redis.eval(
                _SLIDING_WINDOW_LUA,
                2,
                cur_key,
                prev_key,
                str(amount),
                str(self._window_seconds),
                str(limit),
                str(elapsed),
            )
            allowed = int(raw[0]) == 1
            remaining = max(0, int(raw[1]))
            retry_after = max(0.0, float(raw[2])) if not allowed else 0.0
            if not allowed:
                RATE_LIMIT_REJECTIONS_TOTAL.labels(scope=scope).inc()
            return RateLimitResult(allowed, remaining, retry_after, "" if allowed else f"{scope}_limit_exceeded")
        except (RedisError, OSError, ValueError) as exc:
            logger.warning("Redis rate limiter error (%s): %s", scope, exc)
            if self._strict:
                RATE_LIMIT_REJECTIONS_TOTAL.labels(scope=f"{scope}_error").inc()
                return RateLimitResult(False, 0, 5.0, "rate_limiter_error")
            return RateLimitResult(True, limit)

    async def check_request(self, *, user_key: str, ip_key: str) -> RateLimitResult:
        if not self._config.enable_rate_limit and not self._strict:
            return RateLimitResult(True, self._config.rate_limit_per_minute)
        ip_res = await self._consume(ip_key, 1, self._config.ip_rate_limit_per_minute, "ip")
        if not ip_res.allowed:
            return ip_res
        return await self._consume(user_key, 1, self._config.rate_limit_per_minute, "user")

    async def check_tokens(self, *, user_key: str, estimated_tokens: int) -> RateLimitResult:
        if not self._config.enable_rate_limit and not self._strict:
            return RateLimitResult(True, self._config.token_rate_limit_per_minute)
        amount = max(1, int(estimated_tokens))
        return await self._consume(user_key, amount, self._config.token_rate_limit_per_minute, "tokens")

    async def refund_tokens(
        self, *, user_key: str, unused_tokens: int, bucket: int | None = None
    ) -> None:
        """Refund unused pre-reserved tokens into the original minute bucket."""
        if self._redis is None or unused_tokens <= 0:
            return
        target_bucket = int(time.time()) // self._window_seconds if bucket is None else bucket
        window_key = f"rl:tokens:{user_key}:{target_bucket}"
        try:
            await self._redis.eval(_REFUND_LUA, 1, window_key, str(int(unused_tokens)))
        except (RedisError, OSError):
            logger.debug("Token refund skipped due to Redis error", exc_info=True)
