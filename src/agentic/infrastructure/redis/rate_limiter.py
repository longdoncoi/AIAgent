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

_FIXED_WINDOW_LUA = """
local current = redis.call('INCRBY', KEYS[1], tonumber(ARGV[1]))
if current == tonumber(ARGV[1]) then
    redis.call('EXPIRE', KEYS[1], tonumber(ARGV[2]))
end
local ttl = redis.call('TTL', KEYS[1])
if current > tonumber(ARGV[3]) then
    redis.call('DECRBY', KEYS[1], tonumber(ARGV[1]))
    return {0, 0, ttl}
end
return {1, tonumber(ARGV[3]) - current, ttl}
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


def resolve_client_ip(
    direct_peer: str,
    x_forwarded_for: str | None,
    trusted_proxies: tuple[Network, ...],
) -> str:
    """Only trust X-Forwarded-For when direct peer belongs to trusted_proxies."""
    if not trusted_proxies or not x_forwarded_for:
        return direct_peer or "unknown"
    try:
        peer_ip = ip_address(direct_peer)
    except ValueError:
        return direct_peer or "unknown"
    if not any(peer_ip in net for net in trusted_proxies):
        return direct_peer
    first_hop = x_forwarded_for.split(",", 1)[0].strip()
    return first_hop or direct_peer


class RedisRateLimiter:
    """Fail-closed async rate limiter with zero sync Redis calls on the event loop."""

    def __init__(self, redis: Redis | None, config: RedisConfig, *, strict: bool) -> None:
        self._redis = redis
        self._config = config
        self._strict = strict
        self._window_seconds = 60

    async def _consume(self, key: str, amount: int, limit: int, scope: str) -> RateLimitResult:
        if self._redis is None:
            if self._strict:
                RATE_LIMIT_REJECTIONS_TOTAL.labels(scope=f"{scope}_unavailable").inc()
                return RateLimitResult(False, 0, 5.0, "rate_limiter_unavailable")
            return RateLimitResult(True, limit)
        window_key = f"rl:{scope}:{key}:{int(time.time()) // self._window_seconds}"
        try:
            raw = await self._redis.eval(
                _FIXED_WINDOW_LUA, 1, window_key, str(amount), str(self._window_seconds + 5), str(limit)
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

    async def refund_tokens(self, *, user_key: str, unused_tokens: int) -> None:
        """Refund unused pre-reserved tokens using ACTUAL LLM usage (not response bytes)."""
        if self._redis is None or unused_tokens <= 0:
            return
        window_key = f"rl:tokens:{user_key}:{int(time.time()) // self._window_seconds}"
        try:
            await self._redis.eval(_REFUND_LUA, 1, window_key, str(int(unused_tokens)))
        except (RedisError, OSError):
            logger.debug("Token refund skipped due to Redis error", exc_info=True)
