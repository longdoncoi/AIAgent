"""Distributed per-channel outbound rate limiter (Redis Lua + local dev fallback)."""

from __future__ import annotations

import logging
import threading
import time
import uuid
from collections import defaultdict
from collections.abc import Awaitable, Callable
from typing import Protocol

from redis.exceptions import RedisError

logger = logging.getLogger(__name__)

_SLIDING_WINDOW_LUA = """
local now = tonumber(ARGV[1])
local window = tonumber(ARGV[2])
local max_req = tonumber(ARGV[3])
local member = ARGV[4]
local cutoff = now - window
redis.call('ZREMRANGEBYSCORE', KEYS[1], 0, cutoff)
local count = redis.call('ZCARD', KEYS[1])
if count >= max_req then
    local oldest = redis.call('ZRANGE', KEYS[1], 0, 0, 'WITHSCORES')
    local wait_ms = math.ceil(window * 1000)
    if oldest[2] then
        wait_ms = math.max(100, math.ceil((tonumber(oldest[2]) + window - now) * 1000))
    end
    return -wait_ms
end
redis.call('ZADD', KEYS[1], now, member)
redis.call('PEXPIRE', KEYS[1], math.ceil((window + 5) * 1000))
return 1
"""


def rate_spec_from_rps(rate_per_second: float) -> tuple[int, float]:
    """Convert a requests-per-second knob into ``(max_requests, window_seconds)``."""
    if rate_per_second >= 1.0:
        return max(1, int(rate_per_second)), 1.0
    return 1, 1.0 / max(rate_per_second, 0.01)


class _RateLimitRedisClient(Protocol):
    def eval(
        self,
        script: str,
        numkeys: int,
        *args: str | float | int,
    ) -> Awaitable[object]: ...


class ChannelRateLimiter:
    """Enforces provider rate limits per notification channel across replicas."""

    def __init__(
        self,
        limits: dict[str, tuple[int, float]],
        *,
        redis_client_getter: Callable[[], _RateLimitRedisClient | None] | None = None,
        key_prefix: str = "agentic:notifications:rl:",
    ) -> None:
        self._limits = dict(limits)
        self._redis_client_getter = redis_client_getter
        self._key_prefix = key_prefix
        self._lock = threading.Lock()
        self._local: dict[str, list[float]] = defaultdict(list)

    async def acquire(self, channel: str) -> tuple[bool, float]:
        """Return ``(allowed, retry_after_seconds)`` for one send attempt."""
        spec = self._limits.get(channel)
        if spec is None:
            return True, 0.0
        max_req, window = spec
        now = time.time()
        redis_cli = self._redis_client_getter() if callable(self._redis_client_getter) else None
        if redis_cli is not None:
            try:
                member = f"{now}:{uuid.uuid4().hex[:8]}"
                res = await redis_cli.eval(
                    _SLIDING_WINDOW_LUA,
                    1,
                    f"{self._key_prefix}{channel}",
                    now,
                    window,
                    max_req,
                    member,
                )
                value = int(str(res))
                if value == 1:
                    return True, 0.0
                return False, max(0.1, abs(value) / 1000.0)
            except (RedisError, OSError, RuntimeError, ValueError, TypeError) as exc:
                logger.warning("Notification Redis rate limiter unavailable for %s: %s", channel, exc)
                # Fall back to local limiter rather than stalling all alerts during a brief blip.
        with self._lock:
            cutoff = now - window
            entries = [ts for ts in self._local[channel] if ts > cutoff]
            if len(entries) >= max_req:
                wait = max(0.1, (entries[0] + window) - now)
                self._local[channel] = entries
                return False, wait
            entries.append(now)
            self._local[channel] = entries
            return True, 0.0
