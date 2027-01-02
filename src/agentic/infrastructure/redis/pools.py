"""Separated Redis pools: evictable cache vs durable noeviction state."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from urllib.parse import urlparse

from redis.asyncio import ConnectionPool, Redis

from src.agentic.domain.config import RedisConfig

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ParsedRedisEndpoint:
    """Lossless Redis URL representation preserving TLS, ACL username, and DB index."""

    host: str
    port: int
    db: int
    username: str | None
    password: str | None
    ssl: bool

    def to_litellm_kwargs(self) -> dict[str, object]:
        """Build kwargs for LiteLLM Router without dropping rediss://, ACL user, or DB."""
        kwargs: dict[str, object] = {"host": self.host, "port": self.port, "db": self.db}
        if self.username:
            kwargs["username"] = self.username
        if self.password:
            kwargs["password"] = self.password
        if self.ssl:
            kwargs["ssl"] = True
        return kwargs


def parse_redis_url(url: str) -> ParsedRedisEndpoint:
    """Parse redis:// or rediss:// URL faithfully."""
    parsed = urlparse(url.strip())
    if parsed.scheme not in {"redis", "rediss"}:
        raise ValueError(f"Unsupported Redis URL scheme: {parsed.scheme!r}")
    db_raw = parsed.path.lstrip("/")
    db = int(db_raw) if db_raw else 0
    return ParsedRedisEndpoint(
        host=parsed.hostname or "localhost",
        port=parsed.port or 6379,
        db=db,
        username=parsed.username or None,
        password=parsed.password or None,
        ssl=parsed.scheme == "rediss",
    )


def redact_url(url: str) -> str:
    parsed = urlparse(url.strip())
    if not parsed.password:
        return url
    host_part = f"{parsed.hostname or ''}:{parsed.port}" if parsed.port else (parsed.hostname or "")
    user_part = f"{parsed.username}:***@" if parsed.username else ":***@"
    return f"{parsed.scheme}://{user_part}{host_part}{parsed.path}"


class RedisPoolManager:
    """Owns separate async Redis pools for evictable cache and noeviction state."""

    def __init__(self, config: RedisConfig, *, strict: bool) -> None:
        self._config = config
        self._strict = strict
        self._cache_pool: ConnectionPool | None = None
        self._state_pool: ConnectionPool | None = None
        self._state_binary_pool: ConnectionPool | None = None

    @property
    def cache_url(self) -> str:
        return self._config.cache_url

    @property
    def state_url(self) -> str:
        return self._config.state_url or self._config.cache_url

    def cache_client(self) -> Redis:
        if self._cache_pool is None:
            self._cache_pool = ConnectionPool.from_url(
                self.cache_url,
                max_connections=self._config.pool_max_connections,
                socket_timeout=2.0,
                socket_connect_timeout=2.0,
                decode_responses=True,
                health_check_interval=30,
            )
        return Redis(connection_pool=self._cache_pool)

    def state_client(self, *, decode_responses: bool = True) -> Redis:
        if decode_responses:
            if self._state_pool is None:
                self._state_pool = ConnectionPool.from_url(
                    self.state_url,
                    max_connections=self._config.pool_max_connections,
                    socket_timeout=2.0,
                    socket_connect_timeout=2.0,
                    decode_responses=True,
                    health_check_interval=30,
                )
            return Redis(connection_pool=self._state_pool)
        if self._state_binary_pool is None:
            self._state_binary_pool = ConnectionPool.from_url(
                self.state_url,
                max_connections=self._config.pool_max_connections,
                socket_timeout=2.0,
                socket_connect_timeout=2.0,
                decode_responses=False,
                health_check_interval=30,
            )
        return Redis(connection_pool=self._state_binary_pool)

    async def verify_state_policy(self) -> str:
        """Fail closed in strict envs unless state Redis uses maxmemory-policy noeviction."""
        client = self.state_client()
        raw = await client.config_get("maxmemory-policy")
        policy = str(raw.get("maxmemory-policy", "") if isinstance(raw, dict) else "").strip().lower()
        if self._strict and policy != "noeviction":
            raise RuntimeError(
                f"State Redis at {redact_url(self.state_url)} has maxmemory-policy={policy!r}; "
                "noeviction is required in staging/production."
            )
        return policy

    async def ping_all(self) -> dict[str, bool]:
        status: dict[str, bool] = {}
        for name, client in (("cache", self.cache_client()), ("state", self.state_client())):
            try:
                status[name] = bool(await client.ping())
            except Exception:
                status[name] = False
        return status

    async def aclose(self) -> None:
        for pool in (self._cache_pool, self._state_pool, self._state_binary_pool):
            if pool is not None:
                await pool.disconnect()
        self._cache_pool = None
        self._state_pool = None
        self._state_binary_pool = None
