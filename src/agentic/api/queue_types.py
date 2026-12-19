"""Shared queue types and errors re-exported through :mod:`api.queue`.

Keeping the protocol and exception hierarchy in a leaf module lets the job
lifecycle mixin in :mod:`api.queue_jobs` depend on them without importing the
queue implementation (and creating a cycle).
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Protocol


class RedisClientProto(Protocol):
    async def eval(self, script: str, numkeys: int, *keys_and_args: str) -> list[int]: ...
    async def zremrangebyscore(self, name: str, min: str, max: float) -> int: ...
    async def zcard(self, name: str) -> int: ...
    async def set(
        self,
        name: str,
        value: str,
        *,
        ex: int | float | None = None,
        nx: bool = False,
        xx: bool = False,
    ) -> object: ...
    async def get(self, name: str) -> str | bytes | None: ...
    async def delete(self, *names: str) -> int: ...
    async def rpush(self, name: str, *values: str) -> int: ...
    async def llen(self, name: str) -> int: ...
    async def lrem(self, name: str, count: int, value: str) -> int: ...
    async def zadd(self, name: str, mapping: Mapping[str, float]) -> int: ...
    async def zrem(self, name: str, *values: str) -> int: ...
    async def blpop(self, keys: str, timeout: int = 0) -> tuple[str, str] | None: ...


class QueueFullError(RuntimeError):
    """Raised when the chat waiting queue is at capacity."""


class QueueTimeoutError(TimeoutError):
    """Raised when a queued chat request exceeds its maximum wait timeout."""


class QueueUnavailableError(RuntimeError):
    """Raised in strict environments when the distributed queue Redis store is unreachable."""


class JobNotFoundError(LookupError):
    """Raised when an async chat job ID cannot be found."""


class JobOwnershipError(PermissionError):
    """Raised when a caller attempts to read another principal's async chat job."""


@dataclass(frozen=True)
class QueueTicket:
    """Represents an acquired execution slot."""

    ticket_id: str
    waited_seconds: float
