"""Ports for Redis Streams queue, Temporal workflows, locks, and rate limiting."""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from typing import Protocol


@dataclass(frozen=True)
class JobEnvelope:
    """Durable async execution or HITL-resume job."""

    job_id: str
    job_type: str  # "chat" | "hitl_resume" | "rag_ingest"
    tenant_id: str
    owner_id: str
    thread_id: str
    payload: dict[str, object] = field(default_factory=dict)
    attempt: int = 1
    stream_entry_id: str | None = None


@dataclass(frozen=True)
class RateLimitResult:
    allowed: bool
    remaining: int
    retry_after_seconds: float = 0.0
    reason: str = ""


class JobQueueProtocol(Protocol):
    """At-least-once durable job queue (Redis Streams with DLQ and max_attempts)."""

    async def enqueue(self, job: JobEnvelope) -> str: ...

    async def claim(self, *, consumer: str, count: int = 1, block_ms: int = 1000) -> list[JobEnvelope]: ...

    async def ack(self, job: JobEnvelope) -> None: ...

    async def nack(self, job: JobEnvelope, *, reason: str) -> None: ...

    async def purge_by_owner(self, *, tenant_id: str, owner_id: str, dry_run: bool = False) -> int: ...

    async def stats(self) -> dict[str, int]: ...

    async def aclose(self) -> None: ...


class WorkflowEngineProtocol(Protocol):
    """Durable long-running workflow engine (Temporal)."""

    async def start_agent_workflow(
        self,
        *,
        workflow_id: str,
        tenant_id: str,
        owner_id: str,
        thread_id: str,
        steps: list[dict[str, object]],
    ) -> str: ...

    async def signal(self, workflow_id: str, signal_name: str, payload: dict[str, object] | None = None) -> None: ...

    async def describe(self, workflow_id: str) -> dict[str, object]: ...

    async def aclose(self) -> None: ...


class DistributedLockProtocol(Protocol):
    """Owned TTL lock preventing concurrent execution on the same thread."""

    async def acquire(self, key: str, *, ttl_seconds: int) -> str | None: ...

    async def renew(self, key: str, token: str, *, ttl_seconds: int) -> bool: ...

    async def release(self, key: str, token: str) -> bool: ...

    @asynccontextmanager
    def hold(self, key: str, *, ttl_seconds: int) -> AsyncIterator[str]: ...


class RateLimiterProtocol(Protocol):
    """Atomic async rate limiter enforcing user, IP, and token budgets."""

    async def check_request(self, *, user_key: str, ip_key: str) -> RateLimitResult: ...

    async def check_tokens(self, *, user_key: str, estimated_tokens: int) -> RateLimitResult: ...

    async def refund_tokens(self, *, user_key: str, unused_tokens: int) -> None: ...
