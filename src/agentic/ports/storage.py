"""Ports for durable persistence: threads, LTM, audit chain, billing, and outbox."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import datetime
from typing import Protocol

from src.agentic.domain.models import MemoryEntry


@dataclass(frozen=True)
class ThreadRecord:
    """Authoritative thread ownership metadata."""

    thread_id: str
    tenant_id: str
    owner_id: str
    checkpoint_key: str
    created_at: datetime
    updated_at: datetime


@dataclass(frozen=True)
class BillingRecord:
    """Single LLM usage record for chargeback."""

    tenant_id: str
    department: str
    environment: str
    model_alias: str
    prompt_tokens: int
    completion_tokens: int
    total_cost_usd: float
    cost_source: str  # "provider" | "tariff" | "estimate"


@dataclass(frozen=True)
class OutboxEvent:
    """Durable transactional outbox row waiting for relay publication."""

    event_id: str
    topic: str
    payload: dict[str, object] = field(default_factory=dict)
    attempts: int = 0


class ThreadRepositoryProtocol(Protocol):
    async def get_or_register(
        self, *, thread_id: str, tenant_id: str, owner_id: str
    ) -> ThreadRecord: ...

    async def get(self, thread_id: str) -> ThreadRecord | None: ...

    async def list_by_owner(self, *, tenant_id: str, owner_id: str) -> list[ThreadRecord]: ...

    async def delete_by_owner(self, *, tenant_id: str, owner_id: str, dry_run: bool = False) -> int: ...


class LongTermMemoryProtocol(Protocol):
    async def save(self, entry: MemoryEntry) -> None: ...

    async def search(
        self,
        *,
        tenant_id: str,
        owner_id: str,
        query: str,
        category: str | None = None,
        limit: int = 5,
    ) -> list[MemoryEntry]: ...

    async def delete_by_owner(self, *, tenant_id: str, owner_id: str, dry_run: bool = False) -> int: ...

    async def prune_older_than(self, days: int) -> int: ...


class AuditLogProtocol(Protocol):
    async def record(
        self,
        *,
        tenant_id: str,
        actor_id: str,
        event_type: str,
        payload: dict[str, object],
        request_id: str = "",
    ) -> str: ...

    async def verify_chain(self, *, tenant_id: str) -> tuple[bool, int, str | None]: ...


class BillingLedgerProtocol(Protocol):
    async def record(self, item: BillingRecord) -> None: ...

    async def flush(self) -> int: ...

    async def aclose(self) -> None: ...


class OutboxRepositoryProtocol(Protocol):
    async def enqueue(self, topic: str, payload: dict[str, object]) -> str: ...

    async def fetch_pending(self, *, limit: int = 50) -> list[OutboxEvent]: ...

    async def mark_published(self, event_id: str) -> None: ...

    async def mark_failed(self, event_id: str, error: str) -> None: ...

    async def purge_by_owner(self, *, tenant_id: str, owner_id: str, dry_run: bool = False) -> int: ...


def normalize_sources(values: Sequence[str]) -> list[str]:
    return [v.strip() for v in values if v.strip()]
