"""Tenant- AND owner-isolated A2A TaskStore (fixes v1 cross-owner read vulnerability)."""

from __future__ import annotations

import json

from redis.asyncio import Redis

from src.agentic.domain.errors import AuthorizationError


class A2ATaskStore:
    """Durable Redis (or dev in-memory) task & idempotency store scoped by (tenant_id, owner_id)."""

    def __init__(self, *, redis: Redis | None = None, ttl_seconds: int = 3600) -> None:
        self._redis = redis
        self._ttl = max(60, ttl_seconds)
        self._mem: dict[str, dict[str, object]] = {}

    async def put(
        self,
        *,
        task_id: str,
        tenant_id: str,
        owner_id: str,
        payload: dict[str, object],
    ) -> None:
        record = {**payload, "task_id": task_id, "tenant_id": tenant_id, "owner_id": owner_id}
        if self._redis is not None:
            await self._redis.set(
                f"a2a:task:{task_id}", json.dumps(record, ensure_ascii=False), ex=self._ttl
            )
            return
        self._mem[task_id] = record

    async def get(self, *, task_id: str, tenant_id: str, owner_id: str) -> dict[str, object] | None:
        if self._redis is not None:
            raw = await self._redis.get(f"a2a:task:{task_id}")
            if raw is None:
                return None
            record: dict[str, object] = json.loads(
                raw.decode("utf-8") if isinstance(raw, bytes) else str(raw)
            )
        else:
            found = self._mem.get(task_id)
            if found is None:
                return None
            record = dict(found)
        # Fixed v1 security gap: enforce BOTH tenant_id AND owner_id!
        if record.get("tenant_id") != tenant_id or record.get("owner_id") != owner_id:
            raise AuthorizationError("A2A task belongs to a different tenant or owner.")
        return record

    async def get_idempotent(
        self, *, tenant_id: str, owner_id: str, idempotency_key: str
    ) -> dict[str, object] | None:
        return await self.get(
            task_id=f"idem:{tenant_id}:{owner_id}:{idempotency_key}",
            tenant_id=tenant_id,
            owner_id=owner_id,
        )

    async def save_idempotent(
        self,
        *,
        tenant_id: str,
        owner_id: str,
        idempotency_key: str,
        payload: dict[str, object],
    ) -> None:
        await self.put(
            task_id=f"idem:{tenant_id}:{owner_id}:{idempotency_key}",
            tenant_id=tenant_id,
            owner_id=owner_id,
            payload=payload,
        )
