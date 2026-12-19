"""Tenant-scoped A2A task store backed by Redis with an in-memory fallback."""

from __future__ import annotations

import logging
import time
from collections import OrderedDict
from typing import Any

from a2a.server.context import ServerCallContext
from a2a.server.tasks import InMemoryTaskStore, TaskStore
from a2a.types import Task

from src.agentic.a2a.tenant import normalize_tenant_id
from src.agentic.core.config import get_settings, is_strict_env

logger = logging.getLogger(__name__)


class RedisTaskStore(TaskStore):
    """TaskStore with Redis persistence and a tenant-scoped in-memory fallback.

    Keys and fallback records are namespaced by the caller's tenant. The tenant
    is carried on the authenticated request as ``X-Tenant-ID`` and exposed via
    ``ServerCallContext.state["headers"]``. Missing tenant context fails closed
    in staging/production instead of falling back to a global namespace.
    """

    _UNSCOPED = "__unscoped__"

    def __init__(
        self,
        *,
        key_prefix: str = "agentic:a2a:task",
        ttl_seconds: int = 86400,
        max_fallback_entries: int = 1024,
    ) -> None:
        self._key_prefix = key_prefix
        self._ttl_seconds = ttl_seconds
        self._fallback = InMemoryTaskStore()
        # ``InMemoryTaskStore`` never evicts, so mirroring every Redis write
        # into it would leak one Task per request for the process lifetime.
        # Track insertion order/timestamps and bound the mirror instead.
        self._fallback_saved_at: OrderedDict[str, float] = OrderedDict()
        self._fallback_max_entries = max(1, int(max_fallback_entries))

    def _fallback_entry_expired(self, fallback_id: str, *, now: float) -> bool:
        saved_at = self._fallback_saved_at.get(fallback_id)
        if saved_at is None:
            return False
        if self._ttl_seconds > 0 and now - saved_at > self._ttl_seconds:
            self._fallback_saved_at.pop(fallback_id, None)
            return True
        return False

    @staticmethod
    def _tenant_from_context(context: ServerCallContext | None) -> str:
        if context is None:
            return ""
        state = getattr(context, "state", None)
        if not isinstance(state, dict):
            return ""
        direct = normalize_tenant_id(state.get("tenant_id"))
        if direct:
            return direct
        headers = state.get("headers")
        if isinstance(headers, dict):
            for key, value in headers.items():
                if str(key).lower() == "x-tenant-id":
                    return normalize_tenant_id(value)
        return ""

    @staticmethod
    def _owner_from_context(context: ServerCallContext | None) -> str:
        if context is None:
            return ""
        state = getattr(context, "state", None)
        if not isinstance(state, dict):
            return ""
        direct = str(state.get("owner_id") or "").strip()
        if direct:
            return direct
        headers = state.get("headers")
        if isinstance(headers, dict):
            for key, value in headers.items():
                if str(key).lower() == "x-owner-id":
                    return str(value or "").strip()
        return ""

    def _tenant(self, context: ServerCallContext | None) -> str | None:
        tenant = self._tenant_from_context(context)
        if tenant:
            return tenant
        if is_strict_env(get_settings()):
            logger.error(
                "A2A task store called without tenant context; refusing unscoped access."
            )
            return None
        return self._UNSCOPED

    def _redis_key(self, task_id: str, tenant_id: str) -> str:
        return f"{self._key_prefix}:tenant:{tenant_id}:{task_id}"

    @staticmethod
    def _fallback_id(task_id: str, tenant_id: str) -> str:
        return f"{tenant_id}:{task_id}"

    @staticmethod
    def _client() -> Any | None:
        settings = get_settings()
        target_url = settings.redis_state_url or settings.redis_url
        if not target_url:
            return None
        try:
            from src.agentic.core.redis import get_async_redis_client

            return get_async_redis_client(target_url, decode_responses=True)
        except Exception:
            return None

    async def save(self, task: Task, context: ServerCallContext | None = None) -> None:
        tenant_id = self._tenant(context)
        if tenant_id is None:
            return
        metadata = dict(task.metadata or {})
        existing_tenant = str(metadata.get("tenant_id") or "")
        if existing_tenant and existing_tenant != tenant_id:
            logger.error(
                "Refusing to persist A2A task '%s' across tenants (%s -> %s).",
                task.id,
                existing_tenant,
                tenant_id,
            )
            return
        metadata["tenant_id"] = tenant_id
        owner_id = self._owner_from_context(context)
        if owner_id:
            existing_owner = str(metadata.get("owner_id") or "")
            if existing_owner and existing_owner != owner_id:
                logger.error("Refusing cross-owner A2A task write for '%s'.", task.id)
                return
            metadata["owner_id"] = owner_id
        stored_task = task.model_copy(update={"metadata": metadata})
        fallback_id = self._fallback_id(task.id, tenant_id)
        await self._fallback.save(
            stored_task.model_copy(update={"id": fallback_id}),
            context,
        )
        self._fallback_saved_at[fallback_id] = time.monotonic()
        self._fallback_saved_at.move_to_end(fallback_id)
        while len(self._fallback_saved_at) > self._fallback_max_entries:
            evicted_id, _ = self._fallback_saved_at.popitem(last=False)
            await self._fallback.delete(evicted_id, context)
        client = self._client()
        if client is not None:
            try:
                await client.set(
                    self._redis_key(task.id, tenant_id),
                    stored_task.model_dump_json(),
                    ex=self._ttl_seconds,
                )
            except Exception as exc:
                logger.warning("RedisTaskStore save failed for '%s': %s", task.id, exc)

    async def get(self, task_id: str, context: ServerCallContext | None = None) -> Task | None:
        tenant_id = self._tenant(context)
        if tenant_id is None:
            return None
        client = self._client()
        if client is not None:
            try:
                raw = await client.get(self._redis_key(task_id, tenant_id))
                if raw:
                    if isinstance(raw, bytes):
                        raw = raw.decode("utf-8")
                    task = Task.model_validate_json(raw)
                    stored_tenant = str((task.metadata or {}).get("tenant_id") or "")
                    if stored_tenant and stored_tenant != tenant_id:
                        logger.error(
                            "Refusing cross-tenant A2A task read for '%s'.", task_id
                        )
                        return None
                    return task
            except Exception as exc:
                logger.warning("RedisTaskStore get failed for '%s': %s", task_id, exc)
        fallback_id = self._fallback_id(task_id, tenant_id)
        if self._fallback_entry_expired(fallback_id, now=time.monotonic()):
            await self._fallback.delete(fallback_id, context)
            return None
        fallback = await self._fallback.get(fallback_id, context)
        if fallback is not None and fallback.id != task_id:
            return fallback.model_copy(update={"id": task_id})
        return fallback

    async def delete(self, task_id: str, context: ServerCallContext | None = None) -> None:
        tenant_id = self._tenant(context)
        if tenant_id is None:
            return
        fallback_id = self._fallback_id(task_id, tenant_id)
        self._fallback_saved_at.pop(fallback_id, None)
        await self._fallback.delete(fallback_id, context)
        client = self._client()
        if client is not None:
            try:
                await client.delete(self._redis_key(task_id, tenant_id))
                if tenant_id == self._UNSCOPED:
                    # Remove pre-migration flat keys in non-strict environments.
                    await client.delete(f"{self._key_prefix}:{task_id}")
            except Exception as exc:
                logger.warning("RedisTaskStore delete failed for '%s': %s", task_id, exc)
