"""Tenant-safe thread ownership and internal checkpoint identities."""

from __future__ import annotations

import asyncio
import hashlib
import hmac
import logging
import time
import uuid
from contextlib import asynccontextmanager, suppress
from functools import lru_cache
from typing import Any

from src.agentic.core.config import get_settings, is_strict_env
from src.agentic.core.crypto import derive_hmac_subkey

logger = logging.getLogger(__name__)

_LEASE_RENEW_SCRIPT = """
if redis.call('get', KEYS[1]) == ARGV[1] then
    return redis.call('pexpire', KEYS[1], ARGV[2])
end
return 0
"""

_LEASE_RELEASE_SCRIPT = """
if redis.call('get', KEYS[1]) == ARGV[1] then
    return redis.call('del', KEYS[1])
end
return 0
"""


class ThreadOwnershipError(PermissionError):
    """Raised when a caller tries to reuse a thread owned by another principal."""


class ThreadRegistryUnavailable(RuntimeError):
    """Raised when the distributed ownership registry is unavailable in production."""


class ThreadBusyError(RuntimeError):
    """Raised when another request currently holds the thread execution lease."""


class ThreadRegistry:
    """Claims public thread IDs and maps them to tenant-scoped checkpoint IDs."""

    def __init__(
        self,
        *,
        redis_client: Any | None = None,
        local_only: bool = False,
    ) -> None:
        self.settings = get_settings()
        self._owners: dict[str, str] = {}
        # Reverse index used by the Right-to-be-Forgotten purge to enumerate
        # every public thread owned by a principal.
        self._owner_threads: dict[str, set[str]] = {}
        # Immutable public-thread -> checkpoint-thread mapping. Rotating the
        # checkpoint HMAC key must not orphan checkpoints written under the
        # previous key, so the first scoped id is persisted and reused.
        self._checkpoint_ids: dict[str, str] = {}
        self._lock = asyncio.Lock()
        self._redis: Any | None = redis_client
        self._owns_redis = redis_client is None
        self._local_only = local_only
        # (token, monotonic expiry) for the in-process lease fallback used by
        # local development and unit tests. Strict environments never use it.
        self._local_leases: dict[str, tuple[str, float]] = {}

    @staticmethod
    def _registry_id(thread_id: str, tenant_id: str) -> str:
        return f"{tenant_id.strip().lower() or 'default'}\x00{thread_id}"

    def _key(self, thread_id: str, tenant_id: str = "default") -> str:
        digest = hashlib.sha256(self._registry_id(thread_id, tenant_id).encode("utf-8")).hexdigest()
        return f"agentic:thread-owner:{digest}"

    def _owner_index_key(self, owner_id: str) -> str:
        digest = hashlib.sha256(owner_id.encode("utf-8")).hexdigest()
        return f"agentic:owner-threads:{digest}"

    def _checkpoint_key(self, thread_id: str, owner_id: str, tenant_id: str) -> str:
        """Key the immutable checkpoint id by owner and tenant for purge fan-out."""
        owner_digest = hashlib.sha256(owner_id.encode("utf-8")).hexdigest()
        tenant_digest = hashlib.sha256(
            (tenant_id.strip().lower() or "default").encode("utf-8")
        ).hexdigest()
        thread_digest = hashlib.sha256(thread_id.encode("utf-8")).hexdigest()
        return (
            f"agentic:thread-checkpoint:{owner_digest}:"
            f"{tenant_digest}:{thread_digest}"
        )

    def scoped_thread_id(
        self, thread_id: str, owner_id: str, tenant_id: str = "default"
    ) -> str:
        """Create a stable opaque checkpoint key without exposing the principal ID."""
        secret = derive_hmac_subkey(
            self.settings.checkpoint_signing_key, "agentic.thread_registry.scope.v1"
        )
        digest = hmac.new(
            secret,
            f"{tenant_id.strip().lower()}\x00{owner_id}\x00{thread_id}".encode(),
            hashlib.sha256,
        ).hexdigest()
        return f"thread:{digest}"

    def candidate_scoped_thread_ids(
        self, thread_id: str, owner_id: str, tenant_id: str = "default"
    ) -> list[str]:
        """Return candidate scoped thread IDs across active and rotated HMAC keys."""
        keys = getattr(
            self.settings,
            "checkpoint_signing_keys",
            (self.settings.checkpoint_signing_key,),
        )
        scoped: list[str] = []
        msg = f"{tenant_id.strip().lower()}\x00{owner_id}\x00{thread_id}".encode()
        for raw_key in keys:
            secret = derive_hmac_subkey(
                str(raw_key), "agentic.thread_registry.scope.v1"
            )
            digest = hmac.new(secret, msg, hashlib.sha256).hexdigest()
            candidate = f"thread:{digest}"
            if candidate not in scoped:
                scoped.append(candidate)
        return scoped

    async def _client(self) -> Any | None:
        # Backend selection is explicit. Unit tests and local development use
        # ``THREAD_REGISTRY_BACKEND=local`` (or inject a client directly) rather
        # than relying on pytest-runtime introspection in production code.
        backend = getattr(self.settings, "thread_registry_backend", "auto")
        if backend == "auto" and not getattr(self.settings, "redis_state_url", None):
            # ``auto`` uses the in-process registry only when no durable state
            # Redis is configured. Tests and local dev need no runtime sniffing.
            backend = "local"
        if self._local_only or backend == "local":
            if is_strict_env(self.settings):
                raise ThreadRegistryUnavailable(
                    "The thread registry must be distributed in strict environments."
                )
            return None
        if self._redis is not None:
            return self._redis
        if backend == "redis" and not (
            self.settings.redis_state_url or self.settings.redis_url
        ):
            raise ThreadRegistryUnavailable(
                "Distributed thread registry requires a configured state Redis URL."
            )
        try:
            import redis.asyncio as redis

            state_redis_url = self.settings.redis_state_url or self.settings.redis_url
            client = redis.from_url(state_redis_url, socket_timeout=1.0)
            await client.ping()
            self._redis = client
            self._owns_redis = True
            return client
        except Exception as exc:
            if is_strict_env(self.settings):
                raise ThreadRegistryUnavailable(
                    "Distributed thread ownership registry is unavailable."
                ) from exc
            logger.debug("Using process-local thread registry: %s", exc)
            return None

    async def _handle_redis_failure(
        self, operation: str, client: Any, exc: Exception
    ) -> None:
        """Drop a failed client and fail closed for distributed production/staging state."""
        if self._redis is client:
            self._redis = None
        if self._owns_redis:
            with suppress(Exception):
                await client.aclose()
        if is_strict_env(self.settings):
            raise ThreadRegistryUnavailable(
                f"Distributed thread {operation} registry is unavailable."
            ) from exc
        logger.warning(
            "Redis thread %s failed; using process-local registry outside production: %s",
            operation,
            exc,
        )

    async def claim(
        self, thread_id: str, owner_id: str, tenant_id: str = "default"
    ) -> str:
        """Atomically claim a thread or verify that the current caller owns it."""
        client = await self._client()
        registry_id = self._registry_id(thread_id, tenant_id)
        key = self._key(thread_id, tenant_id)
        if client is not None:
            try:
                ttl_seconds = max(
                    int(getattr(self.settings, "thread_registry_ttl_seconds", 86400 * 30)),
                    int(getattr(self.settings, "redis_checkpoint_ttl_seconds", 86400 * 7)),
                )
                created = await client.set(key, owner_id, nx=True, ex=ttl_seconds)
                current = owner_id if created else await client.get(key)
                if isinstance(current, bytes):
                    current = current.decode("utf-8")
                if current != owner_id:
                    raise ThreadOwnershipError("Thread belongs to another principal.")
                # Refresh retention TTL on active threads so keys bound the
                # noeviction redis-state footprint instead of growing unbounded.
                # Durable Postgres checkpoints also carry user_id/tenant_id in
                # metadata for RTBF enumeration after Redis expiry.
                owner_idx_key = self._owner_index_key(owner_id)
                checkpoint_key = self._checkpoint_key(thread_id, owner_id, tenant_id)
                scoped = self.scoped_thread_id(thread_id, owner_id, tenant_id)
                pipeline_fn = getattr(client, "pipeline", None)
                if callable(pipeline_fn):
                    pipe = pipeline_fn()
                    pipe.sadd(owner_idx_key, thread_id)
                    if callable(getattr(pipe, "expire", None)):
                        pipe.expire(key, ttl_seconds)
                        pipe.expire(owner_idx_key, ttl_seconds)
                    pipe.set(checkpoint_key, scoped, nx=True, ex=ttl_seconds)
                    if callable(getattr(pipe, "expire", None)):
                        pipe.expire(checkpoint_key, ttl_seconds)
                    pipe_results = await pipe.execute()
                    created_checkpoint = bool(pipe_results[3] if len(pipe_results) > 3 else pipe_results[1])
                    if created_checkpoint:
                        return scoped
                else:
                    await client.sadd(owner_idx_key, thread_id)
                    expire = getattr(client, "expire", None)
                    if callable(expire):
                        await expire(key, ttl_seconds)
                        await expire(owner_idx_key, ttl_seconds)
                    created_checkpoint = await client.set(
                        checkpoint_key, scoped, nx=True, ex=ttl_seconds
                    )
                    if created_checkpoint:
                        return scoped
                    if callable(expire):
                        await expire(checkpoint_key, ttl_seconds)
                stored = await client.get(checkpoint_key)
                if isinstance(stored, bytes):
                    stored = stored.decode("utf-8")
                if stored:
                    return str(stored)
                return scoped
            except ThreadOwnershipError:
                raise
            except Exception as exc:
                await self._handle_redis_failure("claim", client, exc)

        if client is None or not is_strict_env(self.settings):
            async with self._lock:
                current = self._owners.setdefault(registry_id, owner_id)
                if current != owner_id:
                    raise ThreadOwnershipError("Thread belongs to another principal.")
                self._owner_threads.setdefault(owner_id, set()).add(thread_id)
                return self._checkpoint_ids.setdefault(
                    registry_id, self.scoped_thread_id(thread_id, owner_id, tenant_id)
                )
        return self.scoped_thread_id(thread_id, owner_id, tenant_id)

    async def checkpoint_thread_id(
        self, thread_id: str, owner_id: str, tenant_id: str = "default"
    ) -> str:
        """Resolve the persisted checkpoint id for a public thread.

        Falls back to the active HMAC key only for threads that predate the
        immutable mapping (or when the registry is degraded outside strict
        environments).
        """
        client = await self._client()
        registry_id = self._registry_id(thread_id, tenant_id)
        if client is not None:
            try:
                value = await client.get(
                    self._checkpoint_key(thread_id, owner_id, tenant_id)
                )
                if isinstance(value, bytes):
                    value = value.decode("utf-8")
                if value:
                    return str(value)
            except Exception as exc:
                await self._handle_redis_failure("checkpoint id", client, exc)
        async with self._lock:
            return self._checkpoint_ids.get(
                registry_id,
                self.scoped_thread_id(thread_id, owner_id, tenant_id),
            )

    async def threads_for_owner(
        self, owner_id: str, tenant_id: str | None = None
    ) -> list[str]:
        """Enumerate public thread ids owned by ``owner_id`` (for data purge).

        The Redis owner index is keyed by owner only for backward compatibility.
        When ``tenant_id`` is supplied, each candidate is verified against that
        tenant's ownership key so an admin purge never enumerates or erases a
        same-named principal from another tenant.
        """
        client = await self._client()
        members: list[str] = []
        use_local = client is None
        if client is not None:
            try:
                raw_members = await client.smembers(self._owner_index_key(owner_id))
                members = [
                    m.decode("utf-8") if isinstance(m, bytes) else str(m)
                    for m in raw_members
                ]
            except Exception as exc:
                await self._handle_redis_failure("owner index", client, exc)
                # Outside strict environments the distributed registry degraded;
                # fall back to the process-local index instead of reporting an
                # empty ownership set (which would silently skip a purge).
                use_local = True
        if use_local:
            async with self._lock:
                members = sorted(self._owner_threads.get(owner_id, set()))

        if tenant_id is None:
            return members

        verified: list[str] = []
        for thread_id in members:
            owner = await self.owner(thread_id, tenant_id)
            if owner == owner_id:
                verified.append(thread_id)
        return verified

    async def owner(self, thread_id: str, tenant_id: str = "default") -> str | None:
        """Resolve the owner for an administrative HITL resume operation."""
        client = await self._client()
        if client is not None:
            try:
                value = await client.get(self._key(thread_id, tenant_id))
                if isinstance(value, bytes):
                    return value.decode("utf-8")
                return str(value) if value is not None else None
            except Exception as exc:
                cached_client = self._redis is client
                await self._handle_redis_failure("owner", client, exc)
                if cached_client and not is_strict_env(self.settings):
                    return None
        async with self._lock:
            return self._owners.get(self._registry_id(thread_id, tenant_id))

    # ------------------------------------------------------------------
    # Distributed execution leases
    # ------------------------------------------------------------------
    def _lease_key(self, thread_id: str, tenant_id: str) -> str:
        digest = hashlib.sha256(
            self._registry_id(thread_id, tenant_id).encode("utf-8")
        ).hexdigest()
        return f"agentic:thread-lease:{digest}"

    def _prune_local_leases(self, now: float) -> None:
        expired = [key for key, (_, expiry) in self._local_leases.items() if expiry <= now]
        for key in expired:
            self._local_leases.pop(key, None)

    async def acquire_lease(
        self,
        thread_id: str,
        owner_id: str,
        tenant_id: str = "default",
        *,
        ttl_seconds: int | None = None,
    ) -> str:
        """Acquire the exclusive execution lease for ``thread_id``.

        The token embeds the owner for observability but is otherwise opaque.
        Raises :class:`ThreadBusyError` when another request holds the lease.
        """
        ttl = max(10, int(ttl_seconds or self.settings.thread_lease_ttl_seconds))
        key = self._lease_key(thread_id, tenant_id)
        token = f"{owner_id}:{uuid.uuid4().hex}"
        client = await self._client()
        if client is not None:
            try:
                acquired = await client.set(key, token, nx=True, ex=ttl)
                if acquired:
                    return token
                raise ThreadBusyError(
                    f"Thread '{thread_id}' is already being processed by another request."
                )
            except ThreadBusyError:
                raise
            except Exception as exc:
                await self._handle_redis_failure("lease", client, exc)

        if is_strict_env(self.settings):
            raise ThreadRegistryUnavailable(
                "Distributed thread lease registry is unavailable."
            )
        async with self._lock:
            now = time.monotonic()
            self._prune_local_leases(now)
            existing = self._local_leases.get(key)
            if existing is not None and existing[1] > now:
                raise ThreadBusyError(
                    f"Thread '{thread_id}' is already being processed by another request."
                )
            self._local_leases[key] = (token, now + ttl)
        return token

    async def renew_lease(
        self,
        thread_id: str,
        token: str,
        tenant_id: str = "default",
        *,
        ttl_seconds: int | None = None,
    ) -> bool:
        """Extend a lease only when ``token`` still owns it."""
        ttl = max(10, int(ttl_seconds or self.settings.thread_lease_ttl_seconds))
        key = self._lease_key(thread_id, tenant_id)
        client = await self._client()
        if client is not None:
            try:
                result = await client.eval(
                    _LEASE_RENEW_SCRIPT, 1, key, token, str(ttl * 1000)
                )
                return bool(result)
            except Exception as exc:
                await self._handle_redis_failure("lease renew", client, exc)
        if is_strict_env(self.settings):
            return False
        async with self._lock:
            now = time.monotonic()
            self._prune_local_leases(now)
            entry = self._local_leases.get(key)
            if entry is None or entry[0] != token or entry[1] <= now:
                return False
            self._local_leases[key] = (token, now + ttl)
            return True

    async def release_lease(
        self,
        thread_id: str,
        token: str,
        tenant_id: str = "default",
    ) -> bool:
        """Release a lease if (and only if) ``token`` still owns it."""
        key = self._lease_key(thread_id, tenant_id)
        client = await self._client()
        if client is not None:
            try:
                result = await client.eval(_LEASE_RELEASE_SCRIPT, 1, key, token)
                if result:
                    return True
            except Exception as exc:
                logger.warning("Failed to release thread lease: %s", exc)
        async with self._lock:
            entry = self._local_leases.get(key)
            if entry is not None and entry[0] == token:
                self._local_leases.pop(key, None)
                return True
        return False

    async def _renew_lease_loop(
        self,
        thread_id: str,
        token: str,
        tenant_id: str,
        interval: float,
        lost_event: asyncio.Event | None = None,
    ) -> None:
        while True:
            await asyncio.sleep(interval)
            try:
                renewed = await self.renew_lease(thread_id, token, tenant_id)
            except asyncio.CancelledError:
                raise
            except Exception:
                logger.exception("Thread lease renewal raised; relying on TTL expiry.")
                continue
            if not renewed:
                logger.warning(
                    "Thread lease lost for thread '%s'; another worker may take over.",
                    thread_id,
                )
                if lost_event is not None:
                    lost_event.set()
                return

    def start_lease_heartbeat(
        self,
        thread_id: str,
        token: str,
        tenant_id: str = "default",
        *,
        ttl_seconds: int | None = None,
        lost_event: asyncio.Event | None = None,
    ) -> asyncio.Task[None]:
        """Start the renewal loop for an already acquired lease token.

        Call sites that cannot wrap their work in ``async with lease(...)``
        (for example a long-lived SSE generator) must use this so the lease
        does not silently expire mid-execution. When ``lost_event`` is given it
        is set as soon as renewal fails, letting the caller abort work that
        another worker may now own.
        """
        ttl = max(10, int(ttl_seconds or self.settings.thread_lease_ttl_seconds))
        configured_interval = float(
            getattr(self.settings, "thread_lease_renew_interval_seconds", ttl / 3)
        )
        interval = max(1.0, min(configured_interval, ttl / 3))
        return asyncio.create_task(
            self._renew_lease_loop(thread_id, token, tenant_id, interval, lost_event),
            name=f"thread-lease-heartbeat:{thread_id}",
        )

    @staticmethod
    async def stop_lease_heartbeat(task: asyncio.Task[None] | None) -> None:
        """Cancel and await a heartbeat task created by ``start_lease_heartbeat``."""
        if task is None:
            return
        task.cancel()
        with suppress(asyncio.CancelledError):
            await task

    @asynccontextmanager
    async def lease(
        self,
        thread_id: str,
        owner_id: str,
        tenant_id: str = "default",
        *,
        ttl_seconds: int | None = None,
    ) -> Any:
        """Async context manager that acquires, renews and releases a thread lease."""
        ttl = max(10, int(ttl_seconds or self.settings.thread_lease_ttl_seconds))
        token = await self.acquire_lease(
            thread_id, owner_id, tenant_id, ttl_seconds=ttl
        )
        heartbeat = self.start_lease_heartbeat(
            thread_id, token, tenant_id, ttl_seconds=ttl
        )
        try:
            yield token
        finally:
            await self.stop_lease_heartbeat(heartbeat)
            await self.release_lease(thread_id, token, tenant_id)

    async def forget_local(
        self,
        *,
        owner_id: str | None = None,
        thread_ids: set[str] | None = None,
        tenant_id: str | None = None,
    ) -> None:
        """Evict purged thread/owner ownership mappings from process-local caches."""
        async with self._lock:
            if thread_ids:
                for raw_tid in thread_ids:
                    if tenant_id is not None:
                        # Never evict the same public id from another tenant's
                        # local ownership entry; local keys are tenant-prefixed.
                        scoped_keys = {self._registry_id(raw_tid, tenant_id)}
                        if raw_tid.startswith("thread:"):
                            scoped_keys.add(raw_tid)
                        for key in scoped_keys:
                            self._owners.pop(key, None)
                            self._checkpoint_ids.pop(key, None)
                        continue
                    candidate_keys: set[str] = {raw_tid}
                    candidate_bare: set[str] = {raw_tid}
                    if "\x00" in raw_tid:
                        _, bare = raw_tid.split("\x00", 1)
                        candidate_bare.add(bare)
                    else:
                        suffix = f"\x00{raw_tid}"
                        for existing_key in self._owners:
                            if existing_key == raw_tid or existing_key.endswith(suffix):
                                candidate_keys.add(existing_key)
                    for key in candidate_keys:
                        self._owners.pop(key, None)
                        self._checkpoint_ids.pop(key, None)
                    for owned in self._owner_threads.values():
                        owned.difference_update(candidate_keys)
                        owned.difference_update(candidate_bare)
            if owner_id is not None:
                removed_threads = self._owner_threads.pop(owner_id, set())
                for raw_tid in removed_threads:
                    if "\x00" in raw_tid and self._owners.get(raw_tid) == owner_id:
                        self._owners.pop(raw_tid, None)
                        self._checkpoint_ids.pop(raw_tid, None)
                    else:
                        suffix = f"\x00{raw_tid}"
                        for existing_key in [
                            k
                            for k, oid in self._owners.items()
                            if oid == owner_id and (k == raw_tid or k.endswith(suffix))
                        ]:
                            self._owners.pop(existing_key, None)
                            self._checkpoint_ids.pop(existing_key, None)
                stale = [tid for tid, oid in self._owners.items() if oid == owner_id]
                for tid in stale:
                    self._owners.pop(tid, None)
                    self._checkpoint_ids.pop(tid, None)

    async def aclose(self) -> None:
        client = self._redis
        self._redis = None
        async with self._lock:
            self._local_leases.clear()
        if client is not None and self._owns_redis:
            await client.aclose()


@lru_cache
def get_thread_registry() -> ThreadRegistry:
    return ThreadRegistry()
