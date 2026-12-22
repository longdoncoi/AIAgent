"""Redis Checkpointer for LangGraph Multi-Replica State Persistence."""

import asyncio
import logging
import threading
import time
from collections.abc import AsyncIterator, Iterable, Iterator, Mapping, Sequence
from typing import Any

from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.base import (
    ChannelVersions,
    Checkpoint,
    CheckpointMetadata,
    CheckpointTuple,
    get_checkpoint_id,
)
from langgraph.checkpoint.memory import MemorySaver
from langgraph.checkpoint.serde.base import SerializerProtocol
from redis.exceptions import RedisError

from src.agentic.core.config import get_settings, is_strict_env
from src.agentic.core.crypto import derive_hmac_subkey
from src.agentic.memory.checkpoint_codec import (
    coerce_payload_bytes,
    decode_serde_value,
    encode_serde_value,
    sign_and_serialize,
    sign_serde,
    verify_and_deserialize,
)
from src.agentic.memory.checkpoint_maintenance import purge_empty_local_threads
from src.agentic.memory.redis_blob_mixin import RedisBlobMixin
from src.agentic.memory.redis_clients import init_redis_clients
from src.agentic.memory.redis_keys import escape_glob as _escape_glob
from src.agentic.observability.metrics import CHECKPOINT_PERSIST_ERRORS_TOTAL

logger = logging.getLogger(__name__)

# MemorySaver's in-process dicts are capped; Redis is the durable source.
_MAX_LOCAL_THREADS = 512
_MAX_LOCAL_CHECKPOINTS_PER_THREAD = 256

# Best-effort persistence/cleanup must not crash a request, while unexpected
# programming errors still propagate. These cover Redis transport failures,
# serializer errors, and runtime I/O failures.
_BEST_EFFORT_ERRORS = (RedisError, OSError, RuntimeError, ValueError, TypeError)


def _snapshot_channel_blobs(
    local_blobs: dict[tuple[str, str, str, str | int | float], tuple[str, bytes]],
    serde: SerializerProtocol,
    thread_id: str,
    checkpoint_ns: str,
    new_versions: ChannelVersions,
    checkpoint: Checkpoint | None,
) -> dict[tuple[str, str | int | float], tuple[str, bytes]]:
    """Snapshot only channel versions written by this checkpoint.

    Unchanged versions already live in the per-thread Redis blob hash and in
    every replica's local mirror. Embedding the full channel history in every
    checkpoint payload made a long thread's durable state grow ~O(n²); the
    hash stores each ``(channel, version)`` blob exactly once.
    """
    versions = dict(new_versions)
    values = dict(checkpoint["channel_values"]) if checkpoint is not None else {}
    blobs: dict[tuple[str, str | int | float], tuple[str, bytes]] = {}
    for key, version in versions.items():
        blob_key = (thread_id, checkpoint_ns, key, version)
        if blob_key in local_blobs:
            blobs[(key, version)] = local_blobs[blob_key]
            continue
        if key in values:
            try:
                blobs[(key, version)] = serde.dumps_typed(values[key])
            except _BEST_EFFORT_ERRORS:
                logger.debug("Could not snapshot channel %s", key, exc_info=True)
        else:
            blobs[(key, version)] = ("empty", b"")
    return blobs


class RedisSaver(RedisBlobMixin, MemorySaver):
    """Distributed Redis Checkpointer with multi-tier memory caching, async I/O, and HMAC verification.

    Persists LangGraph checkpoints *and* pending writes (interrupt/resume state)
    to Redis with TTL for multi-pod consistency. Supports both synchronous and
    asynchronous (aput/aput_writes/aget_tuple) LangGraph execution.
    """

    def __init__(
        self,
        redis_url: str | None = None,
        ttl_seconds: int | None = None,
        key_prefix: str = "agentic:checkpoint",
        tenant_scope: str | None = None,
    ) -> None:
        super().__init__()
        # MemorySaver's mirror dicts are not synchronized. Async checkpoint
        # lanes and cold-replica hydration run from different threads, so all
        # direct mirror mutations share this re-entrant lock.
        self._mirror_lock = threading.RLock()
        self.settings = get_settings()
        self.tenant_scope = str(tenant_scope or "default").strip() or "default"
        self.redis_url = redis_url if redis_url is not None else (
            self.settings.redis_state_url or self.settings.redis_url
        )
        self.ttl = (
            ttl_seconds if ttl_seconds is not None else self.settings.redis_checkpoint_ttl_seconds
        )
        self.key_prefix = key_prefix
        raw_keys = getattr(
            self.settings, "checkpoint_signing_keys", (self.settings.checkpoint_signing_key,)
        )
        self._secret_key = derive_hmac_subkey(
            self.settings.checkpoint_signing_key, "agentic.checkpoint.hmac.v1"
        )
        derived_keys = [
            derive_hmac_subkey(k, "agentic.checkpoint.hmac.v1") for k in raw_keys
        ]
        legacy_keys = [k.encode("utf-8") for k in raw_keys]
        self._secret_keys: tuple[bytes, ...] = tuple(dict.fromkeys([*derived_keys, *legacy_keys]))
        self._redis_client: Any = None
        self._async_redis_client: Any = None
        self._last_reconnect_attempt: float = 0.0
        self._reconnect_cooldown_seconds: float = 5.0
        self._init_redis()

    def _init_redis(self) -> None:
        self._redis_client, self._async_redis_client = init_redis_clients(
            self.redis_url,
            self.ttl,
            strict=is_strict_env(self.settings),
        )

    def _ensure_redis_clients(self) -> None:
        """Attempt throttled reconnection when Redis was unavailable at init."""
        if not self.redis_url:
            return
        if self._redis_client is not None and self._async_redis_client is not None:
            return
        now = time.monotonic()
        strict = is_strict_env(self.settings)
        if not strict and (now - self._last_reconnect_attempt) < self._reconnect_cooldown_seconds:
            return
        self._last_reconnect_attempt = now
        sync_client, async_client = init_redis_clients(
            self.redis_url,
            self.ttl,
            strict=strict,
        )
        if sync_client is not None:
            self._redis_client = sync_client
        if async_client is not None:
            self._async_redis_client = async_client

    @property
    def is_redis_active(self) -> bool:
        return self._redis_client is not None or self._async_redis_client is not None

    def _namespace(self) -> str:
        return f"tenant:{_escape_glob(self.tenant_scope)}"

    def _redis_key(self, thread_id: str, checkpoint_ns: str, checkpoint_id: str) -> str:
        return f"{self.key_prefix}:{self._namespace()}:{thread_id}:{checkpoint_ns}:{checkpoint_id}"

    def _writes_key(self, thread_id: str, checkpoint_ns: str, checkpoint_id: str) -> str:
        return (
            f"{self.key_prefix}:writes:{self._namespace()}:"
            f"{thread_id}:{checkpoint_ns}:{checkpoint_id}"
        )

    @staticmethod
    def _record_persist_error(
        operation: str, exc: BaseException, backend: str, thread_id: str, checkpoint_id: str
    ) -> None:
        CHECKPOINT_PERSIST_ERRORS_TOTAL.labels(
            backend=backend, operation=operation
        ).inc()
        logger.error(
            "Checkpoint %s failure: thread_id=%s checkpoint_id=%s backend=%s error=%s",
            operation,
            thread_id,
            checkpoint_id,
            backend,
            exc,
        )

    @staticmethod
    def _coerce_payload_bytes(payload: object) -> bytes | None:
        return coerce_payload_bytes(payload)

    def _sign_serde(self, obj: object, *, binding: str | bytes = "") -> bytes:
        return sign_serde(
            self.serde, self._secret_key, obj, binding=binding,
            encrypt=is_strict_env(self.settings),
        )

    def _encode_serde_value(self, value: object) -> Any:
        return encode_serde_value(self.serde, value)

    def _decode_serde_value(self, encoded: object) -> Any:
        return decode_serde_value(self.serde, encoded)

    def _sign_and_serialize(
        self, obj: object, use_json: bool = False, *, binding: str | bytes = ""
    ) -> bytes:
        return sign_and_serialize(self._secret_key, obj, use_json=use_json, binding=binding)

    def _verify_and_deserialize(
        self, payload: object, *, binding: str | bytes = ""
    ) -> Any | None:
        """Delegate signature verification to the codec module."""
        return verify_and_deserialize(
            payload,
            secret_key=self._secret_key,
            secret_keys=getattr(self, "_secret_keys", (self._secret_key,)),
            serde=self.serde,
            allow_legacy_unsigned=bool(
                getattr(self.settings, "allow_legacy_unsigned_checkpoints", False)
            ),
            strict_env=is_strict_env(self.settings),
            binding=binding,
        )

    def _checkpoint_payload(
        self,
        thread_id: str,
        checkpoint_ns: str,
        checkpoint_id: str,
        new_versions: ChannelVersions,
        checkpoint: Checkpoint | None = None,
    ) -> tuple[bytes | None, dict[tuple[str, str | int | float], tuple[str, bytes]]]:
        """Build the signed payload and the changed blobs for one checkpoint.

        Only versions written by this checkpoint are persisted in the payload
        and per-thread Redis blob hash. The hash stores each
        ``(channel, version)`` blob once and is hydrated on read, so a cold
        replica can resume without O(n²) checkpoint growth.
        """
        saved = self.storage.get(thread_id, {}).get(checkpoint_ns, {}).get(checkpoint_id)
        if saved is None:
            return None, {}
        blobs = _snapshot_channel_blobs(
            self.blobs, self.serde, thread_id, checkpoint_ns, new_versions, checkpoint
        )
        payload_obj = {
            "storage_entry": saved,
            "blobs": blobs,
            # Snapshot any writes already recorded for this checkpoint.
            # Later put_writes() calls persist the authoritative copy.
            "writes": self.writes.get((thread_id, checkpoint_ns, checkpoint_id), {}),
        }
        binding = self._redis_key(thread_id, checkpoint_ns, checkpoint_id)
        try:
            return self._sign_serde(payload_obj, binding=binding), blobs
        except _BEST_EFFORT_ERRORS as exc:
            if is_strict_env(self.settings):
                raise RuntimeError(
                    "Strict Redis checkpoints require HMAC-SERDE serialization; refusing pickle fallback."
                ) from exc
            return self._sign_and_serialize(payload_obj, binding=binding), blobs

    def _writes_payload(self, thread_id: str, checkpoint_ns: str, checkpoint_id: str) -> bytes:
        """Signs the complete pending-write map for one checkpoint via ``self.serde``."""
        writes = self.writes.get((thread_id, checkpoint_ns, checkpoint_id), {})
        binding = self._writes_key(thread_id, checkpoint_ns, checkpoint_id)
        try:
            return self._sign_serde(writes, binding=binding)
        except _BEST_EFFORT_ERRORS as exc:
            if is_strict_env(self.settings):
                raise RuntimeError(
                    "Strict Redis checkpoint writes require HMAC-SERDE serialization; refusing pickle fallback."
                ) from exc
            return self._sign_and_serialize(writes, binding=binding)

    def _enforce_memory_bounds(self) -> None:
        """Evicts oldest local checkpoints/threads; Redis is the durable store."""
        with self._mirror_lock:
            self._enforce_memory_bounds_locked()

    def _checkpoint_channel_versions(
        self, storage_entry: object
    ) -> set[tuple[str, str | int | float]]:
        if not isinstance(storage_entry, (tuple, list)) or not storage_entry:
            return set()
        try:
            checkpoint = self.serde.loads_typed(storage_entry[0])
        except (TypeError, ValueError, KeyError, RuntimeError):
            return set()
        if not isinstance(checkpoint, dict):
            return set()
        versions = checkpoint.get("channel_versions")
        if not isinstance(versions, dict):
            return set()
        return {(str(channel), version) for channel, version in versions.items()}

    def _retained_channel_versions(
        self,
        thread_id: str,
        checkpoint_ns: str,
        latest_versions: ChannelVersions,
    ) -> set[tuple[str, str | int | float]]:
        """Union of channel versions referenced by retained local checkpoints and the latest write."""
        active: set[tuple[str, str | int | float]] = {
            (str(channel), version) for channel, version in latest_versions.items()
        }
        with self._mirror_lock:
            checkpoints = self.storage.get(thread_id, {}).get(checkpoint_ns, {})
            for entry in checkpoints.values():
                active.update(self._checkpoint_channel_versions(entry))
        return active

    def _prune_local_blobs_locked(
        self,
        thread_id: str,
        checkpoint_ns: str,
        checkpoints: Mapping[str, object],
    ) -> None:
        """Drop local blobs no longer referenced by any retained checkpoint."""
        active: set[tuple[str, str | int | float]] = set()
        for entry in checkpoints.values():
            active.update(self._checkpoint_channel_versions(entry))
        stale_keys = [
            key
            for key in self.blobs
            if key[0] == thread_id
            and key[1] == checkpoint_ns
            and (str(key[2]), key[3]) not in active
        ]
        for key in stale_keys:
            del self.blobs[key]

    def _enforce_memory_bounds_locked(self) -> None:
        for thread_id, namespaces in list(self.storage.items()):
            for checkpoint_ns, checkpoints in list(namespaces.items()):
                trimmed = False
                while len(checkpoints) > _MAX_LOCAL_CHECKPOINTS_PER_THREAD:
                    oldest_id = next(iter(checkpoints))
                    checkpoints.pop(oldest_id, None)
                    self.writes.pop((thread_id, checkpoint_ns, oldest_id), None)
                    trimmed = True
                if trimmed:
                    self._prune_local_blobs_locked(
                        thread_id, checkpoint_ns, checkpoints
                    )
        while len(self.storage) > _MAX_LOCAL_THREADS:
            thread_id = next(iter(self.storage))
            del self.storage[thread_id]
            for write_key in [key for key in self.writes if key[0] == thread_id]:
                del self.writes[write_key]
            for blob_key in [key for key in self.blobs if key[0] == thread_id]:
                del self.blobs[blob_key]

    def put(
        self,
        config: RunnableConfig,
        checkpoint: Checkpoint,
        metadata: CheckpointMetadata,
        new_versions: ChannelVersions,
    ) -> RunnableConfig:
        """Saves checkpoint to in-memory state and persists signed serialized payload to Redis."""
        with self._mirror_lock:
            res_config = super().put(config, checkpoint, metadata, new_versions)

        thread_id = str(config["configurable"]["thread_id"])
        checkpoint_ns = str(config["configurable"].get("checkpoint_ns", ""))
        checkpoint_id = str(checkpoint["id"])

        if self._redis_client is None and self.redis_url:
            self._ensure_redis_clients()
        if self._redis_client is None and is_strict_env(self.settings):
            raise RuntimeError(
                f"Production Redis checkpoint persistence requires an active Redis client during put for '{thread_id}'."
            )

        if self._redis_client is not None:
            try:
                effective_ttl = int(config["configurable"].get("checkpoint_ttl") or self.ttl)
                pipe = self._redis_client.pipeline()
                payload, blobs = self._checkpoint_payload(
                    thread_id,
                    checkpoint_ns,
                    checkpoint_id,
                    new_versions,
                    checkpoint,
                )
                if payload is not None:
                    r_key = self._redis_key(thread_id, checkpoint_ns, checkpoint_id)
                    idx_key = self._thread_index_key(thread_id, checkpoint_ns)
                    blob_key = self._blobs_key(thread_id, checkpoint_ns)
                    pipe.set(r_key, payload, ex=effective_ttl)
                    pipe.sadd(idx_key, checkpoint_id)
                    pipe.expire(idx_key, effective_ttl)
                    self._persist_blobs_sync(
                        self._redis_client, pipe, blob_key, blobs, effective_ttl
                    )
                    pipe.execute()
                    self._prune_blobs_sync(
                        self._redis_client,
                        blob_key,
                        self._retained_channel_versions(
                            thread_id,
                            checkpoint_ns,
                            checkpoint.get("channel_versions", {}),
                        ),
                    )
            except _BEST_EFFORT_ERRORS as e:
                self._record_persist_error("put", e, "redis", thread_id, checkpoint_id)
                if is_strict_env(self.settings):
                    raise RuntimeError(
                        f"Production Redis checkpoint persistence failed during put for '{thread_id}'."
                    ) from e

        self._enforce_memory_bounds()
        return res_config

    async def aput(
        self,
        config: RunnableConfig,
        checkpoint: Checkpoint,
        metadata: CheckpointMetadata,
        new_versions: ChannelVersions,
    ) -> RunnableConfig:
        """Asynchronously saves checkpoint to in-memory state and Redis without event loop blocking."""
        # MemorySaver.aput dispatches to ``self.put`` in this SDK version,
        # which would perform synchronous Redis I/O on the event loop and then
        # duplicate the async write below. Call the base sync implementation in
        # a worker thread solely for its local-memory mutation.
        def _local_put() -> RunnableConfig:
            with self._mirror_lock:
                return MemorySaver.put(
                    self, config, checkpoint, metadata, new_versions
                )

        res_config = await asyncio.to_thread(_local_put)

        thread_id = str(config["configurable"]["thread_id"])
        checkpoint_ns = str(config["configurable"].get("checkpoint_ns", ""))
        checkpoint_id = str(checkpoint["id"])

        if self._async_redis_client is None and self.redis_url:
            await asyncio.to_thread(self._ensure_redis_clients)
        if self._async_redis_client is None and is_strict_env(self.settings):
            raise RuntimeError(
                f"Production Redis checkpoint persistence requires an active async Redis client during aput for '{thread_id}'."
            )

        if self._async_redis_client is not None:
            try:
                effective_ttl = int(config["configurable"].get("checkpoint_ttl") or self.ttl)
                pipe = self._async_redis_client.pipeline()
                payload, blobs = self._checkpoint_payload(
                    thread_id,
                    checkpoint_ns,
                    checkpoint_id,
                    new_versions,
                    checkpoint,
                )
                if payload is not None:
                    r_key = self._redis_key(thread_id, checkpoint_ns, checkpoint_id)
                    idx_key = self._thread_index_key(thread_id, checkpoint_ns)
                    blob_key = self._blobs_key(thread_id, checkpoint_ns)
                    pipe.set(r_key, payload, ex=effective_ttl)
                    pipe.sadd(idx_key, checkpoint_id)
                    pipe.expire(idx_key, effective_ttl)
                    await self._persist_blobs_async(
                        self._async_redis_client, pipe, blob_key, blobs, effective_ttl
                    )
                    await pipe.execute()
                    await self._prune_blobs_async(
                        self._async_redis_client,
                        blob_key,
                        self._retained_channel_versions(
                            thread_id,
                            checkpoint_ns,
                            checkpoint.get("channel_versions", {}),
                        ),
                    )
            except _BEST_EFFORT_ERRORS as e:
                self._record_persist_error("aput", e, "redis-async", thread_id, checkpoint_id)
                if is_strict_env(self.settings):
                    raise RuntimeError(
                        f"Production Redis checkpoint persistence failed during aput for '{thread_id}'."
                    ) from e

        self._enforce_memory_bounds()
        return res_config

    def put_writes(
        self,
        config: RunnableConfig,
        writes: Sequence[tuple[str, Any]],
        task_id: str,
        task_path: str = "",
    ) -> None:
        """Persists pending writes (interrupt/resume state) so any pod can resume."""
        with self._mirror_lock:
            super().put_writes(config, writes, task_id, task_path)

        thread_id = str(config["configurable"]["thread_id"])
        checkpoint_ns = str(config["configurable"].get("checkpoint_ns", ""))
        checkpoint_id = str(config["configurable"]["checkpoint_id"])

        if self._redis_client is None and self.redis_url:
            self._ensure_redis_clients()
        if self._redis_client is None and is_strict_env(self.settings):
            raise RuntimeError(
                f"Production Redis checkpoint persistence requires an active Redis client during put_writes for '{thread_id}'."
            )

        if self._redis_client is not None:
            try:
                effective_ttl = int(config["configurable"].get("checkpoint_ttl") or self.ttl)
                self._redis_client.set(
                    self._writes_key(thread_id, checkpoint_ns, checkpoint_id),
                    self._writes_payload(thread_id, checkpoint_ns, checkpoint_id),
                    ex=effective_ttl,
                )
            except _BEST_EFFORT_ERRORS as e:
                self._record_persist_error("put_writes", e, "redis", thread_id, checkpoint_id)
                if is_strict_env(self.settings):
                    raise RuntimeError(
                        f"Production Redis checkpoint persistence failed during put_writes for '{thread_id}'."
                    ) from e

        self._enforce_memory_bounds()

    async def aput_writes(
        self,
        config: RunnableConfig,
        writes: Sequence[tuple[str, Any]],
        task_id: str,
        task_path: str = "",
    ) -> None:
        """Async counterpart of :meth:`put_writes`."""
        await asyncio.to_thread(MemorySaver.put_writes, self, config, writes, task_id, task_path)

        thread_id = str(config["configurable"]["thread_id"])
        checkpoint_ns = str(config["configurable"].get("checkpoint_ns", ""))
        checkpoint_id = str(config["configurable"]["checkpoint_id"])

        if self._async_redis_client is None and self.redis_url:
            await asyncio.to_thread(self._ensure_redis_clients)
        if self._async_redis_client is None and is_strict_env(self.settings):
            raise RuntimeError(
                f"Production Redis checkpoint persistence requires an active async Redis client during aput_writes for '{thread_id}'."
            )

        if self._async_redis_client is not None:
            try:
                effective_ttl = int(config["configurable"].get("checkpoint_ttl") or self.ttl)
                await self._async_redis_client.set(
                    self._writes_key(thread_id, checkpoint_ns, checkpoint_id),
                    self._writes_payload(thread_id, checkpoint_ns, checkpoint_id),
                    ex=effective_ttl,
                )
            except _BEST_EFFORT_ERRORS as e:
                self._record_persist_error("aput_writes", e, "redis-async", thread_id, checkpoint_id)
                if is_strict_env(self.settings):
                    raise RuntimeError(
                        f"Production Redis checkpoint persistence failed during aput_writes for '{thread_id}'."
                    ) from e

        self._enforce_memory_bounds()

    def _assert_tenant_scope(self, tenant_scope: str | None) -> None:
        """Reject cleanup calls that attempt to target a different tenant."""
        if tenant_scope is not None and str(tenant_scope) != self.tenant_scope:
            raise PermissionError(
                "Cross-tenant checkpoint cleanup is forbidden: "
                f"saver scope={self.tenant_scope!r}, requested={tenant_scope!r}."
            )

    def _checkpoint_keys_for_index(
        self, index_key: str, checkpoint_id: str
    ) -> tuple[str, str] | None:
        """Resolve checkpoint and pending-write keys from one tenant-scoped index."""
        current_prefix = f"{self.key_prefix}:index:{self._namespace()}:"
        if index_key.startswith(current_prefix):
            suffix = index_key[len(current_prefix) :]
            checkpoint_prefix = f"{self.key_prefix}:{self._namespace()}"
            writes_prefix = f"{self.key_prefix}:writes:{self._namespace()}"
        else:
            # Retain cleanup compatibility with pre-tenant-namespace keys,
            # but accept only the exact configured tenant (never a wildcard or
            # a caller-selected tenant). This allows safe garbage collection
            # after a rolling deployment changed the key layout.
            legacy_prefix = f"{self.key_prefix}:index:{_escape_glob(self.tenant_scope)}:"
            if not index_key.startswith(legacy_prefix):
                return None
            suffix = index_key[len(legacy_prefix) :]
            checkpoint_prefix = f"{self.key_prefix}:{_escape_glob(self.tenant_scope)}"
            writes_prefix = f"{self.key_prefix}:writes:{_escape_glob(self.tenant_scope)}"
        checkpoint_suffix = f"{suffix}:{checkpoint_id}"
        return (
            f"{checkpoint_prefix}:{checkpoint_suffix}",
            f"{writes_prefix}:{checkpoint_suffix}",
        )

    def _index_patterns(self) -> tuple[str, ...]:
        """Return current and exact-tenant legacy index patterns for cleanup."""
        current = f"{self.key_prefix}:index:{self._namespace()}:*"
        legacy = f"{self.key_prefix}:index:{_escape_glob(self.tenant_scope)}:*"
        return (current,) if current == legacy else (current, legacy)

    def cleanup_inactive_threads(
        self, max_idle_seconds: int = 86400 * 30, tenant_scope: str | None = None
    ) -> int:
        """Evict expired/inactive checkpoints, scoped to this saver's tenant.

        ``tenant_scope`` must either be omitted or match the saver's configured
        scope; cross-tenant cleanup is rejected. The pattern is tenant-scoped;
        the async counterpart uses SCAN for large deployments.
        """
        self._assert_tenant_scope(tenant_scope)
        cleaned = 0
        if self._redis_client is not None:
            try:
                from src.agentic.core.redis import iter_redis_keys

                for pattern in self._index_patterns():
                    for raw_index in iter_redis_keys(self._redis_client, pattern, count=200):
                        index_key = raw_index.decode("utf-8") if isinstance(raw_index, bytes) else str(raw_index)
                        members = self._redis_client.smembers(index_key) or set()
                        for raw_checkpoint_id in list(members):
                            checkpoint_id = (
                                raw_checkpoint_id.decode("utf-8")
                                if isinstance(raw_checkpoint_id, bytes)
                                else str(raw_checkpoint_id)
                            )
                            keys = self._checkpoint_keys_for_index(index_key, checkpoint_id)
                            if keys is None:
                                continue
                            checkpoint_key, writes_key = keys
                            ttl_left = int(self._redis_client.ttl(checkpoint_key))
                            checkpoint_age = self.ttl - ttl_left if ttl_left >= 0 else self.ttl
                            if ttl_left == -2 or checkpoint_age >= max_idle_seconds:
                                self._redis_client.delete(checkpoint_key, writes_key)
                                self._redis_client.srem(index_key, raw_checkpoint_id)
                        if not self._redis_client.smembers(index_key):
                            self._redis_client.delete(index_key)
                            cleaned += 1
            except _BEST_EFFORT_ERRORS as e:
                logger.warning(f"Error during RedisSaver cleanup_inactive_threads: {e}")
        return cleaned + purge_empty_local_threads(self.storage)

    async def acleanup_inactive_threads(
        self, max_idle_seconds: int = 86400 * 30, tenant_scope: str | None = None
    ) -> int:
        """Asynchronously scan this tenant's indexes; never call Redis KEYS."""
        self._assert_tenant_scope(tenant_scope)
        cleaned = 0
        if self._async_redis_client is not None:
            try:
                for pattern in self._index_patterns():
                    async for raw_index in self._async_redis_client.scan_iter(
                        match=pattern, count=200
                    ):
                        index_key = raw_index.decode("utf-8") if isinstance(raw_index, bytes) else str(raw_index)
                        members = await self._async_redis_client.smembers(index_key) or set()
                        for raw_checkpoint_id in list(members):
                            checkpoint_id = (
                                raw_checkpoint_id.decode("utf-8")
                                if isinstance(raw_checkpoint_id, bytes)
                                else str(raw_checkpoint_id)
                            )
                            keys = self._checkpoint_keys_for_index(index_key, checkpoint_id)
                            if keys is None:
                                continue
                            checkpoint_key, writes_key = keys
                            ttl_left = int(await self._async_redis_client.ttl(checkpoint_key))
                            checkpoint_age = self.ttl - ttl_left if ttl_left >= 0 else self.ttl
                            if ttl_left == -2 or checkpoint_age >= max_idle_seconds:
                                await self._async_redis_client.delete(checkpoint_key, writes_key)
                                await self._async_redis_client.srem(index_key, raw_checkpoint_id)
                        if not await self._async_redis_client.smembers(index_key):
                            await self._async_redis_client.delete(index_key)
                            cleaned += 1
            except _BEST_EFFORT_ERRORS as exc:
                logger.warning("Error during async Redis checkpoint cleanup: %s", exc)
        return cleaned + purge_empty_local_threads(self.storage)

    @staticmethod
    def _latest_checkpoint_id(members: Iterable[bytes | str]) -> str:
        """Return the lexicographically newest checkpoint ID from Redis SET members."""
        return max(m.decode("utf-8") if isinstance(m, bytes) else str(m) for m in members)

    def get_tuple(self, config: RunnableConfig) -> CheckpointTuple | None:
        """Retrieves the authoritative latest checkpoint across pods, using Redis as source of truth."""
        thread_id = str(config["configurable"]["thread_id"])
        checkpoint_ns = str(config["configurable"].get("checkpoint_ns", ""))
        checkpoint_id = get_checkpoint_id(config)

        # Immutable explicit checkpoint lookups can safely hit local memory first.
        if checkpoint_id:
            local_result = super().get_tuple(config)
            if local_result is not None:
                return local_result

        if self._redis_client is not None:
            try:
                if checkpoint_id:
                    target_id = checkpoint_id
                else:
                    idx_key = self._thread_index_key(thread_id, checkpoint_ns)
                    members = self._redis_client.smembers(idx_key)
                    if not members:
                        return None
                    target_id = self._latest_checkpoint_id(members)
                    local_latest = super().get_tuple(
                        {
                            "configurable": {
                                "thread_id": thread_id,
                                "checkpoint_ns": checkpoint_ns,
                                "checkpoint_id": target_id,
                            }
                        }
                    )
                    if local_latest is not None:
                        return local_latest

                r_key = self._redis_key(thread_id, checkpoint_ns, target_id)
                raw_payload = self._redis_client.get(r_key)
                if raw_payload:
                    data = self._verify_and_deserialize(raw_payload, binding=r_key)
                    if data is not None:
                        self._restore_payload(thread_id, checkpoint_ns, target_id, data)
                        self._hydrate_blobs_sync(
                            self._redis_client,
                            thread_id,
                            checkpoint_ns,
                            channel_versions=self._extract_channel_versions(data),
                        )
                        w_key = self._writes_key(thread_id, checkpoint_ns, target_id)
                        writes_payload = self._redis_client.get(w_key)
                        if writes_payload:
                            self._restore_writes(
                                thread_id,
                                checkpoint_ns,
                                target_id,
                                self._verify_and_deserialize(writes_payload, binding=w_key),
                            )
                        result = super().get_tuple(
                            {
                                "configurable": {
                                    "thread_id": thread_id,
                                    "checkpoint_ns": checkpoint_ns,
                                    "checkpoint_id": target_id,
                                }
                            }
                        )
                        if result is not None:
                            self._enforce_memory_bounds()
                            return result
                return None
            except _BEST_EFFORT_ERRORS as e:
                self._record_persist_error("get_tuple", e, "redis", thread_id, str(checkpoint_id))

        return super().get_tuple(config)

    async def aget_tuple(self, config: RunnableConfig) -> CheckpointTuple | None:
        """Asynchronously retrieves the authoritative checkpoint tuple across pods."""
        thread_id = str(config["configurable"]["thread_id"])
        checkpoint_ns = str(config["configurable"].get("checkpoint_ns", ""))
        checkpoint_id = get_checkpoint_id(config)

        if checkpoint_id:
            local_result = await asyncio.to_thread(MemorySaver.get_tuple, self, config)
            if local_result is not None:
                return local_result

        if self._async_redis_client is not None:
            try:
                if checkpoint_id:
                    target_id = checkpoint_id
                else:
                    idx_key = self._thread_index_key(thread_id, checkpoint_ns)
                    members = await self._async_redis_client.smembers(idx_key)
                    if not members:
                        return None
                    target_id = self._latest_checkpoint_id(members)
                    local_latest = await asyncio.to_thread(MemorySaver.get_tuple, self,
                        {
                            "configurable": {
                                "thread_id": thread_id,
                                "checkpoint_ns": checkpoint_ns,
                                "checkpoint_id": target_id,
                            }
                        }
                    )
                    if local_latest is not None:
                        return local_latest

                r_key = self._redis_key(thread_id, checkpoint_ns, target_id)
                raw_payload = await self._async_redis_client.get(r_key)
                if raw_payload:
                    data = self._verify_and_deserialize(raw_payload, binding=r_key)
                    if data is not None:
                        self._restore_payload(thread_id, checkpoint_ns, target_id, data)
                        await self._hydrate_blobs_async(
                            self._async_redis_client,
                            thread_id,
                            checkpoint_ns,
                            channel_versions=self._extract_channel_versions(data),
                        )
                        w_key = self._writes_key(thread_id, checkpoint_ns, target_id)
                        writes_payload = await self._async_redis_client.get(w_key)
                        if writes_payload:
                            self._restore_writes(
                                thread_id,
                                checkpoint_ns,
                                target_id,
                                self._verify_and_deserialize(writes_payload, binding=w_key),
                            )
                        result = await asyncio.to_thread(MemorySaver.get_tuple, self,
                            {
                                "configurable": {
                                    "thread_id": thread_id,
                                    "checkpoint_ns": checkpoint_ns,
                                    "checkpoint_id": target_id,
                                }
                            }
                        )
                        if result is not None:
                            self._enforce_memory_bounds()
                            return result
                return None
            except _BEST_EFFORT_ERRORS as e:
                self._record_persist_error(
                    "aget_tuple", e, "redis-async", thread_id, str(checkpoint_id)
                )

        return await asyncio.to_thread(MemorySaver.get_tuple, self, config)

    def list(
        self,
        config: RunnableConfig | None,
        *,
        filter: dict[str, Any] | None = None,
        before: RunnableConfig | None = None,
        limit: int | None = None,
    ) -> Iterator[CheckpointTuple]:
        """List checkpoints, hydrating multi-pod Redis state when ``thread_id`` is given."""
        if config and "configurable" in config and config["configurable"].get("thread_id"):
            thread_id = str(config["configurable"]["thread_id"])
            raw_ns = config["configurable"].get("checkpoint_ns")
            checkpoint_ns = str(raw_ns) if raw_ns is not None else None
            self._hydrate_thread_sync(thread_id, checkpoint_ns)
            self._enforce_memory_bounds()
        return super().list(config, filter=filter, before=before, limit=limit)

    async def alist(
        self,
        config: RunnableConfig | None,
        *,
        filter: dict[str, Any] | None = None,
        before: RunnableConfig | None = None,
        limit: int | None = None,
    ) -> AsyncIterator[CheckpointTuple]:
        """Asynchronously list checkpoints, hydrating multi-pod Redis state first."""
        if config and "configurable" in config and config["configurable"].get("thread_id"):
            thread_id = str(config["configurable"]["thread_id"])
            raw_ns = config["configurable"].get("checkpoint_ns")
            checkpoint_ns = str(raw_ns) if raw_ns is not None else None
            await self._hydrate_thread_async(thread_id, checkpoint_ns)
            self._enforce_memory_bounds()
        local_items = await asyncio.to_thread(
            lambda: list(MemorySaver.list(self, config, filter=filter, before=before, limit=limit))
        )
        for item in local_items:
            yield item

    def delete_thread(self, thread_id: str) -> None:
        """Delete all local and Redis checkpoints/writes for a thread."""
        super().delete_thread(thread_id)
        if self._redis_client is None:
            return
        try:
            from src.agentic.core.redis import iter_redis_keys

            esc_tid = _escape_glob(thread_id)
            patterns = (
                f"{self.key_prefix}:{self._namespace()}:{esc_tid}:*",
                f"{self.key_prefix}:writes:{self._namespace()}:{esc_tid}:*",
                f"{self.key_prefix}:index:{self._namespace()}:{esc_tid}:*",
                f"{self.key_prefix}:blobs:{self._namespace()}:{esc_tid}:*",
            )
            keys: list[Any] = []
            for pattern in patterns:
                keys.extend(iter_redis_keys(self._redis_client, pattern, count=200))
            if keys:
                self._redis_client.delete(*keys)
        except _BEST_EFFORT_ERRORS as exc:
            self._record_persist_error("delete_thread", exc, "redis", thread_id, "")
            if is_strict_env(self.settings):
                raise RuntimeError(
                    f"Production Redis checkpoint deletion failed for '{thread_id}'."
                ) from exc

    async def adelete_thread(self, thread_id: str) -> None:
        """Asynchronously delete all local and Redis checkpoints/writes for a thread."""
        await asyncio.to_thread(MemorySaver.delete_thread, self, thread_id)
        if self._async_redis_client is None:
            return
        try:
            esc_tid = _escape_glob(thread_id)
            patterns = (
                f"{self.key_prefix}:{self._namespace()}:{esc_tid}:*",
                f"{self.key_prefix}:writes:{self._namespace()}:{esc_tid}:*",
                f"{self.key_prefix}:index:{self._namespace()}:{esc_tid}:*",
                f"{self.key_prefix}:blobs:{self._namespace()}:{esc_tid}:*",
            )
            keys: list[Any] = []
            for pattern in patterns:
                async for raw_key in self._async_redis_client.scan_iter(
                    match=pattern, count=200
                ):
                    keys.append(raw_key)
            if keys:
                await self._async_redis_client.delete(*keys)
        except _BEST_EFFORT_ERRORS as exc:
            self._record_persist_error("adelete_thread", exc, "redis-async", thread_id, "")
            if is_strict_env(self.settings):
                raise RuntimeError(
                    f"Production async Redis checkpoint deletion failed for '{thread_id}'."
                ) from exc

    async def aclose(self) -> None:
        """Releases the private Redis clients on application shutdown.

        Fallback clients borrow shared pools, so closing them only returns the
        connection; the pools themselves are closed by ``aclose_redis_pools``.
        """
        if self._redis_client is not None:
            try:
                self._redis_client.close()
            except _BEST_EFFORT_ERRORS as e:
                logger.debug("Error closing sync RedisSaver client: %s", e)
            finally:
                self._redis_client = None

        if self._async_redis_client is not None:
            try:
                await self._async_redis_client.aclose()
            except _BEST_EFFORT_ERRORS as e:
                logger.debug("Error closing async RedisSaver client: %s", e)
            finally:
                self._async_redis_client = None
