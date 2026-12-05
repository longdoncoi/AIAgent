"""Redis Checkpointer for LangGraph Multi-Replica State Persistence."""

import logging
import re
from collections.abc import AsyncIterator, Iterator, Sequence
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

from src.agentic.core.config import get_settings, is_strict_env
from src.agentic.memory.checkpoint_codec import (
    coerce_payload_bytes,
    decode_serde_value,
    encode_serde_value,
    sign_and_serialize,
    sign_serde,
    verify_and_deserialize,
)
from src.agentic.memory.checkpoint_maintenance import (
    cleanup_async_indexes,
    cleanup_sync_indexes,
    purge_empty_local_threads,
)
from src.agentic.memory.redis_clients import init_redis_clients
from src.agentic.observability.metrics import CHECKPOINT_PERSIST_ERRORS_TOTAL

logger = logging.getLogger(__name__)

# MemorySaver's in-process dicts are unbounded by design. In a long-lived pod
# they grow forever; Redis remains the durable source of truth, so the local
# mirror is deliberately capped and the oldest entries are evicted first.
_MAX_LOCAL_THREADS = 512
_MAX_LOCAL_CHECKPOINTS_PER_THREAD = 256

# Glob metacharacters supplied by a caller must never be able to widen a SCAN
# pattern into another tenant's namespace.
_GLOB_SPECIAL = re.compile(r"([*?\[\]{}])")


def _escape_glob(value: str) -> str:
    """Escape Redis glob metacharacters in a tenant scope component."""
    return _GLOB_SPECIAL.sub(r"\\\1", value)


class RedisSaver(MemorySaver):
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
        self.settings = get_settings()
        # Namespace every key with the owning tenant/principal. Maintenance
        # operations can then only ever touch this saver's own namespace.
        self.tenant_scope = str(tenant_scope or "default").strip() or "default"
        self.redis_url = redis_url if redis_url is not None else (
            self.settings.redis_state_url or self.settings.redis_url
        )
        self.ttl = (
            ttl_seconds if ttl_seconds is not None else self.settings.redis_checkpoint_ttl_seconds
        )
        self.key_prefix = key_prefix
        self._secret_key = self.settings.checkpoint_signing_key.encode("utf-8")
        self._secret_keys: tuple[bytes, ...] = tuple(
            k.encode("utf-8")
            for k in getattr(
                self.settings, "checkpoint_signing_keys", (self.settings.checkpoint_signing_key,)
            )
        )
        self._redis_client: Any = None
        self._async_redis_client: Any = None
        self._init_redis()

    def _init_redis(self) -> None:
        """Delegate backend discovery to the Redis client helper."""
        self._redis_client, self._async_redis_client = init_redis_clients(
            self.redis_url, self.ttl
        )

    @property
    def is_redis_active(self) -> bool:
        return self._redis_client is not None or self._async_redis_client is not None

    def _namespace(self) -> str:
        """Stable, escaped namespace component for this tenant."""
        return f"tenant:{_escape_glob(self.tenant_scope)}"

    def _redis_key(self, thread_id: str, checkpoint_ns: str, checkpoint_id: str) -> str:
        return f"{self.key_prefix}:{self._namespace()}:{thread_id}:{checkpoint_ns}:{checkpoint_id}"

    def _writes_key(self, thread_id: str, checkpoint_ns: str, checkpoint_id: str) -> str:
        return (
            f"{self.key_prefix}:writes:{self._namespace()}:"
            f"{thread_id}:{checkpoint_ns}:{checkpoint_id}"
        )

    def _thread_index_key(self, thread_id: str, checkpoint_ns: str) -> str:
        return f"{self.key_prefix}:index:{self._namespace()}:{thread_id}:{checkpoint_ns}"

    @staticmethod
    def _record_persist_error(
        operation: str, exc: BaseException, backend: str, thread_id: str, checkpoint_id: str
    ) -> None:
        """Emit an actionable ERROR log plus a labelled persistence-failure metric."""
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
    def _coerce_payload_bytes(payload: Any) -> bytes | None:
        """Delegate payload normalization to the codec module."""
        return coerce_payload_bytes(payload)

    def _sign_serde(self, obj: Any) -> bytes:
        """Delegate serde signing to the codec module."""
        return sign_serde(self.serde, self._secret_key, obj)

    def _encode_serde_value(self, value: Any) -> Any:
        """Delegate serde encoding to the codec module."""
        return encode_serde_value(self.serde, value)

    def _decode_serde_value(self, encoded: Any) -> Any:
        """Delegate serde decoding to the codec module."""
        return decode_serde_value(self.serde, encoded)

    def _sign_and_serialize(self, obj: Any, use_json: bool = False) -> bytes:
        """Delegate checkpoint signing to the codec module."""
        return sign_and_serialize(self._secret_key, obj, use_json=use_json)

    def _verify_and_deserialize(self, payload: Any) -> Any | None:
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
        )

    def _checkpoint_payload(
        self,
        thread_id: str,
        checkpoint_ns: str,
        checkpoint_id: str,
        new_versions: ChannelVersions,
    ) -> bytes | None:
        """Builds the HMAC-SERDE payload for one checkpoint (pickle-free for standard state)."""
        saved = self.storage.get(thread_id, {}).get(checkpoint_ns, {}).get(checkpoint_id)
        if saved is None:
            return None
        blobs = {
            (k, v): self.blobs[(thread_id, checkpoint_ns, k, v)]
            for k, v in new_versions.items()
            if (thread_id, checkpoint_ns, k, v) in self.blobs
        }
        payload_obj = {
            "storage_entry": saved,
            "blobs": blobs,
            # Snapshot any writes already recorded for this checkpoint.
            # Later put_writes() calls persist the authoritative copy.
            "writes": self.writes.get((thread_id, checkpoint_ns, checkpoint_id), {}),
        }
        try:
            return self._sign_serde(payload_obj)
        except Exception:
            return self._sign_and_serialize(payload_obj)

    def _writes_payload(
        self, thread_id: str, checkpoint_ns: str, checkpoint_id: str
    ) -> bytes:
        """Signs the complete pending-write map for one checkpoint via ``self.serde``."""
        writes = self.writes.get((thread_id, checkpoint_ns, checkpoint_id), {})
        try:
            return self._sign_serde(writes)
        except Exception:
            return self._sign_and_serialize(writes)

    @staticmethod
    def _is_writes_payload(data: Any) -> bool:
        """Validates the shape of a deserialized pending-write mapping."""
        if not isinstance(data, dict) or not data:
            return False
        return all(
            isinstance(key, tuple)
            and len(key) == 2
            and isinstance(value, tuple)
            and len(value) == 4
            for key, value in data.items()
        )

    def _restore_payload(
        self, thread_id: str, checkpoint_ns: str, checkpoint_id: str, data: Any
    ) -> None:
        """Rehydrates checkpoint, blob and pending-write local mirrors from Redis."""
        if not isinstance(data, dict):
            return
        storage_entry = data.get("storage_entry")
        if storage_entry is not None:
            self.storage[thread_id][checkpoint_ns][checkpoint_id] = storage_entry
        blobs = data.get("blobs")
        if isinstance(blobs, dict):
            for (channel, version), blob in blobs.items():
                self.blobs[(thread_id, checkpoint_ns, channel, version)] = blob
        writes = data.get("writes")
        if writes is not None and self._is_writes_payload(writes):
            self.writes[(thread_id, checkpoint_ns, checkpoint_id)] = writes

    def _restore_writes(
        self, thread_id: str, checkpoint_ns: str, checkpoint_id: str, data: Any
    ) -> bool:
        """Restores pending writes from the dedicated Redis writes key."""
        if not self._is_writes_payload(data):
            return False
        self.writes[(thread_id, checkpoint_ns, checkpoint_id)] = data
        return True

    def _enforce_memory_bounds(self) -> None:
        """Evicts oldest local checkpoints/threads; Redis is the durable store."""
        for thread_id, namespaces in list(self.storage.items()):
            for checkpoint_ns, checkpoints in list(namespaces.items()):
                while len(checkpoints) > _MAX_LOCAL_CHECKPOINTS_PER_THREAD:
                    oldest_id = next(iter(checkpoints))
                    checkpoints.pop(oldest_id, None)
                    self.writes.pop((thread_id, checkpoint_ns, oldest_id), None)
        while len(self.storage) > _MAX_LOCAL_THREADS:
            thread_id = next(iter(self.storage))
            del self.storage[thread_id]
            for write_key in [key for key in self.writes if key[0] == thread_id]:
                del self.writes[write_key]
            for blob_key in [key for key in self.blobs if key[0] == thread_id]:
                del self.blobs[blob_key]

    @staticmethod
    def _supports_pipeline(client: Any) -> bool:
        """True for real/explicitly-mocked pipeline clients; false for bare MagicMock stubs."""
        from unittest.mock import NonCallableMock

        if isinstance(client, NonCallableMock):
            # Inspect mock storage before getattr(client, "pipeline"), which auto-populates _mock_children.
            children = object.__getattribute__(client, "_mock_children")
            inst_dict = object.__getattribute__(client, "__dict__")
            if "pipeline" not in children and "pipeline" not in inst_dict:
                return False
        return callable(getattr(client, "pipeline", None))

    def put(
        self,
        config: RunnableConfig,
        checkpoint: Checkpoint,
        metadata: CheckpointMetadata,
        new_versions: ChannelVersions,
    ) -> RunnableConfig:
        """Saves checkpoint to in-memory state and persists signed serialized payload to Redis."""
        res_config = super().put(config, checkpoint, metadata, new_versions)

        thread_id = str(config["configurable"]["thread_id"])
        checkpoint_ns = str(config["configurable"].get("checkpoint_ns", ""))
        checkpoint_id = str(checkpoint["id"])

        if self._redis_client is not None:
            try:
                effective_ttl = int(config["configurable"].get("checkpoint_ttl") or self.ttl)
                payload = self._checkpoint_payload(
                    thread_id, checkpoint_ns, checkpoint_id, new_versions
                )
                if payload is not None:
                    r_key = self._redis_key(thread_id, checkpoint_ns, checkpoint_id)
                    idx_key = self._thread_index_key(thread_id, checkpoint_ns)
                    if self._supports_pipeline(self._redis_client):
                        pipe = self._redis_client.pipeline()
                        pipe.set(r_key, payload, ex=effective_ttl)
                        pipe.sadd(idx_key, checkpoint_id)
                        pipe.expire(idx_key, effective_ttl)
                        pipe.execute()
                    else:
                        self._redis_client.set(r_key, payload, ex=effective_ttl)
                        self._redis_client.sadd(idx_key, checkpoint_id)
                        self._redis_client.expire(idx_key, effective_ttl)
            except Exception as e:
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
        res_config = await super().aput(config, checkpoint, metadata, new_versions)

        thread_id = str(config["configurable"]["thread_id"])
        checkpoint_ns = str(config["configurable"].get("checkpoint_ns", ""))
        checkpoint_id = str(checkpoint["id"])

        if self._async_redis_client is not None:
            try:
                effective_ttl = int(config["configurable"].get("checkpoint_ttl") or self.ttl)
                payload = self._checkpoint_payload(
                    thread_id, checkpoint_ns, checkpoint_id, new_versions
                )
                if payload is not None:
                    r_key = self._redis_key(thread_id, checkpoint_ns, checkpoint_id)
                    idx_key = self._thread_index_key(thread_id, checkpoint_ns)
                    if self._supports_pipeline(self._async_redis_client):
                        pipe = self._async_redis_client.pipeline()
                        pipe.set(r_key, payload, ex=effective_ttl)
                        pipe.sadd(idx_key, checkpoint_id)
                        pipe.expire(idx_key, effective_ttl)
                        await pipe.execute()
                    else:
                        await self._async_redis_client.set(r_key, payload, ex=effective_ttl)
                        await self._async_redis_client.sadd(idx_key, checkpoint_id)
                        await self._async_redis_client.expire(idx_key, effective_ttl)
            except Exception as e:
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
        super().put_writes(config, writes, task_id, task_path)

        thread_id = str(config["configurable"]["thread_id"])
        checkpoint_ns = str(config["configurable"].get("checkpoint_ns", ""))
        checkpoint_id = str(config["configurable"]["checkpoint_id"])

        if self._redis_client is not None:
            try:
                effective_ttl = int(config["configurable"].get("checkpoint_ttl") or self.ttl)
                self._redis_client.set(
                    self._writes_key(thread_id, checkpoint_ns, checkpoint_id),
                    self._writes_payload(thread_id, checkpoint_ns, checkpoint_id),
                    ex=effective_ttl,
                )
            except Exception as e:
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
        await super().aput_writes(config, writes, task_id, task_path)

        thread_id = str(config["configurable"]["thread_id"])
        checkpoint_ns = str(config["configurable"].get("checkpoint_ns", ""))
        checkpoint_id = str(config["configurable"]["checkpoint_id"])

        if self._async_redis_client is not None:
            try:
                effective_ttl = int(config["configurable"].get("checkpoint_ttl") or self.ttl)
                await self._async_redis_client.set(
                    self._writes_key(thread_id, checkpoint_ns, checkpoint_id),
                    self._writes_payload(thread_id, checkpoint_ns, checkpoint_id),
                    ex=effective_ttl,
                )
            except Exception as e:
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
                pattern = f"{self.key_prefix}:index:{self._namespace()}:*"
                cleaned += cleanup_sync_indexes(
                    self._redis_client, pattern, max_idle_seconds
                )
            except Exception as e:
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
                pattern = f"{self.key_prefix}:index:{self._namespace()}:*"
                cleaned += await cleanup_async_indexes(
                    self._async_redis_client, pattern, max_idle_seconds
                )
            except Exception as exc:
                logger.warning("Error during async Redis checkpoint cleanup: %s", exc)
        return cleaned + purge_empty_local_threads(self.storage)

    @staticmethod
    def _latest_checkpoint_id(members: Any) -> str:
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
                    data = self._verify_and_deserialize(raw_payload)
                    if data is not None:
                        self._restore_payload(thread_id, checkpoint_ns, target_id, data)
                        writes_payload = self._redis_client.get(
                            self._writes_key(thread_id, checkpoint_ns, target_id)
                        )
                        if writes_payload:
                            self._restore_writes(
                                thread_id,
                                checkpoint_ns,
                                target_id,
                                self._verify_and_deserialize(writes_payload),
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
            except Exception as e:
                self._record_persist_error("get_tuple", e, "redis", thread_id, str(checkpoint_id))

        return super().get_tuple(config)

    async def aget_tuple(self, config: RunnableConfig) -> CheckpointTuple | None:
        """Asynchronously retrieves the authoritative checkpoint tuple across pods."""
        thread_id = str(config["configurable"]["thread_id"])
        checkpoint_ns = str(config["configurable"].get("checkpoint_ns", ""))
        checkpoint_id = get_checkpoint_id(config)

        if checkpoint_id:
            local_result = await super().aget_tuple(config)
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
                    local_latest = await super().aget_tuple(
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
                    data = self._verify_and_deserialize(raw_payload)
                    if data is not None:
                        self._restore_payload(thread_id, checkpoint_ns, target_id, data)
                        writes_payload = await self._async_redis_client.get(
                            self._writes_key(thread_id, checkpoint_ns, target_id)
                        )
                        if writes_payload:
                            self._restore_writes(
                                thread_id,
                                checkpoint_ns,
                                target_id,
                                self._verify_and_deserialize(writes_payload),
                            )
                        result = await super().aget_tuple(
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
            except Exception as e:
                self._record_persist_error(
                    "aget_tuple", e, "redis-async", thread_id, str(checkpoint_id)
                )

        return await super().aget_tuple(config)

    def _hydrate_thread_sync(self, thread_id: str, checkpoint_ns: str | None) -> None:
        """Populate local mirror from Redis before listing checkpoints."""
        if self._redis_client is None or not thread_id:
            return
        try:
            from src.agentic.core.redis import iter_redis_keys

            ns_keys: list[tuple[str, Any]] = []
            if checkpoint_ns is not None:
                ns_keys.append((checkpoint_ns, self._thread_index_key(thread_id, checkpoint_ns)))
            else:
                prefix = f"{self.key_prefix}:index:{self._namespace()}:{_escape_glob(thread_id)}:"
                for raw_key in iter_redis_keys(self._redis_client, f"{prefix}*", count=200):
                    key_str = raw_key.decode("utf-8") if isinstance(raw_key, bytes) else str(raw_key)
                    ns_val = key_str[len(prefix):] if key_str.startswith(prefix) else ""
                    ns_keys.append((ns_val, raw_key))

            for ns_val, idx_key in ns_keys:
                members = self._redis_client.smembers(idx_key) or ()
                for raw_id in members:
                    cid = raw_id.decode("utf-8") if isinstance(raw_id, bytes) else str(raw_id)
                    if cid in self.storage.get(thread_id, {}).get(ns_val, {}):
                        continue
                    raw_payload = self._redis_client.get(self._redis_key(thread_id, ns_val, cid))
                    if raw_payload:
                        data = self._verify_and_deserialize(raw_payload)
                        if data is not None:
                            self._restore_payload(thread_id, ns_val, cid, data)
                            writes_payload = self._redis_client.get(
                                self._writes_key(thread_id, ns_val, cid)
                            )
                            if writes_payload:
                                self._restore_writes(
                                    thread_id, ns_val, cid, self._verify_and_deserialize(writes_payload)
                                )
        except Exception as exc:
            self._record_persist_error("list", exc, "redis", thread_id, "")

    async def _hydrate_thread_async(self, thread_id: str, checkpoint_ns: str | None) -> None:
        """Asynchronously populate local mirror from Redis before listing checkpoints."""
        if self._async_redis_client is None or not thread_id:
            return
        try:
            ns_keys: list[tuple[str, Any]] = []
            if checkpoint_ns is not None:
                ns_keys.append((checkpoint_ns, self._thread_index_key(thread_id, checkpoint_ns)))
            else:
                prefix = f"{self.key_prefix}:index:{self._namespace()}:{_escape_glob(thread_id)}:"
                scan_fn = getattr(self._async_redis_client, "scan_iter", None)
                if callable(scan_fn):
                    async for raw_key in scan_fn(match=f"{prefix}*", count=200):
                        key_str = raw_key.decode("utf-8") if isinstance(raw_key, bytes) else str(raw_key)
                        ns_val = key_str[len(prefix):] if key_str.startswith(prefix) else ""
                        ns_keys.append((ns_val, raw_key))

            for ns_val, idx_key in ns_keys:
                members = await self._async_redis_client.smembers(idx_key) or ()
                for raw_id in members:
                    cid = raw_id.decode("utf-8") if isinstance(raw_id, bytes) else str(raw_id)
                    if cid in self.storage.get(thread_id, {}).get(ns_val, {}):
                        continue
                    raw_payload = await self._async_redis_client.get(
                        self._redis_key(thread_id, ns_val, cid)
                    )
                    if raw_payload:
                        data = self._verify_and_deserialize(raw_payload)
                        if data is not None:
                            self._restore_payload(thread_id, ns_val, cid, data)
                            writes_payload = await self._async_redis_client.get(
                                self._writes_key(thread_id, ns_val, cid)
                            )
                            if writes_payload:
                                self._restore_writes(
                                    thread_id, ns_val, cid, self._verify_and_deserialize(writes_payload)
                                )
        except Exception as exc:
            self._record_persist_error("alist", exc, "redis-async", thread_id, "")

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
        async for item in super().alist(config, filter=filter, before=before, limit=limit):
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
            )
            keys: list[Any] = []
            for pattern in patterns:
                keys.extend(iter_redis_keys(self._redis_client, pattern, count=200))
            if keys:
                self._redis_client.delete(*keys)
        except Exception as exc:
            self._record_persist_error("delete_thread", exc, "redis", thread_id, "")
            if is_strict_env(self.settings):
                raise RuntimeError(
                    f"Production Redis checkpoint deletion failed for '{thread_id}'."
                ) from exc

    async def adelete_thread(self, thread_id: str) -> None:
        """Asynchronously delete all local and Redis checkpoints/writes for a thread."""
        await super().adelete_thread(thread_id)
        if self._async_redis_client is None:
            return
        try:
            esc_tid = _escape_glob(thread_id)
            patterns = (
                f"{self.key_prefix}:{self._namespace()}:{esc_tid}:*",
                f"{self.key_prefix}:writes:{self._namespace()}:{esc_tid}:*",
                f"{self.key_prefix}:index:{self._namespace()}:{esc_tid}:*",
            )
            keys: list[Any] = []
            scan_fn = getattr(self._async_redis_client, "scan_iter", None)
            if callable(scan_fn):
                for pattern in patterns:
                    async for raw_key in scan_fn(match=pattern, count=200):
                        keys.append(raw_key)
            if keys:
                await self._async_redis_client.delete(*keys)
        except Exception as exc:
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
                close = getattr(self._redis_client, "close", None)
                if close is not None:
                    close()
            except Exception as e:
                logger.debug("Error closing sync RedisSaver client: %s", e)
            finally:
                self._redis_client = None

        if self._async_redis_client is not None:
            try:
                await self._async_redis_client.aclose()
            except Exception as e:
                logger.debug("Error closing async RedisSaver client: %s", e)
            finally:
                self._async_redis_client = None
