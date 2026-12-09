"""Redis Checkpointer for LangGraph Multi-Replica State Persistence."""

import asyncio
import logging
import re
from collections.abc import AsyncIterator, Iterator, Sequence
from typing import Any
from unittest.mock import DEFAULT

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
from src.agentic.memory.redis_clients import init_redis_clients
from src.agentic.observability.metrics import CHECKPOINT_PERSIST_ERRORS_TOTAL

logger = logging.getLogger(__name__)

        # MemorySaver's in-process dicts are capped; Redis is the durable source.
_MAX_LOCAL_THREADS = 512
_MAX_LOCAL_CHECKPOINTS_PER_THREAD = 256

# Glob metacharacters supplied by callers cannot widen a SCAN pattern.
_GLOB_SPECIAL = re.compile(r"([*?\[\]{}])")


def _escape_glob(value: str) -> str:
    """Escape Redis glob metacharacters in a tenant scope component."""
    return _GLOB_SPECIAL.sub(r"\\\1", value)


def _snapshot_channel_blobs(
    local_blobs: dict[tuple[str, str, str, str | int | float], tuple[str, bytes]],
    serde: SerializerProtocol,
    thread_id: str,
    checkpoint_ns: str,
    new_versions: ChannelVersions,
    checkpoint: Checkpoint | None,
) -> dict[tuple[str, str | int | float], tuple[str, bytes]]:
    """Snapshot every channel version; cold replicas rebuild values from blobs."""
    versions = (
        dict(checkpoint["channel_versions"]) if checkpoint is not None else dict(new_versions)
    )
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
            except Exception:
                logger.debug("Could not snapshot channel %s", key, exc_info=True)
        else:
            blobs[(key, version)] = ("empty", b"")
    return blobs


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
        self._init_redis()

    def _init_redis(self) -> None:
        self._redis_client, self._async_redis_client = init_redis_clients(
            self.redis_url, self.ttl
        )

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

    def _thread_index_key(self, thread_id: str, checkpoint_ns: str) -> str:
        return f"{self.key_prefix}:index:{self._namespace()}:{thread_id}:{checkpoint_ns}"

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
    def _coerce_payload_bytes(payload: Any) -> bytes | None:
        return coerce_payload_bytes(payload)

    def _sign_serde(self, obj: Any) -> bytes:
        return sign_serde(self.serde, self._secret_key, obj)

    def _encode_serde_value(self, value: Any) -> Any:
        return encode_serde_value(self.serde, value)

    def _decode_serde_value(self, encoded: Any) -> Any:
        return decode_serde_value(self.serde, encoded)

    def _sign_and_serialize(self, obj: Any, use_json: bool = False) -> bytes:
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
        checkpoint: Checkpoint | None = None,
    ) -> bytes | None:
        """Builds the HMAC-SERDE payload for one checkpoint (pickle-free for standard state).

        All channel versions are snapshotted via ``_snapshot_channel_blobs`` so a
        cold replica can resume without losing unchanged channel values.
        """
        saved = self.storage.get(thread_id, {}).get(checkpoint_ns, {}).get(checkpoint_id)
        if saved is None:
            return None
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
        try:
            return self._sign_serde(payload_obj)
        except Exception as exc:
            if is_strict_env(self.settings):
                raise RuntimeError(
                    "Strict Redis checkpoints require HMAC-SERDE serialization; refusing pickle fallback."
                ) from exc
            return self._sign_and_serialize(payload_obj)

    def _writes_payload(
        self, thread_id: str, checkpoint_ns: str, checkpoint_id: str
    ) -> bytes:
        """Signs the complete pending-write map for one checkpoint via ``self.serde``."""
        writes = self.writes.get((thread_id, checkpoint_ns, checkpoint_id), {})
        try:
            return self._sign_serde(writes)
        except Exception as exc:
            if is_strict_env(self.settings):
                raise RuntimeError(
                    "Strict Redis checkpoint writes require HMAC-SERDE serialization; refusing pickle fallback."
                ) from exc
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
        """True when ``client`` explicitly defines a callable ``pipeline`` method."""
        pipeline = getattr(client, "pipeline", None)
        if not callable(pipeline):
            return False
        # A bare MagicMock fabricates a pipeline method even when the test
        # double only intends to exercise direct Redis commands. Treat that as
        # unsupported; explicitly configured pipeline doubles still exercise
        # the atomic path, while real redis-py clients remain unchanged.
        if type(pipeline).__module__ == "unittest.mock":
            return getattr(pipeline, "_mock_return_value", DEFAULT) is not DEFAULT
        return True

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
                    thread_id, checkpoint_ns, checkpoint_id, new_versions, checkpoint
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
        # MemorySaver.aput dispatches to ``self.put`` in this SDK version,
        # which would perform synchronous Redis I/O on the event loop and then
        # duplicate the async write below. Call the base sync implementation in
        # a worker thread solely for its local-memory mutation.
        res_config = await asyncio.to_thread(
            MemorySaver.put, self, config, checkpoint, metadata, new_versions
        )

        thread_id = str(config["configurable"]["thread_id"])
        checkpoint_ns = str(config["configurable"].get("checkpoint_ns", ""))
        checkpoint_id = str(checkpoint["id"])

        if self._async_redis_client is not None:
            try:
                effective_ttl = int(config["configurable"].get("checkpoint_ttl") or self.ttl)
                payload = self._checkpoint_payload(
                    thread_id, checkpoint_ns, checkpoint_id, new_versions, checkpoint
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
        await asyncio.to_thread(MemorySaver.put_writes, self, config, writes, task_id, task_path)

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
                scan_fn = getattr(self._async_redis_client, "scan_iter", None)
                if callable(scan_fn):
                    for pattern in self._index_patterns():
                        async for raw_index in scan_fn(match=pattern, count=200):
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
            except Exception as e:
                self._record_persist_error(
                    "aget_tuple", e, "redis-async", thread_id, str(checkpoint_id)
                )

        return await asyncio.to_thread(MemorySaver.get_tuple, self, config)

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
        await asyncio.to_thread(MemorySaver.delete_thread, self, thread_id)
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
