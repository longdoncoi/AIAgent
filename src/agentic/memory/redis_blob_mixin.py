"""Blob-hash persistence and cold-replica hydration for :class:`RedisSaver`.

These methods only touch the per-thread blob hash, the local mirror, and the
thread index. Keeping them in a mixin lets the main checkpointer stay within
the review budget while preserving all public ``RedisSaver`` behaviour.
"""

from __future__ import annotations

import base64
import json
import logging
import threading
from collections import defaultdict
from collections.abc import Iterable, Mapping
from typing import Any

from redis.exceptions import RedisError

from src.agentic.memory.redis_keys import escape_glob

logger = logging.getLogger(__name__)


class RedisBlobMixin:
    """Per-thread blob hash helpers mixed into ``RedisSaver``."""

    key_prefix: str
    tenant_scope: str
    blobs: dict[tuple[str, str, str, str | int | float], tuple[str, bytes]]
    storage: defaultdict[
        str, dict[str, dict[str, tuple[tuple[str, bytes], tuple[str, bytes], str | None]]]
    ]
    _mirror_lock: threading.RLock
    _redis_client: Any
    _async_redis_client: Any
    serde: Any

    def _namespace(self) -> str:  # pragma: no cover - implemented by the host
        raise NotImplementedError

    def _redis_key(  # pragma: no cover - implemented by the host
        self, thread_id: str, checkpoint_ns: str, checkpoint_id: str
    ) -> str:
        raise NotImplementedError

    def _writes_key(  # pragma: no cover - implemented by the host
        self, thread_id: str, checkpoint_ns: str, checkpoint_id: str
    ) -> str:
        raise NotImplementedError

    def _verify_and_deserialize(  # pragma: no cover - implemented by the host
        self, payload: object, *, binding: str | bytes = ""
    ) -> object | None:
        raise NotImplementedError

    def _sign_serde(  # pragma: no cover - implemented by the host
        self, obj: object, *, binding: str | bytes = ""
    ) -> bytes:
        raise NotImplementedError

    def _record_persist_error(  # pragma: no cover - implemented by the host
        self,
        operation: str,
        exc: BaseException,
        backend: str,
        thread_id: str,
        checkpoint_id: str,
    ) -> None:
        raise NotImplementedError

    def _thread_index_key(self, thread_id: str, checkpoint_ns: str) -> str:
        return f"{self.key_prefix}:index:{self._namespace()}:{thread_id}:{checkpoint_ns}"

    def _blobs_key(self, thread_id: str, checkpoint_ns: str) -> str:
        return f"{self.key_prefix}:blobs:{self._namespace()}:{thread_id}:{checkpoint_ns}"

    @staticmethod
    def _blob_field(channel: str, version: str | int | float) -> str:
        return json.dumps([channel, version], separators=(",", ":"))

    def _encode_blob_value(self, blob: tuple[str, bytes]) -> bytes:
        """Wrap one channel blob in the checkpoint HMAC envelope.

        Redis hash values must be scalar strings/bytes; the previous code wrote
        a ``(serde_type, payload)`` tuple, which redis-py rejects with a
        ``DataError``. Signing each blob also lets hydration reject a value
        injected by anyone with raw Redis access.
        """
        serde_type, raw = blob
        encoded = base64.b64encode(raw).decode("ascii")
        return self._sign_serde({"__blob__": [str(serde_type), encoded]})

    def _decode_blob_value(self, value: object) -> tuple[str, bytes] | None:
        decoded = self._verify_and_deserialize(value)
        if not isinstance(decoded, dict):
            return None
        blob = decoded.get("__blob__")
        if not isinstance(blob, (list, tuple)) or len(blob) != 2:
            return None
        try:
            return str(blob[0]), base64.b64decode(str(blob[1]), validate=True)
        except (ValueError, TypeError):
            logger.error("Rejected malformed or unverifiable checkpoint blob.")
            return None

    def _persist_blobs_sync(
        self,
        client: Any,
        pipe: Any,
        blob_key: str,
        blobs: dict[tuple[str, str | int | float], tuple[str, bytes]],
        ttl: int,
    ) -> None:
        """Write changed blobs once per thread, outside the checkpoint payload."""
        mapping = {
            self._blob_field(channel, version): self._encode_blob_value(blob)
            for (channel, version), blob in blobs.items()
        }
        if not mapping:
            return
        target = pipe if pipe is not None else client
        target.hset(blob_key, mapping=mapping)
        target.expire(blob_key, ttl)

    async def _persist_blobs_async(
        self,
        client: Any,
        pipe: Any,
        blob_key: str,
        blobs: dict[tuple[str, str | int | float], tuple[str, bytes]],
        ttl: int,
    ) -> None:
        mapping = {
            self._blob_field(channel, version): self._encode_blob_value(blob)
            for (channel, version), blob in blobs.items()
        }
        if not mapping:
            return
        if pipe is not None:
            # redis-py async pipelines queue commands synchronously and only
            # ``execute()`` is awaitable.
            pipe.hset(blob_key, mapping=mapping)
            pipe.expire(blob_key, ttl)
        else:
            await client.hset(blob_key, mapping=mapping)
            await client.expire(blob_key, ttl)

    def _decode_and_store_blobs(
        self,
        thread_id: str,
        checkpoint_ns: str,
        items: Iterable[tuple[str | bytes, str | bytes | None]],
    ) -> None:
        with self._mirror_lock:
            for field, blob in items:
                if blob is None:
                    continue
                try:
                    channel, version = json.loads(
                        field.decode("utf-8") if isinstance(field, bytes) else field
                    )
                except (TypeError, ValueError):
                    continue
                decoded_blob = self._decode_blob_value(blob)
                if decoded_blob is None:
                    continue
                self.blobs[(thread_id, checkpoint_ns, str(channel), version)] = decoded_blob

    def _missing_blob_fields(
        self,
        thread_id: str,
        checkpoint_ns: str,
        channel_versions: Mapping[str, str | int | float],
    ) -> list[str]:
        with self._mirror_lock:
            return [
                self._blob_field(channel, version)
                for channel, version in channel_versions.items()
                if (thread_id, checkpoint_ns, str(channel), version) not in self.blobs
            ]

    def _hydrate_blobs_sync(
        self,
        client: Any,
        thread_id: str,
        checkpoint_ns: str,
        *,
        channel_versions: Mapping[str, str | int | float] | None = None,
    ) -> None:
        """Fill the local mirror from the per-thread blob hash via targeted HMGET."""
        if client is None:
            return
        blob_key = self._blobs_key(thread_id, checkpoint_ns)
        try:
            if channel_versions is not None:
                fields = self._missing_blob_fields(thread_id, checkpoint_ns, channel_versions)
                if not fields:
                    return
                values = client.hmget(blob_key, fields) or []
                self._decode_and_store_blobs(
                    thread_id, checkpoint_ns, zip(fields, values, strict=False)
                )
                return
            raw = client.hgetall(blob_key) or {}
        except (OSError, RuntimeError, ValueError, TypeError):
            logger.debug("Blob hydration skipped", exc_info=True)
            return
        self._decode_and_store_blobs(thread_id, checkpoint_ns, raw.items())

    async def _hydrate_blobs_async(
        self,
        client: Any,
        thread_id: str,
        checkpoint_ns: str,
        *,
        channel_versions: Mapping[str, str | int | float] | None = None,
    ) -> None:
        if client is None:
            return
        blob_key = self._blobs_key(thread_id, checkpoint_ns)
        try:
            if channel_versions is not None:
                fields = self._missing_blob_fields(thread_id, checkpoint_ns, channel_versions)
                if not fields:
                    return
                values = await client.hmget(blob_key, fields) or []
                self._decode_and_store_blobs(
                    thread_id, checkpoint_ns, zip(fields, values, strict=False)
                )
                return
            raw = await client.hgetall(blob_key) or {}
        except (OSError, RuntimeError, ValueError, TypeError):
            logger.debug("Async blob hydration skipped", exc_info=True)
            return
        self._decode_and_store_blobs(thread_id, checkpoint_ns, raw.items())

    def _stale_blob_fields(
        self,
        raw_fields: Iterable[str | bytes],
        active_versions: Mapping[str, str | int | float] | set[tuple[str, str | int | float]],
    ) -> list[str | bytes]:
        threshold = max(64, len(active_versions) * 4)
        field_list = list(raw_fields)
        if len(field_list) <= threshold:
            return []
        active_set = (
            active_versions
            if isinstance(active_versions, set)
            else {(str(ch), ver) for ch, ver in active_versions.items()}
        )
        stale: list[str | bytes] = []
        for field in field_list:
            try:
                ch, ver = json.loads(
                    field.decode("utf-8") if isinstance(field, bytes) else field
                )
            except (TypeError, ValueError):
                continue
            if (str(ch), ver) not in active_set:
                stale.append(field)
        return stale

    def _prune_blobs_sync(
        self,
        client: Any,
        blob_key: str,
        active_versions: Mapping[str, str | int | float] | set[tuple[str, str | int | float]],
    ) -> None:
        if client is None:
            return
        try:
            stale = self._stale_blob_fields(
                client.hkeys(blob_key) or [], active_versions
            )
            if stale:
                client.hdel(blob_key, *stale)
        except (RedisError, OSError, RuntimeError, ValueError, TypeError):
            logger.debug("Sync blob pruning skipped", exc_info=True)

    async def _prune_blobs_async(
        self,
        client: Any,
        blob_key: str,
        active_versions: Mapping[str, str | int | float] | set[tuple[str, str | int | float]],
    ) -> None:
        if client is None:
            return
        try:
            raw_fields = await client.hkeys(blob_key) or []
            stale = self._stale_blob_fields(raw_fields, active_versions)
            if stale:
                await client.hdel(blob_key, *stale)
        except (RedisError, OSError, RuntimeError, ValueError, TypeError):
            logger.debug("Async blob pruning skipped", exc_info=True)

    def _hydrate_thread_sync(self, thread_id: str, checkpoint_ns: str | None) -> None:
        """Populate local mirror from Redis before listing checkpoints."""
        if self._redis_client is None or not thread_id:
            return
        try:
            from src.agentic.core.redis import iter_redis_keys

            ns_keys: list[tuple[str, Any]] = []
            if checkpoint_ns is not None:
                ns_keys.append(
                    (checkpoint_ns, self._thread_index_key(thread_id, checkpoint_ns))
                )
            else:
                prefix = (
                    f"{self.key_prefix}:index:{self._namespace()}:"
                    f"{escape_glob(thread_id)}:"
                )
                for raw_key in iter_redis_keys(
                    self._redis_client, f"{prefix}*", count=200
                ):
                    key_str = (
                        raw_key.decode("utf-8")
                        if isinstance(raw_key, bytes)
                        else str(raw_key)
                    )
                    ns_val = (
                        key_str[len(prefix):] if key_str.startswith(prefix) else ""
                    )
                    ns_keys.append((ns_val, raw_key))

            for ns_val, idx_key in ns_keys:
                members = self._redis_client.smembers(idx_key) or ()
                for raw_id in members:
                    cid = (
                        raw_id.decode("utf-8")
                        if isinstance(raw_id, bytes)
                        else str(raw_id)
                    )
                    if cid in self.storage.get(thread_id, {}).get(ns_val, {}):
                        continue
                    r_key = self._redis_key(thread_id, ns_val, cid)
                    raw_payload = self._redis_client.get(r_key)
                    if raw_payload:
                        data = self._verify_and_deserialize(raw_payload, binding=r_key)
                        if data is not None:
                            self._restore_payload(thread_id, ns_val, cid, data)
                            w_key = self._writes_key(thread_id, ns_val, cid)
                            writes_payload = self._redis_client.get(w_key)
                            if writes_payload:
                                self._restore_writes(
                                    thread_id,
                                    ns_val,
                                    cid,
                                    self._verify_and_deserialize(writes_payload, binding=w_key),
                                )
                self._hydrate_blobs_sync(self._redis_client, thread_id, ns_val)
        except (RedisError, OSError, RuntimeError, ValueError, TypeError) as exc:
            self._record_persist_error("list", exc, "redis", thread_id, "")

    async def _hydrate_thread_async(
        self, thread_id: str, checkpoint_ns: str | None
    ) -> None:
        """Asynchronously populate local mirror from Redis before listing checkpoints."""
        if self._async_redis_client is None or not thread_id:
            return
        try:
            ns_keys: list[tuple[str, Any]] = []
            if checkpoint_ns is not None:
                ns_keys.append(
                    (checkpoint_ns, self._thread_index_key(thread_id, checkpoint_ns))
                )
            else:
                prefix = (
                    f"{self.key_prefix}:index:{self._namespace()}:"
                    f"{escape_glob(thread_id)}:"
                )
                async for raw_key in self._async_redis_client.scan_iter(
                    match=f"{prefix}*", count=200
                ):
                    key_str = (
                        raw_key.decode("utf-8")
                        if isinstance(raw_key, bytes)
                        else str(raw_key)
                    )
                    ns_val = (
                        key_str[len(prefix):] if key_str.startswith(prefix) else ""
                    )
                    ns_keys.append((ns_val, raw_key))

            for ns_val, idx_key in ns_keys:
                members = await self._async_redis_client.smembers(idx_key) or ()
                for raw_id in members:
                    cid = (
                        raw_id.decode("utf-8")
                        if isinstance(raw_id, bytes)
                        else str(raw_id)
                    )
                    if cid in self.storage.get(thread_id, {}).get(ns_val, {}):
                        continue
                    r_key = self._redis_key(thread_id, ns_val, cid)
                    raw_payload = await self._async_redis_client.get(r_key)
                    if raw_payload:
                        data = self._verify_and_deserialize(raw_payload, binding=r_key)
                        if data is not None:
                            self._restore_payload(thread_id, ns_val, cid, data)
                            w_key = self._writes_key(thread_id, ns_val, cid)
                            writes_payload = await self._async_redis_client.get(w_key)
                            if writes_payload:
                                self._restore_writes(
                                    thread_id,
                                    ns_val,
                                    cid,
                                    self._verify_and_deserialize(writes_payload, binding=w_key),
                                )
                await self._hydrate_blobs_async(
                    self._async_redis_client, thread_id, ns_val
                )
        except (RedisError, OSError, RuntimeError, ValueError, TypeError) as exc:
            self._record_persist_error("alist", exc, "redis-async", thread_id, "")

    @staticmethod
    def _is_writes_payload(data: object) -> bool:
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

    def _extract_channel_versions(
        self, data: object
    ) -> dict[str, str | int | float] | None:
        if not isinstance(data, dict):
            return None
        storage_entry = data.get("storage_entry")
        if not isinstance(storage_entry, tuple) or not storage_entry:
            return None
        try:
            ckpt = self.serde.loads_typed(storage_entry[0])
        except (TypeError, ValueError, KeyError, RuntimeError):
            return None
        if isinstance(ckpt, dict):
            versions = ckpt.get("channel_versions")
            if isinstance(versions, dict):
                return versions
        return None

    def _restore_payload(
        self, thread_id: str, checkpoint_ns: str, checkpoint_id: str, data: object
    ) -> None:
        """Rehydrates checkpoint, blob and pending-write local mirrors from Redis."""
        if not isinstance(data, dict):
            return
        with self._mirror_lock:
            storage_entry = data.get("storage_entry")
            if storage_entry is not None:
                self.storage[thread_id][checkpoint_ns][checkpoint_id] = storage_entry
            blobs = data.get("blobs")
            if isinstance(blobs, dict):
                for (channel, version), blob in blobs.items():
                    self.blobs[(thread_id, checkpoint_ns, channel, version)] = blob
            writes = data.get("writes")
            if isinstance(writes, dict) and self._is_writes_payload(writes):
                writes_map = self.__dict__.get("writes")
                if isinstance(writes_map, dict):
                    writes_map[(thread_id, checkpoint_ns, checkpoint_id)] = writes

    def _restore_writes(
        self, thread_id: str, checkpoint_ns: str, checkpoint_id: str, data: object
    ) -> bool:
        """Restores pending writes from the dedicated Redis writes key."""
        if not isinstance(data, dict) or not self._is_writes_payload(data):
            return False
        with self._mirror_lock:
            writes_map = self.__dict__.get("writes")
            if isinstance(writes_map, dict):
                writes_map[(thread_id, checkpoint_ns, checkpoint_id)] = data
        return True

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
        latest_versions: Mapping[str, str | int | float],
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
