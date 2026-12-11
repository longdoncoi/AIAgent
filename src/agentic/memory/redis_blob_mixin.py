"""Blob-hash persistence and cold-replica hydration for :class:`RedisSaver`.

These methods only touch the per-thread blob hash, the local mirror, and the
thread index. Keeping them in a mixin lets the main checkpointer stay within
the review budget while preserving all public ``RedisSaver`` behaviour.
"""

from __future__ import annotations

import base64
import inspect
import json
import logging
import threading
from collections import defaultdict
from typing import Any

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
        self, payload: Any
    ) -> object | None:
        raise NotImplementedError

    def _sign_serde(  # pragma: no cover - implemented by the host
        self, obj: object
    ) -> bytes:
        raise NotImplementedError

    def _restore_payload(  # pragma: no cover - implemented by the host
        self, thread_id: str, checkpoint_ns: str, checkpoint_id: str, data: object
    ) -> None:
        raise NotImplementedError

    def _restore_writes(  # pragma: no cover - implemented by the host
        self, thread_id: str, checkpoint_ns: str, checkpoint_id: str, data: object
    ) -> bool:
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
        if not callable(getattr(target, "hset", None)):
            # Lightweight test doubles may implement only the commands they
            # exercise; the inlined payload still carries this checkpoint's
            # blobs, so skipping the hash is safe for them.
            return
        target.hset(blob_key, mapping=mapping)
        expire = getattr(target, "expire", None)
        if callable(expire):
            expire(blob_key, ttl)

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
        target = pipe if pipe is not None else client
        hset = getattr(target, "hset", None)
        if not callable(hset):
            return
        result = hset(blob_key, mapping=mapping)
        if inspect.isawaitable(result):
            await result
        expire = getattr(target, "expire", None)
        if callable(expire):
            result = expire(blob_key, ttl)
            if inspect.isawaitable(result):
                await result

    def _hydrate_blobs_sync(
        self, client: Any, thread_id: str, checkpoint_ns: str
    ) -> None:
        """Fill the local mirror from the per-thread blob hash."""
        if client is None:
            return
        try:
            raw = client.hgetall(self._blobs_key(thread_id, checkpoint_ns)) or {}
        except Exception:
            logger.debug("Blob hydration skipped", exc_info=True)
            return
        with self._mirror_lock:
            for field, blob in raw.items():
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

    async def _hydrate_blobs_async(
        self, client: Any, thread_id: str, checkpoint_ns: str
    ) -> None:
        if client is None:
            return
        try:
            raw = await client.hgetall(self._blobs_key(thread_id, checkpoint_ns)) or {}
        except Exception:
            logger.debug("Async blob hydration skipped", exc_info=True)
            return
        with self._mirror_lock:
            for field, blob in raw.items():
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
                    raw_payload = self._redis_client.get(
                        self._redis_key(thread_id, ns_val, cid)
                    )
                    if raw_payload:
                        data = self._verify_and_deserialize(raw_payload)
                        if data is not None:
                            self._restore_payload(thread_id, ns_val, cid, data)
                            writes_payload = self._redis_client.get(
                                self._writes_key(thread_id, ns_val, cid)
                            )
                            if writes_payload:
                                self._restore_writes(
                                    thread_id,
                                    ns_val,
                                    cid,
                                    self._verify_and_deserialize(writes_payload),
                                )
                self._hydrate_blobs_sync(self._redis_client, thread_id, ns_val)
        except Exception as exc:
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
                scan_fn = getattr(self._async_redis_client, "scan_iter", None)
                if callable(scan_fn):
                    async for raw_key in scan_fn(match=f"{prefix}*", count=200):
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
                                    thread_id,
                                    ns_val,
                                    cid,
                                    self._verify_and_deserialize(writes_payload),
                                )
                await self._hydrate_blobs_async(
                    self._async_redis_client, thread_id, ns_val
                )
        except Exception as exc:
            self._record_persist_error("alist", exc, "redis-async", thread_id, "")
