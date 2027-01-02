"""Clean RedisCheckpointer (study/alternative backend) with JsonPlus + optional HMAC-verified pickle."""

from __future__ import annotations

import base64
import json
import pickle
from collections.abc import AsyncIterator, Iterator, Sequence
from typing import Any, Literal

from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.base import (
    WRITES_IDX_MAP,
    BaseCheckpointSaver,
    ChannelVersions,
    Checkpoint,
    CheckpointMetadata,
    CheckpointTuple,
    get_checkpoint_id,
)
from redis.asyncio import Redis

from src.agentic.infrastructure.crypto import derive_subkey, hmac_sha256_hex, verify_hmac_hex
from src.agentic.infrastructure.persistence.checkpointer_pg import build_safe_serde


class RedisCheckpointer(BaseCheckpointSaver[str]):
    """Distributed LangGraph checkpointer backed by state Redis (noeviction).

    Supports two selectable serializers for study & production comparison:
    - ``jsonplus`` (default, production-safe): ``JsonPlusSerializer`` + HKDF HMAC-SHA256.
    - ``pickle_hmac`` (dev/study ONLY, blocked when ``strict=True``): ``pickle``
      always verified via constant-time HMAC-SHA256 *before* ``pickle.loads``.
    """

    def __init__(
        self,
        redis: Redis,
        *,
        hmac_secret: str,
        previous_secrets: Sequence[str] = (),
        ttl_seconds: int = 7 * 86400,
        prefix: str = "agentic:ckpt",
        serializer: Literal["jsonplus", "pickle_hmac"] = "jsonplus",
        strict: bool = False,
    ) -> None:
        if strict and serializer == "pickle_hmac":
            raise ValueError("pickle_hmac serializer is forbidden in strict staging/production environments.")
        super().__init__(serde=build_safe_serde())
        self._redis = redis
        self._ttl = max(60, ttl_seconds)
        self._prefix = prefix
        self._serializer = serializer
        self._strict = strict
        all_secrets = [hmac_secret, *previous_secrets]
        self._keys = [derive_subkey(s, "agentic.checkpoint.hmac.v2") for s in all_secrets if s]
        self._active_key = self._keys[0]

    def _encode_signed(self, obj: Any) -> str:
        if self._serializer == "pickle_hmac":
            kind = "pickle"
            raw = pickle.dumps(obj, protocol=pickle.HIGHEST_PROTOCOL)
        else:
            kind, raw = self.serde.dumps_typed(obj)
        body = json.dumps({"t": kind, "b": base64.b64encode(raw).decode("ascii")}, separators=(",", ":"))
        sig = hmac_sha256_hex(self._active_key, body)
        return json.dumps({"s": sig, "p": body}, separators=(",", ":"))

    def _decode_signed(self, envelope_raw: str | bytes) -> Any:
        text = envelope_raw.decode("utf-8") if isinstance(envelope_raw, bytes) else envelope_raw
        env = json.loads(text)
        sig = str(env["s"])
        body = str(env["p"])
        if not any(verify_hmac_hex(key, body, sig) for key in self._keys):
            raise ValueError("Checkpoint HMAC verification failed (tampered or wrong key).")
        inner = json.loads(body)
        kind = str(inner["t"])
        raw = base64.b64decode(str(inner["b"]))
        if kind == "pickle":
            if self._strict or self._serializer != "pickle_hmac":
                raise ValueError("Refusing pickle-encoded checkpoint payload outside study pickle_hmac mode.")
            return pickle.loads(raw)
        return self.serde.loads_typed((kind, raw))

    def _cp_key(self, thread_id: str, ns: str, cid: str) -> str:
        return f"{self._prefix}:cp:{thread_id}:{ns}:{cid}"

    def _idx_key(self, thread_id: str, ns: str) -> str:
        return f"{self._prefix}:idx:{thread_id}:{ns}"

    def _writes_key(self, thread_id: str, ns: str, cid: str) -> str:
        return f"{self._prefix}:wr:{thread_id}:{ns}:{cid}"

    def _parse_tuple(
        self,
        thread_id: str,
        ns: str,
        cid: str,
        raw_cp: str | bytes,
        raw_writes: dict[Any, Any],
    ) -> CheckpointTuple:
        data = json.loads(raw_cp.decode("utf-8") if isinstance(raw_cp, bytes) else raw_cp)
        checkpoint: Checkpoint = self._decode_signed(data["checkpoint"])
        metadata: CheckpointMetadata = self._decode_signed(data["metadata"])
        parent_id: str | None = data.get("parent_id")
        pending_writes: list[tuple[str, str, Any]] = []
        for field_key, raw_val in raw_writes.items():
            fk = field_key.decode("utf-8") if isinstance(field_key, bytes) else str(field_key)
            task_id, channel, _idx = fk.split(":", 2)
            pending_writes.append((task_id, channel, self._decode_signed(raw_val)))
        return CheckpointTuple(
            config={"configurable": {"thread_id": thread_id, "checkpoint_ns": ns, "checkpoint_id": cid}},
            checkpoint=checkpoint,
            metadata=metadata,
            parent_config=(
                {"configurable": {"thread_id": thread_id, "checkpoint_ns": ns, "checkpoint_id": parent_id}}
                if parent_id
                else None
            ),
            pending_writes=pending_writes,
        )

    async def aget_tuple(self, config: RunnableConfig) -> CheckpointTuple | None:
        cfg = config["configurable"]
        thread_id = str(cfg["thread_id"])
        ns = str(cfg.get("checkpoint_ns", ""))
        cid = get_checkpoint_id(config)
        if not cid:
            latest = await self._redis.zrevrange(self._idx_key(thread_id, ns), 0, 0)
            if not latest:
                return None
            cid = latest[0].decode("utf-8") if isinstance(latest[0], bytes) else str(latest[0])
        raw_cp = await self._redis.get(self._cp_key(thread_id, ns, cid))
        if raw_cp is None:
            return None
        raw_writes = await self._redis.hgetall(self._writes_key(thread_id, ns, cid))
        return self._parse_tuple(thread_id, ns, cid, raw_cp, raw_writes)

    async def alist(
        self,
        config: RunnableConfig | None,
        *,
        filter: dict[str, Any] | None = None,
        before: RunnableConfig | None = None,
        limit: int | None = None,
    ) -> AsyncIterator[CheckpointTuple]:
        if config is None:
            return
        cfg = config["configurable"]
        thread_id = str(cfg["thread_id"])
        ns = str(cfg.get("checkpoint_ns", ""))
        before_id = get_checkpoint_id(before) if before else None
        ids = await self._redis.zrevrange(self._idx_key(thread_id, ns), 0, (limit or 50) - 1)
        for raw_cid in ids:
            cid = raw_cid.decode("utf-8") if isinstance(raw_cid, bytes) else str(raw_cid)
            if before_id and cid >= before_id:
                continue
            item = await self.aget_tuple(
                {"configurable": {"thread_id": thread_id, "checkpoint_ns": ns, "checkpoint_id": cid}}
            )
            if item is None:
                continue
            if filter and not all(item.metadata.get(k) == v for k, v in filter.items()):
                continue
            yield item

    async def aput(
        self,
        config: RunnableConfig,
        checkpoint: Checkpoint,
        metadata: CheckpointMetadata,
        new_versions: ChannelVersions,
    ) -> RunnableConfig:
        cfg = config["configurable"]
        thread_id = str(cfg["thread_id"])
        ns = str(cfg.get("checkpoint_ns", ""))
        cid = str(checkpoint["id"])
        parent_id = cfg.get("checkpoint_id")
        envelope = json.dumps(
            {
                "checkpoint": self._encode_signed(checkpoint),
                "metadata": self._encode_signed(metadata),
                "parent_id": str(parent_id) if parent_id else None,
            },
            separators=(",", ":"),
        )
        cp_key = self._cp_key(thread_id, ns, cid)
        idx_key = self._idx_key(thread_id, ns)
        seq_key = f"{self._prefix}:seq:{thread_id}:{ns}"
        seq = await self._redis.incr(seq_key)
        async with self._redis.pipeline(transaction=True) as pipe:
            pipe.set(cp_key, envelope, ex=self._ttl)
            pipe.zadd(idx_key, {cid: float(seq)})
            pipe.expire(idx_key, self._ttl)
            pipe.expire(seq_key, self._ttl)
            await pipe.execute()
        return {"configurable": {"thread_id": thread_id, "checkpoint_ns": ns, "checkpoint_id": cid}}

    async def aput_writes(
        self,
        config: RunnableConfig,
        writes: Sequence[tuple[str, Any]],
        task_id: str,
        task_path: str = "",
    ) -> None:
        cfg = config["configurable"]
        thread_id = str(cfg["thread_id"])
        ns = str(cfg.get("checkpoint_ns", ""))
        cid = str(cfg["checkpoint_id"])
        wkey = self._writes_key(thread_id, ns, cid)
        mapping: dict[str, str] = {}
        for idx, (channel, value) in enumerate(writes):
            resolved_idx = WRITES_IDX_MAP.get(channel, idx)
            mapping[f"{task_id}:{channel}:{resolved_idx}"] = self._encode_signed(value)
        if mapping:
            await self._redis.hset(wkey, mapping=dict(mapping.items()))
            await self._redis.expire(wkey, self._ttl)

    async def adelete_thread(self, thread_id: str) -> None:
        """Delete only keys belonging to the exact thread_id (prevents t1 deleting t10)."""
        patterns = (
            f"{self._prefix}:cp:{thread_id}:*",
            f"{self._prefix}:idx:{thread_id}:*",
            f"{self._prefix}:wr:{thread_id}:*",
            f"{self._prefix}:seq:{thread_id}:*",
        )
        keys: list[Any] = []
        for pattern in patterns:
            keys.extend([k async for k in self._redis.scan_iter(match=pattern, count=200)])
        if keys:
            await self._redis.delete(*keys)

    def get_tuple(self, config: RunnableConfig) -> CheckpointTuple | None:
        raise NotImplementedError("Use async LangGraph execution (ainvoke/astream_events).")

    def list(
        self,
        config: RunnableConfig | None,
        *,
        filter: dict[str, Any] | None = None,
        before: RunnableConfig | None = None,
        limit: int | None = None,
    ) -> Iterator[CheckpointTuple]:
        raise NotImplementedError("Use async LangGraph execution (ainvoke/astream_events).")

    def put(
        self,
        config: RunnableConfig,
        checkpoint: Checkpoint,
        metadata: CheckpointMetadata,
        new_versions: ChannelVersions,
    ) -> RunnableConfig:
        raise NotImplementedError("Use async LangGraph execution (ainvoke/astream_events).")

    def put_writes(
        self,
        config: RunnableConfig,
        writes: Sequence[tuple[str, Any]],
        task_id: str,
        task_path: str = "",
    ) -> None:
        raise NotImplementedError("Use async LangGraph execution (ainvoke/astream_events).")
