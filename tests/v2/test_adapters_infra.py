"""Hermetic unit tests for Redis, persistence, and RAG infrastructure adapters."""

from __future__ import annotations

import json
import sys
import types
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from redis.exceptions import RedisError, ResponseError

from src.agentic.domain.config import DatabaseConfig, RAGConfig, RedisConfig
from src.agentic.domain.errors import AuthorizationError, QueueFullError
from src.agentic.domain.models import MemoryEntry
from src.agentic.infrastructure.persistence.audit import (
    GENESIS_HASH,
    InMemoryAuditLog,
    PostgresAuditLog,
)
from src.agentic.infrastructure.persistence.billing import (
    InMemoryBillingLedger,
    PostgresBillingLedger,
)
from src.agentic.infrastructure.persistence.checkpointer_pg import (
    build_memory_checkpointer,
    build_postgres_checkpointer,
)
from src.agentic.infrastructure.persistence.checkpointer_redis import RedisCheckpointer
from src.agentic.infrastructure.persistence.long_term import (
    PostgresLongTermMemory,
    SQLiteLongTermMemory,
)
from src.agentic.infrastructure.persistence.outbox import (
    InMemoryOutboxRepository,
    PostgresOutboxRepository,
)
from src.agentic.infrastructure.persistence.postgres import PostgresManager
from src.agentic.infrastructure.persistence.threads import (
    InMemoryThreadRepository,
    PostgresThreadRepository,
)
from src.agentic.infrastructure.rag.cache import RAGRetrievalCache
from src.agentic.infrastructure.rag.embedding import (
    OpenAICompatEmbeddingClient,
    deterministic_dev_embedding,
)
from src.agentic.infrastructure.rag.kg_neo4j import Neo4jKnowledgeGraph
from src.agentic.infrastructure.rag.qdrant_store import QdrantHybridStore
from src.agentic.infrastructure.rag.reranker import CrossEncoderReranker
from src.agentic.infrastructure.redis.locking import AdmissionBulkhead, RedisDistributedLock
from src.agentic.infrastructure.redis.pools import (
    RedisPoolManager,
    parse_redis_url,
    redact_url,
)
from src.agentic.infrastructure.redis.rate_limiter import (
    RedisRateLimiter,
    parse_trusted_proxies,
    resolve_client_ip,
)
from src.agentic.infrastructure.redis.streams_queue import RedisStreamsJobQueue
from src.agentic.ports.queue import JobEnvelope
from src.agentic.ports.rag import ChunkRecord, RetrievedChunk
from src.agentic.ports.storage import BillingRecord


class _FakeCursor:
    def __init__(self, rows: list[dict[str, Any]] | None = None, rowcount: int = 1) -> None:
        self._rows = list(rows or [])
        self.rowcount = rowcount
        self.executed: list[tuple[str, Any]] = []

    async def __aenter__(self) -> _FakeCursor:
        return self

    async def __aexit__(self, *args: object) -> None:
        return None

    async def executemany(self, sql: str, rows: list[Any]) -> None:
        self.executed.append((sql, rows))

    async def fetchone(self) -> dict[str, Any] | None:
        return self._rows.pop(0) if self._rows else None

    async def fetchall(self) -> list[dict[str, Any]]:
        out = list(self._rows)
        self._rows.clear()
        return out


class _FakeConn:
    def __init__(self, script: list[_FakeCursor] | None = None) -> None:
        self._script = list(script or [])
        self.queries: list[tuple[str, Any]] = []

    async def execute(self, sql: str, params: Any = None) -> _FakeCursor:
        self.queries.append((sql, params))
        return self._script.pop(0) if self._script else _FakeCursor()

    def cursor(self) -> _FakeCursor:
        return self._script.pop(0) if self._script else _FakeCursor()

    @asynccontextmanager
    async def transaction(self) -> AsyncIterator[None]:
        yield


class _FakePG:
    def __init__(self, conn: _FakeConn) -> None:
        self._conn = conn
        self.pool = self

    @asynccontextmanager
    async def connection(self) -> AsyncIterator[_FakeConn]:
        yield self._conn


# ---------------------------------------------------------------------------
# Redis pools, locking, bulkhead, rate limiter, Streams queue
# ---------------------------------------------------------------------------


def test_parse_redis_url_and_redact() -> None:
    ep = parse_redis_url("rediss://acluser:s3cr3t@redis.internal:6380/2")
    assert ep.ssl is True
    assert ep.db == 2
    assert ep.to_litellm_kwargs() == {
        "host": "redis.internal",
        "port": 6380,
        "db": 2,
        "username": "acluser",
        "password": "s3cr3t",
        "ssl": True,
    }
    assert "s3cr3t" not in redact_url("rediss://acluser:s3cr3t@redis.internal:6380/2")
    assert "s3cr3t" not in redact_url("redis://:s3cr3t@localhost/0")
    assert redact_url("redis://localhost:6379/0") == "redis://localhost:6379/0"
    with pytest.raises(ValueError, match="Unsupported Redis URL scheme"):
        parse_redis_url("http://localhost:6379")


@pytest.mark.asyncio
async def test_redis_pool_manager_lifecycle() -> None:
    cfg = RedisConfig(cache_url="redis://localhost:6379/0", state_url="redis://localhost:6380/1")
    mgr = RedisPoolManager(cfg, strict=True)
    assert mgr.cache_url == "redis://localhost:6379/0"
    assert mgr.state_url == "redis://localhost:6380/1"
    c1 = mgr.cache_client()
    s1 = mgr.state_client(decode_responses=True)
    sb = mgr.state_client(decode_responses=False)
    assert c1 is not None and s1 is not None and sb is not None

    fake_state = AsyncMock()
    fake_state.config_get.return_value = {"maxmemory-policy": "allkeys-lru"}
    with patch.object(mgr, "state_client", return_value=fake_state):
        with pytest.raises(RuntimeError, match="noeviction"):
            await mgr.verify_state_policy()
        fake_state.config_get.return_value = {"maxmemory-policy": "noeviction"}
        assert await mgr.verify_state_policy() == "noeviction"

    fake_cache = AsyncMock()
    fake_cache.ping.return_value = True
    fake_state.ping.side_effect = RuntimeError("down")
    with (
        patch.object(mgr, "cache_client", return_value=fake_cache),
        patch.object(mgr, "state_client", return_value=fake_state),
    ):
        assert await mgr.ping_all() == {"cache": True, "state": False}
    await mgr.aclose()


@pytest.mark.asyncio
async def test_distributed_lock_and_bulkhead() -> None:
    redis = AsyncMock()
    redis.set.return_value = True
    redis.eval.side_effect = [1, 1]
    lock = RedisDistributedLock(redis)
    async with lock.hold("job1", ttl_seconds=6) as token:
        assert token
        assert await lock.renew("job1", token, ttl_seconds=6) is True
    assert redis.eval.call_count == 2

    redis.set.return_value = False
    with pytest.raises(Exception, match="locked"):
        async with lock.hold("job1"):
            pass

    bh = AdmissionBulkhead(max_concurrent=1, max_waiting=1, wait_timeout_seconds=0.1)
    async with bh.acquire():
        assert bh.stats()["active"] == 1
        with pytest.raises(QueueFullError):
            async with bh.acquire():
                pass
    assert bh.stats()["active"] == 0


def test_trusted_proxies_and_client_ip() -> None:
    nets = parse_trusted_proxies(["10.0.0.0/8", " "])
    assert resolve_client_ip("10.1.2.3", "203.0.113.5, 10.1.2.3", nets) == "203.0.113.5"
    assert resolve_client_ip("198.51.100.1", "203.0.113.5", nets) == "198.51.100.1"
    assert resolve_client_ip("not-an-ip", "203.0.113.5", nets) == "not-an-ip"
    assert resolve_client_ip("10.1.2.3", None, nets) == "10.1.2.3"


@pytest.mark.asyncio
async def test_rate_limiter_paths() -> None:
    cfg = RedisConfig(enable_rate_limit=False)
    dev_lim = RedisRateLimiter(None, cfg, strict=False)
    assert (await dev_lim.check_request(user_key="u", ip_key="i")).allowed is True
    assert (await dev_lim.check_tokens(user_key="u", estimated_tokens=10)).allowed is True
    await dev_lim.refund_tokens(user_key="u", unused_tokens=5)

    strict_lim = RedisRateLimiter(None, RedisConfig(enable_rate_limit=True), strict=True)
    assert (await strict_lim.check_request(user_key="u", ip_key="i")).allowed is False

    redis = AsyncMock()
    redis.eval.side_effect = [[1, 9, 55], [0, 0, 30]]
    lim = RedisRateLimiter(redis, RedisConfig(enable_rate_limit=True), strict=True)
    res = await lim.check_request(user_key="u", ip_key="i")
    assert res.allowed is False and res.reason == "user_limit_exceeded"

    redis.eval.side_effect = [[0, 0, 10]]
    assert (await lim.check_request(user_key="u", ip_key="i")).reason == "ip_limit_exceeded"

    redis.eval.side_effect = RedisError("boom")
    assert (await lim.check_tokens(user_key="u", estimated_tokens=10)).allowed is False
    dev_err = RedisRateLimiter(redis, RedisConfig(enable_rate_limit=True), strict=False)
    assert (await dev_err.check_tokens(user_key="u", estimated_tokens=10)).allowed is True
    await dev_err.refund_tokens(user_key="u", unused_tokens=5)
    await dev_err.refund_tokens(user_key="u", unused_tokens=0)


@pytest.mark.asyncio
async def test_redis_streams_job_queue_full_flow() -> None:
    redis = AsyncMock()
    redis.xgroup_create.side_effect = ResponseError("BUSYGROUP already exists")
    redis.xlen.return_value = 0
    redis.xadd.return_value = "1-0"
    cfg = RedisConfig(job_max_attempts=2, max_queue_depth=200)
    q = RedisStreamsJobQueue(redis, cfg)
    job = JobEnvelope(
        job_id="j1", job_type="chat", tenant_id="t1", owner_id="u1", thread_id="th1", payload={"q": "hi"}
    )
    assert await q.enqueue(job) == "1-0"

    # Full queue raises QueueFullError
    redis.xlen.return_value = 2000
    with pytest.raises(QueueFullError):
        await q.enqueue(job)

    # Unexpected xgroup_create error propagates
    q2 = RedisStreamsJobQueue(redis, cfg)
    redis.xgroup_create.side_effect = ResponseError("NOPERM")
    with pytest.raises(ResponseError):
        await q2.ensure_group()

    # Claim: 1 valid reclaimed, 1 malformed -> DLQ, 1 exceeded attempts -> DLQ
    good_body = json.dumps(
        {"job_id": "j1", "job_type": "chat", "tenant_id": "t1", "owner_id": "u1", "thread_id": "th1", "payload": {}}
    )
    bad_body = json.dumps(
        {"job_id": "j2", "job_type": "chat", "tenant_id": "t1", "owner_id": "u1", "thread_id": "th1", "payload": {}}
    )
    redis.xautoclaim.return_value = [
        "0-0",
        [(b"1-0", {b"body": good_body.encode()})],
    ]
    redis.xreadgroup.return_value = [
        [b"stream", [(b"2-0", {b"body": b"{bad"}), (b"3-0", {b"body": bad_body.encode()})]]
    ]
    redis.incr.side_effect = [1, 3]
    claimed = await q.claim(consumer="c1", count=3, block_ms=10)
    assert len(claimed) == 1 and claimed[0].job_id == "j1" and claimed[0].attempt == 1

    await q.ack(claimed[0])
    # nack below max leaves pending; nack at max moves to DLQ
    await q.nack(claimed[0], reason="transient")
    await q.nack(JobEnvelope(**{**claimed[0].__dict__, "attempt": 2}), reason="fatal")
    assert redis.xdel.await_count >= 2

    # RTBF purge scans both stream and DLQ
    redis.xrange.side_effect = [
        [(b"1-0", {b"tenant_id": b"t1", b"owner_id": b"u1"}), (b"2-0", {b"tenant_id": b"t2", b"owner_id": b"u2"})],
        [],
        [(b"9-0", {b"tenant_id": b"t1", b"owner_id": b"u1"})],
        [],
    ]
    assert await q.purge_by_owner(tenant_id="t1", owner_id="u1", dry_run=True) == 2
    redis.xrange.side_effect = [
        [(b"1-0", {b"tenant_id": b"t1", b"owner_id": b"u1"})],
        [],
        [],
    ]
    assert await q.purge_by_owner(tenant_id="t1", owner_id="u1", dry_run=False) == 1
    redis.xlen.return_value = 3
    assert await q.stats() == {"depth": 3, "dlq": 3}
    await q.aclose()


# ---------------------------------------------------------------------------
# Postgres & Checkpointer adapters
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_postgres_manager_and_checkpointer_factory() -> None:
    mgr = PostgresManager(DatabaseConfig(), strict=False)
    with pytest.raises(RuntimeError, match="not been started"):
        _ = mgr.pool
    assert await mgr.health() is False

    fake_pool = MagicMock()
    fake_pool.open = AsyncMock()
    fake_pool.wait = AsyncMock()
    fake_pool.close = AsyncMock()
    fake_conn = _FakeConn()

    @asynccontextmanager
    async def _conn_cm() -> AsyncIterator[_FakeConn]:
        yield fake_conn

    fake_pool.connection = _conn_cm
    with patch("src.agentic.infrastructure.persistence.postgres.AsyncConnectionPool", return_value=fake_pool):
        assert await mgr.start() is fake_pool
        assert await mgr.start() is fake_pool
        assert await mgr.health() is True
        await mgr.aclose()

    assert build_memory_checkpointer() is not None
    fake_saver = MagicMock()
    fake_saver.setup = AsyncMock()
    mgr._pool = fake_pool
    with patch("src.agentic.infrastructure.persistence.checkpointer_pg.AsyncPostgresSaver", return_value=fake_saver):
        assert await build_postgres_checkpointer(mgr, auto_setup=True) is fake_saver
        fake_saver.setup.assert_awaited_once()
    mgr._pool = None


@pytest.mark.asyncio
async def test_redis_checkpointer_full_lifecycle() -> None:
    store: dict[str, Any] = {}
    zsets: dict[str, list[tuple[str, float]]] = {}
    hashes: dict[str, dict[str, str]] = {}
    seq_val = 0

    redis = AsyncMock()

    async def _set(k: str, v: str, ex: int | None = None) -> None:
        store[k] = v

    async def _get(k: str) -> str | None:
        return store.get(k)

    async def _incr(k: str) -> int:
        nonlocal seq_val
        seq_val += 1
        return seq_val

    async def _zadd(k: str, mapping: dict[str, float]) -> None:
        items = zsets.setdefault(k, [])
        items.extend(mapping.items())

    async def _zrevrange(k: str, start: int, stop: int) -> list[str]:
        items = sorted(zsets.get(k, []), key=lambda x: x[1], reverse=True)
        return [cid for cid, _ in items[start : stop + 1]]

    async def _hset(k: str, mapping: dict[str, str]) -> None:
        hashes.setdefault(k, {}).update(mapping)

    async def _hgetall(k: str) -> dict[str, str]:
        return hashes.get(k, {})

    async def _scan_iter(match: str, count: int = 200) -> AsyncIterator[str]:
        prefix = match.split("*")[0]
        for key in list(store.keys()):
            if key.startswith(prefix):
                yield key

    class _FakePipe:
        def __init__(self) -> None:
            self._ops: list[Any] = []

        async def __aenter__(self) -> _FakePipe:
            return self

        async def __aexit__(self, *args: object) -> None:
            return None

        def set(self, k: str, v: str, ex: int | None = None) -> _FakePipe:
            self._ops.append(lambda: _set(k, v, ex=ex))
            return self

        def zadd(self, k: str, mapping: dict[str, float]) -> _FakePipe:
            self._ops.append(lambda: _zadd(k, mapping))
            return self

        def expire(self, k: str, ttl: int) -> _FakePipe:
            return self

        async def execute(self) -> list[Any]:
            return [await op() for op in self._ops]

    async def _delete(*keys: str) -> None:
        for k in keys:
            store.pop(k, None)

    redis.set.side_effect = _set
    redis.get.side_effect = _get
    redis.incr.side_effect = _incr
    redis.zadd.side_effect = _zadd
    redis.zrevrange.side_effect = _zrevrange
    redis.hset.side_effect = _hset
    redis.hgetall.side_effect = _hgetall
    redis.pipeline = MagicMock(side_effect=lambda transaction=True: _FakePipe())
    redis.scan_iter = _scan_iter
    redis.delete.side_effect = _delete

    with pytest.raises(ValueError, match="forbidden"):
        RedisCheckpointer(redis, hmac_secret="s", serializer="pickle_hmac", strict=True)

    cp = RedisCheckpointer(redis, hmac_secret="secret-1", serializer="jsonplus", strict=False)
    cfg: Any = {"configurable": {"thread_id": "t1", "checkpoint_ns": ""}}
    assert await cp.aget_tuple(cfg) is None
    assert [x async for x in cp.alist(None)] == []

    saved_cfg = await cp.aput(cfg, {"id": "c1", "v": 1, "channel_values": {}}, {"source": "loop"}, {})  # type: ignore[arg-type]
    await cp.aput(
        saved_cfg,
        {"id": "c2", "v": 1, "channel_values": {"a": 2}},  # type: ignore[typeddict-item]
        {"source": "input"},
        {},
    )
    await cp.aput_writes(saved_cfg, [("msg", "hello")], task_id="task1")
    tup = await cp.aget_tuple(saved_cfg)
    assert tup is not None and len(tup.pending_writes or []) == 1

    latest = await cp.aget_tuple(cfg)
    assert latest is not None and latest.checkpoint["id"] == "c2" and latest.parent_config is not None

    filtered = [x async for x in cp.alist(cfg, filter={"source": "loop"}, before={"configurable": {"checkpoint_id": "c2"}})]
    assert len(filtered) == 1 and filtered[0].checkpoint["id"] == "c1"

    await cp.adelete_thread("t1")
    assert await cp.aget_tuple(saved_cfg) is None

    # Pickle payload rejected under jsonplus mode
    pk_cp = RedisCheckpointer(redis, hmac_secret="secret-1", serializer="pickle_hmac", strict=False)
    encoded_pk = pk_cp._encode_signed({"hello": "world"})
    with pytest.raises(ValueError, match="Refusing pickle-encoded"):
        cp._decode_signed(encoded_pk)

    with pytest.raises(NotImplementedError):
        cp.get_tuple(cfg)
    with pytest.raises(NotImplementedError):
        cp.list(cfg)
    with pytest.raises(NotImplementedError):
        cp.put(cfg, {"id": "c1"}, {}, {})  # type: ignore[arg-type]
    with pytest.raises(NotImplementedError):
        cp.put_writes(cfg, [], "t")


@pytest.mark.asyncio
async def test_postgres_repositories_and_sqlite_ltm(tmp_path: Path) -> None:
    now = datetime.now(UTC)
    row = {
        "thread_id": "th1",
        "tenant_id": "t1",
        "owner_id": "u1",
        "checkpoint_key": "ck1",
        "created_at": now,
        "updated_at": now,
    }
    pg_threads = PostgresThreadRepository(
        _FakePG(_FakeConn([_FakeCursor([]), _FakeCursor([row]), _FakeCursor([row]), _FakeCursor([row]), _FakeCursor([{"cnt": 1}]), _FakeCursor([], rowcount=1)]))  # type: ignore[arg-type]
    )
    assert (await pg_threads.get_or_register(thread_id="th1", tenant_id="t1", owner_id="u1")).thread_id == "th1"
    with pytest.raises(AuthorizationError):
        await pg_threads.get_or_register(thread_id="th1", tenant_id="other", owner_id="u1")
    assert (await pg_threads.get("th1")) is not None
    assert await pg_threads.delete_by_owner(tenant_id="t1", owner_id="u1", dry_run=True) == 1
    assert await pg_threads.delete_by_owner(tenant_id="t1", owner_id="u1", dry_run=False) == 1

    mem_threads = InMemoryThreadRepository()
    r = await mem_threads.get_or_register(thread_id="th2", tenant_id="t1", owner_id="u1")
    assert (await mem_threads.list_by_owner(tenant_id="t1", owner_id="u1")) == [r]
    assert await mem_threads.delete_by_owner(tenant_id="t1", owner_id="u1", dry_run=True) == 1
    assert await mem_threads.delete_by_owner(tenant_id="t1", owner_id="u1", dry_run=False) == 1

    # Postgres LTM
    entry = MemoryEntry(id="m1", tenant_id="t1", owner_id="u1", category="semantic", content="retention policy", metadata={})
    ltm_row = {**entry.model_dump()}
    pg_ltm = PostgresLongTermMemory(
        _FakePG(_FakeConn([_FakeCursor(), _FakeCursor([ltm_row]), _FakeCursor([ltm_row]), _FakeCursor([{"cnt": 2}]), _FakeCursor([], rowcount=2), _FakeCursor([], rowcount=1)]))  # type: ignore[arg-type]
    )
    await pg_ltm.save(entry)
    assert len(await pg_ltm.search(tenant_id="t1", owner_id="u1", query="retention", category="semantic")) == 1
    assert len(await pg_ltm.search(tenant_id="t1", owner_id="u1", query="retention")) == 1
    assert await pg_ltm.delete_by_owner(tenant_id="t1", owner_id="u1", dry_run=True) == 2
    assert await pg_ltm.delete_by_owner(tenant_id="t1", owner_id="u1", dry_run=False) == 2
    assert await pg_ltm.prune_older_than(7) == 1

    # SQLite LTM
    sq = SQLiteLongTermMemory(tmp_path / "ltm.db")
    old = MemoryEntry(
        id="old", tenant_id="t1", owner_id="u1", category="episodic", content="legacy", created_at=now - timedelta(days=40)
    )
    await sq.save(entry)
    await sq.save(old)
    assert len(await sq.search(tenant_id="t1", owner_id="u1", query="retention", category="semantic")) == 1
    assert await sq.delete_by_owner(tenant_id="t1", owner_id="u1", dry_run=True) == 2
    assert await sq.prune_older_than(10) == 1
    assert await sq.delete_by_owner(tenant_id="t1", owner_id="u1", dry_run=False) == 1

    # Postgres Audit + tamper detection
    conn_audit = _FakeConn([_FakeCursor([])])
    pg_audit = PostgresAuditLog(_FakePG(conn_audit), hmac_secret="audit-sec", key_id="k1", previous_keys={"k0": "old"})  # type: ignore[arg-type]
    h1 = await pg_audit.record(tenant_id="t1", actor_id="u1", event_type="login", payload={"ok": True}, request_id="r1")
    valid_row = {
        "chain_seq": 1, "actor_id": "u1", "event_type": "login", "request_id": "r1",
        "payload": {"ok": True}, "prev_hash": GENESIS_HASH, "entry_hash": h1, "key_id": "k1",
    }
    pg_verify_ok = PostgresAuditLog(_FakePG(_FakeConn([_FakeCursor([valid_row])])), hmac_secret="audit-sec", key_id="k1")  # type: ignore[arg-type]
    assert (await pg_verify_ok.verify_chain(tenant_id="t1")) == (True, 1, None)
    for bad_row, msg in (
        ({**valid_row, "chain_seq": 2}, "sequence gap"),
        ({**valid_row, "prev_hash": "a" * 64}, "broken prev_hash"),
        ({**valid_row, "key_id": "unknown"}, "unknown key_id"),
        ({**valid_row, "entry_hash": "b" * 64}, "HMAC mismatch"),
    ):
        pg_bad = PostgresAuditLog(_FakePG(_FakeConn([_FakeCursor([bad_row])])), hmac_secret="audit-sec", key_id="k1")  # type: ignore[arg-type]
        ok, _, err = await pg_bad.verify_chain(tenant_id="t1")
        assert ok is False and msg in (err or "")

    inmem_audit = InMemoryAuditLog()
    await inmem_audit.record(tenant_id="t1", actor_id="u1", event_type="ev", payload={"a": 1})
    assert len(inmem_audit.rows("t1")) == 1
    inmem_audit._rows["t1"][0]["entry_hash"] = "0" * 64
    assert (await inmem_audit.verify_chain(tenant_id="t1"))[0] is False

    # Outbox Postgres + InMemory
    ev_row = {"event_id": "e1", "topic": "chat", "payload": {"tenant_id": "t1", "owner_id": "u1"}, "attempts": 0}
    pg_outbox = PostgresOutboxRepository(
        _FakePG(_FakeConn([_FakeCursor(), _FakeCursor([ev_row]), _FakeCursor(), _FakeCursor(), _FakeCursor([{"cnt": 1}]), _FakeCursor([], rowcount=1)]))  # type: ignore[arg-type]
    )
    assert await pg_outbox.enqueue("chat", {"tenant_id": "t1", "owner_id": "u1"})
    assert len(await pg_outbox.fetch_pending()) == 1
    await pg_outbox.mark_published("e1")
    await pg_outbox.mark_failed("e1", "boom")
    assert await pg_outbox.purge_by_owner(tenant_id="t1", owner_id="u1", dry_run=True) == 1
    assert await pg_outbox.purge_by_owner(tenant_id="t1", owner_id="u1", dry_run=False) == 1

    mem_outbox = InMemoryOutboxRepository()
    eid = await mem_outbox.enqueue("chat", {"tenant_id": "t1", "owner_id": "u1"})
    await mem_outbox.mark_failed(eid, "err")
    assert len(await mem_outbox.fetch_pending()) == 1
    await mem_outbox.mark_published(eid)
    assert await mem_outbox.purge_by_owner(tenant_id="t1", owner_id="u1", dry_run=True) == 1
    assert await mem_outbox.purge_by_owner(tenant_id="t1", owner_id="u1", dry_run=False) == 1

    # Billing ledger Postgres + InMemory
    conn_bill = _FakeConn([_FakeCursor()])
    ledger = PostgresBillingLedger(_FakePG(conn_bill), batch_size=2, flush_interval_seconds=10.0, max_buffer=100)  # type: ignore[arg-type]
    ledger.start()
    rec = BillingRecord("t1", "eng", "dev", "fast-llm", 10, 5, 0.01, "provider")
    await ledger.record(rec)
    await ledger.record(rec)  # triggers batch flush
    await ledger.aclose()

    failing_pg = MagicMock()
    failing_pg.pool.connection.side_effect = RuntimeError("db down")
    fledger = PostgresBillingLedger(failing_pg, batch_size=50, max_buffer=100)
    await fledger.record(rec)
    assert await fledger.flush() == 0
    assert len(fledger._pending) == 1

    mem_bill = InMemoryBillingLedger()
    await mem_bill.record(rec)
    assert await mem_bill.flush() == 1
    await mem_bill.aclose()


# ---------------------------------------------------------------------------
# RAG adapters: Neo4j KG, Cache, Embedding, Reranker
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_neo4j_kg_with_fake_driver() -> None:
    fake_session = MagicMock()
    fake_session.__enter__.return_value = fake_session
    fake_session.__exit__.return_value = None
    fake_res = MagicMock()
    fake_res.single.return_value = {"n": 2}
    fake_res.__iter__.return_value = iter([{"id": "c1", "text": "Alice policy", "source": "a.md", "score": 1}])
    fake_session.run.return_value = fake_res
    fake_driver = MagicMock()
    fake_driver.session.return_value = fake_session

    fake_neo4j = types.ModuleType("neo4j")
    fake_neo4j.GraphDatabase = MagicMock(driver=MagicMock(return_value=fake_driver))  # type: ignore[attr-defined]
    with patch.dict(sys.modules, {"neo4j": fake_neo4j}):
        kg = Neo4jKnowledgeGraph(url="bolt://localhost:7687", user="neo4j", password="pw")
        chunks = [
            ChunkRecord(node_id="p1", text="Alice Policy", is_parent=True, metadata={"tenant_id": "t1"}),
            ChunkRecord(node_id="c1", text="Alice leads Acme Security Team.", is_parent=False, metadata={"tenant_id": "t1", "acl": ["t1"], "source": "a.md"}),
        ]
        assert await kg.ingest_chunks(chunks) == 1
        assert await kg.query("!!!", tenant_id="t1", acl_principals=["t1"]) == []
        res = await kg.query("Alice security", tenant_id="t1", acl_principals=["grp1"])
        assert len(res) == 1 and res[0].node_id == "c1"
        assert await kg.delete_by_source(tenant_id="t1", source_key="a.md") == 2
        assert await kg.delete_by_tenant("t1", owner_id="u1") == 2
        assert await kg.delete_by_tenant("t1") == 2
        await kg.aclose()


@pytest.mark.asyncio
async def test_rag_cache_embedding_and_reranker() -> None:
    cache_redis = AsyncMock()
    state_redis = AsyncMock()
    state_redis.get.return_value = "0"
    state_redis.incr.return_value = 1
    chunk = RetrievedChunk(node_id="n1", text="hello", score=0.9, source="a.md", doc_id="d1", metadata={})
    cache_redis.get.return_value = json.dumps([chunk.__dict__])

    rc = RAGRetrievalCache(cache_redis=cache_redis, state_redis=state_redis, max_entries=16, ttl_seconds=60)
    inv: list[tuple[str, str]] = []
    rc.register_invalidation_callback(lambda t, s: inv.append((t, s)))
    hit_l2 = await rc.get("t1:k1", tenant_id="t1")
    assert hit_l2 is not None and hit_l2[0].node_id == "n1"
    hit_l1 = await rc.get("t1:k1", tenant_id="t1")
    assert hit_l1 is not None and hit_l1[0].node_id == "n1"
    await rc.set("t1:k2", tenant_id="t1", chunks=[chunk])
    assert await rc.invalidate_tenant("t1", source_key="a.md") >= 1
    assert inv == [("t1", "a.md")]
    await rc.aclose()

    # Embedding client
    emb = OpenAICompatEmbeddingClient(base_url="http://emb", api_key="k", model="m", dimension=4, required=False)
    assert emb.dimension == 4
    assert await emb.embed_texts([]) == []
    resp = MagicMock()
    resp.raise_for_status = MagicMock()
    resp.json.return_value = {"data": [{"embedding": [0.1, 0.2, 0.3, 0.4]}]}
    with patch.object(emb._client, "post", new=AsyncMock(return_value=resp)):
        assert await emb.probe() is True
    resp.json.return_value = {"data": [{"embedding": [0.1, 0.2]}]}
    with patch.object(emb._client, "post", new=AsyncMock(return_value=resp)):
        fallback = await emb.embed_texts(["hi"])
        assert len(fallback[0]) == 4
    emb_req = OpenAICompatEmbeddingClient(base_url="http://emb", api_key="", model="m", dimension=4, required=True)
    with patch.object(emb_req._client, "post", new=AsyncMock(side_effect=RuntimeError("down"))):
        with pytest.raises(RuntimeError, match="unavailable"):
            await emb_req.embed_texts(["hi"])
    await emb.aclose()
    await emb_req.aclose()
    assert len(deterministic_dev_embedding("hello world", 8)) == 8

    # Reranker
    rr = CrossEncoderReranker(required=False)
    assert await rr.score("q", []) == []
    with patch.dict(sys.modules, {"sentence_transformers": None}):
        scores = await rr.score("alpha beta", ["alpha only", "gamma"])
        assert rr.mode == "lexical_heuristic"
        assert scores[0] > scores[1]
        assert await rr.score("!!!", ["alpha"]) == [0.0]

    rr_req = CrossEncoderReranker(required=True)
    with patch.dict(sys.modules, {"sentence_transformers": None}):
        with pytest.raises(RuntimeError, match="failed to load"):
            rr_req.warmup()

    fake_st = types.ModuleType("sentence_transformers")
    fake_model = MagicMock()
    fake_model.predict.return_value = [0.85, 0.12]
    fake_st.CrossEncoder = MagicMock(return_value=fake_model)  # type: ignore[attr-defined]
    rr_neural = CrossEncoderReranker(required=True)
    with patch.dict(sys.modules, {"sentence_transformers": fake_st}):
        assert await rr_neural.score("alpha", ["doc1", "doc2"]) == [0.85, 0.12]
        assert rr_neural.mode == "neural"


def test_rag_config_smoke() -> None:
    assert RAGConfig().reranker_revision


@pytest.mark.asyncio
async def test_qdrant_remote_collection_passes_ha_topology() -> None:
    mock_client = AsyncMock()
    mock_client.collection_exists.return_value = False
    with patch("src.agentic.infrastructure.rag.qdrant_store.AsyncQdrantClient", return_value=mock_client):
        store = QdrantHybridStore(
            RAGConfig(
                enable_qdrant=True,
                qdrant_use_memory=False,
                qdrant_shard_number=2,
                qdrant_replication_factor=3,
                qdrant_write_consistency_factor=2,
            ),
            embedding_dim=16,
        )
        await store.ensure_collection()
        kwargs = mock_client.create_collection.await_args.kwargs
        assert kwargs["shard_number"] == 2
        assert kwargs["replication_factor"] == 3
        assert kwargs["write_consistency_factor"] == 2

    # In-memory client must NOT pass cluster replication kwargs
    mem_client = AsyncMock()
    mem_client.collection_exists.return_value = False
    with patch("src.agentic.infrastructure.rag.qdrant_store.AsyncQdrantClient", return_value=mem_client):
        mem_store = QdrantHybridStore(
            RAGConfig(enable_qdrant=True, qdrant_use_memory=True, qdrant_replication_factor=3),
            embedding_dim=16,
        )
        await mem_store.ensure_collection()
        mem_kwargs = mem_client.create_collection.await_args.kwargs
        assert "shard_number" not in mem_kwargs
        assert "replication_factor" not in mem_kwargs
        assert "write_consistency_factor" not in mem_kwargs
