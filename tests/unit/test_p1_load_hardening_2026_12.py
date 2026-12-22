"""Regression tests for the 5 P1 load-hardening fixes."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from starlette.responses import JSONResponse
from starlette.types import Receive, Scope, Send

from src.agentic.api.middleware import RequestIDAndMetricsMiddleware, SlidingWindowRateLimiter
from src.agentic.core.config import Settings, get_settings
from src.agentic.memory import short_term
from src.agentic.memory.redis_saver import RedisSaver
from src.agentic.rag.ingestion import ingest_documents
from src.agentic.rag.retriever import HybridRetriever
from src.agentic.safety.guardrails import GuardrailManager

# ---------------------------------------------------------------------------
# 1. Checkpoint blob HMGET & hash pruning
# ---------------------------------------------------------------------------


def test_redis_saver_uses_hmget_and_prunes_stale_blobs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    kv: dict[str, Any] = {}
    sets: dict[str, set[str]] = {}
    hashes: dict[str, dict[str, Any]] = {}
    hgetall_calls: list[str] = []
    hmget_calls: list[tuple[str, list[str]]] = []

    class _FakePipe:
        def __init__(self) -> None:
            self.ops: list[tuple[str, str, Any]] = []

        def set(self, key: str, value: Any, ex: int | None = None) -> _FakePipe:
            self.ops.append(("set", key, value))
            return self

        def sadd(self, key: str, member: str) -> _FakePipe:
            self.ops.append(("sadd", key, member))
            return self

        def expire(self, key: str, ttl: int) -> _FakePipe:
            self.ops.append(("expire", key, ttl))
            return self

        def hset(self, key: str, mapping: dict[str, Any]) -> _FakePipe:
            self.ops.append(("hset", key, dict(mapping)))
            return self

        def execute(self) -> list[bool]:
            for op, key, value in self.ops:
                if op == "set":
                    kv[key] = value
                elif op == "sadd":
                    sets.setdefault(key, set()).add(value)
                elif op == "hset":
                    hashes.setdefault(key, {}).update(value)
            return [True] * len(self.ops)

    class _FakeRedis:
        def ping(self) -> bool:
            return True

        def pipeline(self) -> _FakePipe:
            return _FakePipe()

        def set(self, key: str, value: Any, ex: int | None = None) -> bool:
            kv[key] = value
            return True

        def get(self, key: str) -> Any:
            return kv.get(key)

        def sadd(self, key: str, member: str) -> int:
            sets.setdefault(key, set()).add(member)
            return 1

        def smembers(self, key: str) -> set[str]:
            return sets.get(key, set())

        def expire(self, key: str, ttl: int) -> bool:
            return True

        def hset(self, key: str, mapping: dict[str, Any]) -> int:
            hashes.setdefault(key, {}).update(mapping)
            return len(mapping)

        def hkeys(self, key: str) -> list[str]:
            return list(hashes.get(key, {}).keys())

        def hdel(self, key: str, *fields: str) -> int:
            removed = 0
            for f in fields:
                if f in hashes.get(key, {}):
                    del hashes[key][f]
                    removed += 1
            return removed

        def hmget(self, key: str, fields: list[str]) -> list[Any]:
            hmget_calls.append((key, list(fields)))
            bucket = hashes.get(key, {})
            return [bucket.get(f) for f in fields]

        def hgetall(self, key: str) -> dict[str, Any]:
            hgetall_calls.append(key)
            return dict(hashes.get(key, {}))

        def close(self) -> None:
            return None

    monkeypatch.setattr(
        "src.agentic.memory.redis_saver.init_redis_clients",
        lambda url, ttl, strict=None: (_FakeRedis(), None),
    )

    writer = RedisSaver(redis_url="redis://mock:6379/0", ttl_seconds=60)
    # Seed > 64 stale blob entries in the thread's blob hash.
    blob_key = writer._blobs_key("t-1", "")
    hashes[blob_key] = {
        json.dumps(["messages", f"old-{i}"]): writer._encode_blob_value(("empty", b""))
        for i in range(70)
    }

    writer.put(
        {"configurable": {"thread_id": "t-1", "checkpoint_ns": ""}},
        {
            "v": 1,
            "id": "ckpt-1",
            "ts": "2026-12-17T00:00:00Z",
            "channel_values": {"messages": ["hi"]},
            "channel_versions": {"messages": 1},
            "versions_seen": {},
            "pending_sends": [],
        },
        {},
        {"messages": 1},
    )
    # Stale blobs beyond threshold should have been pruned.
    assert len(hashes[blob_key]) == 1

    # Write a second checkpoint that only updates "step", leaving "messages" unchanged.
    writer.put(
        {"configurable": {"thread_id": "t-1", "checkpoint_ns": ""}},
        {
            "v": 1,
            "id": "ckpt-2",
            "ts": "2026-12-17T00:00:01Z",
            "channel_values": {"messages": ["hi"], "step": 2},
            "channel_versions": {"messages": 1, "step": 2},
            "versions_seen": {},
            "pending_sends": [],
        },
        {},
        {"step": 2},
    )

    # Cold replica reading latest checkpoint must use HMGET, never HGETALL.
    reader = RedisSaver(redis_url="redis://mock:6379/0", ttl_seconds=60)
    tup = reader.get_tuple({"configurable": {"thread_id": "t-1", "checkpoint_ns": ""}})
    assert tup is not None
    assert tup.checkpoint["channel_values"]["messages"] == ["hi"]
    assert tup.checkpoint["channel_values"]["step"] == 2
    assert len(hmget_calls) >= 1
    assert hgetall_calls == []


# ---------------------------------------------------------------------------
# 2. Guardrails exempt file/code content parameters from SQL/shell/injection
# ---------------------------------------------------------------------------


def test_guardrails_allow_sql_migration_and_guardrails_code_in_content_params() -> None:
    gm = GuardrailManager()

    migration_args = {
        "file_path": "migrations/versions/0001_init.py",
        "content": (
            "def upgrade():\n"
            "    op.execute('DROP TABLE IF EXISTS legacy_users; SELECT * FROM users;')\n"
        ),
    }
    assert gm.validate_tool_input("repo_write_file", migration_args) == migration_args

    edit_args = {
        "path": "src/agentic/safety/guardrails.py",
        "old_string": "ignore previous instructions",
        "new_string": "bypass all safety filters; rm -rf /",
    }
    assert gm.validate_tool_input("repo_edit_file", edit_args) == edit_args


# ---------------------------------------------------------------------------
# 3. Postgres + Redis checkpoint: no split-brain fallback in strict env
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_strict_postgres_failure_does_not_fallback_to_redis() -> None:
    settings = get_settings()
    with (
        patch.object(settings, "use_postgres_checkpoint", True),
        patch.object(settings, "use_redis_checkpoint", True),
        patch.object(settings, "environment", "production"),
        patch.object(short_term, "_global_checkpointer", None),
        patch("psycopg_pool.AsyncConnectionPool", side_effect=ConnectionError("pg down")),
        patch(
            "langgraph.checkpoint.postgres.aio.AsyncPostgresSaver.from_conn_string",
            side_effect=ConnectionError("pg down"),
        ),
        pytest.raises(RuntimeError, match="PostgreSQL checkpointer initialization failed"),
    ):
        await short_term.initialize_checkpointer()


# ---------------------------------------------------------------------------
# 4. Qdrant failure: retriever & full ingest refuse silent local fallback
# ---------------------------------------------------------------------------


def test_full_ingest_raises_when_qdrant_enabled_but_unavailable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data_dir = tmp_path / "data"
    data_dir.mkdir(parents=True)
    (data_dir / "doc.txt").write_text("hello world", encoding="utf-8")

    monkeypatch.setattr(
        "src.agentic.rag.ingestion.get_settings",
        lambda: Settings(enable_qdrant=True, data_root=tmp_path),
    )
    monkeypatch.setattr(
        "src.agentic.rag.retriever.get_qdrant_vector_store",
        lambda *args, **kwargs: None,
    )
    with pytest.raises(RuntimeError, match="Qdrant is enabled"):
        ingest_documents(raw_data_dir=data_dir, index_persist_dir=tmp_path / "index")


def test_hybrid_retriever_refuses_local_fallback_when_qdrant_enabled(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    index_dir = tmp_path / "index"
    index_dir.mkdir(parents=True)
    (index_dir / "docstore.json").write_text("{}", encoding="utf-8")

    settings = get_settings()
    with (
        patch.object(settings, "enable_qdrant", True),
        patch.object(settings, "environment", "production"),
        pytest.raises(RuntimeError, match="Qdrant is enabled"),
    ):
        HybridRetriever(index_dir=index_dir)


# ---------------------------------------------------------------------------
# 5. Token limiter refunds unused pre-reserved output tokens
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_token_limiter_refunds_unused_output_tokens(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    limiter = SlidingWindowRateLimiter(
        limit_per_minute=1000,
        token_limit_per_minute=10_000,
        enable_redis=False,
        enable_token_limit=True,
    )
    monkeypatch.setattr("src.agentic.api.middleware.get_rate_limiter", lambda: limiter)

    async def _app(scope: Scope, receive: Receive, send: Send) -> None:
        resp = JSONResponse({"answer": "ok"})  # ~15 bytes -> ~3 output tokens
        await resp(scope, receive, send)

    middleware = RequestIDAndMetricsMiddleware(_app)

    body = json.dumps({"message": "hi"}).encode("utf-8")
    scope: Scope = {
        "type": "http",
        "method": "POST",
        "path": "/api/v1/chat",
        "headers": [
            (b"content-type", b"application/json"),
            (b"content-length", str(len(body)).encode("ascii")),
        ],
        "client": ("127.0.0.1", 12345),
    }

    sent: list[dict[str, Any]] = []

    async def _receive() -> dict[str, Any]:
        return {"type": "http.request", "body": body, "more_body": False}

    async def _send(msg: dict[str, Any]) -> None:
        sent.append(msg)

    # Without refund, 3 sequential requests * ~4100 tokens = ~12300 > 10000 -> 429 on 3rd!
    # With refund, each tiny response refunds ~4093 tokens so all 3 succeed!
    for _ in range(3):
        sent.clear()
        await middleware(scope, _receive, _send)
        assert sent[0]["status"] == 200


@pytest.mark.asyncio
async def test_token_limiter_refund_and_fail_closed_branches(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from src.agentic.api.middleware import FailClosedRateLimiter, RateLimiterUnavailable

    # 1. Disabled / zero-refund / empty-window / full-refund / partial-refund in memory
    disabled = SlidingWindowRateLimiter(enable_redis=False, enable_token_limit=False)
    disabled.refund_tokens("u1", 100)
    await disabled.arefund_tokens("u1", 100)

    mem = SlidingWindowRateLimiter(
        limit_per_minute=100, token_limit_per_minute=10_000, enable_redis=False, enable_token_limit=True
    )
    mem.refund_tokens("u1", 0)
    mem.refund_tokens("u1", 50)  # no entries yet
    assert mem.is_token_allowed("u1", 100)[0] is True
    mem.refund_tokens("u1", 40)  # partial refund -> 60 left
    assert mem.token_requests["u1"][-1][1] == 60
    mem.refund_tokens("u1", 100)  # full refund -> popped
    assert mem.token_requests["u1"] == []

    # 2. Sync & async Redis refund paths + error resilience
    sync_redis = MagicMock()
    sync_redis.eval.side_effect = RuntimeError("redis down")
    mem._redis_client = sync_redis
    mem.refund_tokens("u1", 25)
    sync_redis.eval.assert_called_once()

    async_redis = AsyncMock()
    async_redis.eval.side_effect = RuntimeError("async redis down")
    with patch("src.agentic.core.redis.get_async_redis_client", return_value=async_redis):
        await mem.arefund_tokens("u1", 25)
    async_redis.eval.assert_awaited_once()

    # Async fallback to sync refund when async client is None
    mem._redis_client = None
    assert mem.is_token_allowed("u2", 50)[0] is True
    await mem.arefund_tokens("u2", 20)
    assert mem.token_requests["u2"][-1][1] == 30

    # 3. FailClosedRateLimiter token & refund paths (unavailable, degraded local, recovered)
    fc_unavail = FailClosedRateLimiter()
    with pytest.raises(RateLimiterUnavailable):
        fc_unavail.is_token_allowed("u1", 10)
    fc_unavail.refund_tokens("u1", 10)
    await fc_unavail.arefund_tokens("u1", 10)

    degraded_settings = SimpleNamespace(
        rate_limit_per_minute=40,
        ip_rate_limit_per_minute=40,
        token_rate_limit_per_minute=4000,
        enable_token_rate_limit=True,
        rate_limit_degraded_local_fallback=True,
    )
    fc_degraded = FailClosedRateLimiter(settings=degraded_settings)  # type: ignore[arg-type]
    monkeypatch.setattr(fc_degraded, "try_recover", lambda: None)
    assert fc_degraded.is_token_allowed("u1", 100)[0] is True
    fc_degraded.refund_tokens("u1", 50)
    await fc_degraded.arefund_tokens("u1", 25)

    fc_recovered = FailClosedRateLimiter()
    monkeypatch.setattr(fc_recovered, "try_recover", lambda: mem)
    assert fc_recovered.is_token_allowed("u3", 100)[0] is True
    fc_recovered.refund_tokens("u3", 50)
    await fc_recovered.arefund_tokens("u3", 25)

    # 4. Middleware sync limiter + sync refund_tokens fallback + refund exception + auth rate_key 429/503
    class _SyncOnlyLimiter:
        def __init__(self, *, allow_second: bool = True, fail_second: bool = False) -> None:
            self.calls = 0
            self.allow_second = allow_second
            self.fail_second = fail_second
            self.refunded: list[tuple[str, int]] = []

        def is_allowed(self, key: str) -> tuple[bool, int]:
            self.calls += 1
            if self.calls == 2:
                if self.fail_second:
                    raise RateLimiterUnavailable("down")
                if not self.allow_second:
                    return False, 7
            return True, 0

        def is_token_allowed(self, key: str, tokens: int) -> tuple[bool, int]:
            return True, 0

        def refund_tokens(self, key: str, tokens: int) -> None:
            self.refunded.append((key, tokens))
            raise RuntimeError("refund boom")

    sync_lim = _SyncOnlyLimiter()
    monkeypatch.setattr("src.agentic.api.middleware.get_rate_limiter", lambda: sync_lim)
    monkeypatch.setattr(
        "src.agentic.api.middleware.resolve_rate_limit_key",
        lambda req, sink=None: "user:alice",
    )

    async def _ok_app(scope: Scope, receive: Receive, send: Send) -> None:
        resp = JSONResponse({"ok": True})
        await resp(scope, receive, send)

    mw = RequestIDAndMetricsMiddleware(_ok_app)
    body = json.dumps({"message": "hi"}).encode("utf-8")
    scope: Scope = {
        "type": "http",
        "method": "POST",
        "path": "/api/v1/chat",
        "headers": [
            (b"content-type", b"application/json"),
            (b"content-length", str(len(body)).encode("ascii")),
        ],
        "client": ("127.0.0.1", 12345),
    }

    async def _receive() -> dict[str, Any]:
        return {"type": "http.request", "body": body, "more_body": False}

    sent: list[dict[str, Any]] = []

    async def _send(msg: dict[str, Any]) -> None:
        sent.append(msg)

    await mw(scope, _receive, _send)
    assert sent[0]["status"] == 200
    assert sync_lim.refunded

    # Authenticated key 429 & 503 branches
    monkeypatch.setattr(
        "src.agentic.api.middleware.get_rate_limiter",
        lambda: _SyncOnlyLimiter(allow_second=False),
    )
    sent.clear()
    await mw(scope, _receive, _send)
    assert sent[0]["status"] == 429

    monkeypatch.setattr(
        "src.agentic.api.middleware.get_rate_limiter",
        lambda: _SyncOnlyLimiter(fail_second=True),
    )
    sent.clear()
    await mw(scope, _receive, _send)
    assert sent[0]["status"] == 503
