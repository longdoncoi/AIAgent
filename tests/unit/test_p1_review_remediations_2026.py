"""Regression tests for the 2026 P1 review (fail-open config, state Redis,
RTBF durability, tenant isolation, key rotation, and unauthenticated DoS)."""

from __future__ import annotations

import base64
import fnmatch
import hashlib
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from pydantic import ValidationError

from src.agentic.core.config import Settings
from src.agentic.core.execution_context import (
    ToolExecutionContext,
    reset_tool_execution_context,
    set_tool_execution_context,
)
from src.agentic.memory.data_lifecycle import PurgeReport, purge_user_data
from src.agentic.memory.long_term import LongTermStore, MemoryEntry
from src.agentic.memory.thread_registry import ThreadRegistry

# ---------------------------------------------------------------------------
# Shared strict-settings fixture (valid production configuration)
# ---------------------------------------------------------------------------


def _strict_settings(**overrides: Any) -> Settings:
    values: dict[str, Any] = {
        "environment": "production",
        "service_role": "api",
        "require_authentication": True,
        "jwt_secret_key": "prod-jwt-secret-key-for-unit-tests-only",
        "jwt_algorithm": "RS256",
        "jwt_allowed_algorithms": ["RS256"],
        "jwt_jwks_url": "https://auth.example.com/.well-known/jwks.json",
        "s2s_internal_token": "prod-s2s-internal-token-for-unit-tests",
        "checkpoint_hmac_secret": "prod-checkpoint-hmac-secret-32chars",
        "use_postgres_checkpoint": True,
        "postgres_uri": "postgresql://agentic:secret@pgbouncer:5432/agentic_db",
        "allowed_origins": ["https://app.example.com"],
        "approval_private_key": base64.urlsafe_b64encode(b"p" * 32)
        .decode("ascii")
        .rstrip("="),
        "qdrant_api_key": "prod-qdrant-api-key",
        "neo4j_password": "prod-neo4j-test-secret",
        "litellm_api_key": "sk-prod-test-key",
        "enable_redis_rate_limit": True,
        "redis_url": "redis://redis-cache:6379/0",
        "redis_state_url": "redis://redis-state:6379/0",
    }
    values.update(overrides)
    return Settings(**values)


# ---------------------------------------------------------------------------
# P1.1 — fail-open configuration must fail closed
# ---------------------------------------------------------------------------
def test_environment_is_required_and_never_defaults_to_development(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("ENVIRONMENT", raising=False)
    with pytest.raises(ValidationError, match="environment"):
        Settings(_env_file=None)


def test_jwt_secret_has_no_shared_hardcoded_default() -> None:
    first = Settings(environment="development")
    second = Settings(environment="development")
    assert first.jwt_secret_key != "agentic-secret-key-change-in-production-2026"
    assert first.jwt_secret_key
    assert first.jwt_secret_key != second.jwt_secret_key


@pytest.mark.asyncio
async def test_test_mode_token_bypass_requires_explicit_opt_in() -> None:
    from src.agentic.api import deps

    settings = Settings(environment="test", require_authentication=True, enable_test_auth_tokens=False)
    with (
        patch.object(deps, "get_settings", return_value=settings),
        patch.object(
            deps,
            "decode_bearer_jwt_async",
            AsyncMock(side_effect=RuntimeError("decoded instead of bypassed")),
        ) as decode,
    ):
        with pytest.raises(RuntimeError, match="decoded instead of bypassed"):
            await deps.get_current_user(authorization="Bearer admin_token")
        decode.assert_awaited_once()

    enabled = settings.model_copy(update={"enable_test_auth_tokens": True})
    with (
        patch.object(deps, "get_settings", return_value=enabled),
    ):
        user = await deps.get_current_user(authorization="Bearer admin_token")
    assert user["user_id"] == "test_admin"


@pytest.mark.asyncio
async def test_thread_registry_backend_is_explicit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    registry = ThreadRegistry()
    registry.settings = Settings(
        environment="test", thread_registry_backend="redis"
    )
    fake_redis = AsyncMock()
    fake_redis.ping = AsyncMock(return_value=True)
    monkeypatch.setattr("redis.asyncio.from_url", lambda *_a, **_kw: fake_redis)
    assert await registry._client() is fake_redis
    await registry.aclose()

    local_registry = ThreadRegistry()
    local_registry.settings = Settings(
        environment="test", thread_registry_backend="local"
    )
    assert await local_registry._client() is None


# ---------------------------------------------------------------------------
# P1.2 — durable state Redis must be explicit, distinct, and noeviction
# ---------------------------------------------------------------------------
def test_strict_settings_require_distinct_state_redis() -> None:
    with pytest.raises(ValueError, match="redis_state_url must be explicitly configured"):
        _strict_settings(redis_state_url=None)
    with pytest.raises(ValueError, match="must be distinct from redis_url"):
        _strict_settings(redis_state_url="redis://redis-cache:6379/0")
    with pytest.raises(ValueError, match="must be distinct from redis_url"):
        # A different logical DB on the same server still shares eviction policy.
        _strict_settings(redis_state_url="redis://redis-cache:6379/1")


def test_startup_state_redis_policy_is_fail_closed(monkeypatch: pytest.MonkeyPatch) -> None:
    from src.agentic.core import redis as redis_module

    class _FakeRedis:
        def __init__(self, policy: str) -> None:
            self.policy = policy

        def config_get(self, _name: str) -> dict[str, str]:
            return {"maxmemory-policy": self.policy}

        def close(self) -> None:
            return None

    monkeypatch.setattr(
        redis_module,
        "get_settings",
        lambda: SimpleNamespace(
            redis_state_url="redis://state:6379/0", redis_url="redis://cache:6379/0"
        ),
    )
    with patch("redis.from_url", return_value=_FakeRedis("allkeys-lru")):
        with pytest.raises(RuntimeError, match="noeviction is required"):
            redis_module.verify_state_redis_policy()
    with patch("redis.from_url", return_value=_FakeRedis("noeviction")):
        assert redis_module.verify_state_redis_policy() == "noeviction"


# ---------------------------------------------------------------------------
# P1.3/P1.5 — RTBF uses real RedisSaver namespace and survives key rotation
# ---------------------------------------------------------------------------
class _FakeRedis:
    def __init__(self, keys: list[str]) -> None:
        self.keys = set(keys)
        self.values: dict[str, Any] = {}
        self.deleted: list[str] = []
        self.srem_calls: list[tuple[str, str]] = []

    async def set(self, key: str, value: Any, nx: bool = False, **_kw: Any) -> bool:
        if nx and key in self.keys:
            return False
        self.keys.add(key)
        self.values[key] = value
        return True

    async def get(self, key: str) -> Any:
        return self.values.get(key)

    async def sadd(self, key: str, value: str) -> int:
        self.keys.add(key)
        return 1

    async def smembers(self, key: str) -> set[str]:
        return set()

    def scan_iter(self, match: str, count: int = 200) -> Any:
        del count
        for key in list(self.keys):
            if fnmatch.fnmatch(key, match):
                yield key

    def delete(self, key: str) -> int:
        self.deleted.append(key)
        self.keys.discard(key)
        self.values.pop(key, None)
        return 1

    def srem(self, key: str, value: str) -> int:
        self.srem_calls.append((key, value))
        return 1

    async def ping(self) -> bool:
        return True

    async def aclose(self) -> None:
        return None


class _FakeCursor:
    def __init__(self, rows: list[Any]) -> None:
        self.rows = rows
        self.executed: list[tuple[str, tuple[Any, ...]]] = []

    def __enter__(self) -> _FakeCursor:
        return self

    def __exit__(self, *_args: Any) -> bool:
        return False

    def execute(self, sql: str, params: tuple[Any, ...]) -> None:
        self.executed.append((sql, params))

    def fetchall(self) -> list[Any]:
        return self.rows

    @property
    def rowcount(self) -> int:
        return 0


class _FakePgConn:
    def __init__(self, rows: list[Any]) -> None:
        self._cursor = _FakeCursor(rows)
        self.commits = 0

    def cursor(self) -> _FakeCursor:
        return self._cursor

    def commit(self) -> None:
        self.commits += 1


class _FakeRegistry:
    async def owner(self, thread_id: str, tenant_id: str = "default") -> str | None:
        return "alice"

    async def threads_for_owner(
        self, owner_id: str, tenant_id: str | None = None
    ) -> list[str]:
        return ["public-1"] if owner_id == "alice" else []

    def scoped_thread_id(
        self, thread_id: str, owner_id: str, tenant_id: str = "default"
    ) -> str:
        return f"thread:scoped:{owner_id}:{thread_id}"


class _FakeLtm:
    def list_by_user(
        self, user_id: str, tenant_id: str | None = None
    ) -> list[MemoryEntry]:
        return []

    def delete_by_user(self, user_id: str, tenant_id: str | None = None) -> int:
        return 0


class _FakeRag:
    def invalidate_by_source(self, source: str) -> int:
        return 0


@pytest.mark.asyncio
async def test_rtbf_purges_actual_redis_saver_default_namespace_and_mapping() -> None:
    owner_digest = hashlib.sha256(b"alice").hexdigest()
    tenant_digest = hashlib.sha256(b"org-acme").hexdigest()
    thread_digest = hashlib.sha256(b"public-1").hexdigest()
    scoped = "thread:scoped:alice:public-1"
    mapping_key = (
        f"agentic:thread-checkpoint:{owner_digest}:{tenant_digest}:{thread_digest}"
    )
    owner_key = (
        "agentic:thread-owner:"
        + hashlib.sha256(b"org-acme\x00public-1").hexdigest()
    )
    other_tenant_owner_key = (
        "agentic:thread-owner:"
        + hashlib.sha256(b"org-other\x00public-1").hexdigest()
    )
    cache_redis = _FakeRedis(
        [
            f"agentic:checkpoint:tenant:default:{scoped}::cp1",
            f"agentic:checkpoint:writes:tenant:default:{scoped}::cp1",
            f"agentic:checkpoint:index:tenant:default:{scoped}",
            f"agentic:checkpoint:tenant:org-other:{scoped}::cp1",
            f"agentic:checkpoint:{scoped}::legacy",
            mapping_key,
            owner_key,
            other_tenant_owner_key,
        ]
    )
    pg = _FakePgConn([(scoped,)])

    with patch(
        "src.agentic.memory.data_lifecycle.get_thread_registry",
        return_value=_FakeRegistry(),
    ):
        report = await purge_user_data(
            "alice",
            "public-1",
            tenant_id="org-acme",
            pg_conn=pg,
            redis_client=cache_redis,
            long_term_store=_FakeLtm(),
            rag_cache=_FakeRag(),
        )

    assert isinstance(report, PurgeReport)
    assert f"agentic:checkpoint:tenant:default:{scoped}::cp1" in cache_redis.deleted
    assert (
        f"agentic:checkpoint:writes:tenant:default:{scoped}::cp1"
        in cache_redis.deleted
    )
    assert f"agentic:checkpoint:index:tenant:default:{scoped}" in cache_redis.deleted
    assert mapping_key in cache_redis.deleted
    assert owner_key in cache_redis.deleted
    assert f"agentic:checkpoint:tenant:org-other:{scoped}::cp1" not in cache_redis.deleted
    assert f"agentic:checkpoint:{scoped}::legacy" not in cache_redis.deleted
    assert other_tenant_owner_key not in cache_redis.deleted


def test_postgres_tenant_thread_enumeration_groups_owner_predicates() -> None:
    from src.agentic.memory import data_lifecycle

    conn = _FakePgConn([("thread:tenant-owned",)])
    assert data_lifecycle._postgres_thread_ids(conn, "alice", "org-acme") == {
        "thread:tenant-owned"
    }
    sql, params = conn._cursor.executed[0]
    # The original owner predicate must be parenthesised before ANDing the
    # tenant filter, otherwise SQL precedence leaks rows where user_id matches
    # but the checkpoint belongs to another tenant.
    assert (
        "WHERE (metadata->>'user_id' = %s OR metadata->>'owner_id' = %s) "
        "AND metadata->>'tenant_id' = %s" in sql
    )
    assert params == ("alice", "alice", "org-acme")


@pytest.mark.asyncio
async def test_checkpoint_thread_id_survives_signing_key_rotation() -> None:
    registry = ThreadRegistry()
    registry.settings = Settings(
        environment="development", checkpoint_hmac_secret="first-key"
    )
    fake_redis = _FakeRedis([])
    registry._client = AsyncMock(return_value=fake_redis)  # type: ignore[method-assign]

    first = await registry.claim("public-1", "alice", "org-acme")
    registry.settings = Settings(
        environment="development", checkpoint_hmac_secret="rotated-key"
    )
    assert await registry.checkpoint_thread_id("public-1", "alice", "org-acme") == first
    assert await registry.claim("public-1", "alice", "org-acme") == first


def test_rtbf_candidates_cover_previous_checkpoint_signing_keys() -> None:
    registry = ThreadRegistry()
    registry.settings = Settings(
        environment="development", checkpoint_hmac_secret="old-key"
    )
    legacy = registry.scoped_thread_id("public-1", "alice", "org-acme")
    registry.settings = Settings(
        environment="development",
        checkpoint_hmac_secret="new-key",
        checkpoint_hmac_previous_secrets=["old-key"],
    )
    candidates = registry.candidate_scoped_thread_ids(
        "public-1", "alice", "org-acme"
    )
    assert legacy in candidates
    assert len(candidates) == 2


# ---------------------------------------------------------------------------
# P1.4 — LTM and repo MCP tenant isolation
# ---------------------------------------------------------------------------
def test_long_term_store_separates_same_owner_by_tenant(tmp_path: Path) -> None:
    store = LongTermStore(storage_dir=tmp_path, force_sqlite=True)
    for tenant in ("org-a", "org-b", "org-c"):
        store.add_semantic(
            "shared-key",
            f"secret for {tenant}",
            metadata={"user_id": "alice", "tenant_id": tenant},
        )

    for tenant in ("org-a", "org-b", "org-c"):
        entries = store.search("secret", tenant_id=tenant)
        assert [entry.metadata["tenant_id"] for entry in entries] == [tenant]
        assert all(tenant in entry.content for entry in entries)

    assert len(store.list_by_user("alice", "org-a")) == 1
    assert store.search("secret", tenant_id="org-z") == []

    # Tenant-scoped deletion must not erase a same-owner record in another tenant.
    assert store.delete_by_user("alice", "org-a") == 1
    assert store.list_by_user("alice", "org-a") == []
    remaining = store.list_by_user("alice", "org-b")
    assert len(remaining) == 1
    assert remaining[0].metadata["tenant_id"] == "org-b"


def test_long_term_store_rejects_cross_tenant_context(tmp_path: Path) -> None:
    store = LongTermStore(storage_dir=tmp_path, force_sqlite=True)
    context_token = set_tool_execution_context(
        ToolExecutionContext(
            agent_name="planner",
            step_id="step-1",
            owner_id="alice",
            tenant_id="org-a",
        )
    )
    try:
        with pytest.raises(PermissionError, match="tenant"):
            store.add_semantic(
                "k", "v", metadata={"user_id": "alice", "tenant_id": "org-b"}
            )
        with pytest.raises(PermissionError, match="Cross-tenant"):
            store.search("k", tenant_id="org-b")
    finally:
        reset_tool_execution_context(context_token)


def test_repo_mcp_writes_are_physically_tenant_scoped() -> None:
    from src.agentic.tools.servers import repo_server
    from src.agentic.tools.servers.security import reset_mcp_tenant, set_mcp_tenant

    tenant_token = set_mcp_tenant("org-a")
    try:
        path = repo_server._validate_safe_path("data/scratch/result.txt", is_write=True)
        rel = path.relative_to(repo_server._get_workspace_root()).as_posix()
        assert rel == "data/tenants/org-a/scratch/result.txt"

        absolute = (
            repo_server._get_workspace_root() / "data" / "scratch" / "result.txt"
        )
        abs_path = repo_server._validate_safe_path(str(absolute), is_write=True)
        abs_rel = abs_path.relative_to(repo_server._get_workspace_root()).as_posix()
        assert abs_rel == "data/tenants/org-a/scratch/result.txt"

        with pytest.raises(PermissionError, match="Cross-tenant"):
            repo_server._validate_safe_path(
                "data/tenants/org-b/scratch/result.txt", is_write=True
            )
    finally:
        reset_mcp_tenant(tenant_token)


def test_repo_mcp_strict_mode_requires_tenant(monkeypatch: pytest.MonkeyPatch) -> None:
    from src.agentic.tools.servers import repo_server
    from src.agentic.tools.servers.security import reset_mcp_tenant, set_mcp_tenant

    monkeypatch.setattr(repo_server, "_is_strict", lambda: True)
    tenant_token = set_mcp_tenant(None)
    try:
        with pytest.raises(PermissionError, match="Tenant context is required"):
            repo_server._validate_safe_path("data/scratch/result.txt", is_write=True)
    finally:
        reset_mcp_tenant(tenant_token)


@pytest.mark.asyncio
async def test_mcp_middleware_requires_tenant_and_scopes_tool_context() -> None:
    from src.agentic.tools.servers import security

    observed: list[str | None] = []

    async def downstream(_scope: Any, _receive: Any, send: Any) -> None:
        observed.append(security.current_mcp_tenant())
        await security.MCPServiceAuthMiddleware._ok(send)

    middleware = security.MCPServiceAuthMiddleware(downstream)
    middleware.settings = Settings(
        environment="test", require_authentication=False
    ).model_copy(update={"environment": "production"})

    async def call(headers: list[tuple[bytes, bytes]]) -> list[dict[str, Any]]:
        sent: list[dict[str, Any]] = []
        body = b"{}"

        async def receive() -> dict[str, Any]:
            return {"type": "http.request", "body": body, "more_body": False}

        async def send(message: dict[str, Any]) -> None:
            sent.append(message)

        await middleware(
            {"type": "http", "method": "POST", "path": "/mcp", "headers": headers},
            receive,
            send,
        )
        return sent

    missing = await call([])
    assert missing[0]["status"] == 403
    assert observed == []

    invalid = await call([(b"x-tenant-id", b"Org A")])
    assert invalid[0]["status"] == 403

    allowed = await call([(b"x-tenant-id", b"org-a")])
    assert allowed[0]["status"] == 200
    assert observed == ["org-a"]
    # The request-scoped tenant must never leak into the next invocation.
    assert security.current_mcp_tenant() is None


# ---------------------------------------------------------------------------
# P1.6 — pre-auth DoS guards and bounded JWKS refresh behaviour
# ---------------------------------------------------------------------------
def test_rate_limit_runs_before_jwt_decoding(monkeypatch: pytest.MonkeyPatch) -> None:
    from src.agentic.api import middleware

    app = FastAPI()

    @app.get("/api/v1/chat/models")
    async def _models() -> dict[str, str]:
        return {"ok": "1"}

    app.add_middleware(middleware.RequestIDAndMetricsMiddleware)
    settings = Settings(environment="test", enable_token_rate_limit=False)
    monkeypatch.setattr(middleware, "_settings", settings)
    limiter = MagicMock()
    limiter.is_allowed.return_value = (False, 3)
    limiter.is_token_allowed.return_value = (True, 0)
    monkeypatch.setattr(middleware, "_rate_limiter", limiter)
    monkeypatch.setattr(
        middleware,
        "resolve_rate_limit_key",
        MagicMock(side_effect=AssertionError("JWT decoded before IP rate limit")),
    )

    response = TestClient(app).get("/api/v1/chat/models")
    assert response.status_code == 429
    assert response.headers["Retry-After"] == "3"


def test_body_cap_applies_to_non_chat_mutating_routes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from src.agentic.api import middleware

    app = FastAPI()

    @app.post("/api/v1/approvals/t1/resume")
    async def _resume() -> dict[str, str]:
        return {"ok": "1"}

    app.add_middleware(middleware.RequestIDAndMetricsMiddleware)
    settings = Settings(environment="test", enable_token_rate_limit=False)
    monkeypatch.setattr(middleware, "_settings", settings)
    limiter = MagicMock()
    limiter.is_allowed.return_value = (True, 0)
    limiter.is_token_allowed.return_value = (True, 0)
    monkeypatch.setattr(middleware, "_rate_limiter", limiter)

    oversized = b'{"data": "' + b"x" * (middleware._MAX_BODY_BYTES + 1) + b'"}'
    response = TestClient(app).post(
        "/api/v1/approvals/t1/resume",
        content=oversized,
        headers={"content-type": "application/json"},
    )
    assert response.status_code == 413


def test_jwks_client_bounds_timeout_and_refresh_storms() -> None:
    from src.agentic.api import deps

    deps._get_jwks_client.cache_clear()
    with patch("src.agentic.api.deps.jwt.PyJWKClient") as client_cls:
        deps._get_jwks_client("https://auth.example.com/.well-known/jwks.json")
        client_cls.assert_called_once_with(
            "https://auth.example.com/.well-known/jwks.json",
            cache_keys=True,
            lifespan=300,
            timeout=5.0,
            cooldown_duration=30.0,
        )
    deps._get_jwks_client.cache_clear()
