"""Branch coverage for the tenant-aware distributed thread registry."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, patch

import pytest

from src.agentic.memory.thread_registry import (
    ThreadOwnershipError,
    ThreadRegistry,
    ThreadRegistryUnavailable,
)


def _registry(environment: str = "test", **overrides: Any) -> ThreadRegistry:
    registry = ThreadRegistry()
    settings: dict[str, Any] = {
        "environment": environment,
        "checkpoint_signing_key": "test-signing-key",
        "checkpoint_signing_keys": ("test-signing-key",),
        "redis_url": "redis://cache:6379/0",
        "redis_state_url": "redis://state:6379/0",
    }
    settings.update(overrides)
    registry.settings = SimpleNamespace(**settings)
    return registry


class FakeRedis:
    def __init__(self) -> None:
        self.kv: dict[str, Any] = {}
        self.sets: dict[str, set[Any]] = {}
        self.fail: dict[str, Exception] = {}
        self.closed = False
        self.expires: list[tuple[str, int]] = []

    def _raise(self, operation: str) -> None:
        error = self.fail.get(operation)
        if error is not None:
            raise error

    async def set(self, key: str, value: Any, *, nx: bool = False, ex: int | None = None) -> bool:
        self._raise("set")
        if nx and key in self.kv:
            return False
        self.kv[key] = value
        return True

    async def get(self, key: str) -> Any:
        self._raise("get")
        return self.kv.get(key)

    async def expire(self, key: str, seconds: int) -> bool:
        self._raise("expire")
        self.expires.append((key, seconds))
        return True

    async def sadd(self, key: str, member: str) -> int:
        self._raise("sadd")
        self.sets.setdefault(key, set()).add(member)
        return 1

    async def smembers(self, key: str) -> set[Any]:
        self._raise("smembers")
        return set(self.sets.get(key, set()))

    async def aclose(self) -> None:
        self._raise("aclose")
        self.closed = True


@pytest.mark.asyncio
async def test_client_reuses_cached_and_builds_dev_clients() -> None:
    cached = FakeRedis()
    registry = _registry(environment="development")
    registry._redis = cached
    assert await registry._client() is cached

    created = FakeRedis()
    created.ping = AsyncMock()
    registry = _registry(environment="development")
    with patch("redis.asyncio.from_url", return_value=created) as factory:
        assert await registry._client() is created
        assert registry._redis is created
        assert factory.call_args.args[0] == "redis://state:6379/0"

    broken = FakeRedis()
    broken.ping = AsyncMock(side_effect=ConnectionError("down"))
    registry = _registry(environment="development")
    with patch("redis.asyncio.from_url", return_value=broken):
        assert await registry._client() is None

    strict = _registry(environment="production")
    with patch("redis.asyncio.from_url", return_value=broken):
        with pytest.raises(ThreadRegistryUnavailable, match="unavailable"):
            await strict._client()


@pytest.mark.asyncio
async def test_claim_redis_success_and_ownership_conflict() -> None:
    redis = FakeRedis()
    registry = _registry(environment="development")
    registry._redis = redis
    scoped = await registry.claim("thread-1", "alice", "Org-A")
    assert scoped == registry.scoped_thread_id("thread-1", "alice", "Org-A")
    assert redis.kv[registry._key("thread-1", "Org-A")] == "alice"
    assert redis.sets[registry._owner_index_key("alice")] == {"thread-1"}

    # Existing claim owned by the same principal (bytes response) is refreshed.
    redis.kv[registry._key("thread-2", "org-a")] = b"alice"
    assert await registry.claim("thread-2", "alice", "org-a") == registry.scoped_thread_id(
        "thread-2", "alice", "org-a"
    )

    redis.kv[registry._key("thread-3", "org-a")] = "bob"
    with pytest.raises(ThreadOwnershipError, match="another principal"):
        await registry.claim("thread-3", "alice", "org-a")


@pytest.mark.asyncio
async def test_claim_redis_pipeline_success() -> None:
    redis = FakeRedis()

    class Pipeline:
        def __init__(self) -> None:
            self.operations: list[tuple[str, str, Any]] = []

        def sadd(self, key: str, member: str) -> Pipeline:
            self.operations.append(("sadd", key, member))
            return self

        def expire(self, key: str, seconds: int) -> Pipeline:
            self.operations.append(("expire", key, seconds))
            return self

        def set(self, key: str, value: str, *, nx: bool, ex: int) -> Pipeline:
            self.operations.append(("set", key, value))
            return self

        async def execute(self) -> list[object]:
            return [True, True, True, True, True]

    redis.pipeline = lambda: Pipeline()  # type: ignore[attr-defined]
    registry = _registry(environment="development")
    registry._redis = redis

    scoped = await registry.claim("thread-pipeline", "alice")
    assert scoped == registry.scoped_thread_id("thread-pipeline", "alice")


@pytest.mark.asyncio
async def test_claim_degrades_locally_or_fails_closed() -> None:
    redis = FakeRedis()
    redis.fail["set"] = ConnectionError("down")
    registry = _registry(environment="development")
    registry._redis = redis
    assert await registry.claim("thread-1", "alice") == registry.scoped_thread_id(
        "thread-1", "alice"
    )
    assert redis.closed is True
    assert registry._redis is None
    with pytest.raises(ThreadOwnershipError):
        await registry.claim("thread-1", "bob")

    strict = _registry(environment="staging")
    strict._redis = FakeRedis()
    strict._redis.fail["set"] = ConnectionError("down")
    with pytest.raises(ThreadRegistryUnavailable, match="claim"):
        await strict.claim("thread-2", "alice")
    assert strict._redis is None


@pytest.mark.asyncio
async def test_owner_paths_and_failure_fallback() -> None:
    redis = FakeRedis()
    registry = _registry(environment="development")
    registry._client = AsyncMock(return_value=redis)
    redis.kv[registry._key("thread-1")] = b"alice"
    redis.kv[registry._key("thread-2")] = "bob"

    assert await registry.owner("thread-1") == "alice"
    assert await registry.owner("thread-2") == "bob"
    assert await registry.owner("thread-3") is None

    local = _registry(environment="test")
    local._owners[local._registry_id("thread-4", "default")] = "carol"
    assert await local.owner("thread-4") == "carol"

    redis.fail["get"] = ConnectionError("down")
    registry._owners[registry._registry_id("thread-5", "default")] = "dave"
    assert await registry.owner("thread-5") == "dave"

    strict = _registry(environment="production")
    strict._redis = FakeRedis()
    strict._redis.fail["get"] = ConnectionError("down")
    with pytest.raises(ThreadRegistryUnavailable, match="owner"):
        await strict.owner("thread-6")


@pytest.mark.asyncio
async def test_threads_for_owner_scopes_tenant_and_falls_back() -> None:
    redis = FakeRedis()
    registry = _registry(environment="development")
    registry._redis = redis
    redis.sets[registry._owner_index_key("alice")] = {b"thread-1", "thread-2"}
    redis.kv[registry._key("thread-1", "org-a")] = b"alice"
    redis.kv[registry._key("thread-2", "org-a")] = "bob"

    assert set(await registry.threads_for_owner("alice")) == {"thread-1", "thread-2"}
    assert await registry.threads_for_owner("alice", "org-a") == ["thread-1"]

    registry._client = AsyncMock(side_effect=[redis, None])
    redis.fail["smembers"] = ConnectionError("down")
    registry._owner_threads["alice"] = {"thread-3"}
    registry._owners[registry._registry_id("thread-3", "org-a")] = "alice"
    assert await registry.threads_for_owner("alice", "org-a") == ["thread-3"]

    strict = _registry(environment="production")
    strict._redis = FakeRedis()
    strict._redis.fail["smembers"] = ConnectionError("down")
    with pytest.raises(ThreadRegistryUnavailable, match="owner index"):
        await strict.threads_for_owner("alice")

    local = _registry(environment="test")
    local._owner_threads["alice"] = {"thread-9"}
    assert await local.threads_for_owner("alice") == ["thread-9"]


@pytest.mark.asyncio
async def test_forget_local_tenant_composite_and_owner_cleanup() -> None:
    registry = _registry()
    registry._owners = {
        registry._registry_id("thread-1", "org-a"): "alice",
        registry._registry_id("thread-1", "org-b"): "bob",
        "thread:digest": "alice",
        registry._registry_id("thread-2", "org-a"): "alice",
    }
    registry._owner_threads = {
        "alice": {"thread-1", "thread:digest", "thread-2"},
        "bob": {"thread-1"},
    }

    await registry.forget_local(thread_ids={"thread-1"}, tenant_id="org-a")
    assert registry._registry_id("thread-1", "org-a") not in registry._owners
    assert registry._registry_id("thread-1", "org-b") in registry._owners
    assert registry._registry_id("thread-2", "org-a") in registry._owners

    await registry.forget_local(thread_ids={"thread-1"})
    assert registry._registry_id("thread-1", "org-b") not in registry._owners
    assert "thread-1" not in registry._owner_threads["alice"]

    await registry.forget_local(thread_ids={"thread:digest"})
    assert "thread:digest" not in registry._owners

    # Scoped purge of a composite checkpoint id must not keep the bare alias.
    registry._owners = {"thread:scoped": "alice", "org-a\x00thread-9": "alice"}
    registry._owner_threads = {"alice": {"thread:scoped", "org-a\x00thread-9"}}
    await registry.forget_local(thread_ids={"thread:scoped"}, tenant_id="org-a")
    await registry.forget_local(thread_ids={"org-a\x00thread-9"})
    assert registry._owners == {}

    # Composite keys and owner-wide cleanup remove every owned mapping.
    registry._owners = {
        "org-a\x00thread-3": "alice",
        "thread-3": "alice",
        "thread-keep": "bob",
    }
    registry._owner_threads = {"alice": {"org-a\x00thread-3", "thread-3"}}
    await registry.forget_local(owner_id="alice")
    assert registry._owners == {"thread-keep": "bob"}
    assert "alice" not in registry._owner_threads

    # Covers the composite owner-thread key branch separately.
    registry._owners = {"org-a\x00thread-4": "alice"}
    registry._owner_threads = {"alice": {"org-a\x00thread-4"}}
    await registry.forget_local(owner_id="alice")
    assert registry._owners == {}


@pytest.mark.asyncio
async def test_forget_local_owner_suffix_and_stale_entries() -> None:
    registry = _registry()
    registry._owners = {
        "thread-5": "alice",
        "org-a\x00thread-5": "alice",
        "thread-keep": "bob",
    }
    registry._owner_threads = {"alice": {"thread-5"}}
    await registry.forget_local(owner_id="alice")
    assert registry._owners == {"thread-keep": "bob"}

    # Stale reverse-index entries are removed even when no reverse key matches.
    registry._owners = {"orphan-key": "alice"}
    registry._owner_threads = {}
    await registry.forget_local(owner_id="alice")
    assert registry._owners == {}


def test_scoped_ids_rotate_keys_and_normalize_tenants() -> None:
    registry = _registry(
        checkpoint_signing_key="k1",
        checkpoint_signing_keys=("k1", "k2", "k1"),
    )
    candidates = registry.candidate_scoped_thread_ids("thread-1", "alice", " Org-A ")
    assert len(candidates) == 2
    assert candidates[0] == registry.scoped_thread_id("thread-1", "alice", "org-a")

    legacy = _registry()
    del legacy.settings.checkpoint_signing_keys
    assert legacy.candidate_scoped_thread_ids("thread-1", "alice") == [
        legacy.scoped_thread_id("thread-1", "alice")
    ]


@pytest.mark.asyncio
async def test_handle_redis_failure_closes_once_and_raises_when_strict() -> None:
    registry = _registry(environment="development")
    stale = FakeRedis()
    failing = FakeRedis()
    registry._redis = stale
    failing.fail["aclose"] = RuntimeError("close failed")
    await registry._handle_redis_failure("claim", failing, ConnectionError("down"))
    assert registry._redis is stale

    strict = _registry(environment="production")
    strict._redis = failing
    failing.fail.pop("aclose", None)
    with pytest.raises(ThreadRegistryUnavailable):
        await strict._handle_redis_failure("claim", failing, ConnectionError("down"))
    assert strict._redis is None


@pytest.mark.asyncio
async def test_aclose_releases_client_and_is_idempotent() -> None:
    registry = _registry(environment="development")
    redis = FakeRedis()
    registry._redis = redis
    await registry.aclose()
    assert redis.closed is True
    assert registry._redis is None
    await registry.aclose()
