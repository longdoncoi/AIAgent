"""Tenant isolation tests for the A2A task store and outbound tenant header."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest
from a2a.server.context import ServerCallContext
from a2a.types import Task, TaskState, TaskStatus
from langchain_core.messages import AIMessage, AIMessageChunk

from src.agentic.a2a.client import A2AClient, _find_tenant_id
from src.agentic.a2a.executor import RedisTaskStore, _message_has_tool_calls
from src.agentic.a2a.tenant import normalize_tenant_id
from src.agentic.core.config import Settings


def _context(tenant_id: str) -> ServerCallContext:
    return ServerCallContext(state={"headers": {"x-tenant-id": tenant_id}})


def _task(task_id: str, tenant_id: str, output: str) -> Task:
    return Task(
        id=task_id,
        context_id=f"ctx-{tenant_id}",
        status=TaskStatus(state=TaskState.completed),
        metadata={"tenant_id": tenant_id, "output": output},
    )


def _fake_redis(kv: dict[str, str]) -> SimpleNamespace:
    return SimpleNamespace(
        set=AsyncMock(side_effect=lambda k, v, ex=None: kv.__setitem__(k, v)),
        get=AsyncMock(side_effect=lambda k: kv.get(k)),
        delete=AsyncMock(side_effect=lambda k: kv.pop(k, None)),
    )


@pytest.mark.asyncio
async def test_task_store_scopes_redis_and_fallback_by_tenant() -> None:
    kv: dict[str, str] = {}
    store = RedisTaskStore()
    with patch(
        "src.agentic.core.redis.get_async_redis_client",
        return_value=_fake_redis(kv),
    ):
        await store.save(_task("shared-task", "tenant-a", "A"), _context("tenant-a"))
        await store.save(_task("shared-task", "tenant-b", "B"), _context("tenant-b"))

        assert set(kv) == {
            "agentic:a2a:task:tenant:tenant-a:shared-task",
            "agentic:a2a:task:tenant:tenant-b:shared-task",
        }

        loaded_a = await store.get("shared-task", _context("tenant-a"))
        loaded_b = await store.get("shared-task", _context("tenant-b"))
        assert loaded_a is not None and loaded_a.metadata is not None
        assert loaded_b is not None and loaded_b.metadata is not None
        assert loaded_a.metadata["output"] == "A"
        assert loaded_b.metadata["output"] == "B"

        # A third tenant cannot read either task, even with the exact task id.
        assert await store.get("shared-task", _context("tenant-c")) is None

        # Force the Redis path to miss; the local fallback must remain isolated.
        kv.clear()
        fallback_a = await store.get("shared-task", _context("tenant-a"))
        fallback_b = await store.get("shared-task", _context("tenant-b"))
        assert fallback_a is not None and fallback_a.id == "shared-task"
        assert fallback_b is not None and fallback_b.id == "shared-task"
        assert fallback_a.metadata["output"] == "A"
        assert fallback_b.metadata["output"] == "B"


@pytest.mark.asyncio
async def test_task_store_rejects_cross_tenant_metadata_and_missing_tenant() -> None:
    kv: dict[str, str] = {}
    store = RedisTaskStore()
    with patch(
        "src.agentic.core.redis.get_async_redis_client",
        return_value=_fake_redis(kv),
    ):
        # A task claiming tenant-b cannot be written under tenant-a's namespace.
        await store.save(_task("spoofed", "tenant-b", "B"), _context("tenant-a"))
        assert kv == {}
        assert await store.get("spoofed", _context("tenant-a")) is None

        # Strict environments fail closed when the caller omits tenant context.
        with patch("src.agentic.a2a.task_store.is_strict_env", return_value=True):
            await store.save(_task("no-tenant", "tenant-a", "A"))
            assert kv == {}
            assert await store.get("no-tenant", None) is None


def test_client_sends_tenant_header_and_extracts_it_from_rpc_payload() -> None:
    client = A2AClient()
    client.settings = Settings(environment="test", s2s_internal_token="internal-token")

    headers = client._build_headers("tenant-a")
    assert headers["X-Tenant-ID"] == "tenant-a"
    assert "X-Tenant-ID" not in client._build_headers("")
    assert "X-Tenant-ID" not in client._build_headers("bad\r\nheader")
    assert client._build_headers("Tenant-A")["X-Tenant-ID"] == "tenant-a"

    # Tenant ids become Redis key components: reject glob/path/control chars.
    for bad in ("../other", "tenant:*", "tenant a", "tenant\x00b", "x" * 129):
        assert normalize_tenant_id(bad) == ""
        assert "X-Tenant-ID" not in client._build_headers(bad)

    assert (
        _find_tenant_id(
            {"params": {"message": {"metadata": {"tenant_id": "tenant-a"}}}}
        )
        == "tenant-a"
    )


class _RaisingRedis:
    def __init__(self, **errors: Exception) -> None:
        self._errors = errors
        self.calls: list[tuple[str, tuple, dict]] = []

    def _call(self, name: str, *args: object, **kwargs: object) -> object:
        self.calls.append((name, args, kwargs))
        error = self._errors.get(name)
        if error is not None:
            raise error
        return None

    async def set(self, *args: object, **kwargs: object) -> object:
        return self._call("set", *args, **kwargs)

    async def get(self, *args: object, **kwargs: object) -> object:
        return self._call("get", *args, **kwargs)

    async def delete(self, *args: object, **kwargs: object) -> object:
        return self._call("delete", *args, **kwargs)


def test_normalize_tenant_id_accepts_bounded_identifiers() -> None:
    assert normalize_tenant_id(None) == ""
    assert normalize_tenant_id("  Tenant-A  ") == "tenant-a"
    assert normalize_tenant_id("a") == "a"
    assert normalize_tenant_id("a" * 128) == "a" * 128
    assert normalize_tenant_id("org_1.team-x") == "org_1.team-x"
    assert normalize_tenant_id("a" * 129) == ""
    assert normalize_tenant_id("_leading") == ""
    assert normalize_tenant_id("") == ""
    assert normalize_tenant_id("tenant\x00b") == ""
    assert normalize_tenant_id("../other") == ""


def test_message_tool_call_detection_handles_react_shapes() -> None:
    assert _message_has_tool_calls(None) is False
    assert _message_has_tool_calls(AIMessage(content="plain answer")) is False
    assert _message_has_tool_calls(AIMessageChunk(content="draft")) is False
    assert _message_has_tool_calls(SimpleNamespace(tool_calls=[{"name": "t"}])) is True
    assert (
        _message_has_tool_calls(SimpleNamespace(tool_call_chunks=[{"name": "t"}]))
        is True
    )
    # ``on_chat_model_end`` may deliver a batched generation wrapper.
    inner = SimpleNamespace(tool_calls=[{"name": "lookup"}])
    assert _message_has_tool_calls(SimpleNamespace(generations=[[SimpleNamespace(message=inner)]])) is True
    assert (
        _message_has_tool_calls(
            SimpleNamespace(generations=[SimpleNamespace(message=AIMessage(content="done"))])
        )
        is False
    )
    assert _message_has_tool_calls(SimpleNamespace(generations=[])) is False


@pytest.mark.asyncio
async def test_task_store_tenant_parsing_and_client_resolution() -> None:
    store = RedisTaskStore()
    assert store._tenant(None) == "__unscoped__"
    assert store._tenant(SimpleNamespace(state=[])) == "__unscoped__"
    assert store._tenant(ServerCallContext(state={"tenant_id": "Tenant-Direct"})) == "tenant-direct"
    assert (
        store._tenant(
            ServerCallContext(state={"headers": {"X-Tenant-ID": "Tenant-Header"}})
        )
        == "tenant-header"
    )
    assert store._tenant(ServerCallContext(state={"headers": []})) == "__unscoped__"
    assert (
        store._tenant(ServerCallContext(state={"headers": {"X-Tenant-ID": "bad id"}}))
        == "__unscoped__"
    )

    with patch(
        "src.agentic.a2a.task_store.get_settings",
        return_value=SimpleNamespace(redis_url="", redis_state_url=""),
    ):
        assert store._client() is None
    with patch(
        "src.agentic.a2a.task_store.get_settings",
        return_value=SimpleNamespace(redis_url="redis://cache", redis_state_url=""),
    ), patch(
        "src.agentic.core.redis.get_async_redis_client",
        side_effect=RuntimeError("unavailable"),
    ):
        assert store._client() is None

    # A cached client is used directly for deletes (including legacy unscoped).
    redis = _RaisingRedis()
    with patch.object(store, "_client", return_value=redis):
        await store.delete("task-1", _context("tenant-a"))
        assert redis.calls == [
            ("delete", ("agentic:a2a:task:tenant:tenant-a:task-1",), {})
        ]

        with patch("src.agentic.a2a.task_store.is_strict_env", return_value=False):
            await store.delete("task-2", None)
        assert redis.calls[-2:] == [
            ("delete", ("agentic:a2a:task:tenant:__unscoped__:task-2",), {}),
            ("delete", ("agentic:a2a:task:task-2",), {}),
        ]


@pytest.mark.asyncio
async def test_task_store_redis_branches_and_fallback_rewrite() -> None:
    kv: dict[str, bytes | str] = {}
    redis = SimpleNamespace(
        set=AsyncMock(side_effect=lambda k, v, ex=None: kv.__setitem__(k, v)),
        get=AsyncMock(side_effect=lambda k: kv.get(k)),
        delete=AsyncMock(side_effect=lambda k: kv.pop(k, None)),
    )
    store = RedisTaskStore()
    with patch.object(store, "_client", return_value=redis):
        task = _task("task-1", "tenant-a", "A")
        kv[store._redis_key("task-1", "tenant-a")] = task.model_dump_json().encode()
        loaded = await store.get("task-1", _context("tenant-a"))
        assert loaded is not None and loaded.metadata["output"] == "A"

        # A tampered payload whose metadata names another tenant is rejected.
        kv[store._redis_key("task-1", "tenant-a")] = _task(
            "task-1", "tenant-b", "B"
        ).model_dump_json()
        assert await store.get("task-1", _context("tenant-a")) is None

        # Redis errors must degrade to the tenant-scoped in-process fallback.
        failing = _RaisingRedis(get=RuntimeError("down"))
        with patch.object(store, "_client", return_value=failing):
            await store.save(task, _context("tenant-a"))
            fallback = await store.get("task-1", _context("tenant-a"))
        assert fallback is not None and fallback.id == "task-1"

        # Delete failures are logged but never crash the request path.
        with patch.object(store, "_client", return_value=_RaisingRedis(delete=RuntimeError("down"))):
            await store.delete("task-1", _context("tenant-a"))


@pytest.mark.asyncio
async def test_task_store_strict_missing_tenant_blocks_every_operation() -> None:
    store = RedisTaskStore()
    with patch("src.agentic.a2a.task_store.is_strict_env", return_value=True):
        await store.save(_task("t", "tenant-a", "A"), None)
        assert await store.get("t", None) is None
        await store.delete("t", None)


def test_find_tenant_id_walks_lists_and_tuples() -> None:
    assert _find_tenant_id({"params": [{"metadata": {"other": 1}}]}) == ""
    assert (
        _find_tenant_id(
            {"params": ([{"metadata": {"tenant_id": "list-tenant"}}],)}
        )
        == "list-tenant"
    )
    assert _find_tenant_id("plain") == ""
