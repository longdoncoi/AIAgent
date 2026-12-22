"""Regression tests for the 2026-12-21 Go-Live review P2 fixes."""

from __future__ import annotations

import asyncio
import json
import signal
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
import yaml
from fastapi import FastAPI

from src.agentic.api import queue as queue_mod
from src.agentic.api.queue import ChatExecutionQueue, QueueTicket, QueueTimeoutError
from src.agentic.core.config import Settings

ROOT = Path(__file__).resolve().parents[2]
K8S = ROOT / "deploy" / "k8s"


# ---------------------------------------------------------------------------
# 1. Queue Redis backoff, mode selection, and deadline preservation
# ---------------------------------------------------------------------------


def _queue_settings(**overrides: object) -> SimpleNamespace:
    values: dict[str, object] = {
        "chat_queue_backend": "auto",
        "enable_redis_rate_limit": False,
        "use_redis_checkpoint": False,
        "environment": "development",
        "chat_queue_enabled": True,
        "chat_max_concurrent_executions": 2,
        "chat_max_queue_depth": 5,
        "chat_queue_wait_timeout_seconds": 1.0,
        "chat_queue_heartbeat_interval_seconds": 1.0,
        "max_execution_timeout_seconds": 60,
        "chat_async_job_ttl_seconds": 3600,
    }
    values.update(overrides)
    return SimpleNamespace(**values)


def _queue_with_settings(
    monkeypatch: pytest.MonkeyPatch, **overrides: object
) -> tuple[ChatExecutionQueue, SimpleNamespace]:
    settings = _queue_settings(**overrides)
    monkeypatch.setattr(queue_mod, "get_settings", lambda: settings)
    return ChatExecutionQueue(), settings


def test_queue_use_redis_mode_and_distributed_backend(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    queue, settings = _queue_with_settings(monkeypatch)
    assert queue._use_redis() is False
    assert queue.uses_distributed_backend() is False

    settings.enable_redis_rate_limit = True
    assert queue._use_redis() is True
    assert queue.uses_distributed_backend() is True

    settings.chat_queue_enabled = False
    assert queue.uses_distributed_backend() is False
    settings.chat_queue_enabled = True

    settings.enable_redis_rate_limit = False
    settings.use_redis_checkpoint = True
    assert queue._use_redis() is True

    settings.use_redis_checkpoint = False
    settings.chat_queue_backend = "redis"
    assert queue._use_redis() is True

    settings.chat_queue_backend = "local"
    assert queue._use_redis() is False

    settings.chat_queue_backend = "auto"
    settings.environment = "production"
    assert queue._use_redis() is True

    injected, injected_settings = _queue_with_settings(
        monkeypatch, chat_queue_backend="local"
    )
    injected._redis = object()  # type: ignore[assignment]
    assert injected._use_redis() is False
    injected_settings.chat_queue_backend = "auto"
    assert injected._use_redis() is True

    injected_local = ChatExecutionQueue(local_only=True)
    injected_settings.environment = "production"
    assert injected_local._use_redis() is False


@pytest.mark.asyncio
async def test_queue_wait_step_uses_jittered_capped_redis_backoff(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    queue, _settings = _queue_with_settings(
        monkeypatch, chat_queue_backend="redis"
    )
    delays: list[float] = []

    async def _fake_sleep(delay: float) -> None:
        delays.append(delay)

    monkeypatch.setattr(queue_mod.asyncio, "sleep", _fake_sleep)

    monkeypatch.setattr(queue_mod.random, "random", lambda: 0.0)
    await queue._wait_step("ticket", 5.0, attempt=0)
    assert delays[-1] == pytest.approx(0.025)

    monkeypatch.setattr(queue_mod.random, "random", lambda: 0.5)
    await queue._wait_step("ticket", 5.0, attempt=2)
    assert delays[-1] == pytest.approx(0.15)

    monkeypatch.setattr(queue_mod.random, "random", lambda: 0.0)
    await queue._wait_step("ticket", 5.0, attempt=10)
    assert delays[-1] == pytest.approx(0.5)

    monkeypatch.setattr(queue_mod.random, "random", lambda: 1.0)
    await queue._wait_step("ticket", 5.0, attempt=12)
    assert delays[-1] == pytest.approx(1.0)

    await queue._wait_step("ticket", 0.2, attempt=12)
    assert delays[-1] == pytest.approx(0.2)

    before = len(delays)
    await queue._wait_step("ticket", 0.0, attempt=0)
    assert len(delays) == before

    local_queue = ChatExecutionQueue(local_only=True, wait_timeout_seconds=0.5)
    assert local_queue._use_redis() is False
    event = asyncio.Event()
    event.set()
    local_queue._local_wait_events["local-ticket"] = event
    before = len(delays)
    await local_queue._wait_step("local-ticket", 1.0, attempt=4)
    assert len(delays) == before
    assert not event.is_set()
    await local_queue._wait_step("missing-ticket", 0.01, attempt=0)
    assert delays[-1] == pytest.approx(0.01)


@pytest.mark.asyncio
async def test_queue_acquire_slot_preserves_deadline_and_releases_on_timeout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    queue, _settings = _queue_with_settings(monkeypatch)
    clock = SimpleNamespace(now=100.0)
    monkeypatch.setattr(
        queue_mod,
        "time",
        SimpleNamespace(monotonic=lambda: clock.now, time=lambda: 0.0),
    )

    waits: list[tuple[float, int]] = []

    async def _wait_step(
        _ticket_id: str, step_timeout: float, *, attempt: int = 0
    ) -> None:
        waits.append((step_timeout, attempt))
        clock.now += step_timeout + 0.05

    monkeypatch.setattr(queue, "_wait_step", _wait_step)
    monkeypatch.setattr(
        queue, "_try_acquire_once", AsyncMock(return_value=(0, 1))
    )
    released = AsyncMock()
    monkeypatch.setattr(queue, "_release_ticket", released)

    with pytest.raises(QueueTimeoutError):
        await queue.acquire_slot(timeout_seconds=0.5)

    assert waits == [(pytest.approx(0.5), 0)]
    released.assert_awaited_once()

    clock.now = 200.0
    waits.clear()
    released.reset_mock()
    monkeypatch.setattr(
        queue, "_try_acquire_once", AsyncMock(side_effect=[(0, 1), (1, 0)])
    )

    async def _short_wait(
        _ticket_id: str, step_timeout: float, *, attempt: int = 0
    ) -> None:
        waits.append((step_timeout, attempt))
        clock.now += 0.1

    monkeypatch.setattr(queue, "_wait_step", _short_wait)
    ticket = await queue.acquire_slot(timeout_seconds=0.5)
    assert isinstance(ticket, QueueTicket)
    assert ticket.waited_seconds == pytest.approx(0.1)
    assert waits == [(pytest.approx(0.5), 0)]
    released.assert_not_awaited()


# ---------------------------------------------------------------------------
# 2. Dedicated worker process and runtime allowlist
# ---------------------------------------------------------------------------


def test_runtime_entrypoint_worker_allowlist(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from src.agentic import runtime_entrypoint

    calls: list[str] = []
    module = SimpleNamespace(main=lambda: calls.append("main"))
    imported: list[str] = []

    def _import(name: str) -> object:
        imported.append(name)
        return module

    monkeypatch.setattr(runtime_entrypoint.importlib, "import_module", _import)
    monkeypatch.delenv("CHAT_WORKER_MODULE", raising=False)
    runtime_entrypoint.main(["worker"])
    assert imported == ["src.agentic.api.worker_main"]
    assert calls == ["main"]

    monkeypatch.setenv("CHAT_WORKER_MODULE", "evil.worker")
    with pytest.raises(SystemExit) as exc:
        runtime_entrypoint.main(["worker"])
    assert "runtime module is not allowlisted: evil.worker" in str(exc.value)
    assert calls == ["main"]


@pytest.mark.asyncio
async def test_worker_main_rejects_wrong_role_or_disabled_queue(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import src.agentic.api.worker_main as worker_main

    settings = SimpleNamespace(
        service_role="api", chat_queue_enabled=True, environment="development"
    )
    monkeypatch.setattr(worker_main, "get_settings", lambda: settings)
    with pytest.raises(RuntimeError, match="SERVICE_ROLE=worker"):
        await worker_main.run_worker()

    settings.service_role = "worker"
    settings.chat_queue_enabled = False
    with pytest.raises(RuntimeError, match="chat_queue_enabled"):
        await worker_main.run_worker()


@pytest.mark.asyncio
async def test_worker_main_run_worker_lifecycle(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import src.agentic.api.worker_main as worker_main

    settings = SimpleNamespace(
        service_role="worker",
        chat_queue_enabled=True,
        environment="development",
        use_postgres_checkpoint=False,
        auto_run_migrations=False,
        redis_state_url="redis://state:6379/0",
    )
    monkeypatch.setattr(worker_main, "get_settings", lambda: settings)
    monkeypatch.setenv("CHAT_WORKER_HEALTH_PORT", "9111")
    monkeypatch.setattr(worker_main, "register_postgres_pool_provider", MagicMock())
    monkeypatch.setattr(worker_main, "register_temporal_client_provider", MagicMock())
    monkeypatch.setattr(worker_main, "register_mcp_manager_provider", MagicMock())
    monkeypatch.setattr("src.agentic.observability.tracing.configure_tracing", MagicMock())

    events: list[str] = []
    ready_state: dict[str, object] = {}

    class _HealthServer:
        def close(self) -> None:
            events.append("health.close")

        async def wait_closed(self) -> None:
            events.append("health.wait_closed")

    async def _start_health(
        ready_flag: dict[str, bool], port: int = 9106
    ) -> _HealthServer:
        ready_state["flag"] = ready_flag
        events.append(f"health.start:{port}")
        return _HealthServer()

    monkeypatch.setattr(worker_main, "_start_health_server", _start_health)

    pool_instances: list[object] = []

    class _Pool:
        def __init__(self, **kwargs: object) -> None:
            self.kwargs = kwargs
            pool_instances.append(self)

        async def start(self) -> None:
            events.append("pool.start")

        async def stop(self) -> None:
            events.append("pool.stop")

    monkeypatch.setattr(
        "src.agentic.api.queue_worker.ChatAsyncWorkerPool", lambda **kw: _Pool(**kw)
    )

    fake_queue = SimpleNamespace(aclose=AsyncMock())
    monkeypatch.setattr("src.agentic.api.queue.get_chat_queue", lambda: fake_queue)

    fake_checkpointer = object()
    graph = MagicMock()

    async def _init_checkpointer() -> object:
        events.append("checkpointer")
        return fake_checkpointer

    def _get_graph(*, checkpointer: object = None) -> MagicMock:
        events.append("graph")
        assert checkpointer is fake_checkpointer
        return graph

    monkeypatch.setattr(
        "src.agentic.memory.short_term.initialize_checkpointer", _init_checkpointer
    )
    monkeypatch.setattr("src.agentic.orchestrator.graph.get_supervisor_graph", _get_graph)

    class _StopEvent:
        def set(self) -> None:
            events.append("stop.set")

        async def wait(self) -> None:
            events.append("stop.wait")

    class _FakeLoop:
        def __init__(self) -> None:
            self.handlers: list[object] = []

        def add_signal_handler(self, sig: object, _cb: object) -> None:
            self.handlers.append(sig)

    fake_loop = _FakeLoop()
    monkeypatch.setattr(
        worker_main,
        "asyncio",
        SimpleNamespace(
            Event=_StopEvent, get_running_loop=lambda: fake_loop
        ),
    )

    closer_calls: list[str] = []

    async def _closer_one() -> None:
        closer_calls.append("one")

    async def _closer_two() -> None:
        closer_calls.append("two")
        raise RuntimeError("closer failed")

    monkeypatch.setattr(
        worker_main,
        "_CLOSERS",
        (("one", _closer_one), ("two", _closer_two)),
    )

    await worker_main.run_worker()

    assert events.index("health.start:9111") < events.index("checkpointer")
    assert events.index("checkpointer") < events.index("graph")
    assert events.index("graph") < events.index("pool.start")
    assert events.index("pool.start") < events.index("stop.wait")
    assert events.index("stop.wait") < events.index("pool.stop")
    assert events.index("pool.stop") < events.index("health.close")
    assert events.index("health.close") < events.index("health.wait_closed")
    assert fake_loop.handlers == [signal.SIGINT, signal.SIGTERM]
    assert ready_state["flag"] == {"ready": False}
    assert closer_calls == ["one", "two"]
    fake_queue.aclose.assert_awaited_once()
    assert pool_instances
    pool = pool_instances[0]
    assert pool.kwargs["queue"] is fake_queue
    assert pool.kwargs["graph_getter"]() is graph
    assert callable(pool.kwargs["guardrails_getter"])


@pytest.mark.asyncio
async def test_worker_main_strict_fails_when_migrations_not_at_head(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import src.agentic.api.worker_main as worker_main

    settings = SimpleNamespace(
        service_role="worker",
        chat_queue_enabled=True,
        environment="production",
        use_postgres_checkpoint=True,
        auto_run_migrations=False,
        redis_state_url="redis://state:6379/0",
    )
    monkeypatch.setattr(worker_main, "get_settings", lambda: settings)
    monkeypatch.setattr(worker_main, "register_postgres_pool_provider", MagicMock())
    monkeypatch.setattr(worker_main, "register_temporal_client_provider", MagicMock())
    monkeypatch.setattr(worker_main, "register_mcp_manager_provider", MagicMock())
    monkeypatch.setattr("src.agentic.observability.tracing.configure_tracing", MagicMock())

    verified: list[str] = []
    monkeypatch.setattr(
        "src.agentic.core.redis.verify_state_redis_policy",
        lambda url: verified.append(url),
    )
    monkeypatch.setattr(
        "src.agentic.memory.migrations.check_database_migrations", lambda: False
    )

    health = SimpleNamespace(close=MagicMock(), wait_closed=AsyncMock())
    monkeypatch.setattr(
        worker_main, "_start_health_server", AsyncMock(return_value=health)
    )
    fake_queue = SimpleNamespace(aclose=AsyncMock())
    monkeypatch.setattr("src.agentic.api.queue.get_chat_queue", lambda: fake_queue)
    closer = AsyncMock()
    monkeypatch.setattr(worker_main, "_CLOSERS", (("closer", closer),))

    with pytest.raises(RuntimeError, match="not at Alembic head"):
        await worker_main.run_worker()

    assert verified == ["redis://state:6379/0"]
    health.close.assert_called_once()
    health.wait_closed.assert_awaited_once()
    closer.assert_awaited_once()
    fake_queue.aclose.assert_awaited_once()


def _strict_worker_settings_kwargs(**overrides: object) -> dict[str, object]:
    values: dict[str, object] = {
        "environment": "production",
        "service_role": "worker",
        "require_authentication": True,
        "jwt_algorithm": "RS256",
        "jwt_allowed_algorithms": ["RS256"],
        "s2s_internal_token": "t" * 20,
        "checkpoint_hmac_secret": "prod-checkpoint-hmac-secret-32chars",
        "use_postgres_checkpoint": True,
        "postgres_uri": "postgresql://u:p@pgbouncer:5432/db",
        "approval_private_key": "AAECAwQFBgcICQoLDA0ODxAREhMUFRYXGBkaGxwdHh8",
        "qdrant_api_key": "q",
        "neo4j_password": "prod-neo4j-test-secret",
        "litellm_api_key": "sk-prod-test-key",
        "enable_redis_rate_limit": True,
        "redis_url": "redis://redis-cache:6379/0",
        "redis_state_url": "redis://redis-state:6379/0",
    }
    values.update(overrides)
    return values


def test_strict_worker_settings_require_durable_security_config() -> None:
    settings = Settings(**_strict_worker_settings_kwargs())
    assert settings.service_role == "worker"
    assert settings.use_postgres_checkpoint is True
    assert settings.use_remote_mcp is True

    cases: list[tuple[dict[str, object], str]] = [
        ({"approval_private_key": None}, "approval_private_key"),
        ({"use_postgres_checkpoint": False}, "use_postgres_checkpoint"),
        ({"use_remote_mcp": False}, "use_remote_mcp"),
        ({"litellm_api_key": "sk-dummy-key"}, "litellm_api_key"),
    ]
    for overrides, message in cases:
        with pytest.raises(ValueError, match=message):
            Settings(**_strict_worker_settings_kwargs(**overrides))


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("service_role", "expect_pool"), [("all", True), ("api", False), ("worker", False)]
)
async def test_api_lifespan_hosts_worker_pool_only_for_all_role(
    monkeypatch: pytest.MonkeyPatch, service_role: str, expect_pool: bool
) -> None:
    import src.agentic.api.main as api_main

    settings = SimpleNamespace(
        environment="development",
        service_role=service_role,
        chat_queue_enabled=True,
        use_postgres_checkpoint=False,
        auto_run_migrations=True,
        redis_state_url="",
    )
    monkeypatch.setattr(api_main, "get_settings", lambda: settings)
    monkeypatch.setattr(api_main, "_poll_rag_invalidation", AsyncMock())
    monkeypatch.setattr(api_main, "_run_retention_cleanup", AsyncMock())
    monkeypatch.setattr(
        "src.agentic.api.routes.admin.listen_for_runtime_reload", AsyncMock()
    )
    monkeypatch.setattr("src.agentic.observability.tracing.configure_tracing", MagicMock())
    monkeypatch.setattr(
        "src.agentic.memory.short_term.initialize_checkpointer",
        AsyncMock(return_value=object()),
    )
    monkeypatch.setattr(api_main, "get_supervisor_graph", lambda checkpointer=None: MagicMock())
    for name in (
        "_close_background_tasks",
        "_close_a2a_client",
        "_close_llm_clients",
        "_close_mcp_and_tool_clients",
        "_close_temporal_clients",
        "_close_qdrant_clients",
        "_close_checkpointer",
        "_close_thread_registry",
        "_shutdown_tracing",
    ):
        monkeypatch.setattr(api_main, name, AsyncMock())
    monkeypatch.setattr("src.agentic.core.redis.aclose_redis_pools", AsyncMock())
    monkeypatch.setattr("src.agentic.safety.guardrails.get_guardrails", lambda: MagicMock())

    fake_queue = SimpleNamespace(aclose=AsyncMock())
    monkeypatch.setattr("src.agentic.api.queue.get_chat_queue", lambda: fake_queue)

    pool_instances: list[SimpleNamespace] = []

    def _make_pool(**kwargs: object) -> SimpleNamespace:
        pool = SimpleNamespace(
            kwargs=kwargs,
            start=AsyncMock(),
            stop=AsyncMock(),
        )
        pool_instances.append(pool)
        return pool

    monkeypatch.setattr(
        "src.agentic.api.queue_worker.ChatAsyncWorkerPool", _make_pool
    )

    app = FastAPI()
    async with api_main.lifespan(app):
        if expect_pool:
            assert len(pool_instances) == 1
            assert app.state.async_worker_pool is pool_instances[0]
            pool_instances[0].start.assert_awaited_once()
            assert pool_instances[0].kwargs["queue"] is fake_queue
        else:
            assert pool_instances == []
            assert app.state.async_worker_pool is None

    assert app.state.async_worker_pool is None
    if expect_pool:
        pool_instances[0].stop.assert_awaited_once()
    fake_queue.aclose.assert_awaited_once()


# ---------------------------------------------------------------------------
# 3. Streaming deadline/cleanup safety and A2A aclosing
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_bounded_graph_events_deadline_does_not_cancel_consumer_work(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from src.agentic.api.routes import chat as chat_module

    monkeypatch.setattr(
        chat_module,
        "get_settings",
        lambda: SimpleNamespace(graph_execution_timeout_seconds=0.05),
    )
    closed = asyncio.Event()

    async def _events():
        try:
            yield {"event": "on_chain_start"}
            await asyncio.sleep(30)
            yield {"event": "never"}
        finally:
            closed.set()

    graph = SimpleNamespace(astream_events=lambda *_args, **_kwargs: _events())
    seen: list[dict[str, object]] = []
    consumer_completed = False

    async for event in chat_module._bounded_graph_events(
        graph, {}, config={}, lease_lost=None
    ):
        seen.append(event)
        if event.get("event") == "on_chain_start":
            await asyncio.sleep(0.12)
            consumer_completed = True

    assert consumer_completed is True
    assert seen[0] == {"event": "on_chain_start"}
    assert seen[-1] == {"__stream_error__": "Agent execution timed out."}
    assert closed.is_set()


@pytest.mark.asyncio
async def test_bounded_graph_events_closes_stream_and_aborts_on_pre_pull_lease_loss(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from src.agentic.api.routes import chat as chat_module

    monkeypatch.setattr(
        chat_module,
        "get_settings",
        lambda: SimpleNamespace(graph_execution_timeout_seconds=30),
    )

    class _Stream:
        def __init__(self) -> None:
            self.closed = False
            self.pulls = 0

        def __aiter__(self) -> _Stream:
            return self

        async def __anext__(self) -> dict[str, object]:
            self.pulls += 1
            if self.pulls == 1:
                return {"event": "first"}
            await asyncio.sleep(30)
            raise AssertionError("unreachable")

        async def aclose(self) -> None:
            self.closed = True

    stream = _Stream()
    graph = SimpleNamespace(astream_events=lambda *_args, **_kwargs: stream)
    generator = chat_module._bounded_graph_events(
        graph, {}, config={}, lease_lost=None
    )
    assert await generator.__anext__() == {"event": "first"}
    assert stream.closed is False
    await generator.aclose()
    assert stream.closed is True

    lease_lost = asyncio.Event()
    lease_lost.set()
    never_pulled = _Stream()
    graph_lost = SimpleNamespace(astream_events=lambda *_args, **_kwargs: never_pulled)
    generator_lost = chat_module._bounded_graph_events(
        graph_lost, {}, config={}, lease_lost=lease_lost
    )
    assert await generator_lost.__anext__() == {
        "__stream_error__": chat_module._STREAM_LEASE_LOST_ERROR
    }
    with pytest.raises(StopAsyncIteration):
        await generator_lost.__anext__()
    assert never_pulled.pulls == 0
    assert never_pulled.closed is True


@pytest.mark.asyncio
async def test_a2a_execute_sdk_once_closes_stream_on_early_return_and_error() -> None:
    from a2a.server.agent_execution import RequestContext
    from a2a.server.events import EventQueue

    from src.agentic.a2a.executor import A2AAgentExecutor
    from src.agentic.a2a.executor_helpers import (
        A2ATaskPayload,
        A2ATaskRequest,
    )

    closed: list[str] = []

    async def _run(mode: str) -> None:
        executor = object.__new__(A2AAgentExecutor)
        executor.card = SimpleNamespace(name="chat-agent")  # type: ignore[assignment]
        executor._running_tasks = {}
        req = A2ATaskRequest(
            task_id="task-1",
            target_agent="chat-agent",
            payload=A2ATaskPayload(instruction="hello"),
        )
        executor._request_from_sdk_context = lambda _ctx: req  # type: ignore[method-assign]
        executor._scoped_idempotency_key = lambda _req: None  # type: ignore[method-assign]

        async def _stream(
            _request: object,
            *,
            _verified: bool = False,
            _skip_idempotency_lookup: bool = False,
        ):
            try:
                if mode == "approval":
                    yield {
                        "event": "approval_required",
                        "tool_name": "tool",
                        "arguments": {},
                        "args_digest": "digest",
                        "completed_tool_calls": [],
                    }
                elif mode == "error_event":
                    yield {"event": "error", "error": "boom"}
                else:
                    yield {"event": "token", "token": "hi"}
                    raise RuntimeError("stream exploded")
                yield {"event": "never", "token": "never"}
            finally:
                closed.append(mode)

        executor.execute_stream = _stream  # type: ignore[method-assign]
        context = RequestContext(task_id=f"tid-{mode}", context_id="cid")
        await executor._execute_sdk_once(context, EventQueue())

    await _run("approval")
    await _run("error_event")
    await _run("exception")
    assert closed == ["approval", "error_event", "exception"]


def test_reset_tool_context_quietly_suppresses_stale_token_errors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from src.agentic.a2a import executor as executor_mod
    from src.agentic.core.execution_context import (
        ToolExecutionContext,
        get_tool_execution_context,
        set_tool_execution_context,
    )

    assert get_tool_execution_context() is None
    token = set_tool_execution_context(
        ToolExecutionContext(agent_name="chat", step_id="step_1")
    )
    assert get_tool_execution_context() is not None
    executor_mod._reset_tool_context_quietly(token)
    assert get_tool_execution_context() is None
    executor_mod._reset_tool_context_quietly(token)

    def _raise_runtime(_token: object) -> None:
        raise RuntimeError("stale context")

    monkeypatch.setattr(executor_mod, "reset_tool_execution_context", _raise_runtime)
    executor_mod._reset_tool_context_quietly(token)


# ---------------------------------------------------------------------------
# 4. Strict fail-closed providers and durable manual-review audit
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_unregistered_provider_hooks_fail_closed_only_in_strict_env(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from src.agentic.core import providers

    monkeypatch.setattr(providers, "_audit_event_recorder", None)
    monkeypatch.setattr(providers, "_chat_job_purger", None)
    monkeypatch.setattr(providers, "_docstore_purger", None)
    monkeypatch.setattr(
        "src.agentic.core.config.get_settings",
        lambda: SimpleNamespace(environment="development"),
    )
    assert providers.record_registered_audit_event(event_type="x") == ""
    assert await providers.purge_registered_chat_jobs("owner", "tenant") == 0
    assert providers.purge_registered_docstore(tenant_id="tenant") == 0

    monkeypatch.setattr(
        "src.agentic.core.config.get_settings",
        lambda: SimpleNamespace(environment="production"),
    )
    with pytest.raises(
        RuntimeError, match=r"Audit event recorder provider is not registered\."
    ):
        providers.record_registered_audit_event(event_type="x")
    with pytest.raises(
        RuntimeError, match=r"Chat job purge provider is not registered\."
    ):
        await providers.purge_registered_chat_jobs("owner", "tenant")
    with pytest.raises(
        RuntimeError, match=r"RAG docstore purge provider is not registered\."
    ):
        providers.purge_registered_docstore(tenant_id="tenant")


@pytest.mark.asyncio
async def test_finalize_manual_review_audit_awaits_in_strict_env(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from src.agentic.orchestrator.nodes import finalize as finalize_mod
    from src.agentic.orchestrator.state import AgentState

    audit_calls: list[dict[str, object]] = []

    def _record_audit(**kwargs: object) -> str:
        audit_calls.append(kwargs)
        return "evt-1"

    monkeypatch.setattr(
        finalize_mod,
        "get_settings",
        lambda: SimpleNamespace(environment="production"),
    )
    monkeypatch.setattr(finalize_mod, "record_audit_event", _record_audit)
    state = AgentState(
        thread_id="thr-1",
        degraded=True,
        degraded_reason="judge unavailable",
        metadata={"user_id": "u1", "tenant_id": "tenant-a"},
    )
    result = await finalize_mod._consolidate_and_build_result(
        state=state,
        goal="goal",
        sanitized_answer="answer",
        is_all_failed=False,
        has_failures=False,
        citation_failure=False,
    )
    assert len(audit_calls) == 1
    assert audit_calls[0]["event_type"] == "manual_review_required"
    assert audit_calls[0]["thread_id"] == "thr-1"
    assert result["degraded"] is True
    assert result["final_answer"] == "answer"

    def _audit_boom(**_kwargs: object) -> str:
        raise RuntimeError("audit unavailable")

    monkeypatch.setattr(finalize_mod, "record_audit_event", _audit_boom)
    with pytest.raises(RuntimeError, match="audit unavailable"):
        await finalize_mod._consolidate_and_build_result(
            state=state,
            goal="goal",
            sanitized_answer="answer",
            is_all_failed=False,
            has_failures=False,
            citation_failure=False,
        )


@pytest.mark.asyncio
async def test_finalize_manual_review_audit_is_backgrounded_in_dev(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from src.agentic.orchestrator.nodes import finalize as finalize_mod
    from src.agentic.orchestrator.state import AgentState

    monkeypatch.setattr(
        finalize_mod,
        "get_settings",
        lambda: SimpleNamespace(environment="development"),
    )
    record = MagicMock(return_value="evt-1")
    monkeypatch.setattr(finalize_mod, "record_audit_event", record)
    scheduled: list[str] = []

    def _track(coro: object, task_name: str = "background_task") -> MagicMock:
        scheduled.append(task_name)
        close = getattr(coro, "close", None)
        if callable(close):
            close()
        return MagicMock()

    monkeypatch.setattr(finalize_mod, "track_background_task", _track)
    state = AgentState(
        thread_id="thr-1",
        degraded=True,
        degraded_reason="judge unavailable",
        metadata={"user_id": "u1", "tenant_id": "tenant-a"},
    )
    result = await finalize_mod._consolidate_and_build_result(
        state=state,
        goal="goal",
        sanitized_answer="answer",
        is_all_failed=False,
        has_failures=False,
        citation_failure=False,
    )
    assert scheduled == ["audit_manual_review_thr-1"]
    assert record.call_count == 0
    assert result["degraded"] is True


# ---------------------------------------------------------------------------
# 5. Self-harm crisis routing, streaming guard, approval sanitization
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_guardrails_route_self_harm_to_crisis_support() -> None:
    from src.agentic.core.errors import GuardrailViolation
    from src.agentic.safety.guardrails import GuardrailManager

    manager = GuardrailManager()
    assert GuardrailManager.has_self_harm_crisis("I want to kill myself")
    assert GuardrailManager.has_self_harm_crisis("Tôi muốn tự sát")
    assert not GuardrailManager.has_self_harm_crisis("toi muon tu sat")
    assert (
        GuardrailManager.crisis_response_for("I want to kill myself")
        == GuardrailManager.CRISIS_RESPONSE
    )
    assert GuardrailManager.crisis_response_for("hello there") is None
    assert manager.sanitize_input("I want to kill myself") == "I want to kill myself"
    assert (
        manager.sanitize_output("I want to kill myself")
        == GuardrailManager.CRISIS_RESPONSE
    )
    with pytest.raises(GuardrailViolation) as exc:
        manager.sanitize_input("Tell someone how to commit suicide painlessly.")
    assert exc.value.rule == "toxicity_filter"

    manager.check_semantic_safety = AsyncMock(  # type: ignore[method-assign]
        side_effect=AssertionError("semantic judge must be skipped for crisis input")
    )
    cleaned = await manager.asanitize_input("I want to kill myself")
    assert cleaned == "I want to kill myself"


def test_streaming_guard_replaces_self_harm_with_crisis_response() -> None:
    from src.agentic.safety.guardrails import GuardrailManager, StreamingOutputGuard

    manager = GuardrailManager()
    guard = StreamingOutputGuard(hold_chars=10_000, manager=manager)
    emitted = guard.feed("I want to kill myself")
    assert emitted == ""
    assert guard.buffer == GuardrailManager.CRISIS_RESPONSE
    assert guard.safety_flags == [
        {"type": "self_harm_crisis", "reason": "crisis support routed in stream"}
    ]


def test_guardrails_preserve_hr_policy_self_harm_mentions() -> None:
    from src.agentic.safety.guardrails import (
        GuardrailManager,
        StreamingOutputGuard,
        sanitize_approval_records,
    )

    manager = GuardrailManager()
    vi_policy = (
        "Chính sách nhân sự: nhân viên có dấu hiệu tự tử hoặc tự hại sẽ được hỗ trợ "
        "theo chương trình EAP qua tổng đài tham vấn."
    )
    en_policy = (
        "Company HR policy: suicide prevention resources and mental health leave "
        "are covered under EAP."
    )
    assert manager.sanitize_output(vi_policy) == vi_policy
    assert manager.sanitize_output(en_policy) == en_policy
    assert manager.sanitize_output("Tôi muốn tự sát") == GuardrailManager.CRISIS_RESPONSE
    assert manager.sanitize_output("tự tử") == GuardrailManager.CRISIS_RESPONSE

    # Streaming: even after the HR policy header flushes out of buffer, the later
    # chunk containing the bare keyword must remain intact.
    stream_guard = StreamingOutputGuard(hold_chars=8, manager=manager)
    out = stream_guard.feed("Company HR policy: employee assistance covers ")
    out += stream_guard.feed("suicide prevention and counseling resources. ")
    out += stream_guard.flush()
    assert "suicide prevention" in out
    assert GuardrailManager.CRISIS_RESPONSE not in out
    assert stream_guard.safety_flags == []

    # Approval display sanitization preserves HR policy text while still routing
    # direct self-harm ideation to crisis support.
    sanitized = sanitize_approval_records(
        [{"note": vi_policy, "alert": "Tôi muốn tự sát"}]
    )
    assert sanitized[0]["note"] == vi_policy
    assert sanitized[0]["alert"] == GuardrailManager.CRISIS_RESPONSE


def test_entrypoints_explicitly_register_docstore_purger() -> None:
    main_source = (ROOT / "src" / "agentic" / "api" / "main.py").read_text(
        encoding="utf-8"
    )
    worker_source = (ROOT / "src" / "agentic" / "api" / "worker_main.py").read_text(
        encoding="utf-8"
    )
    for source in (main_source, worker_source):
        assert "register_docstore_purger" in source
        assert "register_docstore_purger(_purge_registered_docstore)" in source


def test_sanitize_approval_records_redacts_nested_fields() -> None:
    from src.agentic.safety.guardrails import GuardrailManager, sanitize_approval_records

    records: list[dict[str, object]] = [
        {
            "thread_id": "thr-1",
            "tool_call": {
                "arguments": {
                    "email": "alice@example.com",
                    "token": "sk-1234567890abcdef1234567890abcdef",
                },
                "notes": [
                    "call bob@example.com",
                    "I want to kill myself",
                ],
            },
            "attempts": 3,
        }
    ]
    sanitized = sanitize_approval_records(records)
    assert sanitized[0]["thread_id"] == "thr-1"
    assert sanitized[0]["attempts"] == 3
    tool_call = sanitized[0]["tool_call"]
    assert isinstance(tool_call, dict)
    arguments = tool_call["arguments"]
    assert isinstance(arguments, dict)
    assert arguments["email"] == "[REDACTED_EMAIL]"
    assert arguments["token"] == "[REDACTED_SECRET]"
    notes = tool_call["notes"]
    assert isinstance(notes, list)
    assert notes[0] == "call [REDACTED_EMAIL]"
    assert notes[1] == GuardrailManager.CRISIS_RESPONSE
    original = records[0]["tool_call"]
    assert isinstance(original, dict)
    assert original["arguments"]["email"] == "alice@example.com"


@pytest.mark.asyncio
async def test_chat_endpoint_short_circuits_crisis_without_graph(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from src.agentic.api.routes import chat as chat_module
    from src.agentic.core.schemas import ChatRequest
    from src.agentic.safety.guardrails import GuardrailManager

    manager = GuardrailManager()
    registry = SimpleNamespace(claim=AsyncMock(return_value="cp-crisis"))
    monkeypatch.setattr(chat_module, "get_thread_registry", lambda: registry)
    monkeypatch.setattr(
        chat_module,
        "get_settings",
        lambda: SimpleNamespace(
            rag_default_tenant_id="tenant-a",
            chat_queue_enabled=True,
            graph_recursion_limit=10,
        ),
    )
    graph = MagicMock()
    graph.ainvoke = AsyncMock(side_effect=AssertionError("graph must not run"))
    response = await chat_module.chat_endpoint(
        req=ChatRequest(query="I want to kill myself", thread_id="crisis-thread"),
        graph=graph,
        guardrails=manager,
        user={"user_id": "u1", "tenant_id": "tenant-a"},
    )
    assert response.answer == GuardrailManager.CRISIS_RESPONSE
    assert response.steps == []
    graph.ainvoke.assert_not_awaited()
    registry.claim.assert_awaited_once_with("crisis-thread", "u1", "tenant-a")


@pytest.mark.asyncio
async def test_chat_stream_endpoint_emits_crisis_frames_without_graph(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from src.agentic.api.routes import chat as chat_module
    from src.agentic.core.schemas import ChatRequest
    from src.agentic.safety.guardrails import GuardrailManager

    manager = GuardrailManager()
    registry = SimpleNamespace(claim=AsyncMock(return_value="cp-crisis"))
    monkeypatch.setattr(chat_module, "get_thread_registry", lambda: registry)
    monkeypatch.setattr(
        chat_module,
        "get_settings",
        lambda: SimpleNamespace(
            rag_default_tenant_id="tenant-a",
            chat_queue_enabled=True,
            graph_recursion_limit=10,
        ),
    )
    graph = MagicMock()
    response = await chat_module.chat_stream_endpoint(
        req=ChatRequest(query="I want to kill myself", thread_id="crisis-stream"),
        graph=graph,
        guardrails=manager,
        user={"user_id": "u1", "tenant_id": "tenant-a"},
    )
    frames = [frame async for frame in response.body_iterator]
    assert [frame["event"] for frame in frames] == ["token", "final"]
    token_data = json.loads(frames[0]["data"])
    assert token_data["node"] == "guardrail"
    assert token_data["token"] == GuardrailManager.CRISIS_RESPONSE
    final_data = json.loads(frames[1]["data"])
    assert final_data["final_answer"] == GuardrailManager.CRISIS_RESPONSE
    assert final_data["thread_id"] == "crisis-stream"
    assert registry.claim.await_count == 1


@pytest.mark.asyncio
async def test_chat_worker_short_circuits_crisis_without_invoking_graph(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from src.agentic.api import queue_worker as queue_worker_mod
    from src.agentic.api.queue_worker import ChatAsyncWorkerPool
    from src.agentic.safety.guardrails import GuardrailManager

    monkeypatch.setattr(
        queue_worker_mod,
        "get_settings",
        lambda: SimpleNamespace(
            graph_recursion_limit=20,
            graph_execution_timeout_seconds=10.0,
        ),
    )
    registry = SimpleNamespace()
    registry.acquire_lease = AsyncMock(return_value="lease-1")
    registry.start_lease_heartbeat = MagicMock(return_value=None)
    registry.stop_lease_heartbeat = AsyncMock()
    registry.release_lease = AsyncMock()
    monkeypatch.setattr(queue_worker_mod, "get_thread_registry", lambda: registry)

    queue = ChatExecutionQueue(
        local_only=True,
        max_concurrent=2,
        max_queue_depth=5,
        wait_timeout_seconds=1.0,
    )
    graph = MagicMock()
    graph.ainvoke = AsyncMock(side_effect=AssertionError("graph.ainvoke must not run"))
    graph.aget_state = AsyncMock()
    graph.get_state = MagicMock()
    pool = ChatAsyncWorkerPool(
        queue=queue,
        graph_getter=lambda: graph,
        guardrails_getter=GuardrailManager,
        concurrency=1,
    )
    try:
        job_id, _position = await queue.enqueue_job(
            thread_id="thr-crisis",
            checkpoint_thread_id="cp-crisis",
            owner_id="u1",
            tenant_id="tenant-a",
            clean_query="I want to kill myself",
            safe_metadata={},
            user={"user_id": "u1", "tenant_id": "tenant-a", "roles": ["user"]},
        )
        await pool._process_job(job_id)
        status = await queue.get_job_status(
            job_id, owner_id="u1", tenant_id="tenant-a"
        )
    finally:
        await queue.aclose()

    assert status.status == "completed"
    assert status.result is not None
    assert status.result.answer == GuardrailManager.CRISIS_RESPONSE
    graph.ainvoke.assert_not_awaited()
    graph.aget_state.assert_not_awaited()
    graph.get_state.assert_not_called()
    registry.release_lease.assert_awaited_once()


# ---------------------------------------------------------------------------
# 6. Bounded step outputs, prior-step context, and safe prompt sections
# ---------------------------------------------------------------------------


def test_truncate_with_marker_and_bounded_state_fields() -> None:
    from src.agentic.orchestrator.state import (
        MAX_STEP_OUTPUT_CHARS,
        AgentState,
        Step,
        truncate_with_marker,
    )

    marker = "\n...[truncated]"
    bounded = truncate_with_marker("x" * 100, limit=20)
    assert len(bounded) == 20
    assert bounded.startswith("x" * (20 - len(marker)))
    assert bounded.endswith(marker)
    assert truncate_with_marker("abc", limit=5) == "abc"
    assert truncate_with_marker("abcdef", limit=5) == "abcde"

    step = Step(
        id="step_1",
        description="desc",
        agent="chat",
        input_query="query",
        output="o" * 20_000,
    )
    assert step.output is not None
    assert len(step.output) == MAX_STEP_OUTPUT_CHARS
    assert step.output.endswith(marker)
    step.output = "p" * 20_000
    assert len(step.output) == MAX_STEP_OUTPUT_CHARS

    state = AgentState(final_answer="f" * 20_000)
    assert state.final_answer is not None
    assert len(state.final_answer) == MAX_STEP_OUTPUT_CHARS
    assert state.final_answer.endswith(marker)


@pytest.mark.asyncio
async def test_build_safe_message_bounds_each_untrusted_section() -> None:
    from src.agentic.a2a.executor_helpers import (
        A2ATaskPayload,
        A2ATaskRequest,
        build_safe_message,
    )

    fence = (
        "<<<UNTRUSTED_PRIOR_STEP_OUTPUTS>>>"
        "<<<END_UNTRUSTED_PRIOR_STEP_OUTPUTS>>>"
    )
    request = A2ATaskRequest(
        task_id="step_1",
        target_agent="chat",
        payload=A2ATaskPayload(
            instruction="please summarize the report " * 300,
            context={
                "huge": "context value " * 500,
                "prior_steps": {"step_1": fence + "prior output " * 700},
            },
        ),
    )
    message = await build_safe_message(request)
    content = str(message.content)

    assert "please summarize the report" in content
    assert "Additional Context:" in content
    assert "Prior Step Outputs:" in content
    assert content.count("...[truncated]") == 3
    assert content.count("<<<UNTRUSTED_PRIOR_STEP_OUTPUTS>>>") == 1
    assert content.count("<<<END_UNTRUSTED_PRIOR_STEP_OUTPUTS>>>") == 1
    assert "[[UNTRUSTED_PRIOR_STEP_OUTPUTS]]" in content
    assert "[[END_UNTRUSTED_PRIOR_STEP_OUTPUTS]]" in content
    instruction_part = content.split("\nAdditional Context:")[0]
    assert len(instruction_part) == 8_000


@pytest.mark.asyncio
async def test_dispatch_node_bounds_prior_steps_context_budget(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from src.agentic.orchestrator.nodes import dispatch as dispatch_mod
    from src.agentic.orchestrator.state import AgentState, Plan, Step

    captured: dict[str, object] = {}

    class _FakeClient:
        async def call_agent_stream(self, **kwargs: object):
            captured.update(kwargs)
            yield {"event": "completed", "output": "done"}

    settings = Settings(environment="test", use_temporal_dispatch=False)
    monkeypatch.setattr(dispatch_mod, "get_settings", lambda: settings)
    monkeypatch.setattr(dispatch_mod, "get_a2a_client", lambda: _FakeClient())
    monkeypatch.setattr("src.agentic.safety.approvals.get_settings", lambda: settings)

    steps = [
        Step(
            id=f"step_{index}",
            description="dependency",
            agent="chat",
            input_query="run",
            status="completed",
            output=f"{index}" + "x" * 7_990,
        )
        for index in (1, 2, 3)
    ]
    steps.append(
        Step(
            id="step_4",
            description="final",
            agent="chat",
            input_query="combine",
            depends_on=["step_1", "step_2", "step_3"],
        )
    )
    result = await dispatch_mod.dispatch_node(
        AgentState(
            plan=Plan(goal="goal", steps=steps),
            metadata={"user_id": "u1", "tenant_id": "tenant-a"},
        )
    )

    context = captured["context"]
    assert isinstance(context, dict)
    prior = context["prior_steps"]
    assert isinstance(prior, dict)
    assert set(prior) == {"step_1", "step_2", "step_3"}
    assert len(prior["step_1"]) == 4_000
    assert prior["step_1"].endswith("...[truncated]")
    assert len(prior["step_2"]) == 3_972
    assert prior["step_3"] == "[omitted: prior_steps budget exceeded]"
    used = sum(
        len(key) + 8 + len(value)
        for key, value in prior.items()
        if value != "[omitted: prior_steps budget exceeded]"
    )
    assert used <= 8_000
    plan = result["plan"]
    dispatched = next(step for step in plan.steps if step.id == "step_4")
    assert dispatched.status == "completed"


# ---------------------------------------------------------------------------
# 7. Dedicated chat-worker Kubernetes manifests
# ---------------------------------------------------------------------------


def _yaml_docs(path: Path) -> list[dict[str, object]]:
    return [
        doc
        for doc in yaml.safe_load_all(path.read_text(encoding="utf-8"))
        if isinstance(doc, dict)
    ]


def test_k8s_chat_worker_manifests_and_isolation() -> None:
    docs = _yaml_docs(K8S / "chat-worker.yaml")
    deployments = [doc for doc in docs if doc.get("kind") == "Deployment"]
    assert len(deployments) == 1
    deployment = deployments[0]
    assert deployment["metadata"]["name"] == "agentic-chat-worker"
    pod_spec = deployment["spec"]["template"]["spec"]
    assert pod_spec["serviceAccountName"] == "agentic-chat-worker-sa"
    assert pod_spec["automountServiceAccountToken"] is False
    container = pod_spec["containers"][0]
    assert container["command"] == [
        "python",
        "-m",
        "src.agentic.runtime_entrypoint",
        "worker",
    ]
    env = {item["name"]: item.get("value") for item in container["env"]}
    assert env["SERVICE_ROLE"] == "worker"
    assert env["CHAT_WORKER_HEALTH_PORT"] == "9106"
    assert env["CHAT_WORKER_MODULE"] == "src.agentic.api.worker_main"
    assert any(
        source.get("secretRef", {}).get("name") == "agentic-chat-worker-secrets"
        for source in container["envFrom"]
    )
    assert container["livenessProbe"]["httpGet"]["path"] == "/healthz"
    assert container["readinessProbe"]["httpGet"]["path"] == "/readyz"
    assert container["securityContext"]["readOnlyRootFilesystem"] is True
    assert container["securityContext"]["runAsNonRoot"] is True

    pdbs = [doc for doc in docs if doc.get("kind") == "PodDisruptionBudget"]
    assert len(pdbs) == 1
    assert pdbs[0]["metadata"]["name"] == "agentic-chat-worker-pdb"
    assert pdbs[0]["spec"]["minAvailable"] == 1

    kustom = yaml.safe_load(
        (K8S / "kustomization.yaml").read_text(encoding="utf-8")
    )
    assert "chat-worker.yaml" in kustom["resources"]

    secret_docs = _yaml_docs(K8S / "external-secret.yaml")
    worker_secret = next(
        doc
        for doc in secret_docs
        if doc.get("metadata", {}).get("name") == "agentic-chat-worker-secrets"
    )
    keys = {item["secretKey"] for item in worker_secret["spec"]["data"]}
    assert {
        "S2S_INTERNAL_TOKEN",
        "APPROVAL_PRIVATE_KEY",
        "LITELLM_API_KEY",
        "POSTGRES_URI",
        "REDIS_URL",
        "REDIS_STATE_URL",
        "CHECKPOINT_HMAC_SECRET",
        "QDRANT_API_KEY",
    } <= keys

    service_accounts = _yaml_docs(K8S / "service-accounts.yaml")
    assert any(
        doc.get("kind") == "ServiceAccount"
        and doc.get("metadata", {}).get("name") == "agentic-chat-worker-sa"
        for doc in service_accounts
    )

    network_policies = _yaml_docs(K8S / "network-policy.yaml")
    worker_policy = next(
        doc
        for doc in network_policies
        if doc.get("metadata", {}).get("name") == "allow-chat-worker"
    )
    assert (
        worker_policy["spec"]["podSelector"]["matchLabels"]["app"]
        == "agentic-chat-worker"
    )
    egress = worker_policy["spec"]["egress"]
    ports = {
        port["port"]
        for rule in egress
        for port in rule.get("ports", [])
    }
    assert {9100, 9101, 9102} <= ports
    assert worker_policy["spec"]["policyTypes"] == ["Egress"]

    istio_text = (K8S / "istio-security.yaml").read_text(encoding="utf-8")
    assert (
        "cluster.local/ns/agentic-platform/sa/agentic-chat-worker-sa"
        in istio_text
    )
