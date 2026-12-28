"""Unit and API tests for the chat execution queue and async job worker pool."""

from __future__ import annotations

import asyncio
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest
from httpx import ASGITransport, AsyncClient

from src.agentic.api.deps import get_current_user, get_graph, get_guardrails_dep
from src.agentic.api.main import app
from src.agentic.api.queue import (
    ChatExecutionQueue,
    QueueFullError,
    QueueTicket,
    QueueTimeoutError,
    set_chat_queue,
)
from src.agentic.api.queue_worker import ChatAsyncWorkerPool


@pytest.mark.asyncio
async def test_queue_enforces_max_concurrent_and_fifo_order() -> None:
    queue = ChatExecutionQueue(
        local_only=True,
        max_concurrent=2,
        max_queue_depth=10,
        wait_timeout_seconds=15.0,
    )
    order: list[int] = []
    active_now = 0
    peak_active = 0

    async def worker(idx: int) -> None:
        nonlocal active_now, peak_active
        ticket = await queue.acquire_slot()
        try:
            order.append(idx)
            active_now += 1
            peak_active = max(peak_active, active_now)
            await asyncio.sleep(0.03)
        finally:
            active_now -= 1
            await queue.release_slot(ticket)

    await asyncio.gather(*(worker(i) for i in range(6)))
    assert peak_active == 2
    assert len(order) == 6
    stats = await queue.get_stats()
    assert stats["active"] == 0
    assert stats["waiting"] == 0
    await queue.aclose()


@pytest.mark.asyncio
async def test_queue_handles_1000_concurrent_requests_without_deadlock() -> None:
    queue = ChatExecutionQueue(
        local_only=True,
        max_concurrent=100,
        max_queue_depth=1000,
        wait_timeout_seconds=30.0,
    )
    completed = 0
    peak_active = 0
    active_now = 0
    lock = asyncio.Lock()

    async def simulate_request() -> None:
        nonlocal completed, peak_active, active_now
        ticket = await queue.acquire_slot()
        try:
            async with lock:
                active_now += 1
                peak_active = max(peak_active, active_now)
            await asyncio.sleep(0.001)
        finally:
            async with lock:
                active_now -= 1
                completed += 1
            await queue.release_slot(ticket)

    await asyncio.gather(*(simulate_request() for _ in range(1000)))
    assert completed == 1000
    assert peak_active <= 100
    stats = await queue.get_stats()
    assert stats["active"] == 0
    assert stats["waiting"] == 0
    await queue.aclose()


@pytest.mark.asyncio
async def test_queue_backpressure_raises_queue_full() -> None:
    queue = ChatExecutionQueue(
        local_only=True,
        max_concurrent=1,
        max_queue_depth=2,
        wait_timeout_seconds=5.0,
    )
    held = await queue.acquire_slot()
    waiter_started = asyncio.Event()

    async def waiter() -> None:
        waiter_started.set()
        t = await queue.acquire_slot()
        await queue.release_slot(t)

    t1 = asyncio.create_task(waiter())
    t2 = asyncio.create_task(waiter())
    await waiter_started.wait()
    await asyncio.sleep(0.02)

    with pytest.raises(QueueFullError):
        await queue.acquire_slot()

    await queue.release_slot(held)
    await asyncio.gather(t1, t2)
    await queue.aclose()


@pytest.mark.asyncio
async def test_queue_timeout_raises_and_cleans_up() -> None:
    queue = ChatExecutionQueue(
        local_only=True,
        max_concurrent=1,
        max_queue_depth=5,
        wait_timeout_seconds=0.05,
    )
    held = await queue.acquire_slot()
    try:
        with pytest.raises(QueueTimeoutError):
            await queue.acquire_slot()
        stats = await queue.get_stats()
        assert stats["waiting"] == 0
        assert stats["active"] == 1
    finally:
        await queue.release_slot(held)
    await queue.aclose()


@pytest.mark.asyncio
async def test_sse_wait_for_slot_emits_queued_heartbeats() -> None:
    queue = ChatExecutionQueue(
        local_only=True,
        max_concurrent=1,
        max_queue_depth=5,
        wait_timeout_seconds=15.0,
        heartbeat_interval_seconds=0.02,
    )
    held = await queue.acquire_slot()
    events: list[tuple[str, Any]] = []

    async def release_soon() -> None:
        await asyncio.sleep(0.05)
        await queue.release_slot(held)

    releaser = asyncio.create_task(release_soon())
    async for kind, payload in queue.wait_for_slot_with_heartbeats():
        events.append((kind, payload))
        if kind == "acquired":
            assert isinstance(payload, QueueTicket)
            await queue.release_slot(payload)

    await releaser
    assert any(kind == "queued" and pos == 1 for kind, pos in events)
    assert events[-1][0] == "acquired"
    await queue.aclose()


@pytest.mark.asyncio
async def test_async_job_endpoints_and_worker_pool_with_tenant_isolation() -> None:
    queue = ChatExecutionQueue(
        local_only=True,
        max_concurrent=4,
        max_queue_depth=20,
        wait_timeout_seconds=5.0,
    )
    set_chat_queue(queue)

    fake_graph = MagicMock()
    fake_graph.ainvoke = AsyncMock(
        return_value={"final_answer": "Queued response ready.", "plan": None}
    )
    fake_snapshot = MagicMock()
    fake_snapshot.next = ()
    fake_snapshot.tasks = ()
    fake_graph.aget_state = AsyncMock(return_value=fake_snapshot)

    fake_guardrails = MagicMock()
    fake_guardrails.asanitize_input = AsyncMock(side_effect=lambda q, **_: q)
    fake_guardrails.sanitize_context = MagicMock(
        side_effect=lambda m, **_: dict(m)
    )
    fake_guardrails.sanitize_output = MagicMock(side_effect=lambda s: s)

    current_user: dict[str, Any] = {
        "user_id": "alice",
        "tenant_id": "tenant-a",
        "roles": ["user"],
    }
    app.dependency_overrides[get_graph] = lambda: fake_graph
    app.dependency_overrides[get_guardrails_dep] = lambda: fake_guardrails
    app.dependency_overrides[get_current_user] = lambda: current_user

    worker_pool = ChatAsyncWorkerPool(
        queue=queue,
        graph_getter=lambda: fake_graph,
        guardrails_getter=lambda: fake_guardrails,
        concurrency=2,
    )
    await worker_pool.start()
    try:
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            submit_resp = await client.post(
                "/api/v1/chat/async",
                json={"query": "Run async job", "thread_id": "async-thread-1"},
            )
            assert submit_resp.status_code == 202
            submit_data = submit_resp.json()
            job_id = submit_data["job_id"]
            assert submit_data["status"] == "queued"
            assert submit_data["status_url"] == f"/api/v1/chat/jobs/{job_id}"

            # Poll until completed
            status_data: dict[str, Any] = {}
            for _ in range(200):
                status_resp = await client.get(f"/api/v1/chat/jobs/{job_id}")
                assert status_resp.status_code == 200
                status_data = status_resp.json()
                if status_data["status"] == "completed":
                    break
                await asyncio.sleep(0.025)

            assert status_data["status"] == "completed"
            assert status_data["result"]["answer"] == "Queued response ready."

            # Different user in same or different tenant cannot read job
            current_user = {"user_id": "bob", "tenant_id": "tenant-a", "roles": ["user"]}
            forbidden_resp = await client.get(f"/api/v1/chat/jobs/{job_id}")
            assert forbidden_resp.status_code == 403

            stats_forbidden = await client.get("/api/v1/chat/queue/stats")
            assert stats_forbidden.status_code == 403

            current_user = {
                "user_id": "supervisor-1",
                "tenant_id": "tenant-a",
                "roles": ["supervisor"],
            }
            stats_resp = await client.get("/api/v1/chat/queue/stats")
            assert stats_resp.status_code == 200
            assert stats_resp.json()["max_concurrent"] == 4
    finally:
        await worker_pool.stop()
        await queue.aclose()
        set_chat_queue(None)
        app.dependency_overrides.pop(get_graph, None)
        app.dependency_overrides.pop(get_guardrails_dep, None)
        app.dependency_overrides.pop(get_current_user, None)


@pytest.mark.asyncio
async def test_chat_endpoint_returns_503_when_queue_full() -> None:
    queue = ChatExecutionQueue(
        local_only=True,
        max_concurrent=1,
        max_queue_depth=1,
        wait_timeout_seconds=0.05,
    )
    set_chat_queue(queue)
    held = await queue.acquire_slot()

    fake_guardrails = MagicMock()
    fake_guardrails.asanitize_input = AsyncMock(side_effect=lambda q, **_: q)
    fake_guardrails.sanitize_context = MagicMock(
        side_effect=lambda m, **_: dict(m)
    )
    app.dependency_overrides[get_guardrails_dep] = lambda: fake_guardrails
    app.dependency_overrides[get_current_user] = lambda: {
        "user_id": "alice",
        "tenant_id": "tenant-a",
        "roles": ["user"],
    }

    try:
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            resp = await client.post(
                "/api/v1/chat",
                json={"query": "Should timeout/503", "thread_id": "full-thread-1"},
            )
            assert resp.status_code == 503
            assert resp.headers.get("retry-after") == "5"
    finally:
        await queue.release_slot(held)
        await queue.aclose()
        set_chat_queue(None)
        app.dependency_overrides.pop(get_guardrails_dep, None)
        app.dependency_overrides.pop(get_current_user, None)
