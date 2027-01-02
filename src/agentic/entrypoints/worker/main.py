"""Standalone Redis Streams worker + outbox relay sharing AppContainer & runtime.py."""

from __future__ import annotations

import asyncio
import contextlib
import logging
import os
import signal
import uuid

from langgraph.types import Command

from src.agentic.application.container import AppContainer, build_container
from src.agentic.application.runtime import (
    run_outbox_relay,
    run_retention_loop,
    serve_worker_health,
)
from src.agentic.domain.config import load_settings
from src.agentic.domain.context import ExecutionContext, Principal, bind_execution_context
from src.agentic.infrastructure.observability.metrics import (
    CHAT_ASYNC_WORKERS_ALIVE,
    CHECKPOINT_PERSIST_ERRORS_TOTAL,
)
from src.agentic.ports.queue import JobEnvelope

logger = logging.getLogger(__name__)


async def _handle_job(container: AppContainer, job: JobEnvelope) -> None:
    grant_token = str(job.payload.get("grant_token", "")).strip() or None
    turn_id = str(job.payload.get("turn_id", "")).strip() or uuid.uuid4().hex
    ctx = ExecutionContext(
        principal=Principal(subject=job.owner_id, tenant_id=job.tenant_id),
        request_id=job.job_id,
        turn_id=turn_id,
        thread_id=job.thread_id,
        approval_grant_token=grant_token,
    )
    if job.job_type == "hitl_resume":
        thread = await container.threads.get(job.thread_id)
        if thread is None or container.supervisor_graph is None:
            return
        cfg = {"configurable": {"thread_id": thread.checkpoint_key}}
        resume_payload: dict[str, object] = {
            "decision": str(job.payload.get("decision", "reject")),
            "comment": str(job.payload.get("comment", "")),
            "modified_input": job.payload.get("modified_input") or None,
        }
        snapshot = await container.supervisor_graph.aget_state(cfg)
        hitl = (getattr(snapshot, "values", {}) or {}).get("hitl")
        has_interrupt = bool(getattr(snapshot, "interrupts", None)) or any(
            bool(getattr(t, "interrupts", None)) for t in (getattr(snapshot, "tasks", None) or ())
        )
        resume_value = (
            hitl
            if (hitl is not None and getattr(hitl, "phase", None) in {"approved", "rejected"})
            else resume_payload
        )
        graph_input: object = Command(resume=resume_value) if has_interrupt else None
        if not has_interrupt and not getattr(snapshot, "next", None):
            return
        with bind_execution_context(ctx):
            if container.dist_lock is not None:
                async with container.dist_lock.hold(
                    f"thread:{thread.checkpoint_key}",
                    ttl_seconds=container.settings.redis.thread_lease_ttl_seconds,
                ):
                    await container.supervisor_graph.ainvoke(graph_input, config=cfg)
            else:
                await container.supervisor_graph.ainvoke(graph_input, config=cfg)
    elif job.job_type == "chat" and container.chat_service is not None:
        query = str(job.payload.get("query", ""))
        async for _ in container.chat_service.stream_turn(
            query=query, thread_id=job.thread_id, context=ctx
        ):
            pass


async def run_worker() -> None:
    settings = load_settings(service_role="worker")
    container = build_container(settings, role="worker")
    await container.start()
    stop = asyncio.Event()
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        with contextlib.suppress(NotImplementedError):
            loop.add_signal_handler(sig, stop.set)

    health_server = await serve_worker_health(
        container,
        port=int(os.environ.get("CHAT_WORKER_HEALTH_PORT", os.environ.get("WORKER_HEALTH_PORT", "8088"))),
    )
    relay = asyncio.create_task(run_outbox_relay(container, stop))
    retention = asyncio.create_task(run_retention_loop(container, stop))
    consumer_id = f"worker-{os.environ.get('HOSTNAME', uuid.uuid4().hex[:8])}"
    CHAT_ASYNC_WORKERS_ALIVE.inc()

    try:
        while not stop.is_set():
            if container.job_queue is None or container.chat_service is None:
                await asyncio.wait_for(stop.wait(), timeout=2.0)
                continue
            jobs = await container.job_queue.claim(consumer=consumer_id, count=4, block_ms=1000)
            for job in jobs:
                try:
                    await _handle_job(container, job)
                    await container.job_queue.ack(job)
                except Exception as exc:
                    if "checkpoint" in str(exc).lower():
                        CHECKPOINT_PERSIST_ERRORS_TOTAL.inc()
                    logger.warning("Job %s failed (attempt %s): %s", job.job_id, job.attempt, exc)
                    await container.job_queue.nack(job, reason=str(exc))
    finally:
        CHAT_ASYNC_WORKERS_ALIVE.dec()
        stop.set()
        relay.cancel()
        retention.cancel()
        with contextlib.suppress(asyncio.CancelledError, Exception):
            await relay
            await retention
        health_server.close()
        await health_server.wait_closed()
        await container.close()


def main() -> None:
    asyncio.run(run_worker())
