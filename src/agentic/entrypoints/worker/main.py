"""Standalone Redis Streams worker + outbox relay sharing AppContainer & runtime.py."""

from __future__ import annotations

import asyncio
import contextlib
import logging
import os
import signal
import uuid

from src.agentic.application.container import build_container
from src.agentic.application.runtime import (
    run_outbox_relay,
    run_retention_loop,
    serve_worker_health,
)
from src.agentic.domain.config import load_settings
from src.agentic.domain.context import ExecutionContext, Principal

logger = logging.getLogger(__name__)


async def run_worker() -> None:
    settings = load_settings(service_role="worker")
    container = build_container(settings, role="worker")
    await container.start()
    stop = asyncio.Event()
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        with contextlib.suppress(NotImplementedError):
            loop.add_signal_handler(sig, stop.set)

    health_server = await serve_worker_health(container, port=int(os.environ.get("CHAT_WORKER_HEALTH_PORT", os.environ.get("WORKER_HEALTH_PORT", "8088"))))
    relay = asyncio.create_task(run_outbox_relay(container, stop))
    retention = asyncio.create_task(run_retention_loop(container, stop))
    consumer_id = f"worker-{os.environ.get('HOSTNAME', uuid.uuid4().hex[:8])}"

    try:
        while not stop.is_set():
            if container.job_queue is None or container.chat_service is None:
                await asyncio.wait_for(stop.wait(), timeout=2.0)
                continue
            jobs = await container.job_queue.claim(consumer=consumer_id, count=4, block_ms=1000)
            for job in jobs:
                try:
                    ctx = ExecutionContext(
                        principal=Principal(subject=job.owner_id, tenant_id=job.tenant_id),
                        request_id=job.job_id,
                        turn_id=uuid.uuid4().hex,
                        thread_id=job.thread_id,
                    )
                    if job.job_type == "hitl_resume":
                        thread = await container.threads.get(job.thread_id)
                        if thread is not None and container.supervisor_graph is not None:
                            await container.supervisor_graph.ainvoke(
                                None,
                                config={"configurable": {"thread_id": thread.checkpoint_key}},
                            )
                    elif job.job_type == "chat":
                        query = str(job.payload.get("query", ""))
                        async for _ in container.chat_service.stream_turn(
                            query=query, thread_id=job.thread_id, context=ctx
                        ):
                            pass
                    # XACK ONLY AFTER durable execution completes (fixes v1 blind finally ACK!).
                    await container.job_queue.ack(job)
                except Exception as exc:
                    logger.warning("Job %s failed (attempt %s): %s", job.job_id, job.attempt, exc)
                    await container.job_queue.nack(job, reason=str(exc))
    finally:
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
