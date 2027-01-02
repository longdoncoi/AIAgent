"""Temporal worker process sharing AppContainer & runtime.py health server."""

from __future__ import annotations

import asyncio
import contextlib
import os
import signal

from temporalio.client import Client
from temporalio.converter import DataConverter
from temporalio.worker import Worker

from src.agentic.application.container import build_container
from src.agentic.application.runtime import serve_worker_health
from src.agentic.domain.config import load_settings
from src.agentic.entrypoints.temporal.codec import RotatingAESGCMPayloadCodec
from src.agentic.entrypoints.temporal.workflows import (
    AgentExecutionWorkflow,
    RealtimeKnowledgeCdcWorkflow,
    execute_agent_step_activity,
    ingest_cdc_delta_activity,
)


async def run_temporal_worker() -> None:
    settings = load_settings(service_role="temporal")
    container = build_container(settings, role="temporal")
    await container.start()

    secret = (
        settings.protocols.temporal_payload_key.get_secret_value()
        if settings.protocols.temporal_payload_key
        else settings.db.checkpoint_hmac_secret.get_secret_value()
    )
    codec = RotatingAESGCMPayloadCodec(active_kid="t1", master_keys={"t1": secret})
    client = await Client.connect(
        settings.protocols.temporal_host,
        namespace=settings.protocols.temporal_namespace,
        tls=settings.protocols.temporal_tls_enabled,
        data_converter=DataConverter(payload_codec=codec),
    )
    stop = asyncio.Event()
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        with contextlib.suppress(NotImplementedError):
            loop.add_signal_handler(sig, stop.set)

    health = await serve_worker_health(container, port=int(os.environ.get("TEMPORAL_WORKER_HEALTH_PORT", os.environ.get("WORKER_HEALTH_PORT", "8089"))))
    worker = Worker(
        client,
        task_queue=settings.protocols.temporal_task_queue,
        workflows=[AgentExecutionWorkflow, RealtimeKnowledgeCdcWorkflow],
        activities=[execute_agent_step_activity, ingest_cdc_delta_activity],
    )
    task = asyncio.create_task(worker.run())
    try:
        await stop.wait()
    finally:
        task.cancel()
        with contextlib.suppress(asyncio.CancelledError, Exception):
            await task
        health.close()
        await health.wait_closed()
        await container.close()


def main() -> None:
    asyncio.run(run_temporal_worker())
