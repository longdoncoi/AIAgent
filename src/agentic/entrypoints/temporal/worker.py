"""Temporal worker process sharing AppContainer, real activity handlers & health server."""

from __future__ import annotations

import asyncio
import contextlib
import os
import signal
import uuid
from typing import Literal, cast

from temporalio.client import Client
from temporalio.converter import DataConverter
from temporalio.worker import Worker

from src.agentic.application.container import AppContainer, build_container
from src.agentic.application.runtime import serve_worker_health
from src.agentic.domain.config import load_settings
from src.agentic.domain.context import ExecutionContext, Principal
from src.agentic.entrypoints.temporal.codec import RotatingAESGCMPayloadCodec
from src.agentic.entrypoints.temporal.workflows import (
    AgentExecutionWorkflow,
    RealtimeKnowledgeCdcWorkflow,
    bind_activity_handlers,
    execute_agent_step_activity,
    ingest_cdc_delta_activity,
)


def _wire_handlers(container: AppContainer) -> None:
    async def _run_step(step: dict[str, object]) -> dict[str, object]:
        if container.agent_runner is None:
            raise RuntimeError("AgentRunner is not configured on Temporal worker.")
        agent_raw = str(step.get("agent", "chat")).strip()
        if agent_raw not in {"chat", "rag", "coding"}:
            raise ValueError(f"Unsupported agent: {agent_raw!r}")
        agent = cast(Literal["chat", "rag", "coding"], agent_raw)
        tenant_id = str(step.get("tenant_id", "default"))
        owner_id = str(step.get("owner_id", "temporal-worker"))
        thread_id = str(step.get("thread_id", uuid.uuid4().hex))
        instruction = str(step.get("instruction", ""))
        ctx = ExecutionContext(
            principal=Principal(subject=owner_id, tenant_id=tenant_id),
            request_id=str(step.get("request_id", uuid.uuid4().hex)),
            turn_id=str(step.get("turn_id", uuid.uuid4().hex)),
            thread_id=thread_id,
            agent_name=agent,
        )
        res = await container.agent_runner.run_step(
            agent,
            instruction,
            context=ctx,
            idempotency_key=f"{ctx.turn_id}:{step.get('id', 's1')}",
            timeout_seconds=float(container.settings.safety.max_execution_timeout_seconds),
        )
        return {
            "id": step.get("id"),
            "status": "approval_required" if res.approval_required else "completed",
            "output": res.output,
            "completed_tool_calls": res.completed_tool_calls,
        }

    async def _ingest_cdc(event: dict[str, object]) -> dict[str, object]:
        if container.rag_service is None:
            raise RuntimeError("RAGService is not configured on Temporal worker.")
        source_key = str(event.get("source_key", "")).strip()
        tenant_id = str(event.get("tenant_id", "default")).strip()
        action = str(event.get("action", "upsert")).strip().lower()
        if not source_key:
            raise ValueError("CDC event missing source_key.")
        if action == "delete" and container.vectors is not None:
            deleted = await container.vectors.delete_by_source(tenant_id=tenant_id, source_key=source_key)
            if container.kg is not None:
                await container.kg.delete_by_source(tenant_id=tenant_id, source_key=source_key)
            if container.rag_cache is not None:
                await container.rag_cache.invalidate_tenant(tenant_id, source_key=source_key)
            return {"source_key": source_key, "status": "deleted", "count": deleted}
        text = str(event.get("text", ""))
        owner_id = str(event.get("owner_id", ""))
        raw_acl = event.get("acl")
        acl = [str(a) for a in raw_acl] if isinstance(raw_acl, list) else None
        count = await container.rag_service.ingest_text(
            text=text,
            source_key=source_key,
            tenant_id=tenant_id,
            owner_id=owner_id,
            acl=acl,
        )
        return {"source_key": source_key, "status": "indexed", "count": count}

    bind_activity_handlers(step_handler=_run_step, cdc_handler=_ingest_cdc)


async def run_temporal_worker() -> None:
    settings = load_settings(service_role="temporal")
    container = build_container(settings, role="temporal")
    await container.start()
    _wire_handlers(container)

    if settings.protocols.temporal_payload_key and settings.protocols.temporal_payload_key.get_secret_value().strip():
        secret = settings.protocols.temporal_payload_key.get_secret_value().strip()
    elif settings.is_strict:
        raise RuntimeError("TEMPORAL_PAYLOAD_KEY is required in strict environments.")
    else:
        secret = settings.db.checkpoint_hmac_secret.get_secret_value()

    codec = RotatingAESGCMPayloadCodec(
        active_kid="t1",
        master_keys={"t1": secret},
        strict=settings.is_strict,
    )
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

    health = await serve_worker_health(
        container,
        port=int(os.environ.get("TEMPORAL_WORKER_HEALTH_PORT", os.environ.get("WORKER_HEALTH_PORT", "8089"))),
    )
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
