"""Dedicated process runner for queued asynchronous chat jobs.

The HTTP API only enqueues work; a separate worker fleet owns the
``ChatAsyncWorkerPool`` so API memory/CPU pressure and worker concurrency can
be scaled independently.
"""

from __future__ import annotations

import asyncio
import logging
import os
import signal
from collections.abc import Awaitable, Callable
from contextlib import suppress

from src.agentic.core.config import get_settings, is_strict_env
from src.agentic.core.context import REQUEST_ID_VAR
from src.agentic.core.providers import (
    register_audit_event_recorder,
    register_chat_job_purger,
    register_docstore_purger,
    register_local_agent_graph_provider,
    register_mcp_manager_provider,
    register_notification_emitter,
    register_postgres_pool_provider,
    register_prompt_cache_provider,
    register_rag_cache_provider,
    register_temporal_client_provider,
)
from src.agentic.observability.logging import configure_json_logging


class _WorkerContextFilter(logging.Filter):
    """Attach the request correlation id to every worker log record."""

    def filter(self, record: logging.LogRecord) -> bool:
        record.request_id = REQUEST_ID_VAR.get()
        return True


configure_json_logging(logging.INFO)
for _handler in logging.getLogger().handlers:
    _handler.addFilter(_WorkerContextFilter())
logger = logging.getLogger("chat-worker")


def _get_registered_postgres_pool() -> object | None:
    from src.agentic.memory.short_term import get_postgres_pool

    return get_postgres_pool()


async def _purge_registered_chat_jobs(
    owner_id: str,
    tenant_id: str | None,
    dry_run: bool,
) -> int:
    from src.agentic.api.queue import get_chat_queue

    return await get_chat_queue().purge_local_jobs(owner_id, tenant_id, dry_run=dry_run)


def _record_registered_audit_event(**kwargs: object) -> str:
    from src.agentic.safety.audit import record_audit_event

    return record_audit_event(**kwargs)  # type: ignore[arg-type]


def _purge_registered_docstore(**kwargs: object) -> int:
    from src.agentic.rag.docstore import purge_docstore_for_partition

    return purge_docstore_for_partition(**kwargs)  # type: ignore[arg-type]


def _get_registered_rag_cache() -> object:
    from src.agentic.cache.rag_cache import get_rag_cache

    return get_rag_cache()


def _get_registered_prompt_cache() -> object:
    from src.agentic.cache.prompt_cache import get_prompt_cache

    return get_prompt_cache()


def _get_registered_chat_graph() -> object:
    from src.agentic.agents.chat.graph import get_chat_graph

    return get_chat_graph()


def _get_registered_rag_graph() -> object:
    from src.agentic.agents.rag.graph import get_rag_graph

    return get_rag_graph()


def _get_registered_coding_graph() -> object:
    from src.agentic.agents.coding.graph import get_coding_graph

    return get_coding_graph()


async def _emit_registered_notification(**kwargs: object) -> bool:
    from src.agentic.notifications.service import get_notification_service

    return await get_notification_service().emit(**kwargs)  # type: ignore[arg-type]


register_postgres_pool_provider(_get_registered_postgres_pool)
register_chat_job_purger(_purge_registered_chat_jobs)
register_audit_event_recorder(_record_registered_audit_event)
register_docstore_purger(_purge_registered_docstore)
register_rag_cache_provider(_get_registered_rag_cache)
register_prompt_cache_provider(_get_registered_prompt_cache)
register_notification_emitter(_emit_registered_notification)
register_local_agent_graph_provider("chat", _get_registered_chat_graph)
register_local_agent_graph_provider("rag", _get_registered_rag_graph)
register_local_agent_graph_provider("coding", _get_registered_coding_graph)


async def _start_health_server(
    ready_flag: dict[str, bool], port: int = 9106
) -> asyncio.AbstractServer:
    """Lightweight asyncio health/readiness server for Kubernetes probes."""

    async def _handle(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        try:
            data = await asyncio.wait_for(reader.read(1024), timeout=1.0)
            req_line = data.decode("utf-8", errors="ignore").split("\r\n", 1)[0]
            if "/readyz" in req_line:
                ok = bool(ready_flag.get("ready"))
                status_line = "200 OK" if ok else "503 Service Unavailable"
                body = b'{"status":"ready"}' if ok else b'{"status":"starting"}'
            else:
                status_line = "200 OK"
                body = b'{"status":"ok"}'
            header = (
                f"HTTP/1.1 {status_line}\r\n"
                f"Content-Type: application/json\r\n"
                f"Content-Length: {len(body)}\r\n"
                "Connection: close\r\n\r\n"
            ).encode("ascii")
            writer.write(header + body)
            await writer.drain()
        except (OSError, TimeoutError, UnicodeDecodeError, ValueError):
            pass
        finally:
            writer.close()

    return await asyncio.start_server(_handle, host="0.0.0.0", port=port)  # nosec B104


async def _close_background_tasks() -> None:
    from src.agentic.orchestrator.nodes.finalize import wait_all_background_tasks

    await wait_all_background_tasks(timeout=5.0)


async def _close_a2a_client() -> None:
    from src.agentic.a2a.client import get_a2a_client

    await get_a2a_client().aclose()


async def _close_llm_clients() -> None:
    from src.agentic.llm.gateway import aclose_llm_clients

    await aclose_llm_clients()


async def _close_mcp_and_tool_clients() -> None:
    from src.agentic.tools.mcp_client import get_mcp_client_manager
    from src.agentic.tools.servers.code_exec_server import aclose_code_exec_clients
    from src.agentic.tools.servers.web_search_server import aclose_web_search_clients

    await get_mcp_client_manager().aclose()
    await aclose_web_search_clients()
    await aclose_code_exec_clients()


async def _close_temporal_clients() -> None:
    from src.agentic.workflows.client import close_temporal_clients

    await close_temporal_clients()


async def _close_qdrant_clients() -> None:
    from src.agentic.core.qdrant import aclose_qdrant_clients

    await aclose_qdrant_clients()


async def _shutdown_tracing() -> None:
    from src.agentic.observability.tracing import shutdown_tracing

    await asyncio.to_thread(shutdown_tracing)


async def _flush_billing_ledger() -> None:
    from src.agentic.observability.billing_ledger import flush_billing_ledger

    await asyncio.to_thread(flush_billing_ledger)


async def _close_checkpointer() -> None:
    from src.agentic.memory.short_term import close_checkpointer

    await close_checkpointer()


async def _close_thread_registry() -> None:
    from src.agentic.memory.thread_registry import get_thread_registry

    await get_thread_registry().aclose()


async def _close_notification_clients() -> None:
    from src.agentic.notifications.service import aclose_notification_clients

    await aclose_notification_clients()


async def _close_redis_pools() -> None:
    from src.agentic.core.redis import aclose_redis_pools

    await aclose_redis_pools()


_CLOSERS: tuple[tuple[str, Callable[[], Awaitable[None]]], ...] = (
    ("background tasks", _close_background_tasks),
    ("notifications", _close_notification_clients),
    ("A2A HTTP client", _close_a2a_client),
    ("LLM HTTP clients", _close_llm_clients),
    ("MCP sessions & tool clients", _close_mcp_and_tool_clients),
    ("Temporal clients", _close_temporal_clients),
    ("Qdrant clients", _close_qdrant_clients),
    ("billing ledger", _flush_billing_ledger),
    ("checkpointer", _close_checkpointer),
    ("thread registry", _close_thread_registry),
    ("Redis pools", _close_redis_pools),
    ("OTel tracer", _shutdown_tracing),
)


async def run_worker() -> None:
    """Initialize durable state, consume Redis chat jobs, and shut down cleanly."""
    from src.agentic.api.queue import get_chat_queue
    from src.agentic.api.queue_worker import ChatAsyncWorkerPool
    from src.agentic.core.redis import verify_state_redis_policy
    from src.agentic.memory.migrations import (
        check_database_migrations,
        run_database_migrations,
    )
    from src.agentic.memory.short_term import initialize_checkpointer
    from src.agentic.observability.tracing import configure_tracing
    from src.agentic.orchestrator.graph import get_supervisor_graph
    from src.agentic.safety.guardrails import get_guardrails
    from src.agentic.tools.mcp_client import get_mcp_client_manager
    from src.agentic.workflows.client import get_temporal_client

    settings = get_settings()
    strict = is_strict_env(settings)
    if settings.service_role != "worker":
        raise RuntimeError("Dedicated chat worker requires SERVICE_ROLE=worker.")
    if not settings.chat_queue_enabled:
        raise RuntimeError("chat_queue_enabled must be true for the dedicated chat worker.")

    register_postgres_pool_provider(_get_registered_postgres_pool)
    register_temporal_client_provider(get_temporal_client)
    register_mcp_manager_provider(get_mcp_client_manager)
    configure_tracing(settings)

    ready_flag = {"ready": False}
    health_port = int(os.environ.get("CHAT_WORKER_HEALTH_PORT", "9106"))
    health_server: asyncio.AbstractServer | None = None
    pool: ChatAsyncWorkerPool | None = None
    try:
        health_server = await _start_health_server(ready_flag, port=health_port)
        if strict:
            await asyncio.to_thread(verify_state_redis_policy, settings.redis_state_url)
        if settings.use_postgres_checkpoint or strict:
            if settings.auto_run_migrations or not strict:
                await asyncio.to_thread(run_database_migrations)
            else:
                at_head = await asyncio.to_thread(check_database_migrations)
                if not at_head:
                    raise RuntimeError(
                        "Database schema is not at Alembic head; run db-migration-job before starting chat worker."
                    )
        checkpointer = await initialize_checkpointer()
        graph = get_supervisor_graph(checkpointer=checkpointer)
        pool = ChatAsyncWorkerPool(
            queue=get_chat_queue(),
            graph_getter=lambda: graph,
            guardrails_getter=get_guardrails,
        )
        await pool.start()
        ready_flag["ready"] = True
        logger.info("Dedicated chat worker started (role=worker).")

        stop_event = asyncio.Event()
        loop = asyncio.get_running_loop()
        for sig in (signal.SIGINT, signal.SIGTERM):
            with suppress(NotImplementedError):
                loop.add_signal_handler(sig, stop_event.set)
        await stop_event.wait()
    finally:
        ready_flag["ready"] = False
        if pool is not None:
            with suppress(Exception):
                await pool.stop()
        with suppress(Exception):
            await get_chat_queue().aclose()
        if health_server is not None:
            health_server.close()
            await health_server.wait_closed()
        for label, closer in _CLOSERS:
            with suppress(Exception):
                await closer()
            logger.debug("Worker closer finished: %s", label)


def main() -> None:
    asyncio.run(run_worker())


if __name__ == "__main__":
    main()
