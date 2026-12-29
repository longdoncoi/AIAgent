"""FastAPI main entrypoint with lifespan management and router mounting."""

import asyncio
import logging
import sqlite3
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager, suppress

import psycopg
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from src.agentic.api.middleware import RequestIDAndMetricsMiddleware
from src.agentic.api.routes.admin import router as admin_router
from src.agentic.api.routes.approvals import router as approvals_router
from src.agentic.api.routes.chat import router as chat_router
from src.agentic.api.routes.chat_jobs import router as chat_jobs_router
from src.agentic.api.routes.health import router as health_router
from src.agentic.api.routes.notifications import router as notifications_router
from src.agentic.api.routes.webhooks import router as webhooks_router
from src.agentic.core.config import get_settings, is_strict_env
from src.agentic.core.context import REQUEST_ID_VAR
from src.agentic.core.providers import (
    emit_registered_notification,
    register_audit_event_recorder,
    register_chat_job_purger,
    register_docstore_purger,
    register_local_agent_graph_provider,
    register_notification_emitter,
    register_postgres_pool_provider,
    register_prompt_cache_provider,
    register_rag_cache_provider,
)
from src.agentic.observability.logging import configure_json_logging
from src.agentic.orchestrator.graph import get_supervisor_graph


class RequestContextFilter(logging.Filter):
    """Attach the active request correlation id to every log record."""

    def filter(self, record: logging.LogRecord) -> bool:
        record.request_id = REQUEST_ID_VAR.get()
        return True


configure_json_logging(logging.INFO)
for _handler in logging.getLogger().handlers:
    _handler.addFilter(RequestContextFilter())
logger = logging.getLogger("agentic-platform")


def _get_registered_postgres_pool() -> object | None:
    """Resolve the application pool lazily for cross-cutting audit writes."""
    from src.agentic.memory.short_term import get_postgres_pool

    return get_postgres_pool()


register_postgres_pool_provider(_get_registered_postgres_pool)


async def _purge_registered_chat_jobs(
    owner_id: str,
    tenant_id: str | None,
    dry_run: bool,
) -> int:
    """Resolve and invoke the API-owned queue purge callback lazily."""
    from src.agentic.api.queue import get_chat_queue

    return await get_chat_queue().purge_local_jobs(owner_id, tenant_id, dry_run=dry_run)


register_chat_job_purger(_purge_registered_chat_jobs)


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


register_audit_event_recorder(_record_registered_audit_event)
register_docstore_purger(_purge_registered_docstore)
register_rag_cache_provider(_get_registered_rag_cache)
register_prompt_cache_provider(_get_registered_prompt_cache)
register_notification_emitter(_emit_registered_notification)
register_local_agent_graph_provider("chat", _get_registered_chat_graph)
register_local_agent_graph_provider("rag", _get_registered_rag_graph)
register_local_agent_graph_provider("coding", _get_registered_coding_graph)


async def _run_retention_cleanup(stop_event: asyncio.Event) -> None:
    """Periodically prune expired long-term memories and stale Postgres checkpoints."""
    while not stop_event.is_set():
        settings = get_settings()
        interval = max(60, int(settings.data_retention_interval_seconds))
        try:
            await asyncio.wait_for(stop_event.wait(), timeout=float(interval))
            break
        except TimeoutError:
            pass
        try:
            from src.agentic.memory.long_term import get_long_term_store

            ltm_days = int(settings.ltm_retention_days)
            await asyncio.to_thread(get_long_term_store().delete_older_than, ltm_days)
        except (ImportError, OSError, RuntimeError, ValueError, sqlite3.Error) as exc:
            logger.warning("Scheduled LTM retention cleanup skipped/failed: %s", exc)
        if settings.use_postgres_checkpoint:
            try:
                from src.agentic.memory.data_lifecycle import cleanup_stale_postgres_checkpoints

                cp_seconds = int(settings.checkpoint_retention_seconds)
                await asyncio.to_thread(
                    cleanup_stale_postgres_checkpoints, max_idle_seconds=cp_seconds
                )
            except (OSError, RuntimeError, ValueError, sqlite3.Error, psycopg.Error) as exc:
                # Retention failures (for example a database missing the
                # checkpoints.created_at column that the retention query needs)
                # must be visible in logs and metrics, not silently swallowed.
                logger.warning("Scheduled Postgres checkpoint cleanup failed: %s", exc)
                try:
                    from src.agentic.observability.metrics import OBSERVABILITY_ERRORS_TOTAL

                    OBSERVABILITY_ERRORS_TOTAL.labels(component="checkpoint_retention").inc()
                except (ImportError, RuntimeError, TypeError, ValueError):
                    logger.debug("Could not record checkpoint retention failure metric", exc_info=True)
                with suppress(Exception):
                    await emit_registered_notification(
                        event_type="retention_failed",
                        severity="warning",
                        title="Postgres checkpoint retention failed",
                        summary="Scheduled checkpoint retention cleanup raised an error; check database migration 002_checkpoint_retention.",
                        source="api.retention",
                        metadata={"error_type": exc.__class__.__name__},
                    )


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    """Manages application lifecycle: initializes graph and background resources."""
    settings = get_settings()
    logger.info(f"Starting Agentic Platform on environment='{settings.environment}'...")

    from src.agentic.core.providers import (
        register_mcp_manager_provider,
        register_postgres_pool_provider,
        register_temporal_client_provider,
    )
    from src.agentic.core.redis import aclose_redis_pools, verify_state_redis_policy
    from src.agentic.memory.migrations import check_database_migrations, run_database_migrations
    from src.agentic.memory.short_term import initialize_checkpointer
    from src.agentic.observability.tracing import configure_tracing
    from src.agentic.tools.mcp_client import get_mcp_client_manager
    from src.agentic.workflows.client import get_temporal_client

    # Keep the provider indirection dynamic so audit/health callers observe
    # the active short-term pool even when startup wiring or tests replace it.
    register_postgres_pool_provider(_get_registered_postgres_pool)
    register_temporal_client_provider(get_temporal_client)
    register_mcp_manager_provider(get_mcp_client_manager)

    # Explicit startup configuration; importing the observability package must
    # not mutate global tracer state as a side effect.
    configure_tracing(settings)

    stop_poller = asyncio.Event()
    poller = asyncio.create_task(_poll_rag_invalidation(stop_poller))
    from src.agentic.api.routes.admin import listen_for_runtime_reload

    reload_listener = asyncio.create_task(listen_for_runtime_reload(stop_poller))
    retention_task = asyncio.create_task(_run_retention_cleanup(stop_poller))
    try:
        strict = is_strict_env(settings)
        if strict:
            # Refuse to start against an evictable state Redis (allkeys-lru).
            await asyncio.to_thread(verify_state_redis_policy, settings.redis_state_url)
        if settings.use_postgres_checkpoint or strict:
            if settings.auto_run_migrations or not strict:
                await asyncio.to_thread(run_database_migrations)
            else:
                at_head = await asyncio.to_thread(check_database_migrations)
                if not at_head:
                    raise RuntimeError(
                        "Database schema is not at Alembic head; run db-migration-job before starting API."
                    )
        checkpointer = await initialize_checkpointer()
        app.state.graph = get_supervisor_graph(checkpointer=checkpointer)
        logger.info("Supervisor LangGraph initialized and cached in app.state.")

        async_worker_pool = None
        if settings.chat_queue_enabled and settings.service_role == "all":
            from src.agentic.api.queue import get_chat_queue
            from src.agentic.api.queue_worker import ChatAsyncWorkerPool
            from src.agentic.safety.guardrails import get_guardrails

            async_worker_pool = ChatAsyncWorkerPool(
                queue=get_chat_queue(),
                graph_getter=lambda: app.state.graph,
                guardrails_getter=get_guardrails,
            )
            await async_worker_pool.start()
        app.state.async_worker_pool = async_worker_pool

        notification_service = None
        if (
            settings.notifications_enabled
            and settings.notifications_consumer_enabled
            and settings.service_role in {"all", "api"}
        ):
            from src.agentic.notifications.service import get_notification_service

            notification_service = get_notification_service()
            await notification_service.start_consumer()
        yield
    finally:
        app.state.async_worker_pool = None
        if "async_worker_pool" in locals() and async_worker_pool is not None:
            with suppress(Exception):
                await async_worker_pool.stop()
        with suppress(Exception):
            from src.agentic.api.queue import get_chat_queue

            await get_chat_queue().aclose()
        stop_poller.set()
        poller.cancel()
        with suppress(asyncio.CancelledError, Exception):
            await poller
        reload_listener.cancel()
        with suppress(asyncio.CancelledError, Exception):
            await reload_listener
        retention_task.cancel()
        with suppress(asyncio.CancelledError, Exception):
            await retention_task
        logger.info("Shutting down Agentic Platform...")
        for label, closer in (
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
            ("Redis pools", aclose_redis_pools),
            ("OTel tracer", _shutdown_tracing),
        ):
            try:
                await closer()
            except Exception as e:
                logger.warning("Error while closing %s: %s", label, e)


async def _poll_rag_invalidation(stop: asyncio.Event) -> None:
    """Compatibility wrapper for the shared RAG invalidation poller."""
    from src.agentic.cache.rag_invalidation import poll_rag_invalidation

    await poll_rag_invalidation(stop)


async def _close_background_tasks() -> None:
    from src.agentic.orchestrator.nodes.finalize import wait_all_background_tasks

    await wait_all_background_tasks(timeout=5.0)


async def _close_notification_clients() -> None:
    from src.agentic.notifications.service import aclose_notification_clients

    await aclose_notification_clients()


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


def create_app() -> FastAPI:
    """Application factory for FastAPI server."""
    settings = get_settings()
    strict = is_strict_env(settings)
    app = FastAPI(
        title="Agentic Multi-Agent Platform",
        description="Hierarchical Multi-Agent Platform: LangGraph Supervisor, A2A Sub-Agents, FastMCP Tools, LlamaIndex RAG",
        version="0.1.0",
        lifespan=lifespan,
        docs_url=None if strict else "/docs",
        redoc_url=None if strict else "/redoc",
        openapi_url=None if strict else "/openapi.json",
    )

    # CORS configuration with zero-trust domain policy
    cors_origins = settings.allowed_origins
    if settings.environment in ["development", "test"] and not cors_origins:
        cors_origins = ["*"]

    # Middleware order matters: ``add_middleware`` prepends, so the last added
    # is outermost. CORS must be outermost so early rejections (429/503/413)
    # still carry Access-Control-* headers and preflight is never rate-limited.
    app.add_middleware(RequestIDAndMetricsMiddleware)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=cors_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # Mount routers
    app.include_router(health_router)
    app.include_router(chat_router)
    app.include_router(chat_jobs_router)
    app.include_router(approvals_router)
    app.include_router(admin_router)
    app.include_router(webhooks_router)
    app.include_router(notifications_router)

    try:
        from opentelemetry.instrumentation.fastapi import FastAPIInstrumentor

        FastAPIInstrumentor().instrument_app(
            app, excluded_urls="/healthz,/readyz,/metrics"
        )
    except Exception as exc:
        logger.debug("FastAPIInstrumentor skipped: %s", exc)

    return app


app = create_app()
