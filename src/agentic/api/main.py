"""FastAPI main entrypoint with lifespan management and router mounting."""

import asyncio
import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager, suppress

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from src.agentic.api.middleware import RequestIDAndMetricsMiddleware
from src.agentic.api.routes.admin import router as admin_router
from src.agentic.api.routes.approvals import router as approvals_router
from src.agentic.api.routes.chat import router as chat_router
from src.agentic.api.routes.health import router as health_router
from src.agentic.core.config import get_settings, is_strict_env
from src.agentic.core.context import REQUEST_ID_VAR
from src.agentic.orchestrator.graph import get_supervisor_graph


class RequestContextFilter(logging.Filter):
    """Attach the active request correlation id to every log record."""

    def filter(self, record: logging.LogRecord) -> bool:
        record.request_id = REQUEST_ID_VAR.get()
        return True


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s [request_id=%(request_id)s]: %(message)s",
)
for _handler in logging.getLogger().handlers:
    _handler.addFilter(RequestContextFilter())
logger = logging.getLogger("agentic-platform")


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Manages application lifecycle: initializes graph and background resources."""
    settings = get_settings()
    logger.info(f"Starting Agentic Platform on environment='{settings.environment}'...")

    from src.agentic.core.redis import aclose_redis_pools
    from src.agentic.memory.migrations import check_database_migrations, run_database_migrations
    from src.agentic.memory.short_term import initialize_checkpointer

    stop_poller = asyncio.Event()
    poller = asyncio.create_task(_poll_rag_invalidation(stop_poller))
    try:
        strict = is_strict_env(settings)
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
        yield
    finally:
        stop_poller.set()
        poller.cancel()
        with suppress(asyncio.CancelledError, Exception):
            await poller
        logger.info("Shutting down Agentic Platform...")
        for label, closer in (
            ("background tasks", _close_background_tasks),
            ("A2A HTTP client", _close_a2a_client),
            ("LLM HTTP clients", _close_llm_clients),
            ("MCP sessions & tool clients", _close_mcp_and_tool_clients),
            ("Temporal clients", _close_temporal_clients),
            ("Qdrant clients", _close_qdrant_clients),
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
    """Apply cross-replica RAG cache invalidations from the shared generation key."""
    from src.agentic.cache.rag_cache import get_rag_cache

    cache = get_rag_cache()
    while not stop.is_set():
        try:
            await asyncio.to_thread(cache.check_invalidation_generation)
        except Exception as e:  # observability must never crash the poller
            logger.warning("RAG invalidation poll failed: %s", e)
        with suppress(asyncio.TimeoutError):
            await asyncio.wait_for(stop.wait(), timeout=5.0)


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


async def _close_checkpointer() -> None:
    from src.agentic.memory.short_term import close_checkpointer

    await close_checkpointer()


async def _close_thread_registry() -> None:
    from src.agentic.memory.thread_registry import get_thread_registry

    await get_thread_registry().aclose()


def create_app() -> FastAPI:
    """Application factory for FastAPI server."""
    settings = get_settings()
    app = FastAPI(
        title="Agentic Multi-Agent Platform",
        description="Hierarchical Multi-Agent Platform: LangGraph Supervisor, A2A Sub-Agents, FastMCP Tools, LlamaIndex RAG",
        version="0.1.0",
        lifespan=lifespan,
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
    app.include_router(approvals_router)
    app.include_router(admin_router)

    try:
        from opentelemetry.instrumentation.fastapi import FastAPIInstrumentor

        FastAPIInstrumentor().instrument_app(
            app, excluded_urls="/healthz,/readyz,/metrics"
        )
    except Exception as exc:
        logger.debug("FastAPIInstrumentor skipped: %s", exc)

    return app


app = create_app()
