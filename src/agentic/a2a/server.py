"""Starlette/ASGI composition for an A2A agent server.

The executor and request models stay in :mod:`src.agentic.a2a.executor`; this
module owns only HTTP wiring (health, readiness, metrics, compatibility task
routes) so the executor file can stay focused on task execution.
"""

from __future__ import annotations

import asyncio
import json
import logging
from collections.abc import AsyncIterator, Awaitable, Callable
from typing import TYPE_CHECKING, Any
from urllib.parse import urlparse

from a2a.server.apps import A2AStarletteApplication
from a2a.server.request_handlers import DefaultRequestHandler
from a2a.server.tasks import InMemoryTaskStore, TaskStore
from a2a.utils.constants import AGENT_CARD_WELL_KNOWN_PATH
from opentelemetry.trace.propagation.tracecontext import TraceContextTextMapPropagator
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from pydantic import ValidationError
from sse_starlette.sse import EventSourceResponse
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse, Response
from starlette.routing import Route

from src.agentic.a2a.cards import AgentCard, configure_agent_card_urls
from src.agentic.a2a.task_store import RedisTaskStore
from src.agentic.core.config import Settings
from src.agentic.observability.metrics_auth import authorize_metrics_request

if TYPE_CHECKING:
    from src.agentic.a2a.executor import A2AAgentExecutor


class DeferredGraph:
    """Resolve an agent graph on first use instead of at module import.

    Agent server modules are imported by tooling, tests and the control plane.
    Building a graph (and its checkpointer/Redis clients) during import made
    those processes pay for state they never use and could fail startup before
    configuration was validated.
    """

    def __init__(self, factory: Callable[[], Any]) -> None:
        self._factory = factory
        self._graph: Any = None

    def _resolve(self) -> Any:
        if self._graph is None:
            self._graph = self._factory()
        return self._graph

    def __getattr__(self, name: str) -> Any:
        return getattr(self._resolve(), name)


def create_a2a_server(
    card: AgentCard,
    graph: Any,
    readiness_check: Callable[[], Awaitable[tuple[bool, dict[str, str]]]] | None = None,
    lifespan: Any | None = None,
    task_store: TaskStore | None = None,
) -> Starlette:
    """Build an official ``A2AStarletteApplication`` server backed by ``DefaultRequestHandler``."""
    # Imported lazily: the executor module re-exports this function, so a
    # module-level import here would create an import cycle.
    from src.agentic.a2a.executor import (
        A2AAgentExecutor,
        A2ATaskRequest,
        _A2AServiceAuthMiddleware,
        get_settings,
    )

    executor: A2AAgentExecutor = A2AAgentExecutor(card=card, graph=graph)
    settings = get_settings()
    configure_agent_card_urls(settings)
    from src.agentic.observability.logging import configure_json_logging
    from src.agentic.observability.tracing import configure_tracing

    # Agent servers are standalone ASGI processes without the API lifespan.
    configure_json_logging(logging.INFO)
    configure_tracing(settings)
    if task_store is not None:
        effective_task_store = task_store
    elif settings.redis_state_url:
        effective_task_store = RedisTaskStore()
    else:
        effective_task_store = InMemoryTaskStore()
    request_handler = DefaultRequestHandler(
        agent_executor=executor,
        task_store=effective_task_store,
    )
    a2a_app = A2AStarletteApplication(
        agent_card=card,
        http_handler=request_handler,
    )
    app = a2a_app.build(
        agent_card_url=AGENT_CARD_WELL_KNOWN_PATH,
        rpc_url="/a2a",
        lifespan=lifespan,
    )
    app.state.a2a_app = a2a_app
    app.state.a2a_handler = request_handler
    app.state.a2a_executor = executor
    app.state.task_store = effective_task_store

    async def health(_request: Request) -> JSONResponse:
        return JSONResponse({"status": "ok", "agent": card.name})

    async def ready(_request: Request) -> Response:
        """Readiness probe verifying downstream agent dependencies."""
        from src.agentic.a2a import executor as executor_module

        settings = executor_module.get_settings()
        checks: dict[str, str] = {}
        is_ready = True
        if settings.require_model_gateway_ready:
            from src.agentic.core.providers import get_registered_model_endpoints

            try:
                model_eps = [
                    ep
                    for ep in get_registered_model_endpoints(settings)
                    if getattr(ep, "role", "") in {"primary", "backup"}
                ]
            except RuntimeError:
                model_eps = []
            if model_eps:
                seen: set[tuple[str, int]] = set()
                gw_ok = False
                for ep in model_eps:
                    hp = (ep.host, ep.port)
                    if hp in seen:
                        continue
                    seen.add(hp)
                    if await asyncio.to_thread(executor_module._tcp_reachable, ep.host, ep.port):
                        gw_ok = True
                        break
            else:
                parsed = urlparse(settings.litellm_base_url)
                gw_ok = await asyncio.to_thread(
                    executor_module._tcp_reachable,
                    parsed.hostname or "localhost",
                    parsed.port or (443 if parsed.scheme == "https" else 80),
                )
            checks["model_gateway"] = "ok" if gw_ok else "offline"
            if not gw_ok:
                is_ready = False
        if readiness_check is not None:
            dep_ok, dep_checks = await readiness_check()
            checks.update(dep_checks)
            if not dep_ok:
                is_ready = False
        return JSONResponse(
            status_code=200 if is_ready else 503,
            content={
                "status": "ready" if is_ready else "unhealthy",
                "agent": card.name,
                "checks": checks,
            },
        )

    async def metrics(request: Request) -> Response:
        """Expose the process registry scraped by the agent ServiceMonitor."""
        from src.agentic.a2a import executor as executor_module

        decision = authorize_metrics_request(
            request.headers.get("authorization"), executor_module.get_settings()
        )
        if not decision.allowed:
            return JSONResponse(
                status_code=decision.status_code,
                content={"detail": decision.detail},
                headers=decision.headers,
            )
        return Response(content=generate_latest(), media_type=CONTENT_TYPE_LATEST)

    def _validate_target(target_agent: str) -> JSONResponse | None:
        if target_agent != card.name and target_agent != card.name.replace("_agent", ""):
            return JSONResponse(
                status_code=400,
                content={
                    "detail": f"Target agent mismatch: expected '{card.name}', got '{target_agent}'"
                },
            )
        return None

    async def run_task(raw_request: Request) -> Response:
        """Compatibility REST task endpoint delegating to the A2A executor."""
        from src.agentic.a2a import executor as executor_module

        try:
            body = await raw_request.json()
            task_req = A2ATaskRequest.model_validate(body)
        except ValidationError as exc:
            return JSONResponse(status_code=422, content={"detail": json.loads(exc.json())})
        except Exception:
            return JSONResponse(status_code=400, content={"detail": "Invalid JSON payload."})

        mismatch = _validate_target(task_req.target_agent)
        if mismatch is not None:
            return mismatch

        tracer = executor_module.trace.get_tracer("agentic-a2a")
        extracted_context = TraceContextTextMapPropagator().extract(carrier=raw_request.headers)
        with tracer.start_as_current_span(
            f"a2a.agent.{card.name}", context=extracted_context
        ) as span:
            span.set_attribute("a2a.caller", task_req.caller)
            span.set_attribute("a2a.task_id", task_req.task_id)
            resp = await executor.execute_task_request(task_req)
            return JSONResponse(resp.model_dump(mode="json"))

    async def run_task_stream(raw_request: Request) -> Response:
        """Compatibility SSE streaming endpoint delegating to the A2A executor."""
        from src.agentic.a2a import executor as executor_module

        try:
            body = await raw_request.json()
            task_req = A2ATaskRequest.model_validate(body)
        except ValidationError as exc:
            return JSONResponse(status_code=422, content={"detail": json.loads(exc.json())})
        except Exception:
            return JSONResponse(status_code=400, content={"detail": "Invalid JSON payload."})

        mismatch = _validate_target(task_req.target_agent)
        if mismatch is not None:
            return mismatch

        tracer = executor_module.trace.get_tracer("agentic-a2a")
        extracted_context = TraceContextTextMapPropagator().extract(carrier=raw_request.headers)

        async def _stream_generator() -> AsyncIterator[dict[str, str]]:
            with tracer.start_as_current_span(
                f"a2a.agent.{card.name}.stream", context=extracted_context
            ) as span:
                span.set_attribute("a2a.caller", task_req.caller)
                span.set_attribute("a2a.task_id", task_req.task_id)
                span.set_attribute("a2a.stream", True)
                async for ev in executor.execute_stream(task_req):
                    yield {
                        "event": str(ev.get("event", "message")),
                        "data": json.dumps(ev, ensure_ascii=False),
                    }

        return EventSourceResponse(_stream_generator())

    sdk_extra_routes = [
        route
        for route in a2a_app.routes(agent_card_url="/a2a/card", rpc_url="/")
        if getattr(route, "path", None) in {"/", "/a2a/card"}
    ]
    app.routes.extend(
        [
            *sdk_extra_routes,
            Route("/health", health, methods=["GET"], name="health"),
            Route("/ready", ready, methods=["GET"], name="ready"),
            Route("/metrics", metrics, methods=["GET"], name="metrics"),
            Route("/a2a/tasks", run_task, methods=["POST"], name="a2a_tasks"),
            Route("/a2a/tasks/stream", run_task_stream, methods=["POST"], name="a2a_tasks_stream"),
        ]
    )
    def _current_settings() -> Settings:
        # Resolve through the executor module at request time so the server
        # and its tests use the same settings source as the executor.
        from src.agentic.a2a import executor as executor_module

        return executor_module.get_settings()

    app.add_middleware(
        _A2AServiceAuthMiddleware,
        settings_provider=_current_settings,
    )
    return app
