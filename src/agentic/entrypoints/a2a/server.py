"""Single canonical A2A v0.3+ HTTP/SSE server (chat | rag | coding) with idempotency & backpressure."""

from __future__ import annotations

import argparse
import asyncio
import hmac
import json
import os
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from typing import Any, Literal, cast

from fastapi import FastAPI, Header, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

from src.agentic.application.container import AppContainer, build_container
from src.agentic.domain.config import load_settings
from src.agentic.domain.context import ExecutionContext, Principal
from src.agentic.domain.errors import AuthenticationError, DomainError, ValidationDomainError
from src.agentic.domain.models import AgentName
from src.agentic.infrastructure.observability.metrics import REGISTRY

_ALLOWED_METHODS = frozenset({"message/stream", "message/send"})


def create_a2a_app(agent_name: AgentName, *, container: AppContainer | None = None) -> FastAPI:
    app_container = (
        container
        if container is not None
        else build_container(load_settings(service_role="agent"), role="agent")
    )
    concurrency_sem = asyncio.Semaphore(max(1, app_container.settings.protocols.a2a_max_concurrent_requests))

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
        app.state.container = app_container
        await app_container.start()
        try:
            yield
        finally:
            await app_container.close()

    app = FastAPI(title=f"AIAgent A2A Server ({agent_name})", version="2.0.0", lifespan=lifespan)
    app.state.container = app_container

    @app.exception_handler(DomainError)
    async def _on_domain_error(request: Request, exc: DomainError) -> JSONResponse:
        del request
        return JSONResponse(status_code=exc.status_code, content=exc.to_problem(), media_type="application/problem+json")

    @app.get("/healthz")
    async def healthz() -> dict[str, str]:
        return {"status": "ok", "agent": agent_name}

    @app.get("/readyz")
    async def readyz(response: Response) -> dict[str, object]:
        snap = await app_container.health_snapshot()
        if snap.get("status") != "ok":
            response.status_code = 503
        return snap

    @app.get("/metrics")
    async def metrics(authorization: str | None = Header(default=None)) -> Response:
        token_secret = app_container.settings.auth.metrics_auth_token
        if app_container.settings.is_strict or token_secret is not None:
            if token_secret is None or not token_secret.get_secret_value().strip():
                raise AuthenticationError("Metrics bearer token is not configured.")
            expected = f"Bearer {token_secret.get_secret_value()}"
            if not authorization or not hmac.compare_digest(authorization, expected):
                raise AuthenticationError("Invalid metrics bearer token.")
        payload = await asyncio.to_thread(generate_latest, REGISTRY)
        return Response(content=payload, media_type=CONTENT_TYPE_LATEST)

    @app.get("/.well-known/agent-card.json")
    async def agent_card() -> dict[str, object]:
        card = app_container.a2a_cards[agent_name]
        return card.to_a2a_dict()

    @app.post("/")
    async def jsonrpc_entry(
        body: dict[str, Any],
        x_a2a_identity: str | None = Header(default=None),
        idempotency_key: str = Header(default=""),
        x_approval_grant: str | None = Header(default=None),
    ) -> StreamingResponse:
        method = str(body.get("method", "message/stream")).strip()
        if method not in _ALLOWED_METHODS:
            raise ValidationDomainError(f"Unsupported A2A method: {method!r}")

        if app_container.settings.is_strict or x_a2a_identity:
            if app_container.a2a_verifier is None:
                raise AuthenticationError("A2A verifier unavailable.")
            claims = await app_container.a2a_verifier.verify_once(x_a2a_identity or "")
            tenant_id = str(claims["tenant_id"])
            owner_id = str(claims["owner_id"])
            thread_id = str(claims["thread_id"])
            turn_id = str(claims["turn_id"])
        else:
            tenant_id, owner_id, thread_id, turn_id = "default", "dev", "dev-thread", "dev-turn"

        params = body.get("params") or {}
        message = params.get("message") or {}
        parts = message.get("parts") or []
        instruction = " ".join(str(p.get("text", "")) for p in parts if isinstance(p, dict)).strip()
        eff_idem = idempotency_key.strip() or turn_id
        ctx = ExecutionContext(
            principal=Principal(subject=owner_id, tenant_id=tenant_id),
            request_id=str(body.get("id", "req")),
            turn_id=turn_id,
            thread_id=thread_id,
            agent_name=agent_name,
            approval_grant_token=x_approval_grant,
        )

        async def _sse() -> Any:
            assert app_container.agent_runner is not None
            async with concurrency_sem:
                if app_container.a2a_task_store is not None and idempotency_key.strip():
                    cached = await app_container.a2a_task_store.get_idempotent(
                        tenant_id=tenant_id, owner_id=owner_id, idempotency_key=eff_idem
                    )
                    if cached is not None:
                        yield f"data: {json.dumps({'kind': 'final', 'text': cached.get('text', ''), 'metadata': cached.get('metadata', {})}, ensure_ascii=False)}\n\n"
                        yield "data: [DONE]\n\n"
                        return

                async for chunk in app_container.agent_runner.stream_step(
                    agent_name,
                    instruction,
                    context=ctx,
                    idempotency_key=eff_idem,
                    timeout_seconds=app_container.settings.protocols.a2a_call_timeout_seconds,
                ):
                    if chunk.kind == "final" and app_container.a2a_task_store is not None and idempotency_key.strip():
                        await app_container.a2a_task_store.save_idempotent(
                            tenant_id=tenant_id,
                            owner_id=owner_id,
                            idempotency_key=eff_idem,
                            payload={"text": chunk.text, "metadata": chunk.metadata},
                        )
                    yield f"data: {json.dumps({'kind': chunk.kind, 'text': chunk.text, 'metadata': chunk.metadata}, ensure_ascii=False)}\n\n"
                yield "data: [DONE]\n\n"

        return StreamingResponse(_sse(), media_type="text/event-stream")

    return app


def _default_agent_from_env() -> str:
    explicit = os.environ.get("A2A_AGENT", "").strip().lower()
    if explicit in {"chat", "rag", "coding"}:
        return explicit
    legacy_module = os.environ.get("AGENT_MODULE", "")
    for candidate in ("chat", "rag", "coding"):
        if legacy_module.endswith(f".{candidate}.server"):
            return candidate
    return "chat"


def main() -> None:
    import uvicorn

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--agent",
        choices=("chat", "rag", "coding"),
        default=_default_agent_from_env(),
    )
    parser.add_argument("--host", default=os.environ.get("HOST", "0.0.0.0"))
    parser.add_argument("--port", type=int, default=int(os.environ.get("AGENT_PORT", "9100")))
    args = parser.parse_args()
    name = cast(Literal["chat", "rag", "coding"], args.agent)
    uvicorn.run(create_a2a_app(name), host=args.host, port=args.port)
