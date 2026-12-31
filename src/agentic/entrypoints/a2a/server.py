"""Single canonical A2A v0.3+ HTTP/SSE server (chat | rag | coding) with live streaming."""

from __future__ import annotations

import argparse
import json
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from typing import Any, Literal, cast

from fastapi import FastAPI, Header, Request
from fastapi.responses import JSONResponse, StreamingResponse

from src.agentic.application.container import AppContainer, build_container
from src.agentic.domain.config import load_settings
from src.agentic.domain.context import ExecutionContext, Principal
from src.agentic.domain.errors import AuthenticationError, DomainError
from src.agentic.domain.models import AgentName


def create_a2a_app(agent_name: AgentName, *, container: AppContainer | None = None) -> FastAPI:
    cfg = load_settings(service_role="agent")
    app_container = container or build_container(cfg, role="agent")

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
        return JSONResponse(status_code=exc.status_code, content=exc.to_problem(), media_type="application/problem+json")

    @app.get("/healthz")
    async def healthz() -> dict[str, str]:
        return {"status": "ok", "agent": agent_name}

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
        # Verify Ed25519 envelope EXACTLY ONCE at the server boundary (fixes v1 4x verify!).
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
            async for chunk in app_container.agent_runner.stream_step(
                agent_name,
                instruction,
                context=ctx,
                idempotency_key=idempotency_key or turn_id,
                timeout_seconds=app_container.settings.protocols.a2a_call_timeout_seconds,
            ):
                yield f"data: {json.dumps({'kind': chunk.kind, 'text': chunk.text, 'metadata': chunk.metadata}, ensure_ascii=False)}\n\n"
            yield "data: [DONE]\n\n"

        return StreamingResponse(_sse(), media_type="text/event-stream")

    return app


def main() -> None:
    import uvicorn

    parser = argparse.ArgumentParser()
    parser.add_argument("--agent", choices=("chat", "rag", "coding"), default="chat")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=9100)
    args = parser.parse_args()
    name = cast(Literal["chat", "rag", "coding"], args.agent)
    uvicorn.run(create_a2a_app(name), host=args.host, port=args.port)
