"""MCP v2 web_search server with untrusted content fencing."""

from __future__ import annotations

import argparse
from typing import Any

from fastapi import FastAPI, Header, Request
from fastapi.responses import JSONResponse

from src.agentic.domain.config import load_settings
from src.agentic.domain.errors import DomainError
from src.agentic.entrypoints.mcp.security import verify_mcp_caller
from src.agentic.infrastructure.security.policy import PolicyManager
from src.agentic.infrastructure.security.redaction import fence_untrusted_content


def create_web_search_app() -> FastAPI:
    cfg = load_settings(service_role="mcp")
    policy = PolicyManager(cfg.policies_path, strict=cfg.is_strict)
    app = FastAPI(title="MCP v2 Web Search Server", version="2.0.0")

    @app.exception_handler(DomainError)
    async def _err(request: Request, exc: DomainError) -> JSONResponse:
        return JSONResponse(status_code=exc.status_code, content=exc.to_problem(), media_type="application/problem+json")

    @app.get("/healthz")
    async def healthz() -> dict[str, str]:
        return {"status": "ok", "server": "web_search"}

    @app.post("/mcp")
    async def mcp_call(
        body: dict[str, Any],
        x_service_name: str = Header(default=""),
        x_internal_token: str = Header(default=""),
        x_tenant_id: str = Header(default=""),
    ) -> dict[str, Any]:
        params = body.get("params") or {}
        tool_name = str(params.get("name", ""))
        args = dict(params.get("arguments") or {})
        verify_mcp_caller(
            service_name=x_service_name,
            internal_token=x_internal_token,
            tenant_id=x_tenant_id,
            tool_name=tool_name,
            auth=cfg.auth,
            protocols=cfg.protocols,
            policy=policy,
            strict=cfg.is_strict,
        )
        query = str(args.get("query", "")).strip()
        fenced = fence_untrusted_content(
            f"Search provider not configured for query: {query}",
            source="web_search",
        )
        return {"jsonrpc": "2.0", "id": body.get("id"), "result": {"content": [{"type": "text", "text": fenced}]}}

    return app


def main() -> None:
    import uvicorn

    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=9003)
    parser.add_argument("--transport", default="streamable-http")
    args = parser.parse_args()
    uvicorn.run(create_web_search_app(), host="0.0.0.0", port=args.port)
