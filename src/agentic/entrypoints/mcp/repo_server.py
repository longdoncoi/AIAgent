"""MCP v2 repo server (unified tenant resolver, quota lock, 5,000-entry list cap)."""

from __future__ import annotations

import argparse
import asyncio
from pathlib import Path
from typing import Any

from fastapi import FastAPI, Header, Request
from fastapi.responses import JSONResponse

from src.agentic.domain.config import load_settings
from src.agentic.domain.errors import AuthorizationError, DomainError
from src.agentic.entrypoints.mcp.security import verify_mcp_caller
from src.agentic.infrastructure.security.policy import PolicyManager

_LIST_CAP = 5000


def _safe_child(root: Path, relative_path: str) -> Path:
    resolved_root = root.resolve()
    target = (resolved_root / relative_path).resolve()
    if not target.is_relative_to(resolved_root):
        raise AuthorizationError("Path traversal outside workspace root is forbidden.")
    return target


def create_repo_app(workspace_root: Path | None = None) -> FastAPI:
    cfg = load_settings(service_role="mcp")
    policy = PolicyManager(cfg.policies_path, strict=cfg.is_strict)
    root = (workspace_root or cfg.project_root).resolve()
    scratch_base = (cfg.data_dir / "scratch").resolve()
    quota_lock = asyncio.Lock()

    app = FastAPI(title="MCP v2 Repo Server", version="2.0.0")

    @app.exception_handler(DomainError)
    async def _err(request: Request, exc: DomainError) -> JSONResponse:
        return JSONResponse(status_code=exc.status_code, content=exc.to_problem(), media_type="application/problem+json")

    @app.get("/healthz")
    async def healthz() -> dict[str, str]:
        return {"status": "ok", "server": "repo"}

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
        tenant = verify_mcp_caller(
            service_name=x_service_name,
            internal_token=x_internal_token,
            tenant_id=x_tenant_id,
            tool_name=tool_name,
            auth=cfg.auth,
            protocols=cfg.protocols,
            policy=policy,
            strict=cfg.is_strict,
        )
        if tool_name == "repo_list_files":
            target = _safe_child(root, str(args.get("path", ".")))
            items: list[str] = []
            for p in sorted(target.rglob("*")):
                if p.is_file():
                    items.append(str(p.relative_to(root)))
                if len(items) >= _LIST_CAP:
                    break
            return {"jsonrpc": "2.0", "id": body.get("id"), "result": {"content": [{"type": "text", "text": "\n".join(items)}]}}
        if tool_name == "repo_read_file":
            target = _safe_child(root, str(args["path"]))
            text = await asyncio.to_thread(target.read_text, encoding="utf-8")
            return {"jsonrpc": "2.0", "id": body.get("id"), "result": {"content": [{"type": "text", "text": text[:64_000]}]}}
        if tool_name == "repo_write_file":
            async with quota_lock:
                tenant_dir = _safe_child(scratch_base, tenant)
                tenant_dir.mkdir(parents=True, exist_ok=True)
                target = _safe_child(tenant_dir, str(args["path"]))
                target.parent.mkdir(parents=True, exist_ok=True)
                content = str(args.get("content", ""))
                if len(content.encode("utf-8")) > 1_048_576:
                    raise AuthorizationError("Write exceeds 1 MiB scratch quota.")
                await asyncio.to_thread(target.write_text, content, encoding="utf-8")
            return {"jsonrpc": "2.0", "id": body.get("id"), "result": {"content": [{"type": "text", "text": f"Wrote {args['path']}"}]}}
        return {"jsonrpc": "2.0", "id": body.get("id"), "result": {"isError": True, "content": [{"type": "text", "text": f"Unsupported tool: {tool_name}"}]}}

    return app


def main() -> None:
    import uvicorn

    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=9002)
    parser.add_argument("--transport", default="streamable-http")
    args = parser.parse_args()
    uvicorn.run(create_repo_app(), host="0.0.0.0", port=args.port)
