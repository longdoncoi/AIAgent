"""MCP v2 code_exec server backed by K8s gVisor (ConfigMap) or Docker (dev only)."""

from __future__ import annotations

import argparse
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, Header, Request
from fastapi.responses import JSONResponse

from src.agentic.domain.config import load_settings
from src.agentic.domain.errors import DomainError
from src.agentic.domain.models import canonical_args_digest
from src.agentic.entrypoints.mcp.security import verify_mcp_caller
from src.agentic.infrastructure.redis.pools import RedisPoolManager
from src.agentic.infrastructure.security.approvals import Ed25519ApprovalCrypto
from src.agentic.infrastructure.security.policy import PolicyManager
from src.agentic.infrastructure.tools.sandbox_docker import DockerDevSandbox
from src.agentic.infrastructure.tools.sandbox_k8s import KubernetesGVisorSandbox
from src.agentic.ports.tools import SandboxProtocol


def create_code_exec_app() -> FastAPI:
    cfg = load_settings(service_role="mcp")
    policy = PolicyManager(
        cfg.policies_path,
        strict=cfg.is_strict,
        max_timeout_seconds=cfg.sandbox.execution_timeout_seconds,
    )
    redis_pools = (
        RedisPoolManager(cfg.redis, strict=cfg.is_strict)
        if (cfg.redis.state_url or cfg.is_strict)
        else None
    )
    state_redis = redis_pools.state_client() if redis_pools is not None else None
    crypto = Ed25519ApprovalCrypto(cfg.auth, redis=state_redis, strict=cfg.is_strict)

    sandbox: SandboxProtocol | None = None
    if cfg.sandbox.backend == "k8s":
        sandbox = KubernetesGVisorSandbox(cfg.sandbox)
    elif cfg.sandbox.backend == "docker":
        sandbox = DockerDevSandbox(cfg.sandbox, strict=cfg.is_strict)

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncGenerator[None, None]:
        if redis_pools is not None and cfg.is_strict:
            await redis_pools.verify_state_policy()
        try:
            yield
        finally:
            if sandbox is not None:
                await sandbox.aclose()
            if redis_pools is not None:
                await redis_pools.aclose()

    app = FastAPI(title="MCP v2 Code Exec Server", version="2.0.0", lifespan=lifespan)

    @app.exception_handler(DomainError)
    async def _err(request: Request, exc: DomainError) -> JSONResponse:
        del request
        return JSONResponse(status_code=exc.status_code, content=exc.to_problem(), media_type="application/problem+json")

    @app.get("/healthz")
    async def healthz() -> dict[str, str]:
        return {"status": "ok", "server": "code_exec", "sandbox": cfg.sandbox.backend}

    @app.get("/readyz")
    async def readyz() -> JSONResponse:
        redis_ok = True
        if redis_pools is not None:
            status = await redis_pools.ping_all()
            redis_ok = bool(status.get("state", False))
        ok = redis_ok or not cfg.is_strict
        return JSONResponse(
            status_code=200 if ok else 503,
            content={"status": "ok" if ok else "degraded", "redis_state": redis_ok, "sandbox": cfg.sandbox.backend},
        )

    @app.post("/mcp")
    async def mcp_call(
        body: dict[str, Any],
        x_service_name: str = Header(default=""),
        x_internal_token: str = Header(default=""),
        x_tenant_id: str = Header(default=""),
        x_owner_id: str = Header(default=""),
        x_approval_grant: str = Header(default=""),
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
        await crypto.verify_and_consume(
            x_approval_grant,
            expected_tenant_id=tenant,
            expected_tool_name=tool_name,
            expected_args_digest=canonical_args_digest(tool_name, args),
            expected_owner_id=x_owner_id.strip() or None,
        )
        if sandbox is None:
            return {
                "jsonrpc": "2.0",
                "id": body.get("id"),
                "result": {"isError": True, "content": [{"type": "text", "text": "Sandbox backend is disabled."}]},
            }
        lang = "python" if tool_name == "code_exec_python" else "bash"
        res = await sandbox.execute(
            lang,
            str(args.get("code") or args.get("command") or ""),
            timeout_seconds=policy.get_tool_timeout(tool_name),
            tenant_id=tenant,
        )
        return {
            "jsonrpc": "2.0",
            "id": body.get("id"),
            "result": {
                "isError": res.exit_code != 0,
                "content": [{"type": "text", "text": res.stdout or res.stderr}],
            },
        }

    return app


def main() -> None:
    import uvicorn

    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=9001)
    parser.add_argument("--transport", default="streamable-http")
    args = parser.parse_args()
    uvicorn.run(create_code_exec_app(), host="0.0.0.0", port=args.port)
