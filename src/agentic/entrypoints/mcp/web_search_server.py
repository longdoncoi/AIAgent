"""MCP v2 web_search server with SSRF protection, bounded reads, and untrusted fencing."""

from __future__ import annotations

import argparse
import ipaddress
import os
import socket
from typing import Any
from urllib.parse import urlparse

import httpx
from fastapi import FastAPI, Header, Request
from fastapi.responses import JSONResponse

from src.agentic.domain.config import load_settings
from src.agentic.domain.errors import AuthorizationError, DomainError
from src.agentic.entrypoints.mcp.security import verify_mcp_caller
from src.agentic.infrastructure.security.policy import PolicyManager
from src.agentic.infrastructure.security.redaction import fence_untrusted_content

_MAX_RESPONSE_BYTES = 262_144
_SEARCH_TIMEOUT_SECONDS = 8.0


def _is_forbidden_ip(ip_obj: ipaddress.IPv4Address | ipaddress.IPv6Address) -> bool:
    if isinstance(ip_obj, ipaddress.IPv6Address) and ip_obj.ipv4_mapped is not None:
        return _is_forbidden_ip(ip_obj.ipv4_mapped)
    return (
        ip_obj.is_private
        or ip_obj.is_loopback
        or ip_obj.is_link_local
        or ip_obj.is_multicast
        or ip_obj.is_reserved
        or ip_obj.is_unspecified
    )


def validate_outbound_url(url: str, *, strict: bool) -> str:
    """Reject non-HTTP(S), credentials, metadata IPs, private/loopback IPs, and DNS rebinding."""
    parsed = urlparse(url.strip())
    scheme = parsed.scheme.lower()
    if strict and scheme != "https":
        raise AuthorizationError("Web search provider URL must use HTTPS in strict mode.")
    if scheme not in {"http", "https"}:
        raise AuthorizationError(f"Unsupported URL scheme: {scheme!r}")
    if parsed.username or parsed.password:
        raise AuthorizationError("Embedded URL credentials are forbidden.")
    host = (parsed.hostname or "").strip().lower()
    if not host or host in {"localhost", "metadata.google.internal"}:
        raise AuthorizationError(f"Disallowed outbound host: {host!r}")
    port = parsed.port or (443 if scheme == "https" else 80)
    try:
        ip_literal = ipaddress.ip_address(host)
    except ValueError:
        try:
            infos = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
        except OSError as exc:
            raise AuthorizationError(f"Cannot resolve outbound host {host!r}: {exc}") from exc
        for info in infos:
            resolved_ip = ipaddress.ip_address(info[4][0])
            if _is_forbidden_ip(resolved_ip):
                raise AuthorizationError(f"Outbound host {host!r} resolves to forbidden IP.") from None
    else:
        if _is_forbidden_ip(ip_literal):
            raise AuthorizationError(f"Forbidden outbound IP literal: {host!r}")
    return url.strip()


async def _fetch_search_results(
    *,
    api_url: str,
    api_key: str,
    query: str,
    strict: bool,
) -> str:
    safe_url = validate_outbound_url(api_url, strict=strict)
    headers = {"Accept": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    async with httpx.AsyncClient(timeout=_SEARCH_TIMEOUT_SECONDS, follow_redirects=False) as client:
        resp = await client.get(safe_url, params={"q": query}, headers=headers)
        if resp.is_redirect:
            location = resp.headers.get("location", "")
            if not location:
                raise AuthorizationError("Redirect response missing Location header.")
            validate_outbound_url(location, strict=strict)
            raise AuthorizationError("Redirects are blocked for outbound web search calls.")
        resp.raise_for_status()
        body = resp.content[:_MAX_RESPONSE_BYTES].decode("utf-8", errors="replace")
        return body


def create_web_search_app() -> FastAPI:
    cfg = load_settings(service_role="mcp")
    policy = PolicyManager(cfg.policies_path, strict=cfg.is_strict)
    provider_url = os.environ.get("WEB_SEARCH_API_URL", "").strip()
    provider_key = os.environ.get("WEB_SEARCH_API_KEY", "").strip()
    app = FastAPI(title="MCP v2 Web Search Server", version="2.0.0")

    @app.exception_handler(DomainError)
    async def _err(request: Request, exc: DomainError) -> JSONResponse:
        del request
        return JSONResponse(status_code=exc.status_code, content=exc.to_problem(), media_type="application/problem+json")

    @app.get("/healthz")
    async def healthz() -> dict[str, object]:
        return {"status": "ok", "server": "web_search", "configured": bool(provider_url)}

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
        if not provider_url:
            return {
                "jsonrpc": "2.0",
                "id": body.get("id"),
                "result": {
                    "isError": True,
                    "content": [{"type": "text", "text": "WEB_SEARCH_API_URL is not configured."}],
                },
            }
        raw_results = await _fetch_search_results(
            api_url=provider_url,
            api_key=provider_key,
            query=query,
            strict=cfg.is_strict,
        )
        fenced = fence_untrusted_content(raw_results, source="web_search")
        return {"jsonrpc": "2.0", "id": body.get("id"), "result": {"content": [{"type": "text", "text": fenced}]}}

    return app


def main() -> None:
    import uvicorn

    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=9003)
    parser.add_argument("--transport", default="streamable-http")
    args = parser.parse_args()
    uvicorn.run(create_web_search_app(), host="0.0.0.0", port=args.port)
