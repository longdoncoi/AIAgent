"""Pooled MCP v2 client (fixes v1 bug where ephemeral close destroyed shared pools)."""

from __future__ import annotations

import json
import logging
from typing import Any

import httpx

from src.agentic.domain.config import ProtocolsConfig
from src.agentic.domain.context import ExecutionContext
from src.agentic.domain.errors import ApprovalDeniedError, ServiceUnavailableError
from src.agentic.infrastructure.observability.metrics import TOOL_EXECUTIONS_TOTAL
from src.agentic.infrastructure.security.policy import PolicyManager
from src.agentic.ports.tools import ApprovalCryptoProtocol

logger = logging.getLogger(__name__)

_TOOL_TO_SERVER: dict[str, str] = {
    "code_exec_python": "code_exec",
    "code_exec_bash": "code_exec",
    "repo_list_files": "repo",
    "repo_read_file": "repo",
    "repo_search_symbol": "repo",
    "repo_write_file": "repo",
    "web_search": "web_search",
}


class MCPClientManager:
    """Remote MCP v2 client using streamable-http / SSE with scoped ephemeral sessions."""

    def __init__(
        self,
        *,
        config: ProtocolsConfig,
        policy: PolicyManager,
        s2s_token: str,
        service_name: str,
        approval_crypto: ApprovalCryptoProtocol | None = None,
        ephemeral_sessions: bool = False,
    ) -> None:
        self._config = config
        self._policy = policy
        self._s2s_token = s2s_token
        self._service_name = service_name
        self._approval_crypto = approval_crypto
        self._ephemeral = ephemeral_sessions
        self._urls = {
            "code_exec": config.mcp_code_exec_url,
            "repo": config.mcp_repo_url,
            "web_search": config.mcp_web_search_url,
        }
        self._http = httpx.AsyncClient(timeout=60.0)

    def _headers(self, context: ExecutionContext) -> dict[str, str]:
        headers = {
            "X-Service-Name": self._service_name,
            "X-Internal-Token": self._s2s_token,
            "X-Tenant-Id": context.tenant_id,
            "X-Owner-Id": context.owner_id,
            "X-Request-Id": context.request_id,
        }
        if context.approval_grant_token:
            headers["X-Approval-Grant"] = context.approval_grant_token
        return headers

    async def invoke(
        self,
        tool_name: str,
        args: dict[str, object],
        *,
        context: ExecutionContext,
        timeout_seconds: float,
    ) -> str:
        if not self._policy.is_tool_allowed(context.agent_name, tool_name):
            TOOL_EXECUTIONS_TOTAL.labels(tool_name=tool_name, risk_level="high", status="denied").inc()
            raise PermissionError(f"Tool '{tool_name}' is not allowlisted for agent '{context.agent_name}'.")

        risk = self._policy.get_tool_risk(tool_name)
        if self._policy.is_approval_required(tool_name) and not context.approval_grant_token:
            raise ApprovalDeniedError(f"Tool '{tool_name}' requires a signed approval capability token.")

        server_key = _TOOL_TO_SERVER.get(tool_name)
        if server_key is None:
            raise ServiceUnavailableError(f"No MCP server mapped for tool '{tool_name}'.")
        url = self._urls[server_key]

        try:
            if self._ephemeral:
                async with httpx.AsyncClient(timeout=timeout_seconds) as temp_client:
                    output = await self._call_streamable(
                        temp_client, url, tool_name, args, context, timeout_seconds=timeout_seconds
                    )
            else:
                output = await self._call_streamable(
                    self._http, url, tool_name, args, context, timeout_seconds=timeout_seconds
                )
            TOOL_EXECUTIONS_TOTAL.labels(tool_name=tool_name, risk_level=risk, status="ok").inc()
            return output
        except Exception:
            TOOL_EXECUTIONS_TOTAL.labels(tool_name=tool_name, risk_level=risk, status="error").inc()
            raise

    async def _call_streamable(
        self,
        client: httpx.AsyncClient,
        url: str,
        tool_name: str,
        args: dict[str, object],
        context: ExecutionContext,
        *,
        timeout_seconds: float,
    ) -> str:
        payload: dict[str, Any] = {
            "jsonrpc": "2.0",
            "id": context.request_id,
            "method": "tools/call",
            "params": {"name": tool_name, "arguments": args},
        }
        headers = {**self._headers(context), "Accept": "application/json, text/event-stream"}
        resp = await client.post(url, json=payload, headers=headers, timeout=timeout_seconds)
        resp.raise_for_status()
        content_type = resp.headers.get("content-type", "").lower()
        if "text/event-stream" in content_type:
            data = self._parse_sse_jsonrpc(resp.text)
        else:
            data = resp.json()
        if "error" in data:
            raise RuntimeError(f"MCP error calling {tool_name}: {data['error']}")
        result = data.get("result") or {}
        if result.get("isError"):
            raise RuntimeError(f"MCP tool '{tool_name}' returned error: {result.get('content')}")
        content = result.get("content") or []
        parts = [str(item.get("text", "")) for item in content if isinstance(item, dict)]
        return "\n".join(parts)

    @staticmethod
    def _parse_sse_jsonrpc(body: str) -> dict[str, Any]:
        last_payload: dict[str, Any] | None = None
        for line in body.splitlines():
            if not line.startswith("data:"):
                continue
            raw = line.removeprefix("data:").strip()
            if not raw or raw == "[DONE]":
                continue
            parsed = json.loads(raw)
            if isinstance(parsed, dict):
                last_payload = parsed
        if last_payload is None:
            raise RuntimeError("Empty SSE response from MCP server.")
        return last_payload

    async def aclose(self) -> None:
        await self._http.aclose()
