"""ASGI authorization wrapper shared by network-exposed MCP servers.

Transport authentication is necessary but not sufficient for dangerous MCP
tools.  ``tools/call`` requests for approval-gated tools are therefore checked
again at this final trust boundary using a one-time grant bound to the exact
tool name and arguments.
"""

from __future__ import annotations

import asyncio
import hmac
import json
import logging
import re
from contextvars import ContextVar, Token
from typing import TYPE_CHECKING, Any, cast

if TYPE_CHECKING:
    from mcp.server.transport_security import TransportSecuritySettings

from src.agentic.core.config import get_settings, is_strict_env
from src.agentic.safety.approvals import (
    ApprovalGrant,
    release_tool_call_grant_nonces,
    verify_tool_call_grant,
)
from src.agentic.safety.policy import get_policy_manager

logger = logging.getLogger(__name__)
_MAX_MCP_BODY_BYTES = 2 * 1024 * 1024
_TENANT_RE = re.compile(r"^[A-Za-z0-9_.-]{1,128}$")

# MCP resources and prompts expose the same repository/sandbox/web data as the
# server tools. Per-agent allowlists must therefore gate them too, not just
# ``tools/call``. Each entry lists the tool(s) that authorize the capability.
_RESOURCE_REQUIRED_TOOLS: dict[str, tuple[str, ...]] = {
    "repo://workspace/tree": ("repo_list_files",),
    "repo://config/policies": ("repo_read_file",),
    "sandbox://environment/capabilities": ("code_exec_python", "code_exec_bash"),
    "sandbox://policies/prohibited-patterns": ("code_exec_python", "code_exec_bash"),
    "websearch://provider/status": ("web_search",),
}
_PROMPT_REQUIRED_TOOLS: dict[str, tuple[str, ...]] = {
    "code_review": ("repo_read_file",),
    "bug_triage": ("repo_search_symbol",),
    "research_synthesis": ("web_search",),
    "fact_check_claim": ("web_search",),
    "debug_execution_failure": ("code_exec_python", "code_exec_bash"),
    "write_unit_test": ("code_exec_python", "code_exec_bash"),
}


def _required_tools_for_resource(uri: str) -> tuple[str, ...] | None:
    if uri.startswith("repo://files/"):
        return ("repo_read_file",)
    return _RESOURCE_REQUIRED_TOOLS.get(uri)

# Request-scoped tenant propagated from the authenticated S2S caller into
# synchronous tool cores (single-threaded and thread-offloaded execution alike).
CURRENT_MCP_TENANT: ContextVar[str | None] = ContextVar(
    "agentic_mcp_tenant", default=None
)


def set_mcp_tenant(tenant_id: str | None) -> Token[str | None]:
    return CURRENT_MCP_TENANT.set(tenant_id)


def reset_mcp_tenant(token: Token[str | None]) -> None:
    CURRENT_MCP_TENANT.reset(token)


def current_mcp_tenant() -> str | None:
    return CURRENT_MCP_TENANT.get()


class MCPPayloadTooLargeError(ValueError):
    """Raised when an MCP HTTP request exceeds the allowed payload ceiling."""


class MCPServiceAuthMiddleware:
    def __init__(self, app: Any) -> None:
        self.app = app
        self.settings = get_settings()

    @staticmethod
    async def _ok(send: Any) -> None:
        await send({"type": "http.response.start", "status": 200, "headers": []})
        await send({"type": "http.response.body", "body": b""})

    @staticmethod
    async def _deny(send: Any, status: int, detail: str) -> None:
        body = json.dumps({"detail": detail}).encode("utf-8")
        await send(
            {
                "type": "http.response.start",
                "status": status,
                "headers": [
                    (b"content-type", b"application/json"),
                    (b"content-length", str(len(body)).encode("ascii")),
                ],
            }
        )
        await send({"type": "http.response.body", "body": body})

    @staticmethod
    async def _read_body(receive: Any, max_bytes: int = _MAX_MCP_BODY_BYTES) -> tuple[bytes, Any]:
        """Buffer one bounded HTTP body and return a replayable receive callable."""
        messages: list[dict[str, Any]] = []
        chunks: list[bytes] = []
        total_bytes = 0
        while True:
            message = await receive()
            messages.append(message)
            if message.get("type") != "http.request":
                break
            chunk = message.get("body", b"")
            total_bytes += len(chunk)
            if total_bytes > max_bytes:
                raise MCPPayloadTooLargeError("MCP request body exceeds maximum permitted size.")
            chunks.append(chunk)
            if not message.get("more_body", False):
                break

        async def replay() -> dict[str, Any]:
            if messages:
                return messages.pop(0)
            return cast(dict[str, Any], await receive())

        return b"".join(chunks), replay

    async def _authorize_tool_call(
        self,
        headers: dict[bytes, bytes],
        body: bytes,
        send: object,
        *,
        tenant_id: str | None = None,
        caller: str | None = None,
    ) -> bool:
        """Fail closed for approval-gated JSON-RPC ``tools/call`` requests."""
        authorized, _ = await self._authorize_tool_call_with_grants(
            headers,
            body,
            send,
            tenant_id=tenant_id,
            caller=caller,
        )
        return authorized

    async def _authorize_tool_call_with_grants(
        self,
        headers: dict[bytes, bytes],
        body: bytes,
        send: object,
        *,
        tenant_id: str | None = None,
        caller: str | None = None,
    ) -> tuple[bool, list[tuple[ApprovalGrant, str, dict[str, object]]]]:
        """Authorize JSON-RPC ``tools/call`` requests and return consumed approval grants."""
        if not body:
            return True, []
        try:
            payload = json.loads(body)
        except (UnicodeDecodeError, ValueError):
            await self._deny(send, 400, "Invalid JSON payload.")
            return False, []

        requests = payload if isinstance(payload, list) else [payload]
        policy = get_policy_manager()
        service_agents = {
            str(key).strip().lower().replace("_", "-"): str(value).strip()
            for key, value in (getattr(self.settings, "mcp_service_agents", {}) or {}).items()
        }
        mapped_agent = service_agents.get(str(caller or "").strip().lower().replace("_", "-"))
        agent_key = policy.find_agent_key(mapped_agent or caller or "")
        consumed_grants: list[tuple[ApprovalGrant, str, dict[str, object]]] = []
        for request in requests:
            if not isinstance(request, dict):
                continue
            method = request.get("method")
            if method == "resources/read":
                params = request.get("params") or {}
                uri = params.get("uri") if isinstance(params, dict) else None
                if (
                    not isinstance(uri, str)
                    or not uri.strip()
                    or ".." in uri
                    or "\x00" in uri
                    or not uri.startswith(("repo://", "sandbox://", "websearch://"))
                ):
                    await self._deny(send, 403, "Disallowed or malformed MCP resource URI.")
                    return False, []
                required_tools = _required_tools_for_resource(uri)
                if agent_key is not None and (
                    required_tools is None
                    or not any(
                        policy.is_tool_allowed(agent_key, tool)
                        for tool in required_tools
                    )
                ):
                    logger.warning(
                        "Denied MCP resource '%s' for authenticated agent '%s'",
                        uri,
                        agent_key,
                    )
                    await self._deny(
                        send, 403, "Resource is not allowed for the authenticated agent."
                    )
                    return False, []
                continue
            if method == "prompts/get":
                params = request.get("params") or {}
                prompt_name = (
                    str(params.get("name") or "") if isinstance(params, dict) else ""
                )
                required_tools = _PROMPT_REQUIRED_TOOLS.get(prompt_name)
                if not prompt_name or required_tools is None:
                    if agent_key is not None:
                        await self._deny(
                            send, 403, "Disallowed or malformed MCP prompt."
                        )
                        return False, []
                    continue
                if agent_key is not None and not any(
                    policy.is_tool_allowed(agent_key, tool) for tool in required_tools
                ):
                    logger.warning(
                        "Denied MCP prompt '%s' for authenticated agent '%s'",
                        prompt_name,
                        agent_key,
                    )
                    await self._deny(
                        send, 403, "Prompt is not allowed for the authenticated agent."
                    )
                    return False, []
                continue
            if method != "tools/call":
                continue
            params = request.get("params") or {}
            tool_name = str(params.get("name") or "")
            # Enforce the per-agent allowlist at the final trust boundary.
            # Client-side checks are defence in depth, not the control.
            if agent_key is not None and not policy.is_tool_allowed(agent_key, tool_name):
                logger.warning(
                    "Denied MCP tool '%s' for authenticated agent '%s'", tool_name, agent_key
                )
                await self._deny(
                    send, 403, "Tool is not allowed for the authenticated agent."
                )
                return False, []
            arguments = params.get("arguments") or {}
            if not policy.is_approval_required(tool_name):
                continue
            if not isinstance(arguments, dict):
                await self._deny(send, 403, "Invalid tool arguments for approval validation.")
                return False, []
            token = headers.get(b"x-approval-grant", b"").decode("utf-8")
            grant = await asyncio.to_thread(
                verify_tool_call_grant,
                token,
                tool_name=tool_name,
                arguments=arguments,
                tenant_id=tenant_id,
                settings=self.settings,
            )
            if grant is None:
                logger.warning("Denied MCP call to approval-gated tool '%s'", tool_name)
                await self._deny(send, 403, "Valid call-scoped HITL approval required.")
                return False, []
            consumed_grants.append((grant, tool_name, dict(arguments)))
        return True, consumed_grants

    async def __call__(self, scope: dict[str, Any], receive: Any, send: Any) -> None:
        # Auth-free, information-free endpoint for Kubernetes probes.
        if scope.get("type") == "http" and scope.get("path") in {"/healthz", "/health"}:
            await self._ok(send)
            return
        headers = {key.lower(): value for key, value in scope.get("headers", [])}
        authenticated_service = ""
        if scope.get("type") == "http" and self.settings.require_authentication:
            supplied = headers.get(b"x-internal-service-token", b"").decode("utf-8")
            service_name = headers.get(b"x-internal-service-name", b"").decode("utf-8").strip().lower()
            # Kubernetes service names use hyphens; policy/config keys commonly
            # use underscores. Normalize once for every downstream check.
            service_name = service_name.replace("_", "-")
            authenticated_service = service_name
            configured_tokens = {
                str(key).strip().lower().replace("_", "-"): value
                for key, value in getattr(self.settings, "s2s_service_tokens", {}).items()
            }
            configured_token = configured_tokens.get(service_name)
            allowed_callers = {
                str(item).strip().lower().replace("_", "-")
                for item in getattr(self.settings, "mcp_allowed_callers", [])
            }
            valid_tokens = (
                [configured_token]
                if configured_token
                else []
                if self.settings.is_strict_environment
                else [self.settings.s2s_internal_token, *self.settings.s2s_accepted_tokens]
            )
            supplied_bytes = supplied.encode("utf-8")
            if not any(
                tok and hmac.compare_digest(supplied_bytes, tok.encode("utf-8"))
                for tok in valid_tokens
            ):
                # Authenticate the caller before echoing any allowlist detail.
                await self._deny(send, 401, "Unauthorized")
                return
            # Caller allowlisting is a server-side control in every
            # environment; relying on the client to present an allowlisted
            # name without checking it here would be no control at all.
            if allowed_callers and service_name not in allowed_callers:
                await self._deny(send, 403, "Service is not allowed to call this MCP server.")
                return
        tenant_token: Token[str | None] | None = None
        consumed_grants: list[tuple[ApprovalGrant, str, dict[str, object]]] = []
        if scope.get("type") == "http" and scope.get("method") == "POST":
            raw_len = headers.get(b"content-length", b"")
            try:
                content_length = int(raw_len) if raw_len else 0
            except ValueError:
                content_length = 0
            if content_length > _MAX_MCP_BODY_BYTES:
                await self._deny(send, 413, "Payload too large")
                return
            try:
                body, replay_receive = await self._read_body(receive)
            except MCPPayloadTooLargeError:
                await self._deny(send, 413, "Payload too large")
                return
            raw_tenant = headers.get(b"x-tenant-id", b"").decode("utf-8").strip().lower()
            if raw_tenant and not _TENANT_RE.fullmatch(raw_tenant):
                await self._deny(send, 403, "Invalid tenant header.")
                return
            tenant_bindings = getattr(self.settings, "mcp_service_tenants", {}) or {}
            if tenant_bindings:
                normalized_bindings = {
                    str(key).strip().lower().replace("_", "-"): tenants
                    for key, tenants in tenant_bindings.items()
                }
                allowed_tenants = {
                    str(tenant).strip().lower()
                    for tenant in normalized_bindings.get(authenticated_service, [])
                    if str(tenant).strip()
                }
                # The tenant header is caller-controlled; only the
                # authenticated service identity can authorize it.
                if not allowed_tenants or raw_tenant not in allowed_tenants:
                    await self._deny(
                        send, 403, "Tenant is not bound to this service identity."
                    )
                    return
            if is_strict_env(self.settings) and not raw_tenant:
                # Tools must never fall back to a shared tenant namespace in
                # production/staging: an S2S caller must identify its tenant.
                await self._deny(send, 403, "Tenant header is required.")
                return
            authorized, consumed_grants = await self._authorize_tool_call_with_grants(
                headers,
                body,
                send,
                tenant_id=raw_tenant or None,
                caller=authenticated_service,
            )
            if not authorized:
                return
            receive = replay_receive
            tenant_token = set_mcp_tenant(raw_tenant or None)
        response_status = 200

        async def _capture_send(message: dict[str, object]) -> None:
            nonlocal response_status
            if message.get("type") == "http.response.start":
                response_status = int(str(message.get("status") or 200))
            await send(message)

        try:
            await self.app(scope, receive, _capture_send if consumed_grants else send)
        except BaseException:
            for grant, tool_name, arguments in consumed_grants:
                await asyncio.to_thread(
                    release_tool_call_grant_nonces,
                    grant,
                    tool_name=tool_name,
                    arguments=arguments,
                    settings=self.settings,
                )
            raise
        else:
            if consumed_grants and response_status >= 500:
                for grant, tool_name, arguments in consumed_grants:
                    await asyncio.to_thread(
                        release_tool_call_grant_nonces,
                        grant,
                        tool_name=tool_name,
                        arguments=arguments,
                        settings=self.settings,
                    )
        finally:
            if tenant_token is not None:
                reset_mcp_tenant(tenant_token)


def _mcp_transport_security(port: int) -> TransportSecuritySettings:
    """Allow the deployment's service DNS names through DNS-rebinding checks.

    ``MCPServer.streamable_http_app`` defaults to loopback-only Host headers,
    which rejects Kubernetes service names such as
    ``agentic-mcp-repo-svc:9002``. Build an explicit allowlist from the
    configured MCP URLs plus loopback and operator-supplied hosts.
    """
    from urllib.parse import urlparse

    from mcp.server.transport_security import TransportSecuritySettings

    settings = get_settings()
    hosts = {
        f"127.0.0.1:{port}",
        f"localhost:{port}",
        f"[::1]:{port}",
        f"0.0.0.0:{port}",
    }
    for attr in ("mcp_code_exec_url", "mcp_repo_url", "mcp_web_search_url"):
        parsed = urlparse(str(getattr(settings, attr, "") or ""))
        if parsed.netloc:
            hosts.add(parsed.netloc)
        if parsed.hostname:
            hosts.add(f"{parsed.hostname}:{parsed.port or port}")
    for extra in getattr(settings, "mcp_allowed_hosts", ()) or ():
        value = str(extra).strip()
        if value:
            hosts.add(value)
    ordered = sorted(hosts)
    return TransportSecuritySettings(
        enable_dns_rebinding_protection=True,
        allowed_hosts=ordered,
        allowed_origins=sorted(
            {f"http://{host}" for host in ordered}
            | {f"https://{host}" for host in ordered}
        ),
    )


def run_mcp_server(mcp: Any, *, transport: str, port: int) -> None:
    """Run an MCP server with the configured transport wrapped in auth middleware."""
    if transport == "stdio":
        mcp.run()
        return

    import uvicorn

    from src.agentic.observability.logging import configure_json_logging
    from src.agentic.observability.tracing import configure_tracing

    configure_json_logging(logging.INFO)
    configure_tracing(get_settings())

    if transport == "streamable-http":
        factory = getattr(mcp, "streamable_http_app", None)
        if callable(factory):
            try:
                app = factory(
                    stateless_http=True,
                    json_response=True,
                    transport_security=_mcp_transport_security(port),
                    host="0.0.0.0",
                )
            except TypeError:
                # Compatibility fallback for older MCPServer/FastMCP app signatures.
                app = factory()
        else:
            raise RuntimeError("MCP server does not expose streamable_http_app.")
    elif transport == "sse":
        # Compatibility transport retained for explicit MCP_TRANSPORT=sse setups.
        factory = getattr(mcp, "sse_app", None) or getattr(mcp, "streamable_http_app", None)
        app = factory() if callable(factory) else cast(Any, mcp)
    else:
        raise ValueError(f"Unsupported MCP transport: {transport!r}")

    uvicorn.run(secure_mcp_app(app), host="0.0.0.0", port=port)


def secure_mcp_app(app: Any) -> MCPServiceAuthMiddleware:
    return MCPServiceAuthMiddleware(app)
