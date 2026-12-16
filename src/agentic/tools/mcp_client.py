"""Policy-enforcing MCP client bindings for LangChain agents."""

from __future__ import annotations

import asyncio
import contextlib
import contextvars
import logging
from collections.abc import Awaitable, Callable
from contextlib import AsyncExitStack
from functools import lru_cache
from typing import Any
from urllib.parse import urlsplit

from langchain_core.tools import BaseTool, StructuredTool
from pydantic import BaseModel, Field

from src.agentic.core.config import get_settings, is_strict_env
from src.agentic.core.context import get_request_id
from src.agentic.core.errors import ToolCallApprovalRequired
from src.agentic.core.execution_context import get_tool_execution_context
from src.agentic.core.providers import (
    register_mcp_manager_provider as _register_mcp_manager_provider,
)
from src.agentic.core.tenant import normalize_tenant_id
from src.agentic.observability.metrics import TOOL_EXECUTION_TOTAL
from src.agentic.observability.tracing import get_tracer
from src.agentic.safety.approvals import (
    canonical_args_digest,
    issue_call_grant,
    verify_approval_grant,
    verify_tool_call_grant,
)
from src.agentic.safety.guardrails import get_guardrails
from src.agentic.safety.policy import get_policy_manager
from src.agentic.tools.servers.code_exec_server import execute_bash_command, execute_python_code
from src.agentic.tools.servers.repo_server import (
    list_files_core,
    read_file_core,
    search_symbol_core,
    write_file_core,
)
from src.agentic.tools.servers.web_search_server import search_web_core

logger = logging.getLogger(__name__)

_MCP_REQUEST_HEADERS: contextvars.ContextVar[dict[str, str] | None] = contextvars.ContextVar(
    "_mcp_request_headers", default=None
)


class WebSearchInput(BaseModel):
    query: str
    max_results: int = Field(default=5, ge=1, le=10)


class RepoListFilesInput(BaseModel):
    directory: str = "."
    max_depth: int = Field(default=3, ge=1, le=8)


class RepoReadFileInput(BaseModel):
    file_path: str
    start_line: int = Field(default=1, ge=1)
    end_line: int = Field(default=200, ge=1, le=5000)


class RepoSearchSymbolInput(BaseModel):
    query: str
    directory: str = "."


class RepoWriteFileInput(BaseModel):
    file_path: str
    content: str


class CodeExecPythonInput(BaseModel):
    code: str
    timeout: int = Field(default=30, ge=1, le=60)


class CodeExecBashInput(BaseModel):
    command: str
    timeout: int = Field(default=30, ge=1, le=60)


AsyncTool = Callable[..., Awaitable[str]]


class MCPClientManager:
    """Builds per-agent tools and enforces policy at the execution boundary."""

    def __init__(self) -> None:
        self.settings = get_settings()
        self.policy_mgr = get_policy_manager()
        self._schemas: dict[str, type[BaseModel]] = {
            "web_search": WebSearchInput,
            "repo_list_files": RepoListFilesInput,
            "repo_read_file": RepoReadFileInput,
            "repo_search_symbol": RepoSearchSymbolInput,
            "repo_write_file": RepoWriteFileInput,
            "code_exec_python": CodeExecPythonInput,
            "code_exec_bash": CodeExecBashInput,
        }
        self._descriptions = {
            "web_search": "Search the external web for current facts and documentation.",
            "repo_list_files": "List files in the repository.",
            "repo_read_file": "Read selected lines from a repository file.",
            "repo_search_symbol": "Search repository text and symbols.",
            "repo_write_file": "Create or overwrite a repository file; requires approval.",
            "code_exec_python": "Execute Python in an isolated sandbox.",
            "code_exec_bash": "Execute a shell command in an isolated sandbox; requires approval.",
        }
        self._local: dict[str, AsyncTool] = {
            "web_search": search_web_core,
            "repo_list_files": self._asyncify(list_files_core),
            "repo_read_file": self._asyncify(read_file_core),
            "repo_search_symbol": self._asyncify(search_symbol_core),
            "repo_write_file": self._asyncify(write_file_core),
            "code_exec_python": execute_python_code,
            "code_exec_bash": execute_bash_command,
        }
        self._http_pool_lock = asyncio.Lock()
        self._http2_clients: dict[tuple[int, int], tuple[Any, Any]] = {}
        self._mcp_session_lock = asyncio.Lock()
        self._mcp_session_creation_locks: dict[tuple[object, ...], asyncio.Lock] = {}
        self._mcp_sessions: dict[tuple[object, ...], tuple[AsyncExitStack, Any]] = {}

    @staticmethod
    def _asyncify(func: Callable[..., str]) -> AsyncTool:
        async def invoke(**kwargs: Any) -> str:
            return await asyncio.to_thread(func, **kwargs)

        return invoke

    def _wrap_async_tool(self, name: str, func: AsyncTool) -> AsyncTool:
        """Backward-compatible instrumentation helper; registry tools use `_invoke`."""
        async def wrapped(**kwargs: Any) -> str:
            try:
                get_guardrails().validate_tool_input(name, kwargs)
                result = await func(**kwargs)
                TOOL_EXECUTION_TOTAL.labels(tool_name=name, status="success").inc()
                return result
            except Exception as exc:
                TOOL_EXECUTION_TOTAL.labels(tool_name=name, status="error").inc()
                logger.exception("Tool execution failed: %s", name)
                return f"Tool execution error: {exc}"

        return wrapped

    def _server_url(self, tool_name: str) -> str:
        if tool_name.startswith("repo_") or tool_name == "repo":
            return self.settings.mcp_repo_url
        if tool_name.startswith("code_exec_") or tool_name == "code_exec":
            return self.settings.mcp_code_exec_url
        return self.settings.mcp_web_search_url

    @staticmethod
    def _server_for_uri(uri: str) -> str:
        if uri.startswith("repo://"):
            return "repo"
        if uri.startswith("sandbox://"):
            return "code_exec"
        if uri.startswith("websearch://"):
            return "web_search"
        raise ValueError(f"Unsupported MCP resource URI scheme: {uri!r}")

    @staticmethod
    def _local_mcp_server(server: str) -> Any:
        if server == "repo":
            from src.agentic.tools.servers.repo_server import mcp as repo_mcp

            return repo_mcp
        if server == "code_exec":
            from src.agentic.tools.servers.code_exec_server import mcp as code_exec_mcp

            return code_exec_mcp
        if server == "web_search":
            from src.agentic.tools.servers.web_search_server import mcp as web_search_mcp

            return web_search_mcp
        raise ValueError(f"Unknown MCP server '{server}'")

    def _s2s_headers(self, approval_token: str | None = None) -> dict[str, str]:
        headers: dict[str, str] = {
            "X-Internal-Service-Token": getattr(self.settings, "s2s_service_tokens", {}).get(
                getattr(self.settings, "s2s_service_name", "supervisor"),
                self.settings.s2s_internal_token,
            ),
            "X-Internal-Service-Name": getattr(self.settings, "s2s_service_name", "supervisor"),
        }
        context = get_tool_execution_context()
        if context is not None:
            if context.tenant_id:
                tenant_id = normalize_tenant_id(context.tenant_id)
                if tenant_id:
                    headers["X-Tenant-ID"] = tenant_id
            if context.owner_id:
                headers["X-Owner-ID"] = str(context.owner_id)
        if approval_token:
            # The MCP server is the authoritative enforcement boundary.  The
            # short-lived token is bound to this exact tool + argument set.
            headers["X-Approval-Grant"] = approval_token
        try:
            from opentelemetry import trace
            from opentelemetry.trace.propagation.tracecontext import TraceContextTextMapPropagator

            if trace.get_current_span().is_recording():
                TraceContextTextMapPropagator().inject(headers)
        except Exception:
            pass
        request_id = get_request_id()
        if request_id and request_id != "-":
            headers["X-Request-ID"] = request_id
        return headers

    def _resolve_streamable_transport(self, url: str) -> bool:
        """Select primary MCP v2 Streamable-HTTP (`/mcp`) vs compatibility SSE (`/sse`).

        ``pyproject.toml`` mandates ``mcp>=2.0.0``, and ``Settings.mcp_transport``
        defaults to ``"streamable-http"``. Legacy SSE via ``mcp.client.sse``
        (which remains supported in ``mcp>=2.0.0``) is intentionally kept for
        explicit ``/sse`` URLs, ``MCP_TRANSPORT=sse``, and legacy test stubs
        that omit ``mcp_transport`` on custom settings objects.
        """
        path = urlsplit(url).path.rstrip("/")
        if path.endswith("/sse"):
            return False
        if path.endswith("/mcp"):
            return True
        # Compatibility default: Settings.mcp_transport is always "streamable-http",
        # while minimal test stubs without that attribute route via legacy SSE.
        return getattr(self.settings, "mcp_transport", "sse") == "streamable-http"

    @staticmethod
    def _session_security_key(headers: dict[str, str]) -> tuple[tuple[str, str], ...]:
        """Return the security headers that must be fixed for an SSE session.

        Streamable HTTP injects headers per request.  The legacy SSE transport
        attaches headers when the long-lived stream is opened, so pooling it
        must partition by tenant/owner/approval context to prevent credential
        or tenant context reuse across calls.
        """
        names = (
            "X-Internal-Service-Token",
            "X-Internal-Service-Name",
            "X-Tenant-ID",
            "X-Owner-ID",
            "X-Approval-Grant",
        )
        return tuple((name, str(headers.get(name, ""))) for name in names)

    async def _session_creation_lock(self, key: tuple[object, ...]) -> asyncio.Lock:
        """Return the per-endpoint creation lock (never a global network lock)."""
        async with self._mcp_session_lock:
            lock = self._mcp_session_creation_locks.get(key)
            if lock is None:
                lock = asyncio.Lock()
                self._mcp_session_creation_locks[key] = lock
            return lock

    async def aclose(self) -> None:
        """Close pooled MCP transports used by Streamable HTTP and legacy SSE."""
        async with self._mcp_session_lock:
            sessions = list(self._mcp_sessions.values())
            self._mcp_sessions.clear()
            self._mcp_session_creation_locks.clear()
        for stack, _session in sessions:
            with contextlib.suppress(Exception):
                await stack.aclose()
        async with self._http_pool_lock:
            entries = list(self._http2_clients.values())
            self._http2_clients.clear()
        for loop_ref, cli in entries:
            close = getattr(cli, "aclose", None)
            is_closed = bool(getattr(cli, "is_closed", False))
            if callable(close) and not is_closed and not loop_ref.is_closed():
                try:
                    await close()
                except Exception:
                    logger.debug("Ignoring MCP httpx2 pool close error", exc_info=True)

    async def _get_pooled_httpx2_client(self, read_timeout: float) -> Any:
        import httpx2

        loop = asyncio.get_running_loop()
        bucket = int(max(read_timeout, 65.0))
        async with self._http_pool_lock:
            stale = [
                k for k, (stored_loop, _cli) in self._http2_clients.items() if stored_loop.is_closed()
            ]
            for k in stale:
                self._http2_clients.pop(k, None)

            key = (id(loop), bucket)
            entry = self._http2_clients.get(key)
            if entry is None or entry[0] is not loop or entry[1].is_closed:
                async def _inject_per_request_headers(request: Any) -> None:
                    scoped = _MCP_REQUEST_HEADERS.get()
                    if scoped:
                        for hk, hv in scoped.items():
                            request.headers[hk] = hv

                cli = httpx2.AsyncClient(
                    headers={
                        "X-Internal-Service-Token": getattr(
                            self.settings, "s2s_service_tokens", {}
                        ).get(
                            getattr(self.settings, "s2s_service_name", "supervisor"),
                            self.settings.s2s_internal_token,
                        ),
                        "X-Internal-Service-Name": getattr(
                            self.settings, "s2s_service_name", "supervisor"
                        ),
                    },
                    timeout=httpx2.Timeout(10.0, read=float(bucket)),
                    limits=httpx2.Limits(
                        max_keepalive_connections=20,
                        max_connections=100,
                        keepalive_expiry=30.0,
                    ),
                    event_hooks={"request": [_inject_per_request_headers]},
                )
                self._http2_clients[key] = (loop, cli)
                return cli
            return entry[1]

    async def _with_remote_session(
        self,
        url: str,
        operation: Callable[[Any], Awaitable[Any]],
        *,
        headers: dict[str, str] | None = None,
        timeout: float = 30.0,
    ) -> Any:
        """Open an MCP ClientSession over pooled Streamable-HTTP or SSE and run ``operation``."""
        from mcp import ClientSession

        req_headers = headers if headers is not None else self._s2s_headers()
        use_streamable_http = self._resolve_streamable_transport(url)
        # MCP/AnyIO session streams are task-affine: enter, use, and close the
        # session in the request task. Pool only the HTTP client, never the
        # ClientSession/exit stack across request tasks.
        ephemeral_session = True
        if use_streamable_http:
            from mcp.client.streamable_http import streamable_http_client

            read_timeout = max(timeout + 5.0, 65.0)
            http_client = await self._get_pooled_httpx2_client(read_timeout)
            # Test/local managers are short-lived and do not participate in the
            # application lifespan. Keep their AnyIO cancel scope in the same
            # task that entered it; production managers retain the pooled
            # session lifecycle below and are closed by application shutdown.
            if ephemeral_session:
                hdr_token = _MCP_REQUEST_HEADERS.set(req_headers)
                try:
                    async with streamable_http_client(
                        url, http_client=http_client, terminate_on_close=False
                    ) as streams, ClientSession(streams[0], streams[1]) as session:
                        await session.initialize()
                        return await operation(session)
                finally:
                    _MCP_REQUEST_HEADERS.reset(hdr_token)

            loop = asyncio.get_running_loop()
            session_key = (id(loop), url)
            creation_lock = await self._session_creation_lock(session_key)
            # Headers must be present for ``initialize()``: strict MCP servers
            # authenticate every POST, including the session handshake.
            hdr_token = _MCP_REQUEST_HEADERS.set(req_headers)
            try:
                async with creation_lock:
                    async with self._mcp_session_lock:
                        entry = self._mcp_sessions.get(session_key)
                    if entry is None:
                        stack = AsyncExitStack()
                        try:
                            streams = await stack.enter_async_context(
                                streamable_http_client(
                                    url,
                                    http_client=http_client,
                                    terminate_on_close=False,
                                )
                            )
                            session = await stack.enter_async_context(
                                ClientSession(streams[0], streams[1])
                            )
                            await session.initialize()
                        except BaseException:
                            with contextlib.suppress(Exception):
                                await stack.aclose()
                            raise
                        entry = (stack, session)
                        async with self._mcp_session_lock:
                            self._mcp_sessions[session_key] = entry
                _stack, session = entry
                # The MCP dispatcher multiplexes concurrent requests by id;
                # serializing here made every tool call in a pod queue behind
                # the slowest call to the same server.
                return await operation(session)
            finally:
                _MCP_REQUEST_HEADERS.reset(hdr_token)

        # Compatibility fallback: legacy HTTP+SSE transport (retained in
        # mcp>=2.0.0).  Pool it by security context: SSE binds headers at
        # connection time, unlike Streamable HTTP's per-request hook.
        from mcp.client.sse import sse_client

        if ephemeral_session:
            async with (
                sse_client(
                    url,
                    headers=req_headers,
                    timeout=5.0,
                    sse_read_timeout=max(timeout + 5.0, 65.0),
                ) as streams,
                ClientSession(*streams) as session,
            ):
                await session.initialize()
                return await operation(session)

        loop = asyncio.get_running_loop()
        sse_session_key = (id(loop), url, self._session_security_key(req_headers))
        creation_lock = await self._session_creation_lock(sse_session_key)
        async with creation_lock:
            async with self._mcp_session_lock:
                entry = self._mcp_sessions.get(sse_session_key)
            if entry is None:
                stack = AsyncExitStack()
                try:
                    streams = await stack.enter_async_context(
                        sse_client(
                            url,
                            headers=req_headers,
                            timeout=5.0,
                            sse_read_timeout=max(timeout + 5.0, 65.0),
                        )
                    )
                    session = await stack.enter_async_context(ClientSession(*streams))
                    await session.initialize()
                except BaseException:
                    with contextlib.suppress(Exception):
                        await stack.aclose()
                    raise
                entry = (stack, session)
                async with self._mcp_session_lock:
                    self._mcp_sessions[sse_session_key] = entry
        _stack, session = entry
        return await operation(session)

    async def _remote_call(
        self,
        tool_name: str,
        arguments: dict[str, Any],
        approval_token: str | None = None,
        timeout: float | None = None,
    ) -> str:
        url = self._server_url(tool_name)
        effective_timeout = float(timeout or self.policy_mgr.get_tool_timeout(tool_name))
        headers = self._s2s_headers(approval_token=approval_token)
        result = await self._with_remote_session(
            url,
            lambda session: session.call_tool(tool_name, arguments=arguments),
            headers=headers,
            timeout=effective_timeout,
        )
        # mcp 2.x renamed the field to ``is_error`` (``isError`` is only the
        # JSON alias); checking the old attribute silently treated every remote
        # tool error as success.
        is_error = bool(
            getattr(result, "is_error", False) or getattr(result, "isError", False)
        )
        if is_error:
            err_parts = [
                str(item.text)
                for item in getattr(result, "content", [])
                if hasattr(item, "text")
            ]
            detail = "; ".join(err_parts).strip() or "Remote MCP tool reported an execution error."
            raise RuntimeError(f"Remote MCP tool '{tool_name}' failed: {detail}")
        parts = [str(item.text) for item in getattr(result, "content", []) if hasattr(item, "text")]
        return "\n".join(parts)

    async def list_resources(self, server: str = "repo") -> list[dict[str, Any]]:
        """List static MCP resources exposed by the specified server."""
        with get_tracer().start_as_current_span(f"mcp.resources.list.{server}"):
            if getattr(self.settings, "use_remote_mcp", False):
                res = await self._with_remote_session(
                    self._server_url(server), lambda s: s.list_resources()
                )
                items = getattr(res, "resources", []) or []
            else:
                items = await self._local_mcp_server(server).list_resources()
            return [
                {
                    "uri": str(getattr(item, "uri", "")),
                    "name": str(getattr(item, "name", "")),
                    "description": str(getattr(item, "description", "") or ""),
                    "mime_type": getattr(item, "mime_type", None),
                }
                for item in items
            ]

    async def list_resource_templates(self, server: str = "repo") -> list[dict[str, Any]]:
        """List parameterized MCP resource templates exposed by the specified server."""
        with get_tracer().start_as_current_span(f"mcp.resource_templates.list.{server}"):
            if getattr(self.settings, "use_remote_mcp", False):
                res = await self._with_remote_session(
                    self._server_url(server), lambda s: s.list_resource_templates()
                )
                items = getattr(res, "resourceTemplates", None) or getattr(
                    res, "resource_templates", []
                )
            else:
                items = await self._local_mcp_server(server).list_resource_templates()
            return [
                {
                    "uri_template": str(
                        getattr(item, "uriTemplate", None) or getattr(item, "uri_template", "")
                    ),
                    "name": str(getattr(item, "name", "")),
                    "description": str(getattr(item, "description", "") or ""),
                    "mime_type": getattr(item, "mime_type", None),
                }
                for item in items
            ]

    async def read_resource(self, uri: str, server: str | None = None) -> str:
        """Read an MCP resource URI via remote transport or local server."""
        target_server = server or self._server_for_uri(uri)
        with get_tracer().start_as_current_span(f"mcp.resources.read.{target_server}"):
            if getattr(self.settings, "use_remote_mcp", False):
                res = await self._with_remote_session(
                    self._server_url(target_server), lambda s: s.read_resource(uri)
                )
                contents = getattr(res, "contents", []) or []
                parts = [
                    str(getattr(item, "text", None) or getattr(item, "blob", ""))
                    for item in contents
                ]
                return "\n".join(parts)

            contents = await self._local_mcp_server(target_server).read_resource(uri)
            parts = [
                c.content.decode("utf-8", errors="replace")
                if isinstance(c.content, bytes)
                else str(c.content)
                for c in contents
            ]
            return "\n".join(parts)

    async def list_prompts(self, server: str = "repo") -> list[dict[str, Any]]:
        """List MCP prompts exposed by the specified server."""
        with get_tracer().start_as_current_span(f"mcp.prompts.list.{server}"):
            if getattr(self.settings, "use_remote_mcp", False):
                res = await self._with_remote_session(
                    self._server_url(server), lambda s: s.list_prompts()
                )
                items = getattr(res, "prompts", []) or []
            else:
                items = await self._local_mcp_server(server).list_prompts()
            return [
                {
                    "name": str(getattr(item, "name", "")),
                    "description": str(getattr(item, "description", "") or ""),
                    "arguments": [
                        {
                            "name": str(getattr(arg, "name", "")),
                            "required": bool(getattr(arg, "required", False)),
                        }
                        for arg in (getattr(item, "arguments", None) or [])
                    ],
                }
                for item in items
            ]

    async def get_prompt(
        self,
        name: str,
        arguments: dict[str, str] | None = None,
        server: str = "repo",
    ) -> list[dict[str, str]]:
        """Render a named MCP prompt with arguments via remote transport or local server."""
        with get_tracer().start_as_current_span(f"mcp.prompts.get.{server}.{name}"):
            if getattr(self.settings, "use_remote_mcp", False):
                res = await self._with_remote_session(
                    self._server_url(server), lambda s: s.get_prompt(name, arguments=arguments)
                )
            else:
                res = await self._local_mcp_server(server).get_prompt(name, arguments=arguments)
            messages = getattr(res, "messages", []) or []
            rendered: list[dict[str, str]] = []
            for msg in messages:
                content_obj = getattr(msg, "content", "")
                text = (
                    str(content_obj.text)
                    if hasattr(content_obj, "text")
                    else str(content_obj)
                )
                rendered.append({"role": str(getattr(msg, "role", "user")), "content": text})
            return rendered

    async def _invoke(self, bound_agent: str, tool_name: str, **kwargs: Any) -> str:
        context = get_tool_execution_context()
        effective_agent = context.agent_name if context is not None else bound_agent
        policy = get_policy_manager()
        if not policy.is_tool_allowed(effective_agent, tool_name):
            raise PermissionError(f"Tool '{tool_name}' is not allowed for this agent.")

        # Approval-gated tools require a *server-issued* signed grant. A boolean
        # propagated from the caller (A2A metadata) is never sufficient.
        call_token: str | None = None
        if policy.is_approval_required(tool_name):
            step_grant = None
            if context is not None:
                step_grant = await asyncio.to_thread(
                    verify_approval_grant,
                    context.approval_token,
                    step_id=context.step_id,
                    fingerprint=context.step_fingerprint or "",
                    owner_id=context.owner_id,
                    agent_name=effective_agent,
                    tenant_id=context.tenant_id,
                    settings=self.settings,
                )
                if step_grant is not None and step_grant.payload.purpose != "step":
                    step_grant = None
                if step_grant is not None and tool_name not in step_grant.payload.tools:
                    # A low-risk step's signed grant intentionally excludes
                    # approval-gated tools. Escalate to the two-phase HITL flow
                    # (the orchestrator pauses and asks a human to approve this
                    # exact call) instead of failing the step outright.
                    digest = canonical_args_digest(tool_name, kwargs)
                    raise ToolCallApprovalRequired(tool_name, kwargs, digest)
                if step_grant is not None:
                    # The second HITL layer binds the exact tool arguments. It is
                    # mandatory in staging/production: a step-level grant must
                    # never authorize a different command than the one a human
                    # reviewed. The config flag can only tighten development.
                    if self.settings.require_tool_call_approval or is_strict_env(
                        self.settings
                    ):
                        digest = canonical_args_digest(tool_name, kwargs)
                        approved = step_grant.payload.approved_args_digests
                        if approved is None or digest not in approved:
                            raise ToolCallApprovalRequired(tool_name, kwargs, digest)
                    call_token = await asyncio.to_thread(
                        issue_call_grant,
                        step_grant=step_grant,
                        tool_name=tool_name,
                        arguments=kwargs,
                        settings=self.settings,
                    )
            if step_grant is None or call_token is None:
                TOOL_EXECUTION_TOTAL.labels(tool_name=tool_name, status="denied").inc()
                logger.warning(
                    "Denied approval-gated tool '%s' for step '%s': no valid signed HITL grant",
                    tool_name,
                    context.step_id if context is not None else "<none>",
                )
                raise PermissionError(f"Tool '{tool_name}' requires step-scoped HITL approval.")

        tracer = get_tracer()
        with tracer.start_as_current_span(f"mcp.tool.{tool_name}"):
            try:
                await asyncio.to_thread(
                    get_guardrails().validate_tool_input, tool_name, kwargs
                )
                tool_timeout = float(policy.get_tool_timeout(tool_name))
                if self.settings.use_remote_mcp:
                    result = await self._remote_call(
                        tool_name, kwargs, call_token, timeout=tool_timeout
                    )
                else:
                    # Development-only local execution still uses the same
                    # authoritative call-grant verification semantics.
                    valid_call_grant = (
                        await asyncio.to_thread(
                            verify_tool_call_grant,
                            call_token,
                            tool_name=tool_name,
                            arguments=kwargs,
                            tenant_id=context.tenant_id if context is not None else None,
                            settings=self.settings,
                        )
                        if policy.is_approval_required(tool_name)
                        else None
                    )
                    if policy.is_approval_required(tool_name) and valid_call_grant is None:
                        raise PermissionError(
                            f"Tool '{tool_name}' requires a valid call-scoped HITL approval."
                        )
                    result = await asyncio.wait_for(
                        self._local[tool_name](**kwargs), timeout=tool_timeout
                    )
                TOOL_EXECUTION_TOTAL.labels(tool_name=tool_name, status="success").inc()
                return result
            except Exception:
                TOOL_EXECUTION_TOTAL.labels(tool_name=tool_name, status="error").inc()
                logger.exception("Tool execution failed: %s", tool_name)
                raise

    def _build_tool(self, agent_name: str, tool_name: str) -> BaseTool:
        async def coroutine(**kwargs: Any) -> str:
            return await self._invoke(agent_name, tool_name, **kwargs)

        return StructuredTool(
            name=tool_name,
            description=self._descriptions[tool_name],
            coroutine=coroutine,
            args_schema=self._schemas[tool_name],
        )

    def get_tool(self, tool_name: str, agent_name: str = "coding_agent") -> BaseTool | None:
        """Build a tool only if the target agent's policy allowlist permits it."""
        if tool_name not in self._schemas:
            return None
        if not self.policy_mgr.is_tool_allowed(agent_name, tool_name):
            logger.warning("Tool '%s' is not allowed for agent '%s'", tool_name, agent_name)
            return None
        return self._build_tool(agent_name, tool_name)

    def get_tools_for_agent(self, agent_name: str) -> list[BaseTool]:
        return [
            self._build_tool(agent_name, name)
            for name in self.policy_mgr.get_agent_tools(agent_name)
            if name in self._schemas
        ]


@lru_cache
def get_mcp_client_manager() -> MCPClientManager:
    return MCPClientManager()


def reload_mcp_client_manager() -> MCPClientManager:
    get_mcp_client_manager.cache_clear()
    return get_mcp_client_manager()


_register_mcp_manager_provider(get_mcp_client_manager)
