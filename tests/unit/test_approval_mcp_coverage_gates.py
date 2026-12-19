"""Coverage tests for approval nonce lifecycle and MCP grant release paths."""

from __future__ import annotations

import time
from collections.abc import Awaitable, Callable
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from src.agentic.core.config import Settings
from src.agentic.safety import approvals
from src.agentic.safety.approvals import (
    ApprovalGrant,
    ApprovalGrantPayload,
    _b64encode,
    release_tool_call_grant_nonces,
)
from src.agentic.tools.servers import security
from src.agentic.tools.servers.security import MCPServiceAuthMiddleware


def _grant() -> ApprovalGrant:
    now = int(time.time())
    payload = ApprovalGrantPayload(
        step_id="s1",
        fingerprint="fp1",
        owner_id="alice",
        tenant_id="t1",
        agent_name="coding",
        tools=["run_shell"],
        iat=now,
        exp=now + 300,
        nonce="nonce-1",
        purpose="call",
        args_digest="digest-1",
    )
    return ApprovalGrant(payload=payload, token="step.sig", root_signature=b"root")


def test_release_tool_call_grant_nonces_strict_redis_paths() -> None:
    cfg = Settings(environment="test")
    grant = _grant()
    args = {"cmd": "echo ok"}

    redis_ok = MagicMock()
    with (
        patch.object(approvals, "is_strict_env", return_value=True),
        patch.object(approvals, "get_redis_client", return_value=redis_ok),
    ):
        release_tool_call_grant_nonces(grant, tool_name="run_shell", arguments=args, settings=cfg)
    assert redis_ok.delete.call_count == 2

    with (
        patch.object(approvals, "is_strict_env", return_value=True),
        patch.object(approvals, "get_redis_client", return_value=None),
    ):
        release_tool_call_grant_nonces(grant, tool_name="run_shell", arguments=args, settings=cfg)

    redis_error = MagicMock()
    redis_error.delete.side_effect = RuntimeError("redis unavailable")
    with (
        patch.object(approvals, "is_strict_env", return_value=True),
        patch.object(approvals, "get_redis_client", return_value=redis_error),
    ):
        release_tool_call_grant_nonces(grant, tool_name="run_shell", arguments=args, settings=cfg)
    assert redis_error.delete.call_count == 2


def test_consume_nonce_strict_redis_and_local_expiry_paths() -> None:
    cfg = Settings(environment="test")
    expires_at = int(time.time()) + 60

    with (
        patch.object(approvals, "is_strict_env", return_value=True),
        patch.object(approvals, "get_redis_client", return_value=None),
    ):
        assert approvals._consume_nonce("strict-missing", expires_at, cfg) is False

    redis_error = MagicMock()
    redis_error.set.side_effect = RuntimeError("redis unavailable")
    with (
        patch.object(approvals, "is_strict_env", return_value=True),
        patch.object(approvals, "get_redis_client", return_value=redis_error),
    ):
        assert approvals._consume_nonce("strict-error", expires_at, cfg) is False

    redis_ok = MagicMock()
    redis_ok.set.return_value = True
    with (
        patch.object(approvals, "is_strict_env", return_value=True),
        patch.object(approvals, "get_redis_client", return_value=redis_ok),
    ):
        assert approvals._consume_nonce("strict-ok", expires_at, cfg) is True

    approvals._local_used_nonces.clear()
    try:
        approvals._local_used_nonces["stale"] = int(time.time()) - 5
        assert approvals._consume_nonce("fresh", expires_at, cfg) is True
        assert "stale" not in approvals._local_used_nonces
    finally:
        approvals._local_used_nonces.clear()


def test_approval_key_helpers_validate_and_fall_back() -> None:
    with pytest.raises(ValueError, match="URL-safe base64"):
        approvals._decode_raw_key("a", name="approval_private_key")
    with pytest.raises(ValueError, match="exactly 32 bytes"):
        approvals._decode_raw_key(_b64encode(b"short"), name="approval_private_key")

    no_keys = Settings(environment="test")
    with patch.object(approvals, "is_strict_env", return_value=True):
        with pytest.raises(ValueError, match="approval_public_key"):
            approvals._public_key(no_keys)
    assert len(approvals._verification_keys_for_kid(no_keys, None)) == 1


def _mcp_scope_and_receive() -> tuple[dict[str, object], Callable[[], Awaitable[dict[str, object]]]]:
    scope: dict[str, object] = {
        "type": "http",
        "method": "POST",
        "path": "/mcp",
        "headers": [(b"content-length", b"2")],
    }

    async def receive() -> dict[str, object]:
        return {"type": "http.request", "body": b"{}", "more_body": False}

    return scope, receive


@pytest.mark.asyncio
async def test_mcp_middleware_releases_grants_when_downstream_raises() -> None:
    released: list[tuple[object, str, dict[str, object]]] = []

    def _release(
        grant: object, *, tool_name: str, arguments: dict[str, object], settings: object
    ) -> None:
        released.append((grant, tool_name, arguments))

    async def failing_app(scope: object, receive: object, send: object) -> None:
        raise RuntimeError("downstream failure")

    grant = MagicMock()
    args: dict[str, object] = {"command": "pytest"}
    middleware = MCPServiceAuthMiddleware(failing_app)
    middleware.settings = Settings(environment="test", require_authentication=False)
    scope, receive = _mcp_scope_and_receive()
    sent: list[dict[str, object]] = []

    async def send(message: dict[str, object]) -> None:
        sent.append(message)

    authorize = AsyncMock(return_value=(True, [(grant, "code_exec_bash", args)]))
    with (
        patch.object(middleware, "_authorize_tool_call_with_grants", new=authorize),
        patch.object(security, "release_tool_call_grant_nonces", new=_release),
        pytest.raises(RuntimeError, match="downstream failure"),
    ):
        await middleware(scope, receive, send)

    assert released == [(grant, "code_exec_bash", args)]
    assert sent == []


@pytest.mark.asyncio
async def test_mcp_middleware_releases_grants_on_5xx_response() -> None:
    released: list[tuple[object, str]] = []

    def _release(
        grant: object, *, tool_name: str, arguments: dict[str, object], settings: object
    ) -> None:
        released.append((grant, tool_name))

    async def error_app(
        scope: object,
        receive: object,
        send: Callable[[dict[str, object]], Awaitable[None]],
    ) -> None:
        await send({"type": "http.response.start", "status": 503, "headers": []})
        await send({"type": "http.response.body", "body": b"unavailable"})

    grants = [MagicMock(name="grant-1"), MagicMock(name="grant-2")]
    middleware = MCPServiceAuthMiddleware(error_app)
    middleware.settings = Settings(environment="test", require_authentication=False)
    scope, receive = _mcp_scope_and_receive()
    sent: list[dict[str, object]] = []

    async def send(message: dict[str, object]) -> None:
        sent.append(message)

    authorize = AsyncMock(
        return_value=(
            True,
            [
                (grants[0], "code_exec_bash", {"command": "pytest"}),
                (grants[1], "run_shell", {"cmd": "ls"}),
            ],
        )
    )
    with (
        patch.object(middleware, "_authorize_tool_call_with_grants", new=authorize),
        patch.object(security, "release_tool_call_grant_nonces", new=_release),
    ):
        await middleware(scope, receive, send)

    assert released == [(grants[0], "code_exec_bash"), (grants[1], "run_shell")]
    assert sent[0] == {"type": "http.response.start", "status": 503, "headers": []}
