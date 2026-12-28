"""Coverage for A2A envelope nonce/key paths and MCP server trust-boundary denials."""

from __future__ import annotations

import base64
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from src.agentic.a2a import identity
from src.agentic.a2a.executor import A2ATaskPayload, A2ATaskRequest
from src.agentic.a2a.identity import sign_request, verify_request
from src.agentic.core.config import Settings
from src.agentic.tools.servers.security import MCPServiceAuthMiddleware


def _b64(value: bytes) -> str:
    return base64.urlsafe_b64encode(value).decode("ascii").rstrip("=")


def _keypair() -> tuple[str, str]:
    private = Ed25519PrivateKey.generate()
    return _b64(private.private_bytes_raw()), _b64(private.public_key().public_bytes_raw())


def _request() -> A2ATaskRequest:
    return A2ATaskRequest(
        task_id="step-1",
        target_agent="coding",
        payload=A2ATaskPayload(instruction="inspect", context={"path": "src"}),
        metadata={"tenant_id": "tenant-a", "owner_id": "alice"},
        idempotency_key="turn-1:step-1",
    )


def test_consume_nonce_redis_replay_and_fallback() -> None:
    settings = SimpleNamespace(redis_state_url="redis://state")
    identity._SEEN_NONCES.clear()

    client = MagicMock()
    client.set.return_value = False
    with (
        patch("src.agentic.a2a.identity.get_redis_client", return_value=client),
        pytest.raises(ValueError, match="replayed"),
    ):
        identity._consume_nonce("redis-replay", 60, settings)

    client.set.return_value = True
    with patch("src.agentic.a2a.identity.get_redis_client", return_value=client):
        identity._consume_nonce("redis-ok", 60, settings)

    with patch(
        "src.agentic.a2a.identity.get_redis_client",
        side_effect=RuntimeError("redis down"),
    ):
        identity._consume_nonce("redis-fallback", 60, settings)
    assert "redis-fallback" in identity._SEEN_NONCES

    with patch("src.agentic.a2a.identity.get_redis_client", return_value=None):
        identity._consume_nonce("redis-missing", 60, settings)
    assert "redis-missing" in identity._SEEN_NONCES


def test_consume_nonce_strict_env_fails_closed_without_redis() -> None:
    identity._SEEN_NONCES.clear()
    strict = SimpleNamespace(redis_state_url=None, environment="production")
    with pytest.raises(RuntimeError, match="nonce store is unavailable"):
        identity._consume_nonce("strict-no-url", 60, strict)
    assert "strict-no-url" not in identity._SEEN_NONCES

    with (
        patch(
            "src.agentic.a2a.identity.get_redis_client",
            side_effect=RuntimeError("redis down"),
        ),
        pytest.raises(RuntimeError, match="nonce store is unavailable"),
    ):
        identity._consume_nonce(
            "strict-down", 60, SimpleNamespace(redis_state_url="redis://state", environment="staging")
        )
    assert "strict-down" not in identity._SEEN_NONCES

    with (
        patch("src.agentic.a2a.identity.get_redis_client", return_value=None),
        pytest.raises(RuntimeError, match="nonce store is unavailable"),
    ):
        identity._consume_nonce(
            "strict-missing", 60, SimpleNamespace(redis_state_url="redis://state", environment="production")
        )
    assert "strict-missing" not in identity._SEEN_NONCES


def test_consume_nonce_local_replay_and_bounded_cache() -> None:
    identity._SEEN_NONCES.clear()
    with patch.object(identity, "_MAX_SEEN_NONCES", 2):
        identity._consume_nonce("same", 60)
        with pytest.raises(ValueError, match="replayed"):
            identity._consume_nonce("same", 60)

    # Expired entries are pruned before the oldest-quarter eviction path.
    identity._SEEN_NONCES.clear()
    with (
        patch.object(identity, "_MAX_SEEN_NONCES", 2),
        patch("src.agentic.a2a.identity.time.time", return_value=1_000.0),
    ):
        identity._SEEN_NONCES.update({"old-a": 1.0, "old-b": 2.0})
        identity._consume_nonce("fresh", 60)
        assert set(identity._SEEN_NONCES) == {"fresh"}

    # Still full after pruning: the oldest quarter is evicted under burst load.
    identity._SEEN_NONCES.clear()
    with (
        patch.object(identity, "_MAX_SEEN_NONCES", 8),
        patch("src.agentic.a2a.identity.time.time", return_value=2_000.0),
    ):
        for index in range(8):
            identity._SEEN_NONCES[f"live-{index}"] = 9_000.0
        identity._consume_nonce("overflow", 60)
        assert len(identity._SEEN_NONCES) == 7
        assert "overflow" in identity._SEEN_NONCES


def test_canonical_without_optional_fields_is_stable() -> None:
    request = _request()
    bare = identity._canonical(request, 1)
    full = identity._canonical(request, 1, ttl_seconds=120, nonce="n")
    assert b"identity_nonce" not in bare
    assert b"identity_nonce" in full


def test_delegated_worker_key_verifies_narrow_envelope() -> None:
    private, public = _keypair()
    signer = Settings(
        environment="test",
        delegated_worker_private_key=private,
        delegated_worker_key_id="delegated-kid",
    )
    verifier = Settings(
        environment="test",
        approval_public_key=None,
        delegated_worker_public_key=public,
        delegated_worker_key_id="delegated-kid",
    )
    request = _request()
    with patch("src.agentic.a2a.identity.time.time", return_value=30_000):
        sign_request(request, signer)
        verify_request(request, verifier)

    # A delegated key configured under a different kid must not verify.
    request = _request()
    mismatch = Settings(
        environment="test",
        approval_public_key=None,
        delegated_worker_public_key=public,
        delegated_worker_key_id="other-kid",
    )
    with patch("src.agentic.a2a.identity.time.time", return_value=30_000):
        sign_request(request, signer)
        with pytest.raises(ValueError, match="untrusted"):
            verify_request(request, mismatch)


def test_missing_nonce_is_rejected_in_strict_env() -> None:
    private, public = _keypair()
    settings = Settings(
        environment="test",
        approval_private_key=private,
        approval_public_key=public,
    )
    request = _request()
    with patch("src.agentic.a2a.identity.time.time", return_value=40_000):
        sign_request(request, settings)
    request.metadata["_identity"].pop("nonce")
    with (
        patch("src.agentic.a2a.identity.time.time", return_value=40_000),
        patch("src.agentic.a2a.identity.is_strict_env", return_value=True),
        pytest.raises(ValueError, match="nonce"),
    ):
        verify_request(request, settings)


def _http_scope(
    *,
    service: str = "supervisor",
    token: str = "tok",
    tenant: str | None = "tenant-a",
    content_length: bytes | None = b"2",
) -> dict[str, object]:
    headers = [
        (b"x-internal-service-token", token.encode()),
        (b"x-internal-service-name", service.encode()),
    ]
    if tenant is not None:
        headers.append((b"x-tenant-id", tenant.encode()))
    if content_length is not None:
        headers.append((b"content-length", content_length))
    return {"type": "http", "method": "POST", "path": "/mcp", "headers": headers}


def _settings(**overrides: object) -> Settings:
    base: dict[str, object] = {
        "environment": "test",
        "require_authentication": True,
        "s2s_service_tokens": {"supervisor": "tok"},
        "mcp_allowed_callers": ["supervisor"],
        "mcp_service_tenants": {"supervisor": ["tenant-a"]},
    }
    base.update(overrides)
    return Settings(**base)  # type: ignore[arg-type]


async def _invoke(
    middleware: MCPServiceAuthMiddleware, scope: dict[str, object]
) -> list[dict[str, object]]:
    sent: list[dict[str, object]] = []

    async def send(message: dict[str, object]) -> None:
        sent.append(message)

    async def receive() -> dict[str, object]:
        return {"type": "http.request", "body": b"{}", "more_body": False}

    await middleware(scope, receive, send)
    return sent


@pytest.mark.asyncio
async def test_mcp_skips_non_dict_batch_entries() -> None:
    with patch(
        "src.agentic.tools.servers.security.get_settings",
        return_value=_settings(),
    ):
        middleware = MCPServiceAuthMiddleware(AsyncMock())

    async def send(_message: dict[str, object]) -> None:
        raise AssertionError("no denial expected")

    assert await middleware._authorize_tool_call({}, b"[1, 2]", send) is True


@pytest.mark.asyncio
async def test_mcp_rejects_service_outside_caller_allowlist() -> None:
    with patch(
        "src.agentic.tools.servers.security.get_settings",
        return_value=_settings(mcp_allowed_callers=["other-agent"]),
    ):
        middleware = MCPServiceAuthMiddleware(AsyncMock())

    sent = await _invoke(middleware, _http_scope())

    assert sent[0]["status"] == 403


@pytest.mark.asyncio
async def test_mcp_bound_tenant_and_invalid_content_length_allowed() -> None:
    downstream = AsyncMock()
    with patch(
        "src.agentic.tools.servers.security.get_settings",
        return_value=_settings(),
    ):
        middleware = MCPServiceAuthMiddleware(downstream)

    sent = await _invoke(middleware, _http_scope(content_length=b"not-a-number"))

    assert sent == []
    downstream.assert_awaited_once()


@pytest.mark.asyncio
async def test_mcp_rejects_tenant_not_bound_to_service() -> None:
    with patch(
        "src.agentic.tools.servers.security.get_settings",
        return_value=_settings(),
    ):
        middleware = MCPServiceAuthMiddleware(AsyncMock())

    sent = await _invoke(middleware, _http_scope(tenant="tenant-b"))

    assert sent[0]["status"] == 403
    assert b"Tenant is not bound" in sent[1]["body"]
