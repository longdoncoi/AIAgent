"""Targeted hermetic tests covering security invariants, error paths, and edge cases."""

from __future__ import annotations

import asyncio
import base64
import json
import socket
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import jwt
import pytest
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from fastapi.testclient import TestClient
from pydantic import SecretStr, ValidationError
from temporalio.api.common.v1 import Payload

from src.agentic.application.container import build_container
from src.agentic.application.runtime import (
    run_outbox_relay,
    run_retention_loop,
    serve_worker_health,
)
from src.agentic.domain.config import (
    AuthConfig,
    DatabaseConfig,
    NotificationConfig,
    ObservabilityConfig,
    ProtocolsConfig,
    RAGConfig,
    RedisConfig,
    SafetyConfig,
    SandboxConfig,
    Settings,
)
from src.agentic.domain.context import (
    ExecutionContext,
    Principal,
    bind_execution_context,
    get_execution_context,
)
from src.agentic.domain.errors import (
    ApprovalDeniedError,
    AuthenticationError,
    AuthorizationError,
    ValidationDomainError,
)
from src.agentic.domain.models import (
    HITLState,
    Plan,
    PlannerStep,
    Step,
    ToolCallRequest,
    canonical_args_digest,
)
from src.agentic.entrypoints.a2a.server import _default_agent_from_env, create_a2a_app
from src.agentic.entrypoints.http.app import create_app
from src.agentic.entrypoints.mcp.code_exec_server import create_code_exec_app
from src.agentic.entrypoints.mcp.repo_server import create_repo_app
from src.agentic.entrypoints.mcp.security import verify_mcp_caller
from src.agentic.entrypoints.mcp.web_search_server import (
    _fetch_search_results,
    create_web_search_app,
    validate_outbound_url,
)
from src.agentic.entrypoints.temporal.worker import _wire_handlers
from src.agentic.entrypoints.temporal.workflows import (
    AgentExecutionWorkflow,
    RealtimeKnowledgeCdcWorkflow,
    _run_with_heartbeat,
    bind_activity_handlers,
    execute_agent_step_activity,
    ingest_cdc_delta_activity,
)
from src.agentic.infrastructure.a2a.cards import build_agent_card
from src.agentic.infrastructure.a2a.identity import A2AEnvelopeSigner, A2AEnvelopeVerifier
from src.agentic.infrastructure.a2a.inprocess import InProcessAgentRunner
from src.agentic.infrastructure.a2a.sdk_client import A2ARemoteAgentRunner
from src.agentic.infrastructure.crypto import generate_ed25519_keypair_b64, sign_jws_ed25519
from src.agentic.infrastructure.notifications.channels import (
    SlackChannel,
    TelegramChannel,
    ZaloChannel,
    _require_https_host,
    severity_allowed,
)
from src.agentic.infrastructure.notifications.service import NotificationService
from src.agentic.infrastructure.persistence.audit import InMemoryAuditLog
from src.agentic.infrastructure.persistence.outbox import InMemoryOutboxRepository
from src.agentic.infrastructure.persistence.threads import InMemoryThreadRepository
from src.agentic.infrastructure.security.approvals import Ed25519ApprovalCrypto
from src.agentic.infrastructure.security.jwt import JWTVerifier
from src.agentic.infrastructure.security.policy import PolicyManager
from src.agentic.infrastructure.temporal_client import TemporalWorkflowEngine
from src.agentic.ports.agents import AgentChunk, AgentResult
from src.agentic.ports.observability import NotificationEvent
from src.agentic.ports.tools import SandboxResult

ROOT = Path(__file__).resolve().parents[2]


def _strict_base(**overrides: Any) -> Settings:
    priv, pub = generate_ed25519_keypair_b64()
    defaults: dict[str, Any] = {
        "environment": "production",
        "service_role": "api",
        "auth": AuthConfig(
            require_auth=True,
            jwt_algorithm="RS256",
            jwt_allowed_algorithms=["RS256"],
            jwt_jwks_url="https://idp.example.com/.well-known/jwks.json",
            allowed_origins=["https://app.example.com"],
            metrics_auth_token=SecretStr("m-tok"),
            approval_private_key=SecretStr(priv),
            approval_public_key=pub,
        ),
        "redis": RedisConfig(
            cache_url="redis://redis-cache:6379/0",
            state_url="redis://redis-state:6379/0",
        ),
        "db": DatabaseConfig(
            checkpointer_backend="postgres",
            ltm_backend="postgres",
            auto_run_migrations=False,
        ),
        "rag": RAGConfig(enable_qdrant=False, enable_kg=False),
        "sandbox": SandboxConfig(backend="k8s"),
        "safety": SafetyConfig(fast_heuristic_planner=False),
    }
    defaults.update(overrides)
    return Settings(**defaults)


# ---------------------------------------------------------------------------
# 1. Domain config strict invariants, models, and context
# ---------------------------------------------------------------------------
def test_strict_config_rejects_every_misconfiguration() -> None:
    base = _strict_base()
    priv2, pub2 = generate_ed25519_keypair_b64()

    # Valid strict baseline passes
    assert base.is_strict is True

    # Invalid Ed25519 keys and misaligned pair
    with pytest.raises(ValidationError):
        AuthConfig(approval_private_key=SecretStr("   "))
    with pytest.raises(ValidationError):
        AuthConfig(approval_public_key="not-valid-base64!!!")
    with pytest.raises(ValidationError):
        AuthConfig(approval_private_key=SecretStr(priv2), approval_public_key=base.auth.approval_public_key)

    # Docker sandbox and heuristic planner forbidden
    with pytest.raises(ValidationError, match="Docker"):
        Settings(**{**base.model_dump(), "sandbox": base.sandbox.model_copy(update={"backend": "docker"})})
    with pytest.raises(ValidationError, match="fast_heuristic_planner"):
        Settings(**{**base.model_dump(), "safety": base.safety.model_copy(update={"fast_heuristic_planner": True})})

    # Auth/JWT/CORS/rate-limit/metrics invariants
    bad_auth_cases = [
        {"require_auth": False},
        {"jwt_jwks_url": None},
        {"jwt_allowed_algorithms": ["HS256"]},
        {"jwt_algorithm": "ES256", "jwt_allowed_algorithms": ["RS256"]},
        {"allowed_origins": ["*"]},
        {"allowed_origins": ["https://localhost/app"]},
        {"allowed_origins": ["https://10.0.0.1/app"]},
        {"metrics_auth_token": None},
    ]
    for patch_auth in bad_auth_cases:
        with pytest.raises(ValidationError):
            Settings(**{**base.model_dump(), "auth": base.auth.model_copy(update=patch_auth)})

    with pytest.raises(ValidationError, match="ip_rate_limit_per_minute"):
        Settings(
            **{
                **base.model_dump(),
                "redis": base.redis.model_copy(update={"rate_limit_per_minute": 100, "ip_rate_limit_per_minute": 50}),
            }
        )

    # Redis separation
    with pytest.raises(ValidationError, match="state_url"):
        Settings(**{**base.model_dump(), "redis": base.redis.model_copy(update={"state_url": None})})
    with pytest.raises(ValidationError, match="distinct"):
        Settings(
            **{
                **base.model_dump(),
                "redis": base.redis.model_copy(update={"state_url": base.redis.cache_url}),
            }
        )

    # Postgres / checkpointer / serializer / LTM / migrations
    for bad_db in (
        {"checkpointer_backend": "memory"},
        {"redis_checkpoint_serializer": "pickle_hmac"},
        {"ltm_backend": "sqlite"},
        {"auto_run_migrations": True},
    ):
        with pytest.raises(ValidationError):
            Settings(**{**base.model_dump(), "db": base.db.model_copy(update=bad_db)})

    # Role key boundaries
    with pytest.raises(ValidationError, match="approval_private_key is required"):
        Settings(**{**base.model_dump(), "auth": base.auth.model_copy(update={"approval_private_key": None})})
    with pytest.raises(ValidationError, match="forbidden on non-signing"):
        Settings(**{**base.model_dump(), "service_role": "agent"})
    with pytest.raises(ValidationError, match="approval_public_key is required"):
        Settings(
            **{
                **base.model_dump(),
                "service_role": "mcp",
                "auth": base.auth.model_copy(update={"approval_private_key": None, "approval_public_key": None, "s2s_accepted_tokens": {"api": "t"}}),
            }
        )
    with pytest.raises(ValidationError, match="s2s_accepted_tokens"):
        Settings(
            **{
                **base.model_dump(),
                "service_role": "mcp",
                "auth": base.auth.model_copy(update={"approval_private_key": None, "s2s_accepted_tokens": {}}),
            }
        )

    # Qdrant, Neo4j, Temporal payload key
    with pytest.raises(ValidationError, match="qdrant_api_key"):
        Settings(**{**base.model_dump(), "rag": RAGConfig(enable_qdrant=True, qdrant_api_key=None)})
    with pytest.raises(ValidationError, match="neo4j_password"):
        Settings(**{**base.model_dump(), "rag": RAGConfig(enable_qdrant=False, enable_kg=True, kg_backend="neo4j", neo4j_password=SecretStr(""))})
    with pytest.raises(ValidationError, match="temporal_payload_key"):
        Settings(
            **{
                **base.model_dump(),
                "service_role": "temporal",
                "auth": base.auth.model_copy(update={"approval_private_key": None}),
                "protocols": ProtocolsConfig(temporal_enabled=True, temporal_payload_key=None),
            }
        )

    # Notifications HTTPS validation
    with pytest.raises(ValidationError, match="slack_webhook_url"):
        Settings(**{**base.model_dump(), "notifications": NotificationConfig(enabled=True, slack_enabled=True, slack_webhook_url=None)})
    with pytest.raises(ValidationError):
        Settings(**{**base.model_dump(), "notifications": NotificationConfig(enabled=True, telegram_enabled=True, telegram_api_base_url="http://api.telegram.org")})
    with pytest.raises(ValidationError):
        Settings(**{**base.model_dump(), "notifications": NotificationConfig(enabled=True, zalo_enabled=True, zalo_bot_api_base_url="http://bot.zalo.me")})
    ok_notif = Settings(
        **{
            **base.model_dump(),
            "notifications": NotificationConfig(
                enabled=True,
                slack_enabled=True,
                slack_webhook_url=SecretStr("https://hooks.slack.com/services/a/b/c"),
                telegram_enabled=True,
                zalo_enabled=True,
            ),
        }
    )
    assert ok_notif.notifications.enabled is True
    assert pub2


def test_domain_context_and_models_edge_cases() -> None:
    p_plat = Principal(subject="ops", tenant_id="sys", roles=("platform_admin",))
    assert p_plat.is_platform_admin and p_plat.is_admin and p_plat.is_approver
    p_user = Principal(subject="u", tenant_id="t1")
    assert not p_user.is_admin and not p_user.is_approver

    ctx = ExecutionContext(principal=p_user, request_id="r", turn_id="t", thread_id="th")
    assert get_execution_context() is None
    with bind_execution_context(ctx):
        assert get_execution_context() is ctx
    assert get_execution_context() is None

    s1 = Step.from_planner(PlannerStep(id="s1", agent="chat", instruction="hi"), risk_level="low")
    s2 = Step.from_planner(PlannerStep(id="s2", agent="coding", instruction="go", depends_on=["s1"]), risk_level="low")
    plan = Plan(goal="g", steps=[s1, s2])
    assert [s.id for s in plan.ready_steps()] == ["s1"]
    assert not plan.has_failure()
    plan_failed = Plan(goal="g", steps=[s1.model_copy(update={"status": "failed"}), s2])
    assert plan_failed.has_failure()
    tc = ToolCallRequest(call_id="c1", tool_name="t", args={"a": 1}, args_digest=canonical_args_digest("t", {"a": 1}))
    assert tc.args_digest == canonical_args_digest("t", {"a": 1})
    assert HITLState().phase == "idle"


# ---------------------------------------------------------------------------
# 2. Approvals, JWT, A2A identity, MCP caller security
# ---------------------------------------------------------------------------
async def test_approvals_all_rejection_and_nonce_eviction_paths() -> None:
    priv, pub = generate_ed25519_keypair_b64()
    empty_crypto = Ed25519ApprovalCrypto(AuthConfig(), strict=False)
    with pytest.raises(ApprovalDeniedError, match="not authorized"):
        empty_crypto.sign_grant(approval_id="a", tenant_id="t", owner_id="u", turn_id="tr", step_fingerprint="fp", args_digest="dg", tool_name="code_exec_python")
    with pytest.raises(ApprovalDeniedError, match="No Ed25519 public keyring"):
        await empty_crypto.verify_and_consume("tok", expected_tenant_id="t", expected_tool_name="code_exec_python", expected_args_digest="dg")

    signer = Ed25519ApprovalCrypto(AuthConfig(approval_private_key=SecretStr(priv), approval_public_key=pub), strict=False)
    with pytest.raises(ApprovalDeniedError, match="Invalid approval"):
        await signer.verify_and_consume("not-a-jws", expected_tenant_id="t", expected_tool_name="code_exec_python", expected_args_digest="dg")

    # Expired token
    raw_priv = Ed25519PrivateKey.from_private_bytes(base64.urlsafe_b64decode(priv + "=" * (-len(priv) % 4)))
    expired_tok = sign_jws_ed25519(
        {"jti": "j-exp", "tenant_id": "t", "owner_id": "u", "turn_id": "tr", "step_fingerprint": "fp", "args_digest": "dg", "tool_name": "code_exec_python", "exp": int(time.time()) - 5},
        private_key=raw_priv,
        kid="k1",
    )
    with pytest.raises(ApprovalDeniedError, match="expired"):
        await signer.verify_and_consume(expired_tok, expected_tenant_id="t", expected_tool_name="code_exec_python", expected_args_digest="dg")

    # Missing jti
    no_jti = sign_jws_ed25519(
        {"tenant_id": "t", "owner_id": "u", "turn_id": "tr", "step_fingerprint": "fp", "args_digest": "dg", "tool_name": "code_exec_python", "exp": int(time.time()) + 60},
        private_key=raw_priv,
        kid="k1",
    )
    with pytest.raises(ApprovalDeniedError, match="missing jti"):
        await signer.verify_and_consume(no_jti, expected_tenant_id="t", expected_tool_name="code_exec_python", expected_args_digest="dg")

    # Field mismatches
    grant = signer.sign_grant(approval_id="a1", tenant_id="t", owner_id="u", turn_id="tr", step_fingerprint="fp", args_digest="dg", tool_name="code_exec_python")
    for kw, msg in (
        ({"expected_tenant_id": "other", "expected_tool_name": "code_exec_python", "expected_args_digest": "dg"}, "tenant"),
        ({"expected_tenant_id": "t", "expected_tool_name": "other", "expected_args_digest": "dg"}, "tool"),
        ({"expected_tenant_id": "t", "expected_tool_name": "code_exec_python", "expected_args_digest": "bad"}, "digest"),
        ({"expected_tenant_id": "t", "expected_tool_name": "code_exec_python", "expected_args_digest": "dg", "expected_owner_id": "eve"}, "owner"),
        ({"expected_tenant_id": "t", "expected_tool_name": "code_exec_python", "expected_args_digest": "dg", "expected_turn_id": "other"}, "turn"),
        ({"expected_tenant_id": "t", "expected_tool_name": "code_exec_python", "expected_args_digest": "dg", "expected_step_fingerprint": "bad"}, "fingerprint"),
    ):
        with pytest.raises(ApprovalDeniedError, match=msg):
            await signer.verify_and_consume(grant, **kw)

    # Strict without Redis fails closed
    strict_no_redis = Ed25519ApprovalCrypto(AuthConfig(approval_public_key=pub), redis=None, strict=True)
    with pytest.raises(ApprovalDeniedError, match="State Redis required"):
        await strict_no_redis.verify_and_consume(grant, expected_tenant_id="t", expected_tool_name="code_exec_python", expected_args_digest="dg")

    # Expired local nonce cleanup and bounded eviction
    signer._local_nonces["old"] = time.monotonic() - 10
    for i in range(10_002):
        signer._local_nonces[f"n{i}"] = time.monotonic() + 60
    assert await signer._consume_nonce("fresh-jti", 60) is True
    assert "old" not in signer._local_nonces
    assert len(signer._local_nonces) <= 10_000


async def test_jwt_verifier_jwks_revocation_and_strict_paths() -> None:
    secret = "k" * 40
    hs_tok = jwt.encode(
        {"sub": "alice", "tenant_id": "t1", "jti": "j1", "aud": "agentic-api", "iss": "agentic-platform", "exp": int(time.time()) + 120},
        secret,
        algorithm="HS256",
    )
    # Disallowed algorithm
    v_rs = JWTVerifier(AuthConfig(jwt_allowed_algorithms=["RS256"]), strict=False)
    with pytest.raises(AuthenticationError, match="Disallowed"):
        await v_rs.verify_bearer(f"Bearer {hs_tok}")

    # Strict with HS256 in allowed list fails policy check
    v_bad_policy = JWTVerifier(AuthConfig(jwt_allowed_algorithms=["HS256"]), strict=True)
    with pytest.raises(AuthenticationError, match="Misconfigured"):
        await v_bad_policy.verify_bearer(f"Bearer {hs_tok}")

    # JWKS path mocked
    v_jwks = JWTVerifier(AuthConfig(jwt_allowed_algorithms=["HS256"], jwt_jwks_url="https://idp.example.com/jwks", jwt_revocation_check=True), strict=False)
    fake_key = SimpleNamespace(key=secret)
    fake_redis = AsyncMock()
    fake_redis.exists.return_value = 0
    v_jwks._redis = fake_redis
    with patch.object(v_jwks._jwks_client, "get_signing_key_from_jwt", return_value=fake_key):
        p = await v_jwks.verify_bearer(f"Bearer {hs_tok}")
        assert p.subject == "alice" and p.tenant_id == "t1"
        fake_redis.exists.return_value = 1
        with pytest.raises(AuthenticationError, match="revoked"):
            await v_jwks.verify_bearer(f"Bearer {hs_tok}")

    # Strict missing JWKS & Redis error fail closed
    v_no_jwks = JWTVerifier(AuthConfig(jwt_allowed_algorithms=["RS256"], jwt_jwks_url=None), strict=True)
    rs_fake = jwt.encode({"sub": "a", "aud": "agentic-api", "iss": "agentic-platform", "exp": int(time.time()) + 60}, secret, algorithm="HS256")
    with patch("src.agentic.infrastructure.security.jwt.jwt.get_unverified_header", return_value={"alg": "RS256"}):
        with pytest.raises(AuthenticationError, match="JWKS is required"):
            await v_no_jwks.verify_bearer(f"Bearer {rs_fake}")
    err_redis = AsyncMock()
    err_redis.exists.side_effect = RuntimeError("down")
    assert await JWTVerifier(AuthConfig(), strict=True, redis=err_redis)._is_revoked("j1") is True
    assert await JWTVerifier(AuthConfig(), strict=True, redis=None)._is_revoked("j1") is True
    assert await JWTVerifier(AuthConfig(), strict=False, redis=err_redis)._is_revoked("j1") is False


async def test_a2a_identity_and_mcp_security_edge_cases() -> None:
    priv, pub = generate_ed25519_keypair_b64()
    _, other_pub = generate_ed25519_keypair_b64()
    signer = A2AEnvelopeSigner(private_key_b64=priv, kid="k1")
    tok = signer.sign(tenant_id="t1", owner_id="u1", thread_id="th1", turn_id="tr1", idempotency_key="ik")
    bad_verifier = A2AEnvelopeVerifier(keyring_b64={"k1": other_pub}, strict=False)
    with pytest.raises(AuthenticationError):
        await bad_verifier.verify_once(tok)
    empty_verifier = A2AEnvelopeVerifier(keyring_b64={}, strict=False)
    with pytest.raises(AuthenticationError):
        await empty_verifier.verify_once(tok)
    # Expired local nonce cleanup
    ok_v = A2AEnvelopeVerifier(keyring_b64={"k1": pub}, strict=False)
    ok_v._seen["old"] = time.monotonic() - 10
    await ok_v.verify_once(tok)
    assert "old" not in ok_v._seen

    policy = PolicyManager(ROOT / "configs/policies.yaml", strict=True)
    auth = AuthConfig(s2s_accepted_tokens={"coding-agent": "good", "unknown-svc": "good", "evil": "good"})
    protocols = ProtocolsConfig(mcp_allowed_callers=["coding-agent", "unknown-svc"], mcp_service_tenants={"coding-agent": ["acme"]})
    with pytest.raises(AuthenticationError):
        verify_mcp_caller(service_name="coding-agent", internal_token="bad", tenant_id="acme", tool_name="repo_read_file", auth=auth, protocols=protocols, policy=policy, strict=True)
    with pytest.raises(AuthorizationError):
        verify_mcp_caller(service_name="evil", internal_token="good", tenant_id="acme", tool_name="repo_read_file", auth=auth, protocols=protocols, policy=policy, strict=True)
    with pytest.raises(AuthorizationError):
        verify_mcp_caller(service_name="coding-agent", internal_token="good", tenant_id="bad tenant!", tool_name="repo_read_file", auth=auth, protocols=protocols, policy=policy, strict=True)
    with pytest.raises(AuthorizationError):
        verify_mcp_caller(service_name="coding-agent", internal_token="good", tenant_id="other", tool_name="repo_read_file", auth=auth, protocols=protocols, policy=policy, strict=True)
    with pytest.raises(AuthorizationError):
        verify_mcp_caller(service_name="unknown-svc", internal_token="good", tenant_id="acme", tool_name="repo_read_file", auth=auth, protocols=protocols, policy=policy, strict=True)
    with pytest.raises(AuthorizationError):
        verify_mcp_caller(service_name="coding-agent", internal_token="good", tenant_id="acme", tool_name="search_policy", auth=auth, protocols=protocols, policy=policy, strict=True)


# ---------------------------------------------------------------------------
# 3. Temporal client, workflows, worker handlers
# ---------------------------------------------------------------------------
async def test_temporal_client_codec_and_operations() -> None:
    engine_strict = TemporalWorkflowEngine(ProtocolsConfig(temporal_payload_key=None), strict=True)
    with pytest.raises(RuntimeError, match="TEMPORAL_PAYLOAD_KEY"):
        await engine_strict._ensure_client()

    captured: dict[str, Any] = {}
    fake_handle = AsyncMock()
    fake_handle.id = "wf-123"
    fake_handle.describe.return_value = SimpleNamespace(id="wf-123", status="RUNNING")
    fake_client = MagicMock()
    fake_client.start_workflow = AsyncMock(return_value=fake_handle)
    fake_client.get_workflow_handle.return_value = fake_handle

    async def _connect(host: str, *, namespace: str, tls: bool, data_converter: Any) -> Any:
        captured["codec"] = data_converter.payload_codec
        return fake_client

    with patch("temporalio.client.Client.connect", side_effect=_connect):
        engine = TemporalWorkflowEngine(ProtocolsConfig(temporal_payload_key=SecretStr("t-key")), strict=True)
        wf_id = await engine.start_agent_workflow(workflow_id="wf-123", tenant_id="acme", owner_id="alice", thread_id="th1", steps=[{"id": "s1", "agent": "chat"}])
        assert wf_id == "wf-123"
        # Reuse cached client
        await engine.signal("wf-123", "pause")
        await engine.signal("wf-123", "append_step", {"id": "s2", "agent": "rag"})
        desc = await engine.describe("wf-123")
        assert desc == {"id": "wf-123", "status": "RUNNING"}

        codec = captured["codec"]
        p = Payload(metadata={"encoding": b"json/plain"}, data=b'{"ok":true}')
        enc = await codec.encode([p])
        dec = await codec.decode(enc)
        assert dec[0].data == p.data
        with pytest.raises(ValueError, match="unencrypted"):
            await codec.decode([p])
        await engine.aclose()


async def test_temporal_heartbeat_and_worker_handlers() -> None:
    beats: list[dict[str, object]] = []

    async def _slow() -> dict[str, object]:
        await asyncio.sleep(0.02)
        return {"ok": True}

    with patch("src.agentic.entrypoints.temporal.workflows.activity.heartbeat", side_effect=beats.append):
        out = await _run_with_heartbeat(_slow(), heartbeat_payload={"step": "s1"}, interval_seconds=0.01)
        assert out == {"ok": True} and len(beats) >= 1

    cfg = Settings(environment="test")
    c = build_container(cfg, role="temporal")
    c.agent_runner = AsyncMock()
    c.agent_runner.run_step.return_value = AgentResult(agent="chat", output="hi", completed_tool_calls=["t1"])
    c.rag_service = AsyncMock()
    c.rag_service.ingest_text.return_value = 3
    c.vectors = AsyncMock()
    c.vectors.delete_by_source.return_value = 2
    c.kg = AsyncMock()
    c.rag_cache = AsyncMock()
    _wire_handlers(c)

    with patch("src.agentic.entrypoints.temporal.workflows.activity.heartbeat"):
        step_res = await execute_agent_step_activity({"id": "s1", "agent": "chat", "instruction": "hi"})
        assert step_res["status"] == "completed"
        with pytest.raises(ValueError, match="Unsupported agent"):
            await execute_agent_step_activity({"id": "s2", "agent": "bad"})
        cdc_up = await ingest_cdc_delta_activity({"source_key": "doc.md", "text": "body", "acl": ["tenant:default"]})
        assert cdc_up["status"] == "indexed" and cdc_up["count"] == 3
        cdc_del = await ingest_cdc_delta_activity({"source_key": "doc.md", "action": "delete"})
        assert cdc_del["status"] == "deleted" and cdc_del["count"] == 2
        with pytest.raises(ValueError, match="source_key"):
            await ingest_cdc_delta_activity({"source_key": ""})
    bind_activity_handlers(step_handler=None, cdc_handler=None)
    assert AgentExecutionWorkflow() is not None and RealtimeKnowledgeCdcWorkflow() is not None


# ---------------------------------------------------------------------------
# 4. A2A server, remote client, inprocess runner
# ---------------------------------------------------------------------------
async def test_a2a_server_idempotency_auth_and_readyz(tmp_path: Path) -> None:
    priv, pub = generate_ed25519_keypair_b64()
    cfg = Settings(
        environment="test",
        data_root=tmp_path,
        auth=AuthConfig(require_auth=False, delegated_worker_private_key=SecretStr(priv), delegated_worker_public_key=pub),
        obs=ObservabilityConfig(enable_tracing=False),
    )
    c = build_container(cfg, role="agent")
    from src.agentic.infrastructure.a2a.task_store import A2ATaskStore

    c.a2a_cards = {"chat": build_agent_card("chat", url="http://localhost:9100")}
    c.a2a_verifier = A2AEnvelopeVerifier(keyring_b64={"dw1": pub}, strict=False)
    c.a2a_task_store = A2ATaskStore()
    calls = 0

    async def _stream(*a: Any, **kw: Any) -> AsyncIterator[AgentChunk]:
        nonlocal calls
        calls += 1
        yield AgentChunk(kind="token", text="yo")
        yield AgentChunk(kind="final", text="yo")

    c.agent_runner = MagicMock(stream_step=_stream)
    c.health_snapshot = AsyncMock(return_value={"status": "degraded"})  # type: ignore[method-assign]
    client = TestClient(create_a2a_app("chat", container=c))
    assert client.get("/readyz").status_code == 503
    assert client.post("/", json={"method": "evil/call"}).status_code == 422

    signer = A2AEnvelopeSigner(private_key_b64=priv, kid="dw1")
    tok1 = signer.sign(tenant_id="acme", owner_id="alice", thread_id="th1", turn_id="t1", idempotency_key="ik-1")
    r1 = client.post("/", headers={"x-a2a-identity": tok1, "idempotency-key": "ik-1"}, json={"id": "1", "params": {"message": {"parts": [{"text": "hi"}]}}})
    assert r1.status_code == 200 and calls == 1

    tok2 = signer.sign(tenant_id="acme", owner_id="alice", thread_id="th1", turn_id="t1", idempotency_key="ik-1")
    r2 = client.post("/", headers={"x-a2a-identity": tok2, "idempotency-key": "ik-1"}, json={"id": "2", "params": {"message": {"parts": [{"text": "hi"}]}}})
    assert r2.status_code == 200 and "yo" in r2.text and calls == 1
    assert _default_agent_from_env() in {"chat", "rag", "coding"}


async def test_a2a_remote_retry_parse_error_circuit_and_inprocess_error() -> None:
    priv, _ = generate_ed25519_keypair_b64()
    runner = A2ARemoteAgentRunner(ProtocolsConfig(a2a_max_retries=1), signer=A2AEnvelopeSigner(private_key_b64=priv, kid="k1"))
    ctx = ExecutionContext(principal=Principal(subject="u", tenant_id="t"), request_id="r", turn_id="tr", thread_id="th", agent_name="chat")
    attempts = 0

    class _Resp:
        def raise_for_status(self) -> None:
            return None

        async def aiter_lines(self) -> AsyncIterator[str]:
            yield "data: {bad-json"
            yield "data: " + json.dumps({"kind": "final", "text": "ok"})

        async def aclose(self) -> None:
            return None

    async def _flaky_send(*a: Any, **kw: Any) -> _Resp:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise httpx.ConnectError("transient")
        return _Resp()

    with patch.object(runner._http, "send", side_effect=_flaky_send):
        res = await runner.run_step("chat", "hi", context=ctx, idempotency_key="k", timeout_seconds=2.0)
        assert res.output == "ok" and attempts == 2

    # Open circuit breaker blocks further calls
    for _ in range(5):
        runner._breaker.record_failure("chat")
    with pytest.raises(RuntimeError, match="circuit breaker open"):
        await runner.run_step("chat", "hi", context=ctx, idempotency_key="k2", timeout_seconds=2.0)
    await runner.aclose()

    class _BoomGraph:
        async def astream_events(self, *a: Any, **kw: Any) -> AsyncIterator[dict[str, Any]]:
            if False:
                yield {}
            raise RuntimeError("graph boom")

    inproc = InProcessAgentRunner({"chat": lambda: _BoomGraph()})
    with pytest.raises(RuntimeError, match="graph boom"):
        await inproc.run_step("chat", "hi", context=ctx, idempotency_key="k3", timeout_seconds=2.0)


# ---------------------------------------------------------------------------
# 5. MCP servers: code_exec, repo, web_search
# ---------------------------------------------------------------------------
def test_mcp_code_exec_and_repo_and_web_search_paths(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ENVIRONMENT", "development")
    monkeypatch.setenv("S2S_INTERNAL_TOKEN", "tok-test")
    monkeypatch.setenv("ENABLE_K8S_SANDBOX", "false")
    monkeypatch.setenv("ENABLE_DOCKER_SANDBOX", "false")
    monkeypatch.delenv("REDIS_STATE_URL", raising=False)
    priv, pub = generate_ed25519_keypair_b64()
    monkeypatch.setenv("APPROVAL_PUBLIC_KEY", pub)

    signer = Ed25519ApprovalCrypto(AuthConfig(approval_private_key=SecretStr(priv), approval_public_key=pub), strict=False)
    app_ce = create_code_exec_app()
    client_ce = TestClient(app_ce)
    assert client_ce.get("/healthz").status_code == 200
    assert client_ce.get("/readyz").status_code == 200

    args = {"code": "print(1)"}
    grant = signer.sign_grant(approval_id="a1", tenant_id="acme", owner_id="alice", turn_id="t1", step_fingerprint="fp", args_digest=canonical_args_digest("code_exec_python", args), tool_name="code_exec_python")
    ce_headers = {"X-Service-Name": "coding-agent", "X-Internal-Token": "tok-test", "X-Tenant-Id": "acme", "X-Owner-Id": "alice", "X-Approval-Grant": grant}
    r_disabled = client_ce.post("/mcp", headers=ce_headers, json={"id": "1", "params": {"name": "code_exec_python", "arguments": args}})
    assert r_disabled.status_code == 200 and r_disabled.json()["result"]["isError"] is True

    # Repo server edge cases (write quota, traversal, null byte, read, bad regex)
    monkeypatch.setenv("DATA_ROOT", str(tmp_path / "data"))
    (tmp_path / "ok.py").write_text("alpha = 1\n", encoding="utf-8")
    client_repo = TestClient(create_repo_app(workspace_root=tmp_path))
    rh = {"X-Service-Name": "coding-agent", "X-Internal-Token": "tok-test", "X-Tenant-Id": "acme"}
    assert client_repo.get("/healthz").status_code == 200
    assert client_repo.post("/mcp", headers=rh, json={"id": "1", "params": {"name": "repo_read_file", "arguments": {"path": "../secret"}}}).status_code == 403
    assert client_repo.post("/mcp", headers=rh, json={"id": "2", "params": {"name": "repo_read_file", "arguments": {"path": "a\x00b"}}}).status_code == 403
    assert "alpha" in client_repo.post("/mcp", headers=rh, json={"id": "3", "params": {"name": "repo_read_file", "arguments": {"path": "ok.py"}}}).json()["result"]["content"][0]["text"]
    assert client_repo.post("/mcp", headers=rh, json={"id": "4", "params": {"name": "repo_search_symbol", "arguments": {"pattern": ""}}}).status_code == 422
    assert client_repo.post("/mcp", headers=rh, json={"id": "5", "params": {"name": "repo_search_symbol", "arguments": {"pattern": "[invalid"}}}).status_code == 422
    assert client_repo.post("/mcp", headers=rh, json={"id": "6", "params": {"name": "repo_write_file", "arguments": {"path": "out.txt", "content": "hello"}}}).status_code == 200
    assert client_repo.post("/mcp", headers=rh, json={"id": "7", "params": {"name": "repo_write_file", "arguments": {"path": "big.txt", "content": "x" * (1_048_576 + 10)}}}).status_code == 403
    assert client_repo.post("/mcp", headers=rh, json={"id": "8", "params": {"name": "repo_unknown", "arguments": {}}}).status_code == 403

    # Web search SSRF DNS & httpx mock
    with patch("src.agentic.entrypoints.mcp.web_search_server.socket.getaddrinfo", return_value=[(socket.AF_INET, 1, 6, "", ("10.0.0.5", 443))]):
        with pytest.raises(AuthorizationError, match="forbidden IP"):
            validate_outbound_url("https://rebind.example.com/search", strict=True)
    with pytest.raises(AuthorizationError, match="HTTPS"):
        validate_outbound_url("http://example.com/search", strict=True)
    with pytest.raises(AuthorizationError, match="credentials"):
        validate_outbound_url("https://user:pass@example.com/search", strict=True)
    monkeypatch.setenv("WEB_SEARCH_API_URL", "https://search.example.com/api")
    ws_client = TestClient(create_web_search_app())
    assert ws_client.get("/healthz").json()["configured"] is True
    assert isinstance(SandboxResult(exit_code=0, stdout="", stderr=""), SandboxResult)


async def test_web_search_fetch_results_and_redirect_block() -> None:
    fake_http = AsyncMock()
    ok_resp = MagicMock(is_redirect=False, content=b'{"results":["a"]}')
    ok_resp.raise_for_status = MagicMock()
    redir_resp = MagicMock(is_redirect=True, headers={"location": "https://169.254.169.254/"})

    @asynccontextmanager
    async def _cm(*a: Any, **kw: Any) -> AsyncIterator[Any]:
        yield fake_http

    with (
        patch("src.agentic.entrypoints.mcp.web_search_server.socket.getaddrinfo", return_value=[(socket.AF_INET, 1, 6, "", ("93.184.216.34", 443))]),
        patch("src.agentic.entrypoints.mcp.web_search_server.httpx.AsyncClient", side_effect=lambda **kw: _cm()),
    ):
        fake_http.get.return_value = ok_resp
        body = await _fetch_search_results(api_url="https://search.example.com/api", api_key="k", query="q", strict=True)
        assert "results" in body
        fake_http.get.return_value = redir_resp
        with pytest.raises(AuthorizationError):
            await _fetch_search_results(api_url="https://search.example.com/api", api_key="k", query="q", strict=True)


# ---------------------------------------------------------------------------
# 6. Notifications channels, retries, XAUTOCLAIM & DLQ
# ---------------------------------------------------------------------------
async def test_notifications_channels_refresh_and_dlq_flow() -> None:
    assert severity_allowed("critical", "warning") is True
    assert severity_allowed("info", "warning") is False
    with pytest.raises(ValueError, match="allowlist"):
        _require_https_host("https://evil.example.com/hook", allowed_hosts={"hooks.slack.com"})

    ev = NotificationEvent(event_type="alert", severity="critical", title="T", summary="S", source="prom", dedup_key="dk1")
    client = AsyncMock()
    ok_resp = MagicMock(status_code=200)
    ok_resp.raise_for_status = MagicMock()
    client.post.return_value = ok_resp

    cfg_tg = NotificationConfig(enabled=True, telegram_enabled=True, telegram_bot_token=SecretStr("t"), telegram_chat_id="1", telegram_message_thread_id="42")
    await TelegramChannel(client, cfg_tg).send(ev)
    assert client.post.call_args.kwargs["json"]["message_thread_id"] == "42"

    # Zalo OA v3 401 refresh flow
    unauth = MagicMock(status_code=401)
    ref_resp = MagicMock(status_code=200)
    ref_resp.raise_for_status = MagicMock()
    ref_resp.json.return_value = {"access_token": "new-oa-tok"}
    client.post.side_effect = [unauth, ref_resp, ok_resp]
    cfg_oa = NotificationConfig(
        enabled=True,
        zalo_enabled=True,
        zalo_mode="oa_v3",
        zalo_oa_access_token=SecretStr("old"),
        zalo_oa_refresh_token=SecretStr("ref"),
        zalo_oa_app_id="app1",
        zalo_oa_app_secret=SecretStr("sec"),
        zalo_oa_recipient_id="rcp",
    )
    zalo = ZaloChannel(client, cfg_oa)
    await zalo.send(ev)
    assert zalo._oa_access_token == "new-oa-tok"

    # NotificationService DLQ escalation on repeated failures + empty payload ack
    fake_redis = AsyncMock()
    fake_redis.incr.return_value = 2
    fake_redis.xlen.return_value = 1
    cfg_svc = NotificationConfig(enabled=True, slack_enabled=True, slack_webhook_url=SecretStr("https://hooks.slack.com/x"), max_retries=2)
    svc = NotificationService(cfg_svc, redis=fake_redis)
    client_fail = MagicMock(send=AsyncMock(side_effect=RuntimeError("slack down")), min_severity="info", name="slack")
    svc._channels = [client_fail]  # type: ignore[list-item]
    await svc._process_entry(b"1-0", {})
    fake_redis.xack.assert_awaited()
    raw_ev = json.dumps({"event_type": "alert", "severity": "critical", "title": "T", "summary": "S", "source": "s"})
    await svc._process_entry(b"2-0", {b"payload": raw_ev.encode()})
    fake_redis.xadd.assert_awaited()
    assert isinstance(SlackChannel(client, cfg_svc), SlackChannel)
    await svc.aclose()


# ---------------------------------------------------------------------------
# 7. HTTP routes RBAC, rate limit 429, DLQ entries, runtime helpers
# ---------------------------------------------------------------------------
async def test_http_routes_rbac_dlq_ratelimit_and_runtime_helpers() -> None:
    cfg = Settings(environment="test", auth=AuthConfig(require_auth=False, jwt_revocation_check=False))
    c = build_container(cfg, role="api")
    c.redis_pools = MagicMock()
    fake_state = AsyncMock()
    fake_state.xlen.return_value = 1
    fake_state.xrevrange.return_value = [(b"1-0", {b"payload": b'{"err":"x"}'})]
    c.redis_pools.state_client.return_value = fake_state
    c.rate_limiter = AsyncMock()
    c.rate_limiter.check_tokens.return_value = SimpleNamespace(allowed=False, reason="token_limit_exceeded")
    c.guardrails = MagicMock()
    c.guardrails.check_input = AsyncMock(return_value=SimpleNamespace(text="hi", flags=[]))
    c.chat_service = AsyncMock()
    c.rtbf_service = AsyncMock()
    c.rtbf_service.purge.return_value = MagicMock(tenant_id="other", owner_id="bob", dry_run=True, counts={}, errors=[])

    app = create_app(container=c)
    client = TestClient(app)
    # Token rate limit 429
    assert client.post("/api/v1/chat/stream", json={"query": "hello"}).status_code == 429
    # DLQ returns formatted items
    dlq = client.get("/api/v1/admin/notifications/dlq?limit=10")
    assert dlq.status_code == 200 and dlq.json()["count"] == 1 and dlq.json()["items"][0]["id"] == "1-0"

    # Platform admin can purge another tenant; non-admin cannot reload policy/signal/decide
    c.jwt_verifier = AsyncMock()
    c.jwt_verifier.verify_bearer.return_value = Principal(subject="ops", tenant_id="sys", roles=("platform_admin",))
    c.settings = cfg.model_copy(update={"auth": cfg.auth.model_copy(update={"require_auth": True})})
    app_auth = create_app(container=c)
    ca = TestClient(app_auth)
    assert ca.post("/api/v1/admin/rtbf/purge", headers={"Authorization": "Bearer x"}, json={"tenant_id": "other", "owner_id": "bob", "dry_run": True}).status_code == 200

    c.jwt_verifier.verify_bearer.return_value = Principal(subject="u", tenant_id="t1", roles=())
    assert ca.post("/api/v1/admin/policy/reload", headers={"Authorization": "Bearer x"}).status_code == 403
    assert ca.post("/api/v1/admin/workflows/w1/signal", headers={"Authorization": "Bearer x"}, json={"signal_name": "pause"}).status_code == 403
    assert ca.post("/api/v1/approvals/th1/a1/decision", headers={"Authorization": "Bearer x"}, json={"decision": "approve"}).status_code == 403

    # Outbox relay + retention loop + worker health server
    outbox = InMemoryOutboxRepository()
    await outbox.enqueue("hitl_resume", {"tenant_id": "acme", "owner_id": "alice", "thread_id": "th1"})
    c.outbox = outbox
    c.job_queue = AsyncMock()
    stop = asyncio.Event()

    async def _stop_soon() -> None:
        await asyncio.sleep(0.05)
        stop.set()

    await asyncio.gather(run_outbox_relay(c, stop), _stop_soon())
    c.job_queue.enqueue.assert_awaited()

    stop2 = asyncio.Event()
    stop2.set()
    await run_retention_loop(c, stop2)

    srv = await serve_worker_health(c, port=0)
    port = srv.sockets[0].getsockname()[1]
    try:
        async with httpx.AsyncClient() as hc:
            assert (await hc.get(f"http://127.0.0.1:{port}/healthz")).status_code == 200
            assert (await hc.get(f"http://127.0.0.1:{port}/missing")).status_code == 404
    finally:
        srv.close()
        await srv.wait_closed()
    assert isinstance(InMemoryThreadRepository(), InMemoryThreadRepository)
    assert isinstance(InMemoryAuditLog(), InMemoryAuditLog)
    assert ValidationDomainError("x").status_code == 422
