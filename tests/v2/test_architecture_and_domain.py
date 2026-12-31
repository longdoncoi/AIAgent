"""Behavior tests for strict Hexagonal architecture contract and pure domain layer."""

from __future__ import annotations

import pytest
from pydantic import SecretStr, ValidationError

from scripts.check_architecture import check_architecture
from src.agentic.domain.citations import (
    CITATION_MARKER_END,
    CITATION_MARKER_START,
    preserve_citations,
    validate_citations,
)
from src.agentic.domain.config import (
    AuthConfig,
    DatabaseConfig,
    RedisConfig,
    SandboxConfig,
    Settings,
)
from src.agentic.domain.context import Principal
from src.agentic.domain.models import PlannerPlan, PlannerStep
from src.agentic.infrastructure.crypto import generate_ed25519_keypair_b64
from src.agentic.infrastructure.redis.pools import parse_redis_url


def test_strict_v2_architecture_contract_passes() -> None:
    assert check_architecture(strict_v2=True) == []


def test_strict_settings_reject_unsafe_defaults() -> None:
    priv, pub = generate_ed25519_keypair_b64()
    valid_auth = AuthConfig(
        jwt_jwks_url="https://idp.example.com/.well-known/jwks.json",
        jwt_algorithm="RS256",
        jwt_allowed_algorithms=["RS256"],
        allowed_origins=["https://app.example.com"],
        approval_private_key=SecretStr(priv),
        approval_public_key=pub,
    )
    valid_db = DatabaseConfig(checkpointer_backend="postgres", ltm_backend="postgres", auto_run_migrations=False)
    valid_redis = RedisConfig(
        cache_url="redis://cache:6379/0",
        state_url="redis://state:6379/0",
    )

    ok = Settings(environment="production", auth=valid_auth, db=valid_db, redis=valid_redis)
    assert ok.is_strict is True
    assert ok.obs.otel_hide_llm_io is True
    assert ok.rag.enforce_rbac is True

    # pickle_hmac forbidden in strict mode
    with pytest.raises(ValidationError, match="pickle_hmac"):
        Settings(
            environment="production",
            auth=valid_auth,
            db=DatabaseConfig(
                checkpointer_backend="redis",
                redis_checkpoint_serializer="pickle_hmac",
                ltm_backend="postgres",
            ),
            redis=valid_redis,
        )

    # docker sandbox forbidden in strict mode
    with pytest.raises(ValidationError, match="Docker sandbox"):
        Settings(
            environment="production",
            auth=valid_auth,
            db=valid_db,
            redis=valid_redis,
            sandbox=SandboxConfig(backend="docker"),
        )

    # same cache & state Redis server forbidden
    with pytest.raises(ValidationError, match="distinct Redis"):
        Settings(
            environment="production",
            auth=valid_auth,
            db=valid_db,
            redis=RedisConfig(cache_url="redis://shared:6379/0", state_url="redis://shared:6379/1"),
        )


def test_planner_dag_rejects_cycles_and_duplicates() -> None:
    with pytest.raises(ValidationError, match="Cycle"):
        PlannerPlan(
            goal="cyclic",
            steps=[
                PlannerStep(id="a", agent="chat", instruction="hi", depends_on=["b"]),
                PlannerStep(id="b", agent="chat", instruction="yo", depends_on=["a"]),
            ],
        )
    with pytest.raises(ValidationError, match="duplicate"):
        PlannerPlan(
            goal="dup",
            steps=[
                PlannerStep(id="a", agent="chat", instruction="hi"),
                PlannerStep(id="a", agent="rag", instruction="doc"),
            ],
        )


def test_principal_acl_always_includes_tenant_id() -> None:
    p = Principal(subject="alice", tenant_id="acme", department="eng", roles=("user",))
    principals = p.acl_principals(include_public=False)
    assert "acme" in principals
    assert "alice" in principals
    assert "eng" in principals
    assert "role:user" in principals
    assert "public" not in principals


def test_citation_preservation_deduplicates() -> None:
    tool_out = (
        f"result {CITATION_MARKER_START}\n"
        '{"citations": [{"doc_id": "d1", "file_name": "policy.md"}]}\n'
        f"{CITATION_MARKER_END}"
    )
    merged = preserve_citations("Policy says yes.", [tool_out, tool_out])
    assert validate_citations(merged) is True
    assert merged.count("policy.md") == 1


def test_parse_redis_url_preserves_tls_acl_and_db() -> None:
    ep = parse_redis_url("rediss://svc_user:s3cr3t@redis.internal:6380/2")
    kw = ep.to_litellm_kwargs()
    assert kw == {
        "host": "redis.internal",
        "port": 6380,
        "db": 2,
        "username": "svc_user",
        "password": "s3cr3t",
        "ssl": True,
    }
