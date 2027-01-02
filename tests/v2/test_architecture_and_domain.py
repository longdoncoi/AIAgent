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
    _ed25519_public_from_private,
    load_settings,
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
        metrics_auth_token=SecretStr("metrics-token-for-test"),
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


def test_flat_configmap_env_contract_loads_and_merges(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ENVIRONMENT", "development")
    monkeypatch.setenv("AUTH__JWT_ISSUER", "nested-issuer")
    monkeypatch.setenv("JWT_ISSUER", "flat-issuer")
    monkeypatch.setenv("ALLOWED_ORIGINS", '["https://app.example.com","https://admin.example.com"]')
    monkeypatch.setenv("USE_POSTGRES_CHECKPOINT", "true")
    monkeypatch.setenv("ENABLE_K8S_SANDBOX", "true")
    monkeypatch.setenv("REDIS_STATE_URL", "")
    monkeypatch.setenv("DATA_ROOT", "")

    settings = load_settings()
    # Nested env wins over legacy flat ConfigMap alias.
    assert settings.auth.jwt_issuer == "nested-issuer"
    assert settings.auth.allowed_origins == [
        "https://app.example.com",
        "https://admin.example.com",
    ]
    assert settings.db.checkpointer_backend == "postgres"
    assert settings.sandbox.backend == "k8s"
    assert settings.redis.state_url is None
    assert settings.data_root is None

    # Explicit init overrides take priority over both env sources.
    overridden = load_settings(auth={"jwt_issuer": "init-issuer"})
    assert overridden.auth.jwt_issuer == "init-issuer"


def test_flat_env_rejects_invalid_json_and_bool(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ENVIRONMENT", "development")
    monkeypatch.setenv("ALLOWED_ORIGINS", "not-json")
    with pytest.raises(ValueError, match="ALLOWED_ORIGINS"):
        load_settings()

    monkeypatch.setenv("ALLOWED_ORIGINS", '["http://localhost:3000"]')
    monkeypatch.setenv("USE_POSTGRES_CHECKPOINT", "maybe")
    with pytest.raises(ValueError, match="USE_POSTGRES_CHECKPOINT"):
        load_settings()


def test_checkpointer_backend_wins_over_legacy_flag(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ENVIRONMENT", "development")
    monkeypatch.setenv("CHECKPOINTER_BACKEND", "redis")
    monkeypatch.setenv("USE_POSTGRES_CHECKPOINT", "true")
    assert load_settings().db.checkpointer_backend == "redis"

    # Blank CHECKPOINTER_BACKEND falls back to USE_POSTGRES_CHECKPOINT.
    monkeypatch.setenv("CHECKPOINTER_BACKEND", "   ")
    assert load_settings().db.checkpointer_backend == "postgres"


def test_ed25519_stdlib_derivation_matches_cryptography() -> None:
    import base64

    for _ in range(10):
        priv, pub = generate_ed25519_keypair_b64()
        assert _ed25519_public_from_private(priv).rstrip("=") == pub.rstrip("=")
        padded_priv = priv + "=" * (-len(priv) % 4)
        assert _ed25519_public_from_private(f"base64:{padded_priv}") == pub.rstrip("=")
        raw = base64.urlsafe_b64decode(padded_priv)
        assert len(raw) == 32


def test_strict_settings_require_metrics_token_and_aligned_keys() -> None:
    priv, pub = generate_ed25519_keypair_b64()
    base_auth: dict[str, object] = {
        "jwt_jwks_url": "https://idp.example.com/.well-known/jwks.json",
        "jwt_algorithm": "RS256",
        "jwt_allowed_algorithms": ["RS256"],
        "allowed_origins": ["https://app.example.com"],
        "approval_private_key": SecretStr(priv),
        "approval_public_key": pub,
    }
    valid_db = DatabaseConfig(checkpointer_backend="postgres", ltm_backend="postgres")
    valid_redis = RedisConfig(cache_url="redis://cache:6379/0", state_url="redis://state:6379/0")

    with pytest.raises(ValidationError, match="metrics_auth_token"):
        Settings(environment="production", auth=AuthConfig(**base_auth), db=valid_db, redis=valid_redis)

    # A2A agent pods expose /metrics and MUST also require metrics_auth_token in strict envs.
    agent_auth = AuthConfig(approval_public_key=pub)
    with pytest.raises(ValidationError, match="metrics_auth_token"):
        Settings(environment="production", service_role="agent", auth=agent_auth, db=valid_db, redis=valid_redis)

    bad_priv, _ = generate_ed25519_keypair_b64()
    with pytest.raises(ValidationError, match="do not match"):
        AuthConfig(
            **{
                **base_auth,
                "approval_private_key": SecretStr(bad_priv),
            }
        )

    with pytest.raises(ValidationError, match="approval_private_key is forbidden"):
        Settings(
            environment="production",
            service_role="mcp",
            auth=AuthConfig(**base_auth, metrics_auth_token=SecretStr("metrics")),
            db=valid_db,
            redis=valid_redis,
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
