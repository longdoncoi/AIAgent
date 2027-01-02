"""Regression tests for the strict release environment contract."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from evals.release_config import release_config_errors


def _valid_env() -> dict[str, str]:
    return {
        "ENVIRONMENT": "staging",
        "JWT_JWKS_URL": "https://auth.example.com/.well-known/jwks.json",
        "JWT_ALGORITHM": "RS256",
        "JWT_ALLOWED_ALGORITHMS": '["RS256"]',
        "ALLOWED_ORIGINS": '["https://app.example.com"]',
        "REASONING_LLM_API_BASE": "http://vllm-svc:8001/v1",
        "FAST_LLM_API_BASE": "http://llama-fast-svc:8080/v1",
        "CODING_LLM_API_BASE": "http://vllm-coding-svc:8002/v1",
        "EMBEDDING_API_BASE": "http://embedding-svc:8081/v1",
        "VLLM_API_KEY": "sk-vllm-release",
        "LLAMA_API_KEY": "sk-llama-release",
        "EMBEDDING_API_KEY": "sk-embed-release",
        "POSTGRES_URI": "postgresql://agentic:secret@pgbouncer-svc:6432/agentic_db",
        "REDIS_STATE_URL": "redis://redis-state:6379/0",
        "CHECKPOINT_HMAC_SECRET": "checkpoint-hmac-secret-for-release-gate",
        "S2S_INTERNAL_TOKEN": "s2s-token-for-release-gate",
        "APPROVAL_PRIVATE_KEY": "approval-private-key-for-release-gate",
        "APPROVAL_PUBLIC_KEY": "approval-public-key-for-release-gate",
        "METRICS_AUTH_TOKEN": "metrics-token-for-release-gate",
        "ENABLE_QDRANT": "true",
        "QDRANT_API_KEY": "qdrant-release-key",
        "REQUIRE_EMBEDDING_SERVICE": "true",
        "REQUIRE_NEURAL_RERANKER": "true",
        "REQUIRE_MODEL_GATEWAY_READY": "true",
    }


def test_valid_release_environment_has_no_errors() -> None:
    assert release_config_errors(_valid_env()) == []


def test_missing_jwks_is_reported() -> None:
    env = _valid_env()
    del env["JWT_JWKS_URL"]
    errors = release_config_errors(env)
    assert any("JWT_JWKS_URL" in error for error in errors)


def test_symmetric_algorithm_is_rejected() -> None:
    env = _valid_env()
    env["JWT_ALGORITHM"] = "HS256"
    env["JWT_ALLOWED_ALGORITHMS"] = '["HS256"]'
    errors = release_config_errors(env)
    assert any("JWT_ALGORITHM" in error for error in errors)
    assert any("JWT_ALLOWED_ALGORITHMS" in error for error in errors)


def test_non_https_jwks_and_origin_are_rejected() -> None:
    env = _valid_env()
    env["JWT_JWKS_URL"] = "http://auth.example.com/jwks.json"
    env["ALLOWED_ORIGINS"] = '["http://app.example.com"]'
    errors = release_config_errors(env)
    assert any("JWT_JWKS_URL" in error for error in errors)
    assert any("ALLOWED_ORIGINS" in error for error in errors)


def test_qdrant_api_key_is_required_when_enabled() -> None:
    env = _valid_env()
    env.pop("QDRANT_API_KEY")
    errors = release_config_errors(env)
    assert any("QDRANT_API_KEY" in error for error in errors)


def test_release_gate_must_not_run_as_test_environment() -> None:
    env = _valid_env()
    env["ENVIRONMENT"] = "test"
    errors = release_config_errors(env)
    assert any("ENVIRONMENT" in error for error in errors)


@pytest.mark.parametrize(
    "flag",
    [
        "REQUIRE_EMBEDDING_SERVICE",
        "REQUIRE_NEURAL_RERANKER",
        "REQUIRE_MODEL_GATEWAY_READY",
    ],
)
def test_quality_flags_must_be_enabled(flag: str) -> None:
    env = _valid_env()
    env[flag] = "false"
    errors = release_config_errors(env)
    assert any(flag in error for error in errors)


def test_release_evidence_records_fail_closed_verdict(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from evals import release_gate

    evidence_path = tmp_path / "release-gate.json"
    monkeypatch.setattr(release_gate, "RELEASE_EVIDENCE_PATH", evidence_path)
    release_gate._write_release_evidence(False, {"routing": False}, ["gateway down"])

    payload = json.loads(evidence_path.read_text(encoding="utf-8"))
    assert payload["artifact_type"] == "strict_release_gate"
    assert payload["all_passed"] is False
    assert payload["production_ready"] is False
    assert payload["verdict"] == "NO-GO"
    assert payload["blockers"] == ["gateway down"]
