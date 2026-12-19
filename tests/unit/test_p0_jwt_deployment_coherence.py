"""P0 regressions for strict JWT/OIDC and deploy configuration coherence."""

from __future__ import annotations

import base64
import json
from pathlib import Path
from unittest.mock import patch

import jwt
import pytest
import yaml

from src.agentic.api import deps
from src.agentic.core.config import Settings

ROOT = Path(__file__).resolve().parents[2]
_APPROVAL_PRIVATE_KEY = base64.urlsafe_b64encode(bytes(range(32))).rstrip(b"=").decode("ascii")


def _strict_api_kwargs() -> dict[str, object]:
    return {
        "_env_file": None,
        "environment": "production",
        "service_role": "api",
        "debug": False,
        "require_authentication": True,
        "jwt_secret_key": "legacy-key-present-but-unused-with-jwks",
        "jwt_algorithm": "RS256",
        "jwt_allowed_algorithms": ["RS256"],
        "jwt_jwks_url": "https://auth.example.com/.well-known/jwks.json",
        "allowed_origins": ["https://app.example.com"],
        "s2s_internal_token": "custom-secure-s2s-token-12345",
        "checkpoint_hmac_secret": "prod-checkpoint-hmac-secret-32chars",
        "approval_private_key": _APPROVAL_PRIVATE_KEY,
        "litellm_api_key": "sk-real-prod-key-12345",
        "postgres_uri": "postgresql://u:real-password@pgbouncer-svc:6432/agentic_db",
        "use_postgres_checkpoint": True,
        "enable_knowledge_graph": False,
        "redis_url": "redis://redis-cache:6379/0",
        "redis_state_url": "redis://redis-state:6379/0",
    }


def test_strict_api_requires_https_jwks_and_matching_asymmetric_algorithm() -> None:
    missing_jwks = _strict_api_kwargs()
    missing_jwks["jwt_jwks_url"] = None
    with pytest.raises(ValueError, match="jwt_jwks_url"):
        Settings(**missing_jwks)

    http_jwks = _strict_api_kwargs()
    http_jwks["jwt_jwks_url"] = "http://auth.example.com/jwks.json"
    with pytest.raises(ValueError, match="HTTPS"):
        Settings(**http_jwks)

    mismatched_algorithm = _strict_api_kwargs()
    mismatched_algorithm["jwt_algorithm"] = "HS256"
    with pytest.raises(ValueError, match="jwt_algorithm"):
        Settings(**mismatched_algorithm)


@pytest.mark.parametrize("origins", [[], ["http://app.example.com"]])
def test_strict_api_requires_nonempty_https_cors_origins(origins: list[str]) -> None:
    config = _strict_api_kwargs()
    config["allowed_origins"] = origins
    with pytest.raises(ValueError, match="allowed_origins"):
        Settings(**config)


def test_strict_runtime_never_falls_back_to_shared_secret_without_jwks() -> None:
    valid = Settings(**_strict_api_kwargs())
    bypassed = valid.model_copy(update={"jwt_jwks_url": None, "jwt_algorithm": "HS256"})
    with patch.object(
        deps.jwt,
        "decode",
        side_effect=AssertionError("strict auth reached shared-secret jwt.decode"),
    ) as decode:
        with pytest.raises(jwt.InvalidTokenError, match="JWKS"):
            deps.decode_bearer_jwt("token", bypassed)
    decode.assert_not_called()


def test_production_configmap_bootstraps_strict_api_auth_settings() -> None:
    documents = list(
        yaml.safe_load_all(
            (ROOT / "deploy" / "k8s" / "configmap-secrets.yaml").read_text(encoding="utf-8")
        )
    )
    configmap = next(
        document
        for document in documents
        if document
        and document.get("kind") == "ConfigMap"
        and document.get("metadata", {}).get("name") == "agentic-config"
    )
    data = configmap["data"]

    config = _strict_api_kwargs()
    config.update(
        {
            "environment": data["ENVIRONMENT"],
            "jwt_algorithm": data["JWT_ALGORITHM"],
            "jwt_allowed_algorithms": json.loads(data["JWT_ALLOWED_ALGORITHMS"]),
            "jwt_jwks_url": data["JWT_JWKS_URL"],
            "allowed_origins": json.loads(data["ALLOWED_ORIGINS"]),
        }
    )
    settings = Settings(**config)
    assert settings.jwt_jwks_url.startswith("https://")
    assert settings.jwt_algorithm in settings.jwt_allowed_algorithms

    overlay = yaml.safe_load(
        (ROOT / "deploy" / "overlays" / "production" / "kustomization.yaml").read_text(
            encoding="utf-8"
        )
    )
    configmap_patch = next(
        patch_entry
        for patch_entry in overlay["patches"]
        if patch_entry["target"].get("kind") == "ConfigMap"
        and patch_entry["target"].get("name") == "agentic-config"
    )
    operations = yaml.safe_load(configmap_patch["patch"])
    patched_values = {operation["path"]: operation["value"] for operation in operations}
    assert json.loads(patched_values["/data/ALLOWED_ORIGINS"])[0].startswith("https://")
    assert patched_values["/data/JWT_JWKS_URL"].startswith("https://")


def test_tag_release_gate_supplies_same_strict_auth_contract() -> None:
    ci = (ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
    release_job = ci.split("  release-gate:", 1)[1].split("  # ----", 1)[0]

    assert "JWT_JWKS_URL: ${{ vars.JWT_JWKS_URL }}" in release_job
    assert 'JWT_ALGORITHM: "RS256"' in release_job
    assert "JWT_ALLOWED_ALGORITHMS: '[\"RS256\"]'" in release_job
    assert "ALLOWED_ORIGINS: '[\"https://release-gate.agentic.example.com\"]'" in release_job
