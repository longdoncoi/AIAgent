"""Fail-closed validation of the environment contract required by the strict release gate.

This module deliberately does not import ``src.agentic.domain.config`` at import
time so the release job reports *every* missing variable in one pass.
"""

from __future__ import annotations

import json
import os
import sys
from collections.abc import Mapping
from urllib.parse import urlparse

_STRICT_ENVIRONMENTS = {"staging", "production"}
_ASYMMETRIC_ALGORITHMS = {"RS256", "ES256"}
_REQUIRED_STRINGS = (
    "JWT_JWKS_URL",
    "JWT_ALGORITHM",
    "JWT_ALLOWED_ALGORITHMS",
    "ALLOWED_ORIGINS",
    "REASONING_LLM_API_BASE",
    "FAST_LLM_API_BASE",
    "CODING_LLM_API_BASE",
    "EMBEDDING_API_BASE",
    "VLLM_API_KEY",
    "LLAMA_API_KEY",
    "EMBEDDING_API_KEY",
    "POSTGRES_URI",
    "REDIS_STATE_URL",
    "CHECKPOINT_HMAC_SECRET",
    "S2S_INTERNAL_TOKEN",
    "APPROVAL_PRIVATE_KEY",
    "APPROVAL_PUBLIC_KEY",
    "METRICS_AUTH_TOKEN",
)


def _json_list(raw: str) -> list[str] | None:
    try:
        value = json.loads(raw)
    except json.JSONDecodeError:
        return None
    if not isinstance(value, list):
        return None
    return [str(item).strip() for item in value if str(item).strip()]


def _is_https_url(value: str) -> bool:
    parsed = urlparse(value)
    return (
        parsed.scheme.lower() == "https"
        and bool(parsed.hostname)
        and parsed.username is None
        and parsed.password is None
        and not parsed.fragment
    )


def _is_https_origin(value: str) -> bool:
    parsed = urlparse(value)
    return (
        _is_https_url(value)
        and parsed.path in ("", "/")
        and not parsed.params
        and not parsed.query
    )


def release_config_errors(environ: Mapping[str, str] | None = None) -> list[str]:
    """Return every missing or unsafe release-gate setting, in stable order."""
    env = os.environ if environ is None else environ
    errors: list[str] = []

    environment = env.get("ENVIRONMENT", "").strip().lower()
    if environment not in _STRICT_ENVIRONMENTS:
        errors.append("ENVIRONMENT must be 'staging' or 'production' for a release-quality run")

    for name in _REQUIRED_STRINGS:
        if not env.get(name, "").strip():
            errors.append(f"{name} is required")

    jwks_url = env.get("JWT_JWKS_URL", "").strip()
    if jwks_url and not _is_https_url(jwks_url):
        errors.append("JWT_JWKS_URL must be an HTTPS URL without credentials/fragments")

    algorithms_raw = env.get("JWT_ALLOWED_ALGORITHMS", "").strip()
    algorithms: list[str] | None = None
    if algorithms_raw:
        algorithms = _json_list(algorithms_raw)
        if algorithms is None or not algorithms:
            errors.append("JWT_ALLOWED_ALGORITHMS must be a non-empty JSON array")
        elif any(algorithm.upper() not in _ASYMMETRIC_ALGORITHMS for algorithm in algorithms):
            errors.append("JWT_ALLOWED_ALGORITHMS may contain only RS256 or ES256")

    algorithm = env.get("JWT_ALGORITHM", "").strip().upper()
    if algorithm and algorithm not in _ASYMMETRIC_ALGORITHMS:
        errors.append("JWT_ALGORITHM must be RS256 or ES256")
    if algorithm and algorithms and algorithm not in {a.upper() for a in algorithms}:
        errors.append("JWT_ALGORITHM must be present in JWT_ALLOWED_ALGORITHMS")

    origins_raw = env.get("ALLOWED_ORIGINS", "").strip()
    if origins_raw:
        origins = _json_list(origins_raw)
        if origins is None or not origins:
            errors.append("ALLOWED_ORIGINS must be a non-empty JSON array")
        elif any(origin == "*" or not _is_https_origin(origin) for origin in origins):
            errors.append("ALLOWED_ORIGINS must contain only explicit HTTPS origins")

    if env.get("ENABLE_QDRANT", "").strip().lower() == "true" and not env.get("QDRANT_API_KEY", "").strip():
        errors.append("QDRANT_API_KEY is required when ENABLE_QDRANT=true")

    for flag in (
        "REQUIRE_EMBEDDING_SERVICE",
        "REQUIRE_NEURAL_RERANKER",
        "REQUIRE_MODEL_GATEWAY_READY",
    ):
        if env.get(flag, "").strip().lower() != "true":
            errors.append(f"{flag} must be 'true' for a release-quality run")

    return errors


def main() -> int:
    errors = release_config_errors()
    if errors:
        print(">> RELEASE CONFIG INVALID — the strict gate cannot run:")
        for error in errors:
            print(f"   - {error}")
        return 1
    print(">> RELEASE CONFIG VALID")
    return 0


if __name__ == "__main__":
    sys.exit(main())
