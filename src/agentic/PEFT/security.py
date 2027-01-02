"""Authentication, RBAC, path-traversal, and model/dataset supply-chain guards."""

from __future__ import annotations

import hmac
import re
import threading
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import jwt

from src.agentic.PEFT.config import PEFTServiceSettings, RateLimitSettings
from src.agentic.PEFT.errors import (
    PEFTAuthenticationError,
    PEFTAuthorizationError,
    PEFTSecurityError,
    PEFTServiceUnavailableError,
    PEFTValidationError,
)

Scope = Literal["peft:read", "peft:train", "peft:merge", "peft:admin"]

_HF_REPO_RE = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9._-]*(/[a-zA-Z0-9][a-zA-Z0-9._-]*)?$")
_COMMIT_SHA_RE = re.compile(r"^[0-9a-f]{40}$")
_SAFE_SLUG_RE = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9._-]{0,127}$")


@dataclass(frozen=True)
class PEFTPrincipal:
    subject: str
    tenant_id: str
    scopes: frozenset[str]

    def has_scope(self, required: str) -> bool:
        return "peft:admin" in self.scopes or required in self.scopes


class PEFTAuthVerifier:
    """Verifies Bearer JWT tokens (RS256/ES256/HS256) or dev-only static API keys."""

    def __init__(
        self,
        settings: PEFTServiceSettings,
        *,
        is_jti_revoked: Callable[[str], bool] | None = None,
    ) -> None:
        self._cfg = settings
        self._revoked_jtis = frozenset(settings.auth.revoked_jtis)
        self._is_jti_revoked = is_jti_revoked
        self._jwks_client: jwt.PyJWKClient | None = None
        if settings.auth.jwt_jwks_url:
            self._jwks_client = jwt.PyJWKClient(
                settings.auth.jwt_jwks_url,
                cache_jwk_set=True,
                lifespan=300,
                timeout=5.0,
            )

    def verify_bearer(self, authorization: str | None) -> PEFTPrincipal:
        if not self._cfg.auth.require_auth and not self._cfg.is_strict:
            return PEFTPrincipal(
                subject="dev-user",
                tenant_id="default",
                scopes=frozenset({"peft:admin", "peft:read", "peft:train", "peft:merge"}),
            )
        if not authorization or not authorization.startswith("Bearer "):
            raise PEFTAuthenticationError("Missing or malformed Bearer Authorization header.")
        token = authorization.removeprefix("Bearer ").strip()
        if not token:
            raise PEFTAuthenticationError("Empty bearer token.")

        # Constant-time check for dev/service API keys (disabled in strict environments).
        if not self._cfg.is_strict and self._cfg.auth.api_keys:
            for key, raw_scopes in self._cfg.auth.api_keys.items():
                if hmac.compare_digest(token, key):
                    return PEFTPrincipal(
                        subject="api-key-client",
                        tenant_id="default",
                        scopes=frozenset(raw_scopes),
                    )

        try:
            header = jwt.get_unverified_header(token)
        except jwt.PyJWTError as exc:
            raise PEFTAuthenticationError("Invalid JWT header.") from exc

        alg = str(header.get("alg", "")).upper()
        allowed = {a.upper() for a in self._cfg.auth.jwt_allowed_algorithms}
        if alg not in allowed or alg == "NONE":
            raise PEFTAuthenticationError("Disallowed JWT signing algorithm.", algorithm=alg)

        try:
            if self._jwks_client is not None and alg in {"RS256", "ES256"}:
                signing_key = self._jwks_client.get_signing_key_from_jwt(token).key
            elif alg == "HS256":
                signing_key = self._cfg.auth.jwt_secret_key.get_secret_value()
            else:
                raise PEFTAuthenticationError("No signing key source configured for JWT algorithm.")
            claims = jwt.decode(
                token,
                signing_key,
                algorithms=[alg],
                issuer=self._cfg.auth.jwt_issuer,
                audience=self._cfg.auth.jwt_audience,
                options={"require": ["sub", "exp", "iat"]},
            )
        except jwt.PyJWKClientConnectionError as exc:
            raise PEFTServiceUnavailableError("JWKS identity endpoint is unavailable.") from exc
        except jwt.PyJWTError as exc:
            raise PEFTAuthenticationError("JWT verification failed.") from exc

        jti = claims.get("jti")
        if jti is not None:
            jti_str = str(jti)
            if jti_str in self._revoked_jtis or (
                self._is_jti_revoked is not None and self._is_jti_revoked(jti_str)
            ):
                raise PEFTAuthenticationError("JWT token has been revoked.")

        raw_scope = claims.get("scope") or claims.get("scopes") or []
        if isinstance(raw_scope, str):
            scopes = frozenset(s for s in raw_scope.split() if s)
        elif isinstance(raw_scope, list):
            scopes = frozenset(str(s) for s in raw_scope)
        else:
            scopes = frozenset()

        raw_tenant = claims.get("tenant_id") or claims.get("org_id")
        if not raw_tenant or not str(raw_tenant).strip():
            if self._cfg.is_strict:
                raise PEFTAuthenticationError("Missing required tenant_id/org_id claim in strict mode.")
            tenant_id = "default"
        else:
            tenant_id = str(raw_tenant).strip()
        if not _SAFE_SLUG_RE.match(tenant_id):
            raise PEFTAuthenticationError("Invalid tenant_id claim format.")
        return PEFTPrincipal(subject=str(claims["sub"]), tenant_id=tenant_id, scopes=scopes)

    def require_scope(self, principal: PEFTPrincipal, scope: Scope) -> None:
        if not principal.has_scope(scope):
            raise PEFTAuthorizationError(
                f"Missing required scope '{scope}'.",
                required_scope=scope,
            )


def safe_resolve_under(base_dir: Path, relative_or_child: str) -> Path:
    """Resolve a path strictly inside `base_dir`, blocking traversal and symlink escapes."""
    if "\x00" in relative_or_child:
        raise PEFTSecurityError("Null byte detected in path.")
    root = base_dir.resolve()
    candidate = Path(relative_or_child)
    resolved = candidate.resolve() if candidate.is_absolute() else (root / candidate).resolve()
    if resolved != root and root not in resolved.parents:
        raise PEFTSecurityError(
            "Path escapes authorized storage root.",
            requested=relative_or_child,
        )
    return resolved


def validate_slug(value: str, *, field_name: str) -> str:
    if not _SAFE_SLUG_RE.match(value):
        raise PEFTValidationError(
            f"{field_name} must match ^[a-zA-Z0-9][a-zA-Z0-9._-]{{0,127}}$.",
            field=field_name,
        )
    return value


def validate_model_reference(
    model_id: str,
    revision: str | None,
    settings: PEFTServiceSettings,
) -> None:
    """Enforce safe HuggingFace repo syntax, prefix allowlist, and immutable revision pins."""
    cleaned = model_id.strip()
    is_local = cleaned.startswith(("/", "./", "../")) or (len(cleaned) > 2 and cleaned[1] == ":")
    if is_local:
        if settings.is_strict:
            raise PEFTSecurityError("Local filesystem base model paths are disallowed in strict mode.")
        safe_resolve_under(settings.storage.root_dir, cleaned)
        return

    if not _HF_REPO_RE.match(cleaned):
        raise PEFTValidationError("Invalid HuggingFace model identifier.", base_model=cleaned)
    prefixes = settings.training.allowed_model_prefixes
    if prefixes and not any(cleaned.startswith(p) for p in prefixes):
        raise PEFTSecurityError(
            "Base model is not in allowed_model_prefixes policy.",
            base_model=cleaned,
        )
    if settings.training.require_pinned_revision and (
        not revision or not _COMMIT_SHA_RE.match(revision.strip())
    ):
        raise PEFTSecurityError(
            "Strict mode requires base_model_revision to be a 40-char immutable commit SHA.",
            base_model=cleaned,
        )


def validate_dataset_reference(
    source_type: str,
    path_or_id: str,
    revision: str | None,
    settings: PEFTServiceSettings,
) -> None:
    """Enforce dataset allowlists, safe local root containment, and revision pinning."""
    if source_type == "inline":
        return
    if source_type == "local":
        safe_resolve_under(settings.datasets_dir, path_or_id)
        return
    cleaned = path_or_id.strip()
    if not _HF_REPO_RE.match(cleaned):
        raise PEFTValidationError("Invalid HuggingFace dataset identifier.", dataset=cleaned)
    prefixes = settings.training.allowed_dataset_prefixes
    if prefixes and not any(cleaned.startswith(p) for p in prefixes):
        raise PEFTSecurityError(
            "Dataset is not in allowed_dataset_prefixes policy.",
            dataset=cleaned,
        )
    if settings.training.require_pinned_revision and (
        not revision or not _COMMIT_SHA_RE.match(revision.strip())
    ):
        raise PEFTSecurityError(
            "Strict mode requires dataset revision to be a 40-char immutable commit SHA.",
            dataset=cleaned,
        )


def validate_external_adapter_reference(
    adapter_ref: str,
    revision: str | None,
    settings: PEFTServiceSettings,
) -> Path | None:
    """Validate an XLoRA adapter reference against path traversal and supply-chain rules.

    Returns resolved local Path when referencing local storage (non-strict only),
    or None when validated as a HuggingFace repository identifier.
    """
    cleaned = adapter_ref.strip()
    if not cleaned:
        raise PEFTValidationError("XLoRA adapter reference must not be empty.")
    is_local = (
        cleaned.startswith(("/", "./", "../"))
        or (len(cleaned) > 2 and cleaned[1] == ":")
        or "\\" in cleaned
    )
    if is_local:
        if settings.is_strict:
            raise PEFTSecurityError(
                "Local filesystem adapter paths are disallowed in strict mode; use registered adapter IDs (adp_*)."
            )
        return safe_resolve_under(settings.adapters_dir, cleaned)

    if not _HF_REPO_RE.match(cleaned):
        raise PEFTValidationError("Invalid HuggingFace adapter identifier.", adapter=cleaned)
    prefixes = settings.training.allowed_model_prefixes
    if prefixes and not any(cleaned.startswith(p) for p in prefixes):
        raise PEFTSecurityError(
            "XLoRA adapter is not in allowed_model_prefixes policy.",
            adapter=cleaned,
        )
    if settings.training.require_pinned_revision and (
        not revision or not _COMMIT_SHA_RE.match(revision.strip())
    ):
        raise PEFTSecurityError(
            "Strict mode requires adapter_revisions entry to be a 40-char immutable commit SHA.",
            adapter=cleaned,
        )
    return None


class SlidingWindowRateLimiter:
    """Bounded thread-safe sliding-window rate limiter keyed by tenant, client, or IP."""

    def __init__(self, settings: RateLimitSettings, *, max_requests: int | None = None) -> None:
        self._cfg = settings
        self._max_requests = max_requests if max_requests is not None else settings.requests_per_minute
        self._lock = threading.Lock()
        self._hits: dict[str, deque[float]] = {}

    def check(self, key: str) -> tuple[bool, int]:
        """Return (allowed, retry_after_seconds)."""
        if not self._cfg.enabled:
            return True, 0
        now = time.monotonic()
        cutoff = now - self._cfg.window_seconds
        with self._lock:
            if key not in self._hits and len(self._hits) >= self._cfg.max_tracked_keys:
                # Evict the oldest idle bucket to keep memory strictly bounded.
                oldest_key = min(self._hits, key=lambda k: self._hits[k][-1] if self._hits[k] else 0.0)
                self._hits.pop(oldest_key, None)
            bucket = self._hits.setdefault(key, deque())
            while bucket and bucket[0] <= cutoff:
                bucket.popleft()
            if len(bucket) >= self._max_requests:
                retry_after = max(1, int(self._cfg.window_seconds - (now - bucket[0])) + 1)
                return False, retry_after
            bucket.append(now)
            return True, 0
