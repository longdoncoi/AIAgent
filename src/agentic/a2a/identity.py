"""Ed25519 signatures for authorization-relevant A2A request envelopes."""

from __future__ import annotations

import asyncio
import base64
import hashlib
import hmac
import json
import threading
import time
import uuid
from collections.abc import Mapping
from typing import Protocol

from cryptography.hazmat.primitives.asymmetric.ed25519 import (
    Ed25519PrivateKey,
    Ed25519PublicKey,
)

from src.agentic.core.config import Settings, is_strict_env
from src.agentic.core.redis import get_redis_client

_DOMAIN = b"agentic-a2a-envelope-v1\x00"
_AUTH_DOMAIN = b"agentic-a2a-auth-v1\x00"
_FIELD = "_identity"
_AUTH_FIELD = "_auth_envelope"
_PRIVILEGED_AUTH_FIELDS = frozenset(
    {"user_roles", "roles", "department", "client_id", "approved_tool_call"}
)
_NONCE_LOCK = threading.Lock()
_SEEN_NONCES: dict[str, float] = {}
_MAX_SEEN_NONCES = 8192


def _consume_nonce(nonce: str, ttl_seconds: int, settings: Settings | None = None) -> None:
    """Reject replayed A2A envelope nonces across Redis (when available) and local memory."""
    strict = settings is not None and is_strict_env(settings)
    if settings is not None and strict and not settings.redis_state_url:
        raise RuntimeError("A2A nonce store is unavailable in a strict environment")
    if settings is not None and settings.redis_state_url:
        try:
            client = get_redis_client(settings.redis_state_url)
            if client is None:
                raise RuntimeError("A2A nonce store is unavailable")
            acquired = client.set(
                f"agentic:a2a:nonce:{nonce}", "1", nx=True, ex=ttl_seconds
            )
            if not acquired:
                raise ValueError("replayed A2A identity envelope nonce")
            return
        except ValueError:
            raise
        except Exception as exc:
            if strict:
                raise RuntimeError(
                    "A2A nonce store is unavailable in a strict environment"
                ) from exc
    now = time.time()
    expires_at = now + ttl_seconds
    with _NONCE_LOCK:
        if len(_SEEN_NONCES) >= _MAX_SEEN_NONCES:
            expired = [k for k, exp in _SEEN_NONCES.items() if exp <= now]
            for k in expired:
                _SEEN_NONCES.pop(k, None)
            if len(_SEEN_NONCES) >= _MAX_SEEN_NONCES:
                # Evict oldest quarter if still full under burst load.
                for k in list(_SEEN_NONCES)[: _MAX_SEEN_NONCES // 4]:
                    _SEEN_NONCES.pop(k, None)
        if nonce in _SEEN_NONCES and _SEEN_NONCES[nonce] > now:
            raise ValueError("replayed A2A identity envelope nonce")
        _SEEN_NONCES[nonce] = expires_at


def _decode(value: str) -> bytes:
    return base64.urlsafe_b64decode(value + "=" * (-len(value) % 4))


def _key_id(public_key: bytes) -> str:
    """Return the stable short fingerprint used to route rotated verifier keys."""
    return hashlib.sha256(public_key).hexdigest()[:16]


class _SignedRequest(Protocol):
    metadata: dict[str, object]

    def model_dump(self, *, mode: str = ...) -> dict[str, object]: ...


def _canonical(
    request: _SignedRequest,
    issued_at: int,
    ttl_seconds: int | None = None,
    nonce: str | None = None,
) -> bytes:
    body = request.model_dump(mode="json")
    raw_metadata = body.get("metadata")
    metadata = dict(raw_metadata) if isinstance(raw_metadata, dict) else {}
    metadata.pop(_FIELD, None)
    # Capability fields are part of the signed body. Excluding them let any
    # holder of an S2S token (or a network intermediary) add an
    # ``approved_tool_call`` to an otherwise valid envelope and force a
    # non-gated tool to execute with attacker-controlled arguments.
    body["metadata"] = metadata
    body["identity_issued_at"] = issued_at
    if ttl_seconds is not None:
        body["identity_ttl"] = ttl_seconds
    if nonce is not None:
        body["identity_nonce"] = nonce
    return _DOMAIN + json.dumps(
        body, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    ).encode("utf-8")


def _has_privileged_auth_fields(metadata: Mapping[str, object]) -> bool:
    return any(metadata.get(field) is not None for field in _PRIVILEGED_AUTH_FIELDS)


def _canonical_auth(
    metadata: Mapping[str, object],
    issued_at: int,
    ttl_seconds: int,
) -> bytes:
    claims = {
        key: metadata[key]
        for key in (
            "tenant_id",
            "owner_id",
            "idempotency_key",
            "step_fingerprint",
            *_PRIVILEGED_AUTH_FIELDS,
        )
        if key in metadata
    }
    payload = {
        "claims": claims,
        "issued_at": issued_at,
        "ttl": ttl_seconds,
    }
    return _AUTH_DOMAIN + json.dumps(
        payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    ).encode("utf-8")


def sign_auth_metadata(
    metadata: dict[str, object], settings: Settings, *, ttl_seconds: int = 900
) -> dict[str, object]:
    """Sign authorization/capability metadata with the primary approval key (never delegated)."""
    private_material = settings.approval_private_key
    if not private_material:
        if is_strict_env(settings):
            raise ValueError("Primary approval_private_key is unavailable for auth attestation")
        return metadata
    issued_at = int(time.time())
    bounded_ttl = min(900, max(120, int(ttl_seconds)))
    private_key = Ed25519PrivateKey.from_private_bytes(_decode(private_material))
    signature = private_key.sign(_canonical_auth(metadata, issued_at, bounded_ttl))
    configured_kid = settings.approval_key_id
    metadata[_AUTH_FIELD] = {
        "issued_at": issued_at,
        "ttl": bounded_ttl,
        "kid": configured_kid or _key_id(private_key.public_key().public_bytes_raw()),
        "signature": base64.urlsafe_b64encode(signature).decode("ascii").rstrip("="),
    }
    return metadata


def verify_auth_metadata(metadata: Mapping[str, object], settings: Settings) -> None:
    """Verify primary-key attestation over authorization/capability metadata."""
    auth_env = metadata.get(_AUTH_FIELD)
    if not isinstance(auth_env, dict):
        raise ValueError("delegated worker envelope cannot carry authorization metadata without _auth_envelope")
    issued_at = int(auth_env.get("issued_at") or 0)
    ttl_seconds = int(auth_env.get("ttl") or 0)
    if ttl_seconds < 120 or ttl_seconds > 900:
        raise ValueError("invalid A2A auth attestation ttl")
    if abs(int(time.time()) - issued_at) > ttl_seconds:
        raise ValueError("stale A2A auth attestation")
    raw_kid = auth_env.get("kid")
    if not isinstance(raw_kid, str) or not raw_kid:
        raise ValueError("A2A auth attestation key id is unavailable")
    public_key = settings.approval_public_key
    if public_key:
        active_kid = settings.approval_key_id or _key_id(_decode(public_key))
        if not hmac.compare_digest(raw_kid.encode("utf-8"), active_kid.encode("utf-8")):
            public_key = None
    if public_key is None:
        public_key = settings.approval_previous_public_keys.get(raw_kid)
    if not public_key:
        raise ValueError("A2A auth attestation key is unavailable or untrusted")
    signature = _decode(str(auth_env.get("signature") or ""))
    Ed25519PublicKey.from_public_bytes(_decode(public_key)).verify(
        signature, _canonical_auth(metadata, issued_at, ttl_seconds)
    )


def sign_request(
    request: _SignedRequest, settings: Settings, *, ttl_seconds: int | None = None
) -> None:
    """Attach a short-lived signature covering identity, payload, and routing fields."""
    delegated = bool(settings.delegated_worker_private_key)
    if delegated and _has_privileged_auth_fields(request.metadata):
        if not isinstance(request.metadata.get(_AUTH_FIELD), dict):
            raise ValueError(
                "delegated worker key cannot sign authorization or capability metadata"
            )
        if settings.approval_public_key:
            verify_auth_metadata(request.metadata, settings)
    private_material = (
        settings.delegated_worker_private_key
        if delegated
        else settings.approval_private_key
    )
    if not private_material:
        if is_strict_env(settings):
            raise ValueError("A2A envelope signing key is unavailable")
        return
    issued_at = int(time.time())
    nonce = uuid.uuid4().hex
    bounded_ttl = (
        min(900, max(120, int(ttl_seconds))) if ttl_seconds is not None else None
    )
    private_key = Ed25519PrivateKey.from_private_bytes(_decode(private_material))
    signature = private_key.sign(_canonical(request, issued_at, bounded_ttl, nonce))
    configured_kid = (
        settings.delegated_worker_key_id
        if delegated
        else settings.approval_key_id
    )
    envelope: dict[str, object] = {
        "issued_at": issued_at,
        "nonce": nonce,
        "kid": configured_kid or _key_id(private_key.public_key().public_bytes_raw()),
        "signature": base64.urlsafe_b64encode(signature).decode("ascii").rstrip("="),
    }
    if bounded_ttl is not None:
        envelope["ttl"] = bounded_ttl
    request.metadata[_FIELD] = envelope


def verify_request(
    request: _SignedRequest,
    settings: Settings,
    *,
    consume_nonce: bool = True,
) -> None:
    """Fail closed on missing, stale, or modified envelopes in strict environments."""
    identity = request.metadata.get(_FIELD)
    if not isinstance(identity, dict):
        if is_strict_env(settings):
            raise ValueError("missing signed A2A identity envelope")
        return
    issued_at = int(identity.get("issued_at") or 0)
    raw_ttl = identity.get("ttl")
    canonical_ttl: int | None = None
    max_age_seconds = 120
    if raw_ttl is not None:
        canonical_ttl = int(raw_ttl)
        if canonical_ttl < 120 or canonical_ttl > 900:
            raise ValueError("invalid A2A identity envelope ttl")
        max_age_seconds = canonical_ttl
    if abs(int(time.time()) - issued_at) > max_age_seconds:
        raise ValueError("stale A2A identity envelope")
    raw_kid = identity.get("kid")
    if not isinstance(raw_kid, str) or not raw_kid:
        raise ValueError("A2A envelope key id is unavailable")

    public_key = settings.approval_public_key
    if public_key:
        active_kid = settings.approval_key_id or _key_id(_decode(public_key))
        if not hmac.compare_digest(
            raw_kid.encode("utf-8"), active_kid.encode("utf-8")
        ):
            public_key = None
    if public_key is None:
        public_key = settings.approval_previous_public_keys.get(raw_kid)
    delegated_public_key = settings.delegated_worker_public_key
    used_delegated_key = False
    if public_key is None and delegated_public_key:
        delegated_kid = settings.delegated_worker_key_id or _key_id(
            _decode(delegated_public_key)
        )
        if hmac.compare_digest(
            raw_kid.encode("utf-8"), delegated_kid.encode("utf-8")
        ):
            public_key = delegated_public_key
            used_delegated_key = True
    if not public_key:
        raise ValueError("A2A envelope verification key is unavailable or untrusted")
    if used_delegated_key and _has_privileged_auth_fields(request.metadata):
        verify_auth_metadata(request.metadata, settings)

    raw_nonce = identity.get("nonce")
    nonce = str(raw_nonce) if isinstance(raw_nonce, str) and raw_nonce else None
    if nonce is None and is_strict_env(settings):
        raise ValueError("missing A2A identity envelope nonce")

    signature = _decode(str(identity.get("signature") or ""))
    Ed25519PublicKey.from_public_bytes(_decode(public_key)).verify(
        signature, _canonical(request, issued_at, canonical_ttl, nonce)
    )
    if nonce is not None and consume_nonce:
        _consume_nonce(nonce, max_age_seconds, settings)


async def async_verify_request(
    request: _SignedRequest,
    settings: Settings,
    *,
    consume_nonce: bool = True,
) -> None:
    """Verify an A2A envelope without blocking the event loop on nonce I/O."""
    await asyncio.to_thread(
        verify_request,
        request,
        settings,
        consume_nonce=consume_nonce,
    )
