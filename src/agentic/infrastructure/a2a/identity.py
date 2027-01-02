"""Ed25519 A2A transport envelope: sign ONCE, verify ONCE, Redis replay protection."""

from __future__ import annotations

import time
import uuid
from collections import OrderedDict

from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey
from redis.asyncio import Redis

from src.agentic.domain.errors import AuthenticationError
from src.agentic.infrastructure.crypto import (
    load_ed25519_private_key,
    load_ed25519_public_key,
    sign_jws_ed25519,
    verify_jws_ed25519,
)

_MAX_LOCAL_NONCES = 10_000


class A2AEnvelopeSigner:
    """Signs outbound A2A request envelopes once per attempt."""

    def __init__(self, *, private_key_b64: str, kid: str = "k1", service: str = "supervisor") -> None:
        self._key = load_ed25519_private_key(private_key_b64)
        self._kid = kid
        self._service = service

    def sign(
        self,
        *,
        tenant_id: str,
        owner_id: str,
        thread_id: str,
        turn_id: str,
        idempotency_key: str,
        ttl_seconds: int = 120,
    ) -> str:
        now = int(time.time())
        return sign_jws_ed25519(
            {
                "iss": self._service,
                "jti": uuid.uuid4().hex,
                "tenant_id": tenant_id,
                "owner_id": owner_id,
                "thread_id": thread_id,
                "turn_id": turn_id,
                "idem": idempotency_key,
                "iat": now,
                "exp": now + max(15, ttl_seconds),
            },
            private_key=self._key,
            kid=self._kid,
        )


class A2AEnvelopeVerifier:
    """Verifies inbound A2A envelopes once at the server boundary with Redis nonce guard."""

    def __init__(
        self,
        *,
        keyring_b64: dict[str, str],
        redis: Redis | None = None,
        strict: bool = False,
    ) -> None:
        self._keyring: dict[str, Ed25519PublicKey] = {
            kid: load_ed25519_public_key(b64) for kid, b64 in keyring_b64.items() if b64
        }
        self._redis = redis
        self._strict = strict
        self._seen: OrderedDict[str, float] = OrderedDict()

    async def verify_once(self, token: str) -> dict[str, object]:
        if not token:
            raise AuthenticationError("Missing A2A Ed25519 identity envelope.")
        try:
            claims = verify_jws_ed25519(token, keyring=self._keyring)
        except ValueError as exc:
            raise AuthenticationError(f"Invalid A2A envelope: {exc}") from exc
        now = int(time.time())
        exp = int(str(claims.get("exp", 0)))
        if exp <= now:
            raise AuthenticationError("A2A envelope expired.")
        jti = str(claims.get("jti", "")).strip()
        if not jti:
            raise AuthenticationError("A2A envelope missing jti.")
        if self._redis is not None:
            fresh = await self._redis.set(f"a2a:nonce:{jti}", "1", nx=True, ex=max(30, exp - now + 30))
            if not fresh:
                raise AuthenticationError("A2A envelope replay detected.")
        elif self._strict:
            raise AuthenticationError("State Redis required for A2A replay protection.")
        else:
            mono_now = time.monotonic()
            expired = [k for k, exp_at in self._seen.items() if exp_at <= mono_now]
            for k in expired:
                self._seen.pop(k, None)
            if jti in self._seen:
                raise AuthenticationError("A2A envelope replay detected.")
            self._seen[jti] = mono_now + max(30, exp - now + 30)
            while len(self._seen) > _MAX_LOCAL_NONCES:
                self._seen.popitem(last=False)
        return claims
