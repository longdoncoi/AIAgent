"""Two-phase HITL Ed25519 capability tokens with atomic single-use nonce consumption."""

from __future__ import annotations

import hmac
import time
import uuid
from collections import OrderedDict

from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey
from redis.asyncio import Redis

from src.agentic.domain.config import AuthConfig
from src.agentic.domain.errors import ApprovalDeniedError
from src.agentic.infrastructure.crypto import (
    load_ed25519_private_key,
    load_ed25519_public_key,
    sign_jws_ed25519,
    verify_jws_ed25519,
)
from src.agentic.infrastructure.observability.metrics import APPROVAL_GRANTS_TOTAL

_MAX_LOCAL_NONCES = 10_000


class Ed25519ApprovalCrypto:
    """Asymmetric HITL capability service.

    Supervisor holds private key only; agents/MCP hold public keyring only.
    Every grant binds tenant, owner, turn, step_fingerprint, tool_name, and
    canonical args_digest and is consumed atomically via Redis SET NX.
    """

    def __init__(self, config: AuthConfig, *, redis: Redis | None = None, strict: bool = False) -> None:
        self._strict = strict
        self._redis = redis
        self._kid = config.approval_key_id
        self._private_key = (
            load_ed25519_private_key(config.approval_private_key.get_secret_value())
            if config.approval_private_key
            else None
        )
        self._keyring: dict[str, Ed25519PublicKey] = {}
        if config.approval_public_key:
            self._keyring[self._kid] = load_ed25519_public_key(config.approval_public_key)
        elif self._private_key is not None:
            self._keyring[self._kid] = self._private_key.public_key()
        for old_kid, encoded in config.approval_previous_public_keys.items():
            self._keyring[old_kid] = load_ed25519_public_key(encoded)
        self._local_nonces: OrderedDict[str, float] = OrderedDict()

    def sign_grant(
        self,
        *,
        approval_id: str,
        tenant_id: str,
        owner_id: str,
        turn_id: str,
        step_fingerprint: str,
        args_digest: str,
        tool_name: str,
        ttl_seconds: int = 300,
    ) -> str:
        if self._private_key is None:
            raise ApprovalDeniedError("This workload is not authorized to sign approval grants.")
        now = int(time.time())
        claims: dict[str, object] = {
            "jti": uuid.uuid4().hex,
            "approval_id": approval_id,
            "tenant_id": tenant_id,
            "owner_id": owner_id,
            "turn_id": turn_id,
            "step_fingerprint": step_fingerprint,
            "args_digest": args_digest,
            "tool_name": tool_name,
            "iat": now,
            "exp": now + max(10, ttl_seconds),
        }
        APPROVAL_GRANTS_TOTAL.labels(outcome="issued").inc()
        return sign_jws_ed25519(claims, private_key=self._private_key, kid=self._kid)

    async def verify_and_consume(
        self,
        token: str,
        *,
        expected_tenant_id: str,
        expected_tool_name: str,
        expected_args_digest: str,
        expected_owner_id: str | None = None,
        expected_turn_id: str | None = None,
        expected_step_fingerprint: str | None = None,
    ) -> dict[str, object]:
        if not self._keyring:
            APPROVAL_GRANTS_TOTAL.labels(outcome="rejected").inc()
            raise ApprovalDeniedError("No Ed25519 public keyring configured.")
        try:
            claims = verify_jws_ed25519(token, keyring=self._keyring)
        except ValueError as exc:
            APPROVAL_GRANTS_TOTAL.labels(outcome="rejected").inc()
            raise ApprovalDeniedError(f"Invalid approval capability token: {exc}") from exc

        now = int(time.time())
        exp = int(str(claims.get("exp", 0)))
        if exp <= now:
            APPROVAL_GRANTS_TOTAL.labels(outcome="expired").inc()
            raise ApprovalDeniedError("Approval capability token has expired.")
        if claims.get("tenant_id") != expected_tenant_id:
            APPROVAL_GRANTS_TOTAL.labels(outcome="rejected").inc()
            raise ApprovalDeniedError("Approval grant tenant mismatch.")
        if claims.get("tool_name") != expected_tool_name:
            APPROVAL_GRANTS_TOTAL.labels(outcome="rejected").inc()
            raise ApprovalDeniedError("Approval grant tool mismatch.")
        if not hmac.compare_digest(str(claims.get("args_digest", "")), expected_args_digest):
            APPROVAL_GRANTS_TOTAL.labels(outcome="rejected").inc()
            raise ApprovalDeniedError("Approval grant arguments digest mismatch.")
        if expected_owner_id is not None and claims.get("owner_id") != expected_owner_id:
            APPROVAL_GRANTS_TOTAL.labels(outcome="rejected").inc()
            raise ApprovalDeniedError("Approval grant owner mismatch.")
        if expected_turn_id is not None and claims.get("turn_id") != expected_turn_id:
            APPROVAL_GRANTS_TOTAL.labels(outcome="rejected").inc()
            raise ApprovalDeniedError("Approval grant turn mismatch.")
        if expected_step_fingerprint is not None and not hmac.compare_digest(
            str(claims.get("step_fingerprint", "")), expected_step_fingerprint
        ):
            APPROVAL_GRANTS_TOTAL.labels(outcome="rejected").inc()
            raise ApprovalDeniedError("Approval grant step fingerprint mismatch.")

        jti = str(claims.get("jti", "")).strip()
        if not jti:
            APPROVAL_GRANTS_TOTAL.labels(outcome="rejected").inc()
            raise ApprovalDeniedError("Approval grant missing jti nonce.")
        ttl = max(30, exp - now + 30)
        if not await self._consume_nonce(jti, ttl):
            APPROVAL_GRANTS_TOTAL.labels(outcome="replay").inc()
            raise ApprovalDeniedError("Approval grant nonce has already been used (replay blocked).")
        APPROVAL_GRANTS_TOTAL.labels(outcome="verified").inc()
        return claims

    async def _consume_nonce(self, jti: str, ttl_seconds: int) -> bool:
        if self._redis is not None:
            key = f"hitl:nonce:{jti}"
            return bool(await self._redis.set(key, "1", nx=True, ex=ttl_seconds))
        if self._strict:
            raise ApprovalDeniedError("State Redis required for replay-safe nonce consumption.")
        now = time.monotonic()
        expired = [k for k, exp_at in self._local_nonces.items() if exp_at <= now]
        for k in expired:
            self._local_nonces.pop(k, None)
        if jti in self._local_nonces:
            return False
        self._local_nonces[jti] = now + ttl_seconds
        while len(self._local_nonces) > _MAX_LOCAL_NONCES:
            self._local_nonces.popitem(last=False)
        return True
