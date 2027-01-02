"""JWT/OIDC/JWKS verifier (asymmetric-only in strict mode + Redis JTI revocation)."""

from __future__ import annotations

import asyncio

import jwt
from jwt import PyJWKClient
from redis.asyncio import Redis

from src.agentic.domain.config import AuthConfig
from src.agentic.domain.context import Principal
from src.agentic.domain.errors import AuthenticationError


class JWTVerifier:
    """Single JWT verification boundary shared by HTTP middleware and FastAPI deps."""

    def __init__(self, config: AuthConfig, *, strict: bool, redis: Redis | None = None) -> None:
        self._config = config
        self._strict = strict
        self._redis = redis
        self._jwks_client: PyJWKClient | None = (
            PyJWKClient(config.jwt_jwks_url, cache_keys=True, lifespan=300)
            if config.jwt_jwks_url
            else None
        )

    async def verify_bearer(self, authorization_header: str | None) -> Principal:
        if not authorization_header or not authorization_header.startswith("Bearer "):
            raise AuthenticationError("Missing Bearer token.")
        token = authorization_header.removeprefix("Bearer ").strip()
        if not token:
            raise AuthenticationError("Empty Bearer token.")

        allowed_algs = [a.upper() for a in self._config.jwt_allowed_algorithms]
        if self._strict and not set(allowed_algs).issubset({"RS256", "ES256"}):
            raise AuthenticationError("Misconfigured JWT algorithm policy.")

        try:
            header = jwt.get_unverified_header(token)
            alg = str(header.get("alg", "")).upper()
            if alg not in allowed_algs:
                raise AuthenticationError(f"Disallowed JWT algorithm: {alg!r}")
            if self._jwks_client is not None:
                signing_key = await asyncio.to_thread(self._jwks_client.get_signing_key_from_jwt, token)
                key: object = signing_key.key
            else:
                if self._strict:
                    raise AuthenticationError("JWKS is required in strict mode.")
                key = self._config.jwt_secret_key.get_secret_value()
            claims = jwt.decode(
                token,
                key=key,  # type: ignore[arg-type]
                algorithms=allowed_algs,
                audience=self._config.jwt_audience,
                issuer=self._config.jwt_issuer,
                options={"require": ["exp", "sub"]},
            )
        except jwt.PyJWTError as exc:
            raise AuthenticationError(f"Invalid JWT token: {exc}") from exc

        jti = str(claims.get("jti", "")).strip() or None
        if jti and self._config.jwt_revocation_check and await self._is_revoked(jti):
            raise AuthenticationError("JWT token has been revoked.")

        raw_tenant = claims.get("tenant_id")
        if raw_tenant is None or not str(raw_tenant).strip():
            if self._strict:
                raise AuthenticationError("JWT token missing required tenant_id claim.")
            tenant_id = "default"
        else:
            tenant_id = str(raw_tenant).strip()

        roles_raw = claims.get("roles", ())
        roles = tuple(str(r) for r in roles_raw) if isinstance(roles_raw, (list, tuple)) else ()
        return Principal(
            subject=str(claims["sub"]),
            tenant_id=tenant_id,
            department=str(claims.get("department", "")),
            roles=roles,
            token_jti=jti,
        )

    async def _is_revoked(self, jti: str) -> bool:
        if self._redis is None:
            return self._strict  # Fail closed if revocation store unavailable in strict mode.
        try:
            return bool(await self._redis.exists(f"jwt:revoked:{jti}"))
        except Exception:
            return self._strict
