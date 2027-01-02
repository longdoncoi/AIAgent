"""Temporal AES-256-GCM payload codec supporting zero-restart key rotation & strict mode."""

from __future__ import annotations

from collections.abc import Sequence

from temporalio.api.common.v1 import Payload
from temporalio.converter import PayloadCodec

from src.agentic.infrastructure.crypto import KeyringAESGCM, derive_subkey

_ENCODING = b"binary/encrypted-aes-gcm-v2"


class RotatingAESGCMPayloadCodec(PayloadCodec):
    """Encrypts all Temporal workflow inputs/outputs/signals with versioned AES-256-GCM."""

    def __init__(
        self,
        *,
        active_kid: str,
        master_keys: dict[str, str],
        strict: bool = False,
    ) -> None:
        if active_kid not in master_keys or not master_keys[active_kid].strip():
            raise ValueError(f"Active Temporal payload key {active_kid!r} is missing or empty.")
        derived = {
            kid: derive_subkey(secret, "agentic.temporal.payload.v2")
            for kid, secret in master_keys.items()
            if secret.strip()
        }
        self._cipher = KeyringAESGCM(active_kid=active_kid, keys=derived)
        self._strict = strict

    async def encode(self, payloads: Sequence[Payload]) -> list[Payload]:
        return [
            Payload(
                metadata={"encoding": _ENCODING},
                data=self._cipher.encrypt(p.SerializeToString()),
            )
            for p in payloads
        ]

    async def decode(self, payloads: Sequence[Payload]) -> list[Payload]:
        decoded: list[Payload] = []
        for p in payloads:
            if p.metadata.get("encoding") == _ENCODING:
                raw = self._cipher.decrypt(p.data)
                decoded.append(Payload.FromString(raw))
            elif self._strict:
                raise ValueError("Refusing unencrypted Temporal payload in strict environment.")
            else:
                decoded.append(p)
        return decoded
