"""Temporal AES-256-GCM payload codec supporting zero-restart key rotation via kid."""

from __future__ import annotations

from collections.abc import Sequence

from temporalio.api.common.v1 import Payload
from temporalio.converter import PayloadCodec

from src.agentic.infrastructure.crypto import KeyringAESGCM, derive_subkey

_ENCODING = b"binary/encrypted-aes-gcm-v2"


class RotatingAESGCMPayloadCodec(PayloadCodec):
    """Encrypts all Temporal workflow inputs/outputs/signals with versioned AES-256-GCM."""

    def __init__(self, *, active_kid: str, master_keys: dict[str, str]) -> None:
        derived = {kid: derive_subkey(secret, "agentic.temporal.payload.v2") for kid, secret in master_keys.items()}
        self._cipher = KeyringAESGCM(active_kid=active_kid, keys=derived)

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
            else:
                decoded.append(p)
        return decoded
