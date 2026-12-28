"""Temporal payload encryption codec.

Temporal persists workflow inputs, activity inputs and results in its own
database. Agent prompts, tool arguments and retrieved context routinely carry
tenant data, so those payloads must be encrypted at rest rather than relying on
Temporal's storage-layer encryption alone.

The codec uses AES-256-GCM with a key derived from the configured checkpoint
signing secret (or an explicit dedicated secret). Both the API client and the
worker must derive the same key; payloads produced by a different key fail
authentication instead of silently decoding to corrupted data.
"""

from __future__ import annotations

import hashlib
import os
from collections.abc import Sequence

from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from temporalio.api.common.v1 import Payload
from temporalio.converter import DataConverter, PayloadCodec

from src.agentic.core.config import Settings, get_settings
from src.agentic.core.crypto import get_kms_keys

_ENCODING = b"binary/agentic-aes-gcm"
_CODEC_METADATA_KEY = "agentic_codec"
_PREFIX = b"AGPC1"
_NONCE_BYTES = 12
_AAD = b"agentic.temporal.payload.v1"


def _derive_key(material: str) -> bytes:
    return hashlib.sha256(f"agentic.temporal.payload.v1\x00{material}".encode()).digest()


def derive_payload_key(settings: Settings | None = None) -> bytes:
    """Derive a stable 256-bit AES key for Temporal payload encryption."""
    return derive_payload_keys(settings)[0]


def derive_payload_keys(settings: Settings | None = None) -> list[bytes]:
    """Return the active payload key followed by rotated keys for decryption.

    Data already persisted in Temporal must remain readable after the
    checkpoint signing key is rotated; the active key is used for new
    payloads, previous keys are only tried on decode.
    """
    cfg = settings or get_settings()
    keys: list[bytes] = []
    seen: set[bytes] = set()

    def add_raw(key: bytes) -> None:
        if len(key) == 32 and key not in seen:
            seen.add(key)
            keys.append(key)

    def add(material: str) -> None:
        add_raw(_derive_key(material))

    for kms_rec in get_kms_keys():
        add_raw(kms_rec.key_bytes)

    explicit = (getattr(cfg, "temporal_payload_encryption_key", None) or "").strip()
    if explicit:
        add(f"explicit\x00{explicit}")
    checkpoint_keys = getattr(cfg, "checkpoint_signing_keys", None)
    if not checkpoint_keys:
        fallback = getattr(cfg, "checkpoint_signing_key", None) or getattr(
            cfg, "checkpoint_hmac_secret", ""
        )
        checkpoint_keys = (fallback,)
    for fallback_key in checkpoint_keys:
        add(f"derived\x00{fallback_key}")
    if not keys:
        add("derived\x00")
    return keys


class AesGcmPayloadCodec(PayloadCodec):
    """Encrypt/decrypt every Temporal payload with AES-256-GCM."""

    def __init__(self, key: bytes | Sequence[bytes]) -> None:
        keys = [key] if isinstance(key, (bytes, bytearray)) else list(key)
        if not keys or any(len(item) != 32 for item in keys):
            raise ValueError("Temporal payload codec requires 32-byte key(s).")
        self._keys = [bytes(item) for item in keys]
        self._key_ids = [hashlib.sha256(k).hexdigest()[:12].encode("ascii") for k in self._keys]
        self._aes = [AESGCM(k) for k in self._keys]
        self._by_kid = dict(zip(self._key_ids, self._aes, strict=True))

    async def encode(self, payloads: Sequence[Payload]) -> list[Payload]:
        encoded: list[Payload] = []
        active_kid = self._key_ids[0]
        active_aes = self._aes[0]
        for payload in payloads:
            nonce = os.urandom(_NONCE_BYTES)
            # Encrypt the whole serialized payload so the original metadata
            # (notably ``encoding``) survives the round trip unchanged.
            ciphertext = active_aes.encrypt(
                nonce, payload.SerializeToString(), _AAD
            )
            encoded.append(
                Payload(
                    metadata={
                        "encoding": _ENCODING,
                        _CODEC_METADATA_KEY: _PREFIX,
                        "kid": active_kid,
                    },
                    data=_PREFIX + nonce + ciphertext,
                )
            )
        return encoded

    async def decode(self, payloads: Sequence[Payload]) -> list[Payload]:
        decoded: list[Payload] = []
        for payload in payloads:
            if payload.metadata.get("encoding") != _ENCODING:
                decoded.append(payload)
                continue
            if payload.metadata.get(_CODEC_METADATA_KEY) != _PREFIX:
                raise ValueError("Unsupported Temporal payload codec marker.")
            blob = payload.data
            if not blob.startswith(_PREFIX) or len(blob) <= len(_PREFIX) + _NONCE_BYTES:
                raise ValueError("Malformed encrypted Temporal payload.")
            nonce = blob[len(_PREFIX) : len(_PREFIX) + _NONCE_BYTES]
            ciphertext = blob[len(_PREFIX) + _NONCE_BYTES :]
            plaintext: bytes | None = None
            last_error: InvalidTag | None = None
            kid = payload.metadata.get("kid")
            candidates: list[AESGCM]
            if kid and kid in self._by_kid:
                preferred = self._by_kid[kid]
                candidates = [preferred, *[a for a in self._aes if a is not preferred]]
            else:
                candidates = self._aes
            for aes in candidates:
                try:
                    plaintext = aes.decrypt(nonce, ciphertext, _AAD)
                    break
                except InvalidTag as exc:
                    last_error = exc
                    continue
            if plaintext is None:
                if last_error is not None:
                    raise last_error
                raise ValueError("Temporal payload could not be decrypted by any active key.")
            decoded.append(Payload.FromString(plaintext))
        return decoded


def get_temporal_data_converter(settings: Settings | None = None) -> DataConverter:
    """Return the shared client/worker data converter with payload encryption."""
    return DataConverter(
        payload_codec=AesGcmPayloadCodec(derive_payload_keys(settings))
    )
