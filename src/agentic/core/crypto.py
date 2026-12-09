"""Cryptographic key-derivation helpers for purpose-separated HMAC subkeys."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.kdf.hkdf import HKDF

_HKDF_SALT = b"agentic-platform-hkdf-v1"


@dataclass(frozen=True)
class KmsKeyRecord:
    """Versioned data encryption key supplied by an external KMS provider."""

    kid: str
    key_bytes: bytes
    active: bool = True


_kms_key_provider: Callable[[], Sequence[KmsKeyRecord]] | None = None


def register_kms_key_provider(provider: Callable[[], Sequence[KmsKeyRecord]]) -> None:
    """Register an external KMS key provider (e.g. AWS KMS / GCP KMS / Vault)."""
    global _kms_key_provider
    _kms_key_provider = provider


def get_kms_keys() -> list[KmsKeyRecord]:
    """Return active + rotated KMS keys ordered with the active key first."""
    if _kms_key_provider is None:
        return []
    records = list(_kms_key_provider())
    return sorted(records, key=lambda r: (not r.active, r.kid))


def derive_hmac_subkey(master_key: str | bytes, purpose: str) -> bytes:
    """Derive a 32-byte purpose-separated HMAC subkey via HKDF-SHA256.

    Separates checkpoint HMAC, thread-registry scoping, and audit-chain signing
    keys even when operators configure a single root secret.
    """
    ikm = master_key.encode("utf-8") if isinstance(master_key, str) else bytes(master_key)
    hkdf = HKDF(
        algorithm=hashes.SHA256(),
        length=32,
        salt=_HKDF_SALT,
        info=purpose.encode("utf-8"),
    )
    return hkdf.derive(ikm)
