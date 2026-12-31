"""Cryptographic primitives: HKDF-SHA256, Ed25519 signing/verification, AES-256-GCM."""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
from dataclasses import dataclass

from cryptography.exceptions import InvalidSignature, InvalidTag
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.asymmetric.ed25519 import (
    Ed25519PrivateKey,
    Ed25519PublicKey,
)
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.hazmat.primitives.kdf.hkdf import HKDF

_HKDF_SALT = b"agentic-platform-hkdf-v2"


def b64url_encode(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def b64url_decode(encoded: str) -> bytes:
    cleaned = encoded.removeprefix("base64:").strip()
    padding = "=" * (-len(cleaned) % 4)
    return base64.urlsafe_b64decode(cleaned + padding)


def derive_subkey(master_key: str | bytes, purpose: str, *, length: int = 32) -> bytes:
    """Derive a domain-separated subkey using HKDF-SHA256."""
    ikm = master_key.encode("utf-8") if isinstance(master_key, str) else bytes(master_key)
    hkdf = HKDF(
        algorithm=hashes.SHA256(),
        length=length,
        salt=_HKDF_SALT,
        info=purpose.encode("utf-8"),
    )
    return hkdf.derive(ikm)


def hmac_sha256_hex(key: bytes, payload: str | bytes) -> str:
    raw = payload.encode("utf-8") if isinstance(payload, str) else payload
    return hmac.new(key, raw, hashlib.sha256).hexdigest()


def verify_hmac_hex(key: bytes, payload: str | bytes, expected_hex: str) -> bool:
    actual = hmac_sha256_hex(key, payload)
    return hmac.compare_digest(actual, expected_hex)


def generate_ed25519_keypair_b64() -> tuple[str, str]:
    """Generate a URL-safe base64 (private_seed, public_key) Ed25519 keypair."""
    priv = Ed25519PrivateKey.generate()
    pub = priv.public_key()
    return b64url_encode(priv.private_bytes_raw()), b64url_encode(pub.public_bytes_raw())


def load_ed25519_private_key(encoded: str) -> Ed25519PrivateKey:
    raw = b64url_decode(encoded)
    if len(raw) != 32:
        raise ValueError("Ed25519 private seed must be exactly 32 bytes")
    return Ed25519PrivateKey.from_private_bytes(raw)


def load_ed25519_public_key(encoded: str) -> Ed25519PublicKey:
    raw = b64url_decode(encoded)
    if len(raw) != 32:
        raise ValueError("Ed25519 public key must be exactly 32 bytes")
    return Ed25519PublicKey.from_public_bytes(raw)


def sign_jws_ed25519(claims: dict[str, object], *, private_key: Ed25519PrivateKey, kid: str) -> str:
    """Create a compact EdDSA (Ed25519) JWS-style token binding header + claims."""
    header = {"alg": "EdDSA", "typ": "AGJWS", "kid": kid}
    h_b64 = b64url_encode(json.dumps(header, sort_keys=True, separators=(",", ":")).encode("utf-8"))
    p_b64 = b64url_encode(json.dumps(claims, sort_keys=True, separators=(",", ":")).encode("utf-8"))
    signing_input = f"{h_b64}.{p_b64}".encode("ascii")
    sig_b64 = b64url_encode(private_key.sign(signing_input))
    return f"{h_b64}.{p_b64}.{sig_b64}"


def verify_jws_ed25519(token: str, *, keyring: dict[str, Ed25519PublicKey]) -> dict[str, object]:
    """Verify a compact EdDSA JWS token against a kid->public_key keyring."""
    parts = token.split(".")
    if len(parts) != 3:
        raise ValueError("Malformed EdDSA token structure")
    h_b64, p_b64, sig_b64 = parts
    header = json.loads(b64url_decode(h_b64).decode("utf-8"))
    if not isinstance(header, dict) or header.get("alg") != "EdDSA":
        raise ValueError("Unsupported token algorithm")
    kid = str(header.get("kid", "")).strip()
    pub = keyring.get(kid)
    if pub is None:
        raise ValueError(f"Unknown signing key id: {kid!r}")
    signing_input = f"{h_b64}.{p_b64}".encode("ascii")
    try:
        pub.verify(b64url_decode(sig_b64), signing_input)
    except InvalidSignature as exc:
        raise ValueError("Invalid Ed25519 signature") from exc
    claims = json.loads(b64url_decode(p_b64).decode("utf-8"))
    if not isinstance(claims, dict):
        raise ValueError("Token payload must be a JSON object")
    return dict(claims)


@dataclass(frozen=True)
class KeyringAESGCM:
    """Versioned AES-256-GCM envelope cipher supporting zero-restart key rotation."""

    active_kid: str
    keys: dict[str, bytes]

    def encrypt(self, plaintext: bytes, *, aad: bytes = b"") -> bytes:
        key = self.keys[self.active_kid]
        nonce = os.urandom(12)
        ciphertext = AESGCM(key).encrypt(nonce, plaintext, aad or None)
        envelope = {
            "kid": self.active_kid,
            "n": b64url_encode(nonce),
            "ct": b64url_encode(ciphertext),
        }
        return json.dumps(envelope, separators=(",", ":")).encode("utf-8")

    def decrypt(self, payload: bytes, *, aad: bytes = b"") -> bytes:
        envelope = json.loads(payload.decode("utf-8"))
        if not isinstance(envelope, dict):
            raise ValueError("Malformed encrypted envelope")
        kid = str(envelope.get("kid", ""))
        key = self.keys.get(kid)
        if key is None:
            raise ValueError(f"Unknown encryption key id: {kid!r}")
        nonce = b64url_decode(str(envelope["n"]))
        ciphertext = b64url_decode(str(envelope["ct"]))
        try:
            return AESGCM(key).decrypt(nonce, ciphertext, aad or None)
        except InvalidTag as exc:
            raise ValueError("Encrypted envelope authentication failed") from exc
