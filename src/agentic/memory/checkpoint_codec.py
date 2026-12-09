"""Checkpoint serialization, signing, and verification primitives.

These helpers are deliberately independent of the Redis checkpointer class so
the cryptographic envelope can be tested and audited in isolation. The saver
still owns lifecycle and key naming; this module owns the wire format.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import logging
import pickle
from typing import Any

from src.agentic.observability.metrics import CHECKPOINT_PERSIST_ERRORS_TOTAL

logger = logging.getLogger(__name__)


def coerce_payload_bytes(payload: Any) -> bytes | None:
    """Normalize str/bytearray payloads coming from decoding Redis clients."""
    if isinstance(payload, bytes):
        return payload
    if isinstance(payload, (bytearray, memoryview)):
        return bytes(payload)
    if isinstance(payload, str):
        return payload.encode("utf-8", errors="replace")
    return None


def encode_serde_value(serde: Any, value: Any) -> Any:
    """Recursively serialize checkpoint containers via ``serde`` without pickle."""
    if isinstance(value, dict):
        return {
            "__dict__": [
                [encode_serde_value(serde, k), encode_serde_value(serde, v)]
                for k, v in value.items()
            ]
        }
    if isinstance(value, tuple):
        return {"__tuple__": [encode_serde_value(serde, v) for v in value]}
    if isinstance(value, list):
        return {"__list__": [encode_serde_value(serde, v) for v in value]}
    serde_type, raw_bytes = serde.dumps_typed(value)
    return {"__serde__": [serde_type, base64.b64encode(raw_bytes).decode("ascii")]}


def decode_serde_value(serde: Any, encoded: Any) -> Any:
    """Reconstruct checkpoint containers deserialized via ``serde``."""
    if isinstance(encoded, dict):
        if "__dict__" in encoded:
            return {
                decode_serde_value(serde, k): decode_serde_value(serde, v)
                for k, v in encoded["__dict__"]
            }
        if "__tuple__" in encoded:
            return tuple(decode_serde_value(serde, v) for v in encoded["__tuple__"])
        if "__list__" in encoded:
            return [decode_serde_value(serde, v) for v in encoded["__list__"]]
        if "__serde__" in encoded:
            serde_type, b64_payload = encoded["__serde__"]
            return serde.loads_typed((str(serde_type), base64.b64decode(b64_payload)))
    return encoded


def sign_serde(serde: Any, secret_key: bytes, obj: Any) -> bytes:
    """Serialize with ``serde`` (msgpack/JSON, no pickle) plus HMAC-SHA256."""
    encoded = encode_serde_value(serde, obj)
    raw_json = json.dumps(encoded, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    sig = hmac.new(secret_key, raw_json, hashlib.sha256).hexdigest().encode("ascii")
    return b"HMAC-SERDE:" + sig + b":" + raw_json


def sign_and_serialize(secret_key: bytes, obj: Any, use_json: bool = False) -> bytes:
    """Serialize a checkpoint object and prefix it with an HMAC signature."""
    if use_json and isinstance(obj, (dict, list, str, int, float, bool)):
        try:
            raw_json = json.dumps(obj).encode("utf-8")
            sig = hmac.new(secret_key, raw_json, hashlib.sha256).hexdigest().encode("ascii")
            return b"HMAC-JSON:" + sig + b":" + raw_json
        except (TypeError, ValueError):
            pass

    raw = pickle.dumps(obj)
    sig = hmac.new(secret_key, raw, hashlib.sha256).hexdigest().encode("ascii")
    return b"HMAC-SHA256:" + sig + b":" + raw


def _matches_any_key(secret_keys: tuple[bytes, ...], sig: bytes, raw: bytes) -> bool:
    for key in secret_keys:
        expected = hmac.new(key, raw, hashlib.sha256).hexdigest().encode("ascii")
        if hmac.compare_digest(sig, expected):
            return True
    return False


def _record_verify_failure(label: str) -> None:
    CHECKPOINT_PERSIST_ERRORS_TOTAL.labels(backend="redis", operation="verify").inc()
    logger.error(
        "Security Alert: Redis checkpoint %s signature mismatch! "
        "Tampered payload rejected (thread/checkpoint unknown).",
        label,
    )


def verify_and_deserialize(
    payload: Any,
    *,
    secret_key: bytes,
    secret_keys: tuple[bytes, ...],
    serde: Any,
    allow_legacy_unsigned: bool,
    strict_env: bool,
) -> Any | None:
    """Verify the HMAC envelope and deserialize a checkpoint payload securely."""
    raw_payload = coerce_payload_bytes(payload)
    if raw_payload is None:
        return None

    effective_keys = secret_keys
    if secret_key not in effective_keys:
        effective_keys = (secret_key, *effective_keys)

    if raw_payload.startswith(b"HMAC-SERDE:"):
        parts = raw_payload.split(b":", 2)
        if len(parts) == 3:
            sig, raw = parts[1], parts[2]
            if not _matches_any_key(effective_keys, sig, raw):
                _record_verify_failure("HMAC-SERDE")
                return None
            return decode_serde_value(serde, json.loads(raw.decode("utf-8")))

    if raw_payload.startswith(b"HMAC-JSON:"):
        parts = raw_payload.split(b":", 2)
        if len(parts) == 3:
            sig, raw = parts[1], parts[2]
            if not _matches_any_key(effective_keys, sig, raw):
                _record_verify_failure("HMAC-JSON")
                return None
            return json.loads(raw.decode("utf-8"))

    if raw_payload.startswith(b"HMAC-SHA256:"):
        if strict_env:
            _record_verify_failure("HMAC-SHA256-pickle-disallowed")
            logger.error(
                "Security Alert: rejected pickle-encoded Redis checkpoint in strict environment."
            )
            return None
        parts = raw_payload.split(b":", 2)
        if len(parts) == 3:
            sig, raw = parts[1], parts[2]
            if not _matches_any_key(effective_keys, sig, raw):
                _record_verify_failure("HMAC")
                return None
            return pickle.loads(raw)

    if allow_legacy_unsigned and not strict_env:
        logger.warning("Loading an unsigned legacy checkpoint; migrate it immediately.")
        try:
            return pickle.loads(raw_payload)
        except Exception as exc:
            logger.warning("Could not deserialize legacy Redis payload: %s", exc)
    else:
        CHECKPOINT_PERSIST_ERRORS_TOTAL.labels(backend="redis", operation="verify").inc()
        logger.error("Security Alert: rejected unsigned Redis checkpoint payload.")
    return None
