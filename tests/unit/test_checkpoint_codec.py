"""Contract tests for the checkpoint HMAC envelope and serde codec."""

from __future__ import annotations

import json
from typing import Any

from src.agentic.memory.checkpoint_codec import (
    coerce_payload_bytes,
    decode_serde_value,
    encode_serde_value,
    sign_and_serialize,
    sign_serde,
    verify_and_deserialize,
)

SECRET = b"unit-test-secret"


class _JsonSerde:
    def dumps_typed(self, value: Any) -> tuple[str, bytes]:
        return "json", json.dumps(value).encode("utf-8")

    def loads_typed(self, pair: tuple[str, bytes]) -> Any:
        assert pair[0] == "json"
        return json.loads(pair[1])


def _verify(payload: Any, *, allow_legacy: bool = False, strict: bool = True) -> Any:
    return verify_and_deserialize(
        payload,
        secret_key=SECRET,
        secret_keys=(SECRET,),
        serde=_JsonSerde(),
        allow_legacy_unsigned=allow_legacy,
        strict_env=strict,
    )


def test_coerce_payload_bytes_normalizes_supported_types() -> None:
    assert coerce_payload_bytes(b"x") == b"x"
    assert coerce_payload_bytes(bytearray(b"x")) == b"x"
    assert coerce_payload_bytes("x") == b"x"
    assert coerce_payload_bytes(123) is None


def test_serde_round_trip_preserves_nested_containers() -> None:
    serde = _JsonSerde()
    value = {"a": (1, 2), "b": [{"c": "d"}]}
    encoded = encode_serde_value(serde, value)
    assert decode_serde_value(serde, encoded) == value


def test_hmac_serde_round_trip_and_tamper_rejection() -> None:
    payload = sign_serde(_JsonSerde(), SECRET, {"turn": 1, "items": (1, 2)})
    assert _verify(payload) == {"turn": 1, "items": (1, 2)}
    assert _verify(payload[:-1] + b"0") is None


def test_json_and_pickle_envelopes_round_trip() -> None:
    json_payload = sign_and_serialize(SECRET, {"turn": 1}, use_json=True)
    assert json_payload.startswith(b"HMAC-JSON:")
    assert _verify(json_payload) == {"turn": 1}

    pickle_payload = sign_and_serialize(SECRET, {"turn": 2})
    assert pickle_payload.startswith(b"HMAC-SHA256:")
    assert _verify(pickle_payload, strict=False) == {"turn": 2}


def test_unsigned_legacy_payload_is_only_allowed_outside_strict_env() -> None:
    import pickle

    payload = pickle.dumps({"legacy": True})
    assert _verify(payload, allow_legacy=True, strict=True) is None
    assert _verify(payload, allow_legacy=True, strict=False) == {"legacy": True}
    assert _verify(payload, allow_legacy=False, strict=False) is None
