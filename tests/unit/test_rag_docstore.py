"""Unit tests for the shared cache-Redis docstore mirror."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from src.agentic.rag.docstore import (
    _cache_client,
    delete_docstore_nodes_from_redis,
    docstore_redis_key,
    load_docstore_entries,
    sync_docstore_to_redis,
)


def _settings(**overrides: Any) -> Any:
    base = {
        "enable_redis_cache": True,
        "redis_url": "redis://cache:6379/0",
        "is_strict_environment": False,
    }
    base.update(overrides)
    return SimpleNamespace(**base)


class _FakeClient:
    def __init__(self, existing: dict[bytes, bytes] | None = None) -> None:
        self.existing = existing or {}
        self.hset_calls: list[tuple[str, dict[str, str]]] = []
        self.hdel_calls: list[tuple[str, tuple[str, ...]]] = []
        self.delete_calls: list[str] = []
        self.fail_hset = False

    def hgetall(self, key: str) -> dict[bytes, bytes]:
        return self.existing

    def hset(self, key: str, mapping: dict[str, str]) -> None:
        if self.fail_hset:
            raise RuntimeError("redis write failed")
        self.hset_calls.append((key, mapping))

    def hdel(self, key: str, *fields: str) -> None:
        self.hdel_calls.append((key, tuple(fields)))

    def delete(self, key: str) -> None:
        self.delete_calls.append(key)


class _ScannedClient:
    def __init__(self, items: list[tuple[bytes, bytes]]) -> None:
        self.items = items

    def hscan_iter(self, key: str, count: int) -> Any:
        del key, count
        return iter(self.items)


def test_docstore_key_is_stable_and_resolved(tmp_path: Path) -> None:
    first = docstore_redis_key(tmp_path)
    second = docstore_redis_key(tmp_path / ".")
    assert first == second
    assert first.startswith("agentic:rag:docstore:v1:")
    assert docstore_redis_key(tmp_path / "other") != first


def test_cache_client_disabled_returns_none() -> None:
    assert _cache_client(_settings(enable_redis_cache=False)) is None


def test_cache_client_requires_url_in_strict_env() -> None:
    with pytest.raises(RuntimeError, match="cache Redis"):
        _cache_client(_settings(redis_url=None, is_strict_environment=True))


def test_cache_client_non_strict_without_url_returns_none() -> None:
    assert _cache_client(_settings(redis_url=None)) is None


def test_cache_client_uses_shared_redis(monkeypatch: pytest.MonkeyPatch) -> None:
    sentinel = object()
    calls: list[str] = []

    def _get(url: str) -> object:
        calls.append(url)
        return sentinel

    monkeypatch.setattr("src.agentic.core.redis.get_redis_client", _get)
    assert _cache_client(_settings()) is sentinel
    assert calls == ["redis://cache:6379/0"]


def test_sync_docstore_writes_mapping_and_prunes_stale(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    client = _FakeClient({"old-node": b"payload"})
    monkeypatch.setattr("src.agentic.core.redis.get_redis_client", lambda _url: client)
    storage = SimpleNamespace(
        docstore=SimpleNamespace(
            docs={
                "node-1": SimpleNamespace(
                    text="hello", metadata={"source": "policy.md"}
                )
            }
        )
    )

    sync_docstore_to_redis(storage, tmp_path, _settings())

    assert len(client.hset_calls) == 1
    key, mapping = client.hset_calls[0]
    assert key == docstore_redis_key(tmp_path)
    payload = json.loads(mapping["node-1"])
    assert payload == {"text": "hello", "metadata": {"source": "policy.md"}}
    assert client.hdel_calls == [(key, ("old-node",))]


def test_sync_docstore_update_only_keeps_existing_mirror(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    client = _FakeClient({"other-node": b"payload"})
    monkeypatch.setattr("src.agentic.core.redis.get_redis_client", lambda _url: client)
    storage = SimpleNamespace(
        docstore=SimpleNamespace(
            docs={
                "delta-node": SimpleNamespace(
                    text="delta", metadata={"source": "delta.md"}
                )
            }
        )
    )

    sync_docstore_to_redis(storage, tmp_path, _settings(), prune_stale=False)

    assert client.hdel_calls == []
    assert client.delete_calls == []
    assert len(client.hset_calls) == 1
    key, mapping = client.hset_calls[0]
    assert key == docstore_redis_key(tmp_path)
    assert set(mapping) == {"delta-node"}


def test_sync_docstore_empty_corpus_deletes_mirror(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    client = _FakeClient()
    monkeypatch.setattr("src.agentic.core.redis.get_redis_client", lambda _url: client)

    sync_docstore_to_redis(
        SimpleNamespace(docstore=SimpleNamespace(docs={})), tmp_path, _settings()
    )

    assert client.delete_calls == [docstore_redis_key(tmp_path)]


def test_sync_docstore_strict_failure_propagates(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    client = _FakeClient()
    client.fail_hset = True
    monkeypatch.setattr("src.agentic.core.redis.get_redis_client", lambda _url: client)

    with pytest.raises(RuntimeError):
        sync_docstore_to_redis(
            SimpleNamespace(
                docstore=SimpleNamespace(docs={"node": SimpleNamespace(text="x")})
            ),
            tmp_path,
            _settings(is_strict_environment=True),
        )


def test_sync_docstore_disabled_is_noop(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(
        "src.agentic.core.redis.get_redis_client",
        lambda _url: pytest.fail("cache client must not be built"),
    )
    sync_docstore_to_redis(
        SimpleNamespace(docstore=SimpleNamespace(docs={"node": object()})),
        tmp_path,
        _settings(enable_redis_cache=False),
    )


def test_delete_docstore_nodes(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    client = _FakeClient()
    monkeypatch.setattr("src.agentic.core.redis.get_redis_client", lambda _url: client)

    delete_docstore_nodes_from_redis(tmp_path, ["b", "a", "a"], _settings())

    assert client.hdel_calls == [(docstore_redis_key(tmp_path), ("a", "b"))]


def test_delete_docstore_nodes_strict_failure(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    class _Failing(_FakeClient):
        def hdel(self, key: str, *fields: str) -> None:
            raise RuntimeError("delete failed")

    monkeypatch.setattr(
        "src.agentic.core.redis.get_redis_client", lambda _url: _Failing()
    )

    with pytest.raises(RuntimeError):
        delete_docstore_nodes_from_redis(
            tmp_path, ["a"], _settings(is_strict_environment=True)
        )


def test_load_docstore_entries_scans_with_bounded_truncation(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    items = [
        (b"a", json.dumps({"text": "one"}).encode()),
        (b"b", json.dumps({"text": "two"}).encode()),
        (b"c", json.dumps({"text": "three"}).encode()),
    ]
    client = _ScannedClient(items)
    monkeypatch.setattr("src.agentic.core.redis.get_redis_client", lambda _url: client)

    entries, truncated = load_docstore_entries(tmp_path, max_entries=2, settings=_settings())

    assert entries == [
        {"text": "one", "node_id": "a"},
        {"text": "two", "node_id": "b"},
    ]
    assert truncated is True


def test_load_docstore_entries_requires_hscan_iter(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    client = _FakeClient({b"node": json.dumps({"text": "fallback"}).encode()})
    monkeypatch.setattr("src.agentic.core.redis.get_redis_client", lambda _url: client)

    with pytest.raises(AttributeError):
        load_docstore_entries(tmp_path, max_entries=10, settings=_settings())


def test_load_docstore_entries_without_shared_client() -> None:
    assert load_docstore_entries(
        Path("unused"), max_entries=5, settings=_settings(redis_url=None)
    ) == ([], False)
