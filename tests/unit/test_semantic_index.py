"""Direct tests for the pure semantic-cache matching policy."""

from __future__ import annotations

from typing import Any

from src.agentic.cache.semantic_index import append_entry, find_best_match, purge_expired


def _entry(**overrides: Any) -> dict[str, Any]:
    entry: dict[str, Any] = {
        "query": "refund policy",
        "vector": [1.0, 0.0],
        "embed_kind": "neural",
        "quantifiers": (),
        "entities": (),
        "domain": "general",
        "result": "answer",
        "top_k": 5,
        "expire_at": 100.0,
        "metadata": {},
        "scope": "tenant-a",
    }
    entry.update(overrides)
    return entry


def _match(entries: list[dict[str, Any]], **overrides: Any) -> Any:
    params: dict[str, Any] = {
        "query": "refund policy",
        "target_vec": [1.0, 0.0],
        "target_kind": "neural",
        "domain": "general",
        "top_k": 5,
        "scope": "tenant-a",
        "threshold": 0.9,
        "quantifier_tokens": lambda text: (),
        "entity_tokens": lambda text: (),
        "is_sensitive_domain": lambda domain: domain in {"legal", "finance"},
        "similarity": lambda left, right: 1.0 if left == right else 0.0,
    }
    params.update(overrides)
    return find_best_match(entries, **params)


def test_matching_entry_is_returned_with_score() -> None:
    match = _match([_entry()])
    assert match is not None
    assert match[0]["result"] == "answer"
    assert match[1] == 1.0


def test_sensitive_domain_never_reuses_general_entry() -> None:
    assert _match([_entry(domain="general")], domain="legal") is None
    assert _match([_entry(domain="legal")], domain="general") is None
    assert _match([_entry(domain="finance")], domain="finance") is not None


def test_general_and_chat_may_share_entries() -> None:
    assert _match([_entry(domain="general")], domain="chat") is not None
    assert _match([_entry(domain="chat")], domain="general") is not None


def test_scope_top_k_embedding_kind_and_quantifiers_must_match() -> None:
    assert _match([_entry(scope="tenant-b")]) is None
    assert _match([_entry(top_k=3)]) is None
    assert _match([_entry(embed_kind="trigram")]) is None
    assert _match([_entry(quantifiers=("15%",))]) is None
    assert _match([_entry(entities=("acme",))]) is None


def test_below_threshold_entry_is_not_served() -> None:
    assert _match([_entry()], threshold=1.01) is None


def test_purge_expired_keeps_only_future_entries() -> None:
    entries = [_entry(expire_at=5.0), _entry(expire_at=50.0)]
    assert purge_expired(entries, now=10.0) == [entries[1]]


def test_append_entry_evicts_oldest_at_capacity() -> None:
    entries = [_entry(result="old"), _entry(result="current")]
    append_entry(entries, _entry(result="new"), max_entries=2)
    assert [entry["result"] for entry in entries] == ["current", "new"]
