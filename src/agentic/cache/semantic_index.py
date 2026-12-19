"""Pure semantic-cache matching policy for :class:`RAGCache`.

The cache keeps the entry list itself (tests and invalidation operate on it
directly); this module owns the rules that decide whether an entry may answer a
query. Keeping the policy pure makes the cross-domain, quantifier, entity, and
embedding-kind guards testable without Redis or a cache instance.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

Entry = dict[str, Any]


def purge_expired(entries: list[Entry], now: float) -> list[Entry]:
    """Return only entries whose expiry is in the future."""
    return [entry for entry in entries if entry["expire_at"] > now]


def _is_compatible_domain(
    entry_domain: str,
    domain: str,
    *,
    is_sensitive: Callable[[str], bool],
) -> bool:
    """Sensitive domains match exactly; general/chat may share with each other."""
    if entry_domain == domain:
        return True
    if is_sensitive(domain) or is_sensitive(entry_domain):
        return False
    return domain in ("general", "chat")


def find_best_match(
    entries: list[Entry],
    *,
    query: str,
    target_vec: list[float],
    target_kind: str,
    domain: str,
    top_k: int,
    scope: str,
    threshold: float,
    quantifier_tokens: Callable[[str], tuple[str, ...]],
    entity_tokens: Callable[[str], tuple[str, ...]],
    is_sensitive_domain: Callable[[str], bool],
    similarity: Callable[[list[float], list[float]], float],
) -> tuple[Entry, float] | None:
    """Return the highest-scoring compatible entry at or above ``threshold``."""
    query_quantifiers = quantifier_tokens(query)
    query_entities = entity_tokens(query)
    best_candidate: Entry | None = None
    best_score = 0.0

    for entry in entries:
        if entry.get("top_k", top_k) != top_k:
            continue
        if entry.get("scope", "") != scope:
            continue
        entry_kind = entry.get("embed_kind")
        if entry_kind and entry_kind != target_kind:
            continue
        entry_quantifiers = entry.get(
            "quantifiers", quantifier_tokens(str(entry.get("query", "")))
        )
        if query_quantifiers != entry_quantifiers:
            continue
        entry_entities = entry.get("entities", entity_tokens(str(entry.get("query", ""))))
        if query_entities != entry_entities:
            continue
        if not _is_compatible_domain(
            str(entry.get("domain", "general")),
            domain,
            is_sensitive=is_sensitive_domain,
        ):
            continue
        score = similarity(target_vec, entry["vector"])
        if score >= threshold and score > best_score:
            best_score = score
            best_candidate = entry

    if best_candidate is None:
        return None
    return best_candidate, best_score


def append_entry(entries: list[Entry], entry: Entry, max_entries: int) -> None:
    """Append an entry, evicting the oldest when the cache is full."""
    if len(entries) >= max_entries:
        entries.pop(0)
    entries.append(entry)
