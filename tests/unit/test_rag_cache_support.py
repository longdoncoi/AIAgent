"""Direct tests for stateless RAG cache keying, scoring, and redaction helpers."""

from __future__ import annotations

from types import SimpleNamespace

from src.agentic.cache.rag_cache_support import (
    compute_similarity,
    domain_threshold,
    entity_tokens,
    generate_text_vector,
    hash_key,
    is_sensitive_domain,
    quantifier_tokens,
    redact_payload,
    source_matches,
)


def test_hash_key_is_scoped_by_tenant_and_domain() -> None:
    base = hash_key("Refund policy", 3, scope="tenant-a", domain="general")
    assert base == hash_key("  refund   policy ", 3, scope="tenant-a", domain="general")
    assert base != hash_key("Refund policy", 3, scope="tenant-b", domain="general")
    assert base != hash_key("Refund policy", 3, scope="tenant-a", domain="finance")


def test_similarity_and_lexical_vectors_are_deterministic() -> None:
    vector = generate_text_vector("kubernetes architecture")
    assert vector == generate_text_vector("kubernetes architecture")
    assert abs(sum(x * x for x in vector) - 1.0) < 1e-9
    assert compute_similarity(vector, vector) == 1.0
    assert compute_similarity([1.0, 0.0], [0.0, 1.0]) == 0.0
    assert compute_similarity([], [1.0]) == 0.0


def test_domain_threshold_and_sensitivity() -> None:
    settings = SimpleNamespace(
        semantic_cache_default_threshold=0.9,
        semantic_cache_domain_thresholds={"finance": 0.97},
    )
    assert domain_threshold(settings, "general") == 0.9
    assert domain_threshold(settings, "finance") == 0.97
    assert is_sensitive_domain(settings, "finance") is True
    assert is_sensitive_domain(settings, "general") is False


def test_quantifier_and_entity_tokens_preserve_high_risk_distinctions() -> None:
    assert quantifier_tokens("Version v2.1 costs 15% on 2026-12-05") == (
        "15%",
        "2026-12-05",
        "v2.1",
    )
    assert entity_tokens("Compare AcmeCorp and Globex") == ("acmecorp", "globex")


def test_source_matches_checks_metadata_result_query_and_scope() -> None:
    assert source_matches("policy.md", {"source": "Policy.MD"}, "")
    assert source_matches("policy.md", {}, "see policy.md")
    assert source_matches("policy.md", {}, "", query="policy.md")
    assert source_matches("policy.md", {}, "", scope="tenant/policy.md")
    assert not source_matches("", {"source": "policy.md"}, "policy.md")


def test_redact_payload_masks_pii_in_result_and_query_only() -> None:
    payload = {
        "result": "email a@example.com",
        "query": "call 0912 345 678",
        "metadata": {"keep": "a@example.com"},
    }
    redacted = redact_payload(payload)
    assert "a@example.com" not in redacted["result"]
    assert "0912 345 678" not in redacted["query"]
    assert redacted["metadata"]["keep"] == "a@example.com"
