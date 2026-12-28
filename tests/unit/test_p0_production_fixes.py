"""Regression tests for the five P0 production-readiness fixes."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

import pytest
from llama_index.core import Document
from llama_index.core.node_parser import HierarchicalNodeParser, get_leaf_nodes
from llama_index.core.schema import NodeRelationship, NodeWithScore, TextNode
from llama_index.core.storage.docstore import SimpleDocumentStore

from src.agentic.cache.rag_cache import RAGCache
from src.agentic.core.execution_context import (
    ToolExecutionContext,
    reset_tool_execution_context,
    set_tool_execution_context,
)
from src.agentic.core.redaction import (
    _looks_like_jwt,
    _looks_like_secret_token,
    _shannon_entropy,
    mask_pii,
    pii_match_end,
    redact_pii,
)
from src.agentic.rag.ingestion import (
    _assign_deterministic_node_ids,
    ingest_documents,
    ingest_single_document,
)
from src.agentic.rag.tools import format_citations, search_policy
from src.agentic.safety.guardrails import GuardrailManager


def test_p0_short_document_parent_and_leaf_have_distinct_node_ids() -> None:
    doc = Document(text="short document", metadata={"file_name": "short.md"})
    parser = HierarchicalNodeParser.from_defaults(
        chunk_sizes=[1024, 256], chunk_overlap=32
    )
    nodes = parser.get_nodes_from_documents([doc])
    assert len(nodes) >= 2

    _assign_deterministic_node_ids(nodes, "acme")
    assigned_ids = [node.id_ for node in nodes]
    assert len(set(assigned_ids)) == len(assigned_ids)

    for leaf in get_leaf_nodes(nodes):
        parent_rel = leaf.relationships.get(NodeRelationship.PARENT)
        parent_id = getattr(parent_rel, "node_id", None)
        assert parent_id is not None
        assert parent_id != leaf.id_
        assert parent_id in assigned_ids


def test_p0_search_policy_semantic_entry_tracks_provenance_and_invalidates() -> None:
    node = NodeWithScore(
        node=TextNode(
            text="Shared security handbook content",
            metadata={
                "doc_id": "doc-handbook-1",
                "file_name": "handbook.md",
                "file_path": "/docs/handbook.md",
                "tenant_id": "acme",
                "acl": ["acme", "engineering", "role:user"],
            },
        ),
        score=0.95,
    )
    cache = RAGCache(max_entries=20, default_ttl=300, enable_redis=False)
    fake_retriever = MagicMock()
    fake_retriever.retrieve.return_value = [node]
    fake_reranker = MagicMock(mode="heuristic")
    fake_reranker.rerank.side_effect = lambda _q, nodes: nodes

    token = set_tool_execution_context(
        ToolExecutionContext(
            agent_name="rag",
            step_id="s1",
            tenant_id="acme",
            user_roles=("user",),
            department="engineering",
        )
    )
    try:
        with (
            patch("src.agentic.rag.tools.get_rag_cache", return_value=cache),
            patch(
                "src.agentic.rag.tools.get_hybrid_retriever",
                return_value=fake_retriever,
            ),
            patch(
                "src.agentic.rag.tools.CrossEncoderReranker",
                return_value=fake_reranker,
            ),
        ):
            result = search_policy("handbook summary")
    finally:
        reset_tool_execution_context(token)

    assert "Shared security handbook content" in result
    assert len(cache._semantic_entries) == 1
    metadata = cache._semantic_entries[0]["metadata"]

    def _as_values(value: Any) -> list[str]:
        return [str(item) for item in value] if isinstance(value, list) else [str(value)]

    assert "doc-handbook-1" in _as_values(metadata["doc_id"])
    assert "/docs/handbook.md" in _as_values(metadata["source"])
    assert "/docs/handbook.md" in _as_values(metadata["file_path"])

    removed = cache.invalidate_by_source("/docs/handbook.md", tenant_id="acme")
    assert removed >= 1
    assert cache._semantic_entries == []


def test_p0_set_semantic_records_citation_provenance() -> None:
    cache = RAGCache(max_entries=10, default_ttl=300, enable_redis=False)
    citations = format_citations(
        [{"doc_id": "doc-policy-1", "source": "/docs/policy.md", "file_name": "policy.md"}]
    )
    cache.set_semantic(
        "refund policy question",
        f"Refund within 30 days.\n\n{citations}",
        domain="general",
        top_k=3,
        query_vector=[1.0, 0.0],
        metadata={"tenant_id": "acme"},
    )

    entry = cache._semantic_entries[0]
    metadata = entry["metadata"]
    assert metadata["doc_id"] == "doc-policy-1"
    assert "/docs/policy.md" in (
        metadata["source"] if isinstance(metadata["source"], list) else [metadata["source"]]
    )
    assert "/docs/policy.md" in (
        metadata["file_path"]
        if isinstance(metadata["file_path"], list)
        else [metadata["file_path"]]
    )
    assert entry["global_generation"] == 0
    assert entry["tenant_generation"] == 0

    assert cache.invalidate_by_source("/docs/policy.md", tenant_id="acme") >= 1
    assert cache._semantic_entries == []


def test_p0_semantic_lookup_is_fenced_by_tenant_generation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cache = RAGCache(max_entries=10, default_ttl=300, enable_redis=False)
    cache.set_semantic(
        "original policy question",
        "old policy answer",
        domain="general",
        top_k=3,
        query_vector=[1.0, 0.0],
        metadata={"tenant_id": "acme", "source": "/docs/policy.md", "doc_id": "d1"},
    )
    assert (
        cache.get_semantic(
            "paraphrased policy question",
            domain="general",
            top_k=3,
            query_vector=[1.0, 0.0],
        )
        == "old policy answer"
    )

    monkeypatch.setattr(
        cache._invalidation,
        "generation_state",
        lambda tenant_id=None: (0, 1 if tenant_id == "acme" else 0),
    )
    assert (
        cache.get_semantic(
            "paraphrased policy question",
            domain="general",
            top_k=3,
            query_vector=[1.0, 0.0],
        )
        is None
    )
    assert cache._semantic_entries == []


def test_p0_redaction_preserves_ordinary_token_and_bearer_prose() -> None:
    questions = [
        "How does token validation work?",
        "We use bearer authentication for service calls.",
        "Explain token management and bearer authorization.",
    ]
    for text in questions:
        assert mask_pii(text) == text
        assert redact_pii(text) == text
        assert GuardrailManager().mask_pii(text) == text

    jwt = (
        "eyJhbGciOiJIUzI1NiJ9."
        "eyJzdWIiOiIxMjM0NTY3ODkwIn0."
        "A9f3K2m8Q1x7Z4v6B0n5C3d8E2g9H1j4"
    )
    high_entropy = "A9f3K2m8Q1x7Z4v6B0n5C3d8E2g9H1j4"
    assert jwt not in mask_pii(f"Token: {jwt}")
    assert high_entropy not in mask_pii(f"Authorization: Bearer {high_entropy}")
    assert "sk-abc12345678901234567890" not in mask_pii(
        "Bearer sk-abc12345678901234567890"
    )


def test_p0_redaction_credential_detection_edges() -> None:
    assert _shannon_entropy("") == 0.0
    assert _looks_like_secret_token("") is False
    assert _looks_like_jwt("short.token.here") is False
    assert _looks_like_jwt("abcdefgh.abcdefgh.abcdefgh") is False
    assert _looks_like_secret_token("a1b2c3d4e5f6a7b8") is True
    assert _looks_like_secret_token("abcdefghijklmnopqrst") is False

    # Dotted package-like text is not a JWT; a real standalone JWT is masked.
    assert mask_pii("abcdefgh.abcdefgh.abcdefgh") == "abcdefgh.abcdefgh.abcdefgh"
    jwt = (
        "eyJhbGciOiJIUzI1NiJ9."
        "eyJzdWIiOiIxMjM0NTY3ODkwIn0."
        "A9f3K2m8Q1x7Z4v6B0n5C3d8E2g9H1j4"
    )
    assert mask_pii(jwt) == "[REDACTED_SECRET]"

    high_entropy = "A9f3K2m8Q1x7Z4v6B0n5C3d8E2g9H1j4"
    assert pii_match_end(f"Authorization: Bearer {high_entropy}", 20) is not None
    assert pii_match_end(f"prefix {jwt}", 10) is not None

    card_text = "card 4111 1111 1111 1111"
    assert pii_match_end(card_text, 10) == len(card_text)
    assert pii_match_end(card_text, 0) is None


def test_p0_tool_input_allows_code_content_with_relative_imports() -> None:
    guardrails = GuardrailManager()
    write_args = {
        "file_path": "src/ui/App.tsx",
        "content": 'import api from "../utils/api";\nexport default api;\n',
    }
    assert guardrails.validate_tool_input("repo_write_file", write_args) == write_args

    code_args = {
        "code": 'from pathlib import Path\nprint(Path("../config/app.yaml").read_text())\n'
    }
    assert guardrails.validate_tool_input("code_exec_python", code_args) == code_args

    with pytest.raises(Exception) as exc_info:
        guardrails.validate_tool_input("repo_read_file", {"file_path": "../../etc/passwd"})
    assert "path_traversal_defense" in str(getattr(exc_info.value, "rule", ""))

    benign = "show me the file system rules for Linux"
    assert guardrails.sanitize_input(benign) == benign


def test_p0_full_reingest_reuses_cdc_document_acl(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    index_dir = tmp_path / "index"
    source = raw_dir / "policy.md"
    source.write_text("Restricted policy content. " * 80, encoding="utf-8")

    qdrant_store = MagicMock()
    with (
        patch(
            "src.agentic.rag.retriever.get_qdrant_vector_store",
            return_value=qdrant_store,
        ),
        patch("src.agentic.rag.kg.get_knowledge_graph_store") as mock_kg,
    ):
        mock_kg.return_value.index_text.return_value = 0
        assert ingest_single_document(
            source,
            index_dir,
            tenant_id="acme",
            acl=["alice"],
            department="finance",
            allowed_roles=["analyst"],
            owner_id="alice",
        ) > 0

        manifest_path = index_dir / "ingestion_manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        stored = manifest["document_security"][str(source)]
        assert stored["acl"] == ["alice"]
        assert stored["department"] == "finance"
        assert stored["allowed_roles"] == ["analyst"]
        assert stored["owner_id"] == "alice"

        # Full re-ingest with default tenant-wide arguments must not widen ACLs.
        assert ingest_documents(
            raw_data_dir=raw_dir,
            index_persist_dir=index_dir,
            tenant_id="acme",
        ) > 0
        updated = json.loads(manifest_path.read_text(encoding="utf-8"))
        preserved = updated["document_security"][str(source)]
        assert preserved["acl"] == ["alice"]
        assert preserved["department"] == "finance"
        assert preserved["allowed_roles"] == ["analyst"]
        assert preserved["owner_id"] == "alice"

    docstore = SimpleDocumentStore.from_persist_dir(str(index_dir))
    source_nodes = [
        node
        for node in docstore.docs.values()
        if str(node.metadata.get("file_path")) == str(source)
    ]
    assert source_nodes
    for node in source_nodes:
        assert node.metadata["tenant_id"] == "acme"
        assert node.metadata["acl"] == ["alice"]
        assert node.metadata["department"] == "finance"
        assert node.metadata["allowed_roles"] == ["analyst"]
        assert node.metadata["owner_id"] == "alice"
