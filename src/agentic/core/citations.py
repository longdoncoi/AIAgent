"""Shared RAG citation marker constants and structural validation helpers."""

from __future__ import annotations

import json

CITATION_MARKER_START = "[CITATIONS]"
CITATION_MARKER_END = "[/CITATIONS]"
NO_CONTEXT_MARKER = "No relevant enterprise documentation found"


def extract_citations(text: str) -> list[dict[str, object]]:
    """Parse and return only structurally valid citations from tool output."""
    if not text or CITATION_MARKER_START not in text or CITATION_MARKER_END not in text:
        return []
    try:
        block = text.split(CITATION_MARKER_START, 1)[1].split(CITATION_MARKER_END, 1)[0]
        parsed = json.loads(block.strip())
        if not isinstance(parsed, dict):
            return []
        citations = parsed.get("citations")
        if not isinstance(citations, list) or not citations:
            return []
        valid: list[dict[str, object]] = []
        for citation in citations:
            if (
                isinstance(citation, dict)
                and str(citation.get("doc_id", "")).strip()
                and (
                    str(citation.get("file_name", "")).strip()
                    or str(citation.get("source", "")).strip()
                )
            ):
                valid.append(dict(citation))
        return valid
    except (ValueError, TypeError, IndexError):
        return []


def validate_citations(text: str) -> bool:
    """Return True when ``text`` contains at least one well-formed citation."""
    return bool(extract_citations(text))
