"""Canonical RAG citation parsing, validation, and preservation helpers."""

from __future__ import annotations

import json
import re

CITATION_MARKER_START = "[CITATIONS]"
CITATION_MARKER_END = "[/CITATIONS]"
NO_CONTEXT_MARKER = "No relevant enterprise documentation found"

_LEXICAL_TERM_RE = re.compile(r"\w+", re.UNICODE)


def lexical_terms(text: str) -> list[str]:
    """Tokenize text preserving short non-ASCII words (e.g., Vietnamese content words)."""
    return [
        term
        for term in _LEXICAL_TERM_RE.findall(text.casefold())
        if len(term) > 2 or not term.isascii()
    ]


def extract_citations(text: str) -> list[dict[str, object]]:
    """Parse and return structurally valid citations from a text block."""
    if not text or CITATION_MARKER_START not in text or CITATION_MARKER_END not in text:
        return []
    try:
        raw_block = text.split(CITATION_MARKER_START, 1)[1].split(CITATION_MARKER_END, 1)[0]
        parsed = json.loads(raw_block.strip())
        if not isinstance(parsed, dict):
            return []
        entries = parsed.get("citations")
        if not isinstance(entries, list) or not entries:
            return []
        valid: list[dict[str, object]] = []
        for entry in entries:
            if not isinstance(entry, dict):
                continue
            doc_id = str(entry.get("doc_id", "")).strip()
            source = str(entry.get("file_name") or entry.get("source") or "").strip()
            if doc_id and source:
                valid.append(dict(entry))
        return valid
    except (ValueError, TypeError, IndexError):
        return []


def validate_citations(text: str) -> bool:
    """Return True when text contains at least one structurally valid citation."""
    return bool(extract_citations(text))


def format_citations_block(citations: list[dict[str, object]]) -> str:
    """Render a deterministic citation footer block."""
    payload = json.dumps({"citations": citations}, ensure_ascii=False)
    return f"{CITATION_MARKER_START}\n{payload}\n{CITATION_MARKER_END}"


def preserve_citations(output: str, tool_outputs: list[str]) -> str:
    """Append deduplicated citations from tool outputs if the final text omitted them."""
    if validate_citations(output):
        return output
    deduped: list[dict[str, object]] = []
    seen: set[tuple[str, str]] = set()
    for tool_text in tool_outputs:
        for item in extract_citations(tool_text):
            key = (
                str(item.get("doc_id", "")),
                str(item.get("file_name") or item.get("source") or ""),
            )
            if key not in seen:
                seen.add(key)
                deduped.append(item)
    if not deduped:
        return output
    body = output.rstrip()
    footer = format_citations_block(deduped)
    return f"{body}\n\n{footer}" if body else footer
