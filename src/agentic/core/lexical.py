"""Language-aware lexical tokenization shared by BM25, KG, and rerankers.

A plain ``len(term) > 2`` filter is correct for English function words but
wrong for Vietnamese, where common content words are two characters
(``xử``, ``lý``, ``tỷ``). Filtering them turned ``"xử lý tỷ lệ lỗi"`` into
just ``["lỗi"]`` and silently degraded lexical retrieval and reranking.
"""

from __future__ import annotations

import re

_TERM_RE = re.compile(r"\w+", re.UNICODE)


def lexical_terms(text: str) -> list[str]:
    """Return normalized search terms, keeping short non-ASCII words.

    ASCII terms shorter than three characters are still treated as noise
    (``a``, ``of``, ``is``). A short term containing a non-ASCII letter is kept
    because it is a legitimate Vietnamese/Unicode content word.
    """
    return [
        term
        for term in _TERM_RE.findall(text.casefold())
        if len(term) > 2 or not term.isascii()
    ]


__all__ = ["lexical_terms"]
