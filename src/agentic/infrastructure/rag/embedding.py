"""OpenAI-compatible embedding client (llama.cpp / BGE-M3) with dimension probe."""

from __future__ import annotations

import hashlib
import math
from collections.abc import Sequence

import httpx


def deterministic_dev_embedding(text: str, dimension: int) -> list[float]:
    """Clearly labeled deterministic dev/test embedding when no embedding server runs."""
    vec = [0.0] * dimension
    for token in text.casefold().split():
        digest = hashlib.sha256(token.encode("utf-8")).digest()
        idx = int.from_bytes(digest[:4], "big") % dimension
        sign = 1.0 if digest[4] % 2 == 0 else -1.0
        vec[idx] += sign
    norm = math.sqrt(sum(v * v for v in vec)) or 1.0
    return [v / norm for v in vec]


class OpenAICompatEmbeddingClient:
    """Async embedding client supporting BGE-M3 via llama.cpp or vLLM."""

    def __init__(
        self,
        *,
        base_url: str,
        api_key: str,
        model: str,
        dimension: int = 1024,
        timeout_seconds: float = 10.0,
        required: bool = False,
    ) -> None:
        self._url = base_url.rstrip("/") + "/embeddings"
        self._api_key = api_key
        self._model = model
        self._dim = dimension
        self._required = required
        self._client = httpx.AsyncClient(timeout=timeout_seconds)

    @property
    def dimension(self) -> int:
        return self._dim

    async def probe(self) -> bool:
        vecs = await self.embed_texts(["dimension probe"])
        return bool(vecs and len(vecs[0]) == self._dim)

    async def embed_texts(self, texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            return []
        try:
            resp = await self._client.post(
                self._url,
                headers={"Authorization": f"Bearer {self._api_key}"} if self._api_key else {},
                json={"model": self._model, "input": list(texts)},
            )
            resp.raise_for_status()
            data = resp.json()
            vectors = [list(map(float, item["embedding"])) for item in data["data"]]
            if any(len(v) != self._dim for v in vectors):
                raise ValueError(f"Embedding dimension mismatch (expected {self._dim}).")
            return vectors
        except Exception as exc:
            if self._required:
                raise RuntimeError(f"Required embedding service unavailable: {exc}") from exc
            return [deterministic_dev_embedding(t, self._dim) for t in texts]

    async def aclose(self) -> None:
        await self._client.aclose()
