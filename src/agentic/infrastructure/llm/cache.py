"""Prompt Cache (exact), Semantic Cache (per-domain threshold), and KV Prefix Headers."""

from __future__ import annotations

import hashlib
import json
import math
import time
from collections import OrderedDict
from collections.abc import Sequence

from redis.asyncio import Redis

from src.agentic.infrastructure.observability.metrics import (
    CACHE_OPERATIONS_TOTAL,
    PROMPT_CACHE_HITS_TOTAL,
    PROMPT_CACHE_MISSES_TOTAL,
    PROMPT_CACHE_TIER_HITS_TOTAL,
)


def cosine_similarity(a: Sequence[float], b: Sequence[float]) -> float:
    if not a or len(a) != len(b):
        return 0.0
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return dot / (na * nb)


def build_kv_prefix_headers(*, tenant_id: str | None, agent_name: str, enabled: bool) -> dict[str, str]:
    """Emit deterministic KV-cache routing headers for vLLM/SGLang prefix reuse."""
    if not enabled:
        return {}
    scope = f"{tenant_id or 'global'}:{agent_name}"
    digest = hashlib.sha256(scope.encode("utf-8")).hexdigest()[:24]
    return {"X-Prefix-Cache-Key": digest}


class MultiTierPromptCache:
    """Tenant- and owner-scoped L1 LRU + L2 Redis exact-match completion cache."""

    def __init__(
        self,
        *,
        redis: Redis | None = None,
        max_entries: int = 2048,
        ttl_seconds: int = 3600,
        enabled: bool = True,
    ) -> None:
        self._redis = redis
        self._max_entries = max(16, max_entries)
        self._ttl = max(10, ttl_seconds)
        self._enabled = enabled
        self._l1: OrderedDict[str, tuple[float, str]] = OrderedDict()

    @staticmethod
    def make_key(
        *,
        alias: str,
        messages: Sequence[dict[str, object]],
        temperature: float,
        tenant_id: str | None,
        owner_id: str | None,
    ) -> str:
        raw = json.dumps(
            {
                "alias": alias,
                "messages": list(messages),
                "temp": round(float(temperature), 3),
                "tenant": tenant_id or "",
                "owner": owner_id or "",
            },
            sort_keys=True,
            ensure_ascii=False,
        )
        return "pc:" + hashlib.sha256(raw.encode("utf-8")).hexdigest()

    async def get(self, key: str, *, temperature: float) -> str | None:
        if not self._enabled or temperature > 0.7:
            return None
        now = time.monotonic()
        cached = self._l1.get(key)
        if cached is not None:
            exp, value = cached
            if exp > now:
                self._l1.move_to_end(key)
                CACHE_OPERATIONS_TOTAL.labels(cache="prompt", tier="l1", outcome="hit").inc()
                PROMPT_CACHE_HITS_TOTAL.inc()
                PROMPT_CACHE_TIER_HITS_TOTAL.labels(tier="l1").inc()
                return value
            self._l1.pop(key, None)
        if self._redis is not None:
            raw = await self._redis.get(key)
            if raw is not None:
                text = raw.decode("utf-8") if isinstance(raw, bytes) else str(raw)
                self._store_l1(key, text)
                CACHE_OPERATIONS_TOTAL.labels(cache="prompt", tier="l2", outcome="hit").inc()
                PROMPT_CACHE_HITS_TOTAL.inc()
                PROMPT_CACHE_TIER_HITS_TOTAL.labels(tier="l2").inc()
                return text
        CACHE_OPERATIONS_TOTAL.labels(cache="prompt", tier="all", outcome="miss").inc()
        PROMPT_CACHE_MISSES_TOTAL.inc()
        return None

    async def set(self, key: str, value: str, *, temperature: float) -> None:
        if not self._enabled or temperature > 0.7 or not value:
            return
        self._store_l1(key, value)
        if self._redis is not None:
            await self._redis.set(key, value, ex=self._ttl)

    def _store_l1(self, key: str, value: str) -> None:
        self._l1[key] = (time.monotonic() + self._ttl, value)
        self._l1.move_to_end(key)
        while len(self._l1) > self._max_entries:
            self._l1.popitem(last=False)


class SemanticCache:
    """Tenant-, owner-, model-, and context-isolated semantic response cache."""

    def __init__(
        self,
        *,
        domain_thresholds: dict[str, float],
        max_entries_per_tenant: int = 256,
        ttl_seconds: int = 3600,
        enabled: bool = True,
    ) -> None:
        self._thresholds = {k.lower(): float(v) for k, v in domain_thresholds.items()}
        self._max_entries = max(16, max_entries_per_tenant)
        self._ttl = max(10, ttl_seconds)
        self._enabled = enabled
        self._entries: dict[str, list[tuple[float, str, list[float], str]]] = {}

    @staticmethod
    def scope_key(
        *,
        tenant_id: str,
        owner_id: str = "",
        alias: str = "",
        context_hash: str = "",
    ) -> str:
        raw = json.dumps(
            {"tenant": tenant_id, "owner": owner_id, "alias": alias, "ctx": context_hash},
            sort_keys=True,
            separators=(",", ":"),
        )
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    def threshold_for(self, domain: str) -> float:
        return self._thresholds.get(domain.lower(), self._thresholds.get("general", 0.93))

    def lookup(
        self,
        *,
        tenant_id: str,
        domain: str,
        query_embedding: Sequence[float],
        owner_id: str = "",
        alias: str = "",
        context_hash: str = "",
    ) -> str | None:
        if not self._enabled or not query_embedding:
            return None
        now = time.monotonic()
        threshold = self.threshold_for(domain)
        key = self.scope_key(
            tenant_id=tenant_id, owner_id=owner_id, alias=alias, context_hash=context_hash
        )
        bucket = [item for item in self._entries.get(key, ()) if item[0] > now]
        if bucket:
            self._entries[key] = bucket
        else:
            self._entries.pop(key, None)
        best_score = -1.0
        best_val: str | None = None
        for _exp, item_domain, vec, answer in bucket:
            if item_domain != domain.lower():
                continue
            sim = cosine_similarity(query_embedding, vec)
            if sim >= threshold and sim > best_score:
                best_score = sim
                best_val = answer
        outcome = "hit" if best_val is not None else "miss"
        CACHE_OPERATIONS_TOTAL.labels(cache="semantic", tier="l1", outcome=outcome).inc()
        return best_val

    def store(
        self,
        *,
        tenant_id: str,
        domain: str,
        query_embedding: Sequence[float],
        answer: str,
        owner_id: str = "",
        alias: str = "",
        context_hash: str = "",
    ) -> None:
        if not self._enabled or not query_embedding or not answer:
            return
        key = self.scope_key(
            tenant_id=tenant_id, owner_id=owner_id, alias=alias, context_hash=context_hash
        )
        bucket = self._entries.setdefault(key, [])
        bucket.append((time.monotonic() + self._ttl, domain.lower(), list(query_embedding), answer))
        if len(bucket) > self._max_entries:
            del bucket[: len(bucket) - self._max_entries]
