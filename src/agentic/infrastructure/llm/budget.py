"""Enforces litellm_config.yaml max_budget & budget_duration (fixes v1 dead comments)."""

from __future__ import annotations

import logging
import re
import time
from dataclasses import dataclass

from redis.asyncio import Redis

from src.agentic.domain.errors import BudgetExceededError
from src.agentic.infrastructure.observability.metrics import BUDGET_REJECTIONS_TOTAL

logger = logging.getLogger(__name__)

_DURATION_RE = re.compile(r"^(\d+)([smhd])$")
_UNIT_SECONDS = {"s": 1, "m": 60, "h": 3600, "d": 86400}


def parse_duration_seconds(raw: str | None, default_seconds: int = 30 * 86400) -> int:
    if not raw:
        return default_seconds
    match = _DURATION_RE.match(raw.strip().lower())
    if not match:
        return default_seconds
    return max(60, int(match.group(1)) * _UNIT_SECONDS[match.group(2)])


@dataclass(frozen=True)
class BudgetPolicy:
    global_max_usd: float | None = None
    global_window_seconds: int = 30 * 86400
    enforce_on_fallbacks: bool = True
    per_model_max_usd: dict[str, tuple[float, int]] | None = None


class BudgetGuard:
    """Atomic Redis (or in-memory dev) spend tracker enforcing FinOps caps."""

    def __init__(self, policy: BudgetPolicy, *, redis: Redis | None = None, enabled: bool = True) -> None:
        self._policy = policy
        self._redis = redis
        self._enabled = enabled
        self._local_spend: dict[str, float] = {}

    def _window_key(self, scope: str, window_seconds: int) -> str:
        bucket = int(time.time()) // max(60, window_seconds)
        return f"agentic:budget:{scope}:{bucket}"

    async def _read_spend(self, key: str) -> float:
        if self._redis is not None:
            raw = await self._redis.get(key)
            return float(raw) if raw is not None else 0.0
        return self._local_spend.get(key, 0.0)

    async def check(self, alias: str, *, is_fallback: bool = False) -> None:
        if not self._enabled:
            return
        if is_fallback and not self._policy.enforce_on_fallbacks:
            return
        if self._policy.global_max_usd is not None:
            gkey = self._window_key("global", self._policy.global_window_seconds)
            if await self._read_spend(gkey) >= self._policy.global_max_usd:
                BUDGET_REJECTIONS_TOTAL.labels(scope="global").inc()
                raise BudgetExceededError(
                    f"Global LLM budget cap (${self._policy.global_max_usd:.2f}) reached."
                )
        per_model = self._policy.per_model_max_usd or {}
        if alias in per_model:
            cap, win = per_model[alias]
            mkey = self._window_key(f"model:{alias}", win)
            if await self._read_spend(mkey) >= cap:
                BUDGET_REJECTIONS_TOTAL.labels(scope=alias).inc()
                raise BudgetExceededError(f"Model budget cap for '{alias}' (${cap:.2f}) reached.")

    async def record_spend(self, alias: str, cost_usd: float) -> None:
        if not self._enabled or cost_usd <= 0.0:
            return
        gkey = self._window_key("global", self._policy.global_window_seconds)
        per_model = self._policy.per_model_max_usd or {}
        targets: list[tuple[str, int]] = [(gkey, self._policy.global_window_seconds + 300)]
        if alias in per_model:
            _, win = per_model[alias]
            targets.append((self._window_key(f"model:{alias}", win), win + 300))
        for key, ttl in targets:
            if self._redis is not None:
                await self._redis.incrbyfloat(key, cost_usd)
                await self._redis.expire(key, ttl)
            else:
                self._local_spend[key] = self._local_spend.get(key, 0.0) + cost_usd
