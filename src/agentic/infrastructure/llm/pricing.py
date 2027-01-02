"""FinOps cost resolution: provider -> operator tariff -> indicative estimate."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import yaml

logger = logging.getLogger(__name__)

_ESTIMATED_PER_1K_USD: dict[str, tuple[float, float]] = {
    "reasoning-llm": (0.012, 0.024),
    "fast-llm": (0.002, 0.004),
    "guardrail-llm": (0.002, 0.004),
    "coding-llm": (0.006, 0.012),
    "llama-chat-backup": (0.002, 0.004),
    "other": (0.005, 0.010),
}


def bounded_alias(alias: str) -> str:
    return alias if alias in _ESTIMATED_PER_1K_USD else "other"


class PricingResolver:
    """Resolves (cost_usd, cost_source) without global mutable tariff caches."""

    def __init__(self, tariff_path: Path | None = None) -> None:
        self._tariff: dict[str, tuple[float, float]] = {}
        if tariff_path is not None and tariff_path.exists():
            self._tariff = self._load(tariff_path)

    @staticmethod
    def _load(path: Path) -> dict[str, tuple[float, float]]:
        try:
            text = path.read_text(encoding="utf-8")
            raw = json.loads(text) if path.suffix.lower() == ".json" else yaml.safe_load(text)
        except (OSError, ValueError, yaml.YAMLError) as exc:
            logger.warning("Failed to load billing tariff %s: %s", path, exc)
            return {}
        table: dict[str, tuple[float, float]] = {}
        if isinstance(raw, dict):
            for alias, val in raw.items():
                if isinstance(val, (list, tuple)) and len(val) == 2:
                    table[str(alias).strip()] = (float(val[0]), float(val[1]))
                elif isinstance(val, dict):
                    p = val.get("prompt", val.get("prompt_per_1k"))
                    c = val.get("completion", val.get("completion_per_1k"))
                    if p is not None and c is not None:
                        table[str(alias).strip()] = (float(p), float(c))
        return table

    def resolve(
        self,
        *,
        alias: str,
        prompt_tokens: int,
        completion_tokens: int,
        provider_cost_usd: float | None = None,
    ) -> tuple[float, str]:
        if provider_cost_usd is not None and provider_cost_usd >= 0.0:
            return float(provider_cost_usd), "provider"
        if alias in self._tariff:
            p_price, c_price = self._tariff[alias]
            return prompt_tokens / 1000.0 * p_price + completion_tokens / 1000.0 * c_price, "tariff"
        p_price, c_price = _ESTIMATED_PER_1K_USD[bounded_alias(alias)]
        return prompt_tokens / 1000.0 * p_price + completion_tokens / 1000.0 * c_price, "estimate"


def extract_provider_cost(response: Any) -> float | None:
    """Extract authoritative LiteLLM response_cost when present."""
    if response is None:
        return None
    hidden = getattr(response, "_hidden_params", None)
    if isinstance(hidden, dict) and hidden.get("response_cost") is not None:
        try:
            cost = float(hidden["response_cost"])
            return cost if cost >= 0.0 else None
        except (TypeError, ValueError):
            return None
    return None
