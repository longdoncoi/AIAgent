"""Billing-grade cost resolution for gateway completions.

The hardcoded gateway price map is indicative only and feeds dashboard
counters plus ledger rows tagged ``cost_source="estimate"``. Billing-grade cost
comes from LiteLLM's reported ``response_cost`` (``provider``) or from an
operator tariff table at ``settings.llm_billing_price_table_path`` (``tariff``).
"""

from __future__ import annotations

import json
import logging
import threading
from collections.abc import Mapping
from typing import Any

import yaml
from langchain_core.outputs import LLMResult

from src.agentic.core.config import Settings

logger = logging.getLogger(__name__)

# Indicative, self-hosted-equivalent USD price per 1K tokens: (prompt, completion).
# Hardcoded on purpose so operational cost is always observable; these are NOT
# billing-grade tariffs.
_ESTIMATED_PRICE_PER_1K_USD: dict[str, tuple[float, float]] = {
    "reasoning-llm": (0.012, 0.024),  # ~72B reasoning class
    "fast-llm": (0.002, 0.004),  # ~14B chat class
    "coding-llm": (0.006, 0.012),  # ~32B coder class
    "llama-chat-backup": (0.002, 0.004),  # CPU/llama.cpp backup
    "other": (0.005, 0.010),  # bounded default for unknown custom aliases
}

_BILLING_GRADE_SOURCES = frozenset({"provider", "tariff"})

_TARIFF_CACHE_LOCK = threading.Lock()
_TARIFF_CACHE: tuple[tuple[str, int, int], dict[str, tuple[float, float]]] | None = None


def _bounded_alias(alias: str) -> str:
    """Keep metric label cardinality bounded: map unknown aliases to 'other'."""
    return alias if alias in _ESTIMATED_PRICE_PER_1K_USD else "other"


def _coerce_cost(value: Any) -> float | None:
    """Return a finite non-negative USD cost, or None when unusable."""
    if value is None or isinstance(value, bool):
        return None
    try:
        cost = float(value)
    except (TypeError, ValueError):
        return None
    if cost < 0.0 or cost != cost or cost in (float("inf"), float("-inf")):
        return None
    return cost


def _parse_tariff_entry(entry: Any) -> tuple[float, float] | None:
    prompt: Any
    completion: Any
    if isinstance(entry, (list, tuple)) and len(entry) == 2:
        prompt, completion = entry[0], entry[1]
    elif isinstance(entry, dict):
        prompt = entry.get("prompt", entry.get("prompt_per_1k"))
        completion = entry.get("completion", entry.get("completion_per_1k"))
    else:
        return None
    prompt_cost = _coerce_cost(prompt)
    completion_cost = _coerce_cost(completion)
    if prompt_cost is None or completion_cost is None:
        return None
    return (prompt_cost, completion_cost)


def _load_billing_tariff(settings: Settings) -> dict[str, tuple[float, float]]:
    """Load the operator tariff table (alias -> USD per 1K prompt/completion tokens)."""
    global _TARIFF_CACHE
    path = settings.llm_billing_price_table_path
    if path is None:
        return {}
    try:
        st = path.stat()
    except OSError as exc:
        logger.warning("Billing tariff table at %s could not be read: %s", path, exc)
        return {}
    cache_key = (str(path), int(st.st_mtime_ns), int(st.st_size))
    with _TARIFF_CACHE_LOCK:
        if _TARIFF_CACHE is not None and _TARIFF_CACHE[0] == cache_key:
            return dict(_TARIFF_CACHE[1])
    try:
        with open(path, encoding="utf-8") as handle:
            raw = json.load(handle) if path.suffix.lower() == ".json" else yaml.safe_load(handle)
    except (OSError, ValueError, yaml.YAMLError) as exc:
        logger.warning("Billing tariff table at %s is not readable: %s", path, exc)
        return {}
    tariff: dict[str, tuple[float, float]] = {}
    if isinstance(raw, dict):
        for alias, entry in raw.items():
            if not isinstance(alias, str) or not alias.strip():
                continue
            pair = _parse_tariff_entry(entry)
            if pair is not None:
                tariff[alias.strip()] = pair
    with _TARIFF_CACHE_LOCK:
        _TARIFF_CACHE = (cache_key, tariff)
    return dict(tariff)


def _resolve_cost(
    *,
    alias: str,
    prompt_tokens: int,
    completion_tokens: int,
    provider_cost_usd: float | None,
    settings: Settings,
) -> tuple[float, str]:
    """Return ``(cost_usd, cost_source)``; only provider/tariff are billing-grade."""
    provider_cost = _coerce_cost(provider_cost_usd)
    if provider_cost is not None:
        return provider_cost, "provider"
    tariff = _load_billing_tariff(settings)
    if alias in tariff:
        prompt_price, completion_price = tariff[alias]
        return (
            prompt_tokens / 1000.0 * prompt_price
            + completion_tokens / 1000.0 * completion_price,
            "tariff",
        )
    prompt_price, completion_price = _ESTIMATED_PRICE_PER_1K_USD[_bounded_alias(alias)]
    return (
        prompt_tokens / 1000.0 * prompt_price
        + completion_tokens / 1000.0 * completion_price,
        "estimate",
    )


def _extract_provider_cost(response: LLMResult) -> float | None:
    """Return LiteLLM-reported cost when included in the completion payload.

    LiteLLM writes the same ``response_cost`` value to its spend logs; when the
    proxy surfaces it (``llm_output``, ``generation_info`` or message
    ``response_metadata``) it becomes the authoritative billing cost.
    """
    containers: list[Any] = []
    if isinstance(response.llm_output, dict):
        containers.append(response.llm_output)
    for gen_list in response.generations or []:
        for gen in gen_list:
            generation_info = getattr(gen, "generation_info", None)
            if isinstance(generation_info, dict):
                containers.append(generation_info)
            message = getattr(gen, "message", None)
            metadata = getattr(message, "response_metadata", None) if message is not None else None
            if isinstance(metadata, dict):
                containers.append(metadata)
    for container in containers:
        for key in ("response_cost", "total_cost"):
            if key in container:
                cost = _coerce_cost(container.get(key))
                if cost is not None:
                    return cost
    return None


def _freeze_cache_key(value: object) -> object:
    """Convert nested request/header data into a stable, hashable cache-key value."""
    if isinstance(value, Mapping):
        return tuple(
            sorted((str(key), _freeze_cache_key(item)) for key, item in value.items())
        )
    if isinstance(value, (list, tuple)):
        return tuple(_freeze_cache_key(item) for item in value)
    if isinstance(value, (set, frozenset)):
        return tuple(sorted((_freeze_cache_key(item) for item in value), key=repr))
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return (type(value).__name__, repr(value))


def _extra_body_cache_identity(extra_body: dict[str, object]) -> dict[str, object]:
    """Exclude live per-request protected metadata from the client cache key."""
    body = dict(extra_body)
    metadata = body.get("metadata")
    if not isinstance(metadata, dict):
        return body
    meta = dict(metadata)
    spend = meta.get("spend_logs_metadata")
    if isinstance(spend, dict):
        meta["spend_logs_metadata"] = {
            key: item
            for key, item in spend.items()
            if key not in {"client_id", "department", "environment", "agent"}
        }
    body["metadata"] = meta
    return body
