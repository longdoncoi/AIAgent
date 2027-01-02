"""In-process LiteLLM SDK Router wrapper (pinned safe version, TLS/ACL Redis, BudgetPolicy)."""

from __future__ import annotations

import logging
import os
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

import yaml

from src.agentic.domain.config import LLMConfig, RedisConfig
from src.agentic.infrastructure.llm.budget import BudgetPolicy, parse_duration_seconds
from src.agentic.infrastructure.redis.pools import parse_redis_url

logger = logging.getLogger(__name__)

# Supply-chain blocklist: known compromised LiteLLM PyPI releases.
BLOCKED_LITELLM_VERSIONS: frozenset[str] = frozenset({"1.82.7", "1.82.8", "1.107.0"})
_NON_PARAM_KEYS: frozenset[str] = frozenset({"max_budget", "budget_duration"})


def verify_litellm_supply_chain() -> str:
    """Refuse to run compromised LiteLLM releases and disable telemetry."""
    os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")
    try:
        installed = version("litellm")
    except PackageNotFoundError:
        return "not-installed"
    if installed in BLOCKED_LITELLM_VERSIONS:
        raise RuntimeError(f"Blocked compromised litellm version detected: {installed}")
    return installed


def load_router_spec(
    config_path: Path,
    *,
    strict: bool,
) -> tuple[list[dict[str, Any]], dict[str, Any], BudgetPolicy]:
    """Load litellm_config.yaml, expand comma-separated replica URLs, and parse budgets."""
    raw = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    general = raw.get("general_settings") or {}
    router_settings = dict(raw.get("router_settings") or {})

    per_model_caps: dict[str, tuple[float, int]] = {}
    deployments: list[dict[str, Any]] = []

    for entry in raw.get("model_list") or []:
        alias = str(entry["model_name"]).strip()
        params = dict(entry.get("litellm_params") or {})
        raw_base = _resolve_env(params.get("api_base"), strict=strict, fallback="http://localhost:8001/v1")
        raw_key = _resolve_env(params.get("api_key"), strict=strict, fallback="sk-dev-local")
        params["api_key"] = raw_key

        if "max_budget" in params:
            win = parse_duration_seconds(str(params.get("budget_duration", "30d")))
            per_model_caps[alias] = (float(params["max_budget"]), win)
        clean_params = {k: v for k, v in params.items() if k not in _NON_PARAM_KEYS}

        # Expand comma-separated replica URLs for least-busy load balancing.
        bases = [b.strip() for b in raw_base.split(",") if b.strip()]
        for base in bases:
            deployments.append(
                {
                    "model_name": alias,
                    "litellm_params": {**clean_params, "api_base": base},
                }
            )

    budget_policy = BudgetPolicy(
        global_max_usd=float(general["max_budget"]) if general.get("max_budget") is not None else None,
        global_window_seconds=parse_duration_seconds(str(general.get("budget_duration", "30d"))),
        enforce_on_fallbacks=bool(general.get("enforce_budget_on_fallbacks", True)),
        per_model_max_usd=per_model_caps,
    )
    return deployments, router_settings, budget_policy


def _resolve_env(value: object, *, strict: bool, fallback: str) -> str:
    text = str(value or "").strip()
    if text.startswith("os.environ/"):
        env_name = text.split("/", 1)[1].strip()
        resolved = os.environ.get(env_name, "").strip()
        if resolved:
            return resolved
        if strict:
            raise RuntimeError(f"Missing required LiteLLM backend environment variable: {env_name}")
        return fallback
    return text or fallback


def build_litellm_router(
    llm_cfg: LLMConfig,
    redis_cfg: RedisConfig,
    *,
    config_path: Path,
    strict: bool,
) -> tuple[Any, BudgetPolicy]:
    """Instantiate configured litellm.Router preserving Redis TLS/ACL/DB settings."""
    verify_litellm_supply_chain()
    import litellm

    litellm.telemetry = False
    litellm.drop_params = True

    deployments, router_settings, budget_policy = load_router_spec(config_path, strict=strict)
    kwargs: dict[str, Any] = {
        "model_list": deployments,
        "routing_strategy": router_settings.get("routing_strategy", "least-busy"),
        "num_retries": router_settings.get("num_retries", llm_cfg.max_retries),
        "timeout": router_settings.get("timeout", llm_cfg.request_timeout_seconds),
        "allowed_fails": router_settings.get("allowed_fails", 3),
        "cooldown_time": router_settings.get("cooldown_time", 30),
        "fallbacks": router_settings.get("fallbacks", []),
        "enable_pre_call_checks": bool(router_settings.get("enable_pre_call_checks", True)),
    }
    if llm_cfg.router_redis_enabled:
        endpoint = parse_redis_url(redis_cfg.cache_url)
        kwargs.update(endpoint.to_litellm_kwargs())
    router = litellm.Router(**kwargs)
    return router, budget_policy
