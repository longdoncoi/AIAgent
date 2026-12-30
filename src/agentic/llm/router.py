"""In-process LiteLLM SDK Router lifecycle, config resolution, and safety guards.

All primary GPU (vLLM) and fallback CPU (llama.cpp) inference is routed through
a single process-wide ``litellm.Router`` built from ``configs/litellm_config.yaml``.
Supply-chain and air-gap safeguards are applied before importing ``litellm``:
local bundled cost map only (no GitHub fetches), telemetry disabled, verbose
debug output disabled, and exact pinned version in ``pyproject.toml``.
"""

from __future__ import annotations

import logging
import os
import threading
from dataclasses import dataclass
from typing import Protocol
from urllib.parse import urlparse

import yaml

from src.agentic.core.config import Settings, get_settings, is_strict_env
from src.agentic.core.providers import register_model_endpoints_provider

logger = logging.getLogger(__name__)

FALLBACK_ALIAS = "llama-chat-backup"
EMBEDDING_ALIAS = "text-embedding-bge"

# Compromised PyPI versions explicitly rejected at runtime defense-in-depth.
BLOCKED_LITELLM_VERSIONS: frozenset[str] = frozenset({"1.82.7", "1.82.8", "1.107.0"})

_PLACEHOLDER_API_KEYS: frozenset[str] = frozenset(
    {
        "",
        "sk-dummy-key",
        "sk-vllm-dummy",
        "sk-llama-dummy",
        "sk-embed-dummy",
        "REPLACE_ME_NON_FUNCTIONAL_PLACEHOLDER",
    }
)

_DEV_API_BASE_DEFAULTS: dict[str, str] = {
    "REASONING_LLM_API_BASE": "http://localhost:8001/v1",
    "FAST_LLM_API_BASE": "http://localhost:8080/v1",
    "CODING_LLM_API_BASE": "http://localhost:8002/v1",
    "LLAMA_BACKUP_API_BASE": "http://localhost:8080/v1",
    "EMBEDDING_API_BASE": "http://localhost:8081/v1",
}

_DEV_API_KEY_DEFAULTS: dict[str, str] = {
    "VLLM_API_KEY": "sk-vllm-dummy",
    "LLAMA_API_KEY": "sk-llama-dummy",
    "EMBEDDING_API_KEY": "sk-embed-dummy",
}

_ENV_TO_SETTINGS_FIELD: dict[str, str] = {
    "REASONING_LLM_API_BASE": "reasoning_llm_api_base",
    "FAST_LLM_API_BASE": "fast_llm_api_base",
    "CODING_LLM_API_BASE": "coding_llm_api_base",
    "LLAMA_BACKUP_API_BASE": "llama_backup_api_base",
    "EMBEDDING_API_BASE": "embedding_api_base",
    "VLLM_API_KEY": "vllm_api_key",
    "LLAMA_API_KEY": "llama_api_key",
    "EMBEDDING_API_KEY": "embedding_api_key",
}

# Metadata-only keys that belong in model_info (not passed into downstream HTTP calls).
_NON_PARAM_KEYS: frozenset[str] = frozenset({"max_budget", "budget_duration"})


class RouterProtocol(Protocol):
    """Minimal structural interface for ``litellm.Router`` used across gateway/RAG."""

    def completion(self, **kwargs: object) -> object: ...
    async def acompletion(self, **kwargs: object) -> object: ...
    def embedding(self, **kwargs: object) -> object: ...
    async def aembedding(self, **kwargs: object) -> object: ...


@dataclass(frozen=True)
class ModelEndpoint:
    """Resolved backend endpoint metadata for health probes and fallback detection."""

    alias: str
    role: str  # "primary" | "backup" | "embedding"
    url: str
    host: str
    port: int
    model_id: str


@dataclass(frozen=True)
class ResolvedRouterConfig:
    """Validated ``litellm.Router`` construction payload and lookup tables."""

    model_list: list[dict[str, object]]
    router_settings: dict[str, object]
    litellm_settings: dict[str, object]
    endpoints: tuple[ModelEndpoint, ...]
    backup_model_ids: frozenset[str]
    backup_api_bases: frozenset[str]


_router_lock = threading.Lock()
_router_instance: RouterProtocol | None = None
_router_cache_key: tuple[object, ...] | None = None
_resolved_config_cache: ResolvedRouterConfig | None = None
_resolved_config_key: tuple[object, ...] | None = None


def _normalize_api_base(url: str) -> str:
    return url.strip().rstrip("/")


def _parse_endpoint(alias: str, role: str, url: str, model_id: str) -> ModelEndpoint:
    parsed = urlparse(url)
    host = parsed.hostname
    if not host:
        raise RuntimeError(
            f"Invalid api_base for model alias '{alias}': cannot parse hostname from {url!r}."
        )
    port = parsed.port if parsed.port is not None else (443 if parsed.scheme == "https" else 80)
    return ModelEndpoint(
        alias=alias,
        role=role,
        url=_normalize_api_base(url),
        host=host,
        port=port,
        model_id=model_id,
    )


def _lookup_env_value(env_name: str, settings: Settings) -> str:
    raw = os.environ.get(env_name)
    if raw is not None and raw.strip():
        return raw.strip()
    settings_field = _ENV_TO_SETTINGS_FIELD.get(env_name)
    if settings_field:
        val = getattr(settings, settings_field, "")
        if isinstance(val, str) and val.strip():
            return val.strip()
    if env_name == "REASONING_LLM_API_BASE" and settings.vllm_base_url:
        return settings.vllm_base_url.strip()
    if env_name in {"FAST_LLM_API_BASE", "LLAMA_BACKUP_API_BASE"} and settings.llama_chat_base_url:
        return settings.llama_chat_base_url.strip()
    if env_name == "EMBEDDING_API_BASE" and settings.llama_embed_base_url:
        return settings.llama_embed_base_url.strip()
    return ""


def _resolve_param_value(
    raw: object,
    *,
    param_name: str,
    alias: str,
    settings: Settings,
    strict: bool,
) -> str:
    value = str(raw or "").strip()
    if value.startswith("os.environ/"):
        env_name = value.split("/", 1)[1].strip()
        resolved = _lookup_env_value(env_name, settings)
        if not resolved:
            if strict:
                raise RuntimeError(
                    f"Missing required environment variable '{env_name}' for model alias "
                    f"'{alias}' ({param_name}) in strict environment '{settings.environment}'."
                )
            if param_name == "api_base":
                resolved = _DEV_API_BASE_DEFAULTS.get(env_name, "")
            elif param_name == "api_key":
                resolved = _DEV_API_KEY_DEFAULTS.get(env_name, "")
        value = resolved

    if param_name == "api_base" and not value:
        raise RuntimeError(f"Model alias '{alias}' is missing a valid api_base.")
    if param_name == "api_key":
        if strict and value in _PLACEHOLDER_API_KEYS:
            raise RuntimeError(
                f"Model alias '{alias}' uses a missing or placeholder api_key in strict "
                f"environment '{settings.environment}'."
            )
        if not value:
            raise RuntimeError(f"Model alias '{alias}' is missing api_key.")
    return value


def _env_signature(settings: Settings) -> tuple[object, ...]:
    keys = sorted(set(_DEV_API_BASE_DEFAULTS) | set(_DEV_API_KEY_DEFAULTS))
    return (
        *(
            (
                k,
                os.environ.get(k, ""),
                getattr(settings, _ENV_TO_SETTINGS_FIELD[k], ""),
            )
            for k in keys
        ),
        str(settings.environment),
        bool(settings.litellm_router_redis_enabled),
        settings.redis_url,
        bool(settings.litellm_local_model_cost_map),
        bool(settings.litellm_telemetry),
        settings.vllm_base_url,
        settings.llama_chat_base_url,
        settings.llama_embed_base_url,
    )


def _config_cache_key(settings: Settings) -> tuple[object, ...]:
    config_path = settings.litellm_config_path
    try:
        st = config_path.stat()
    except OSError as exc:
        raise RuntimeError(
            f"LiteLLM config at {config_path} could not be read ({exc}); refusing to start router."
        ) from exc
    return (str(config_path), int(st.st_mtime_ns), int(st.st_size), _env_signature(settings))


def load_router_config(settings: Settings | None = None) -> ResolvedRouterConfig:
    """Parse, expand, and fail-closed validate ``configs/litellm_config.yaml``."""
    global _resolved_config_cache, _resolved_config_key
    effective = settings or get_settings()
    key = _config_cache_key(effective)
    with _router_lock:
        if _resolved_config_cache is not None and _resolved_config_key == key:
            return _resolved_config_cache

    config_path = effective.litellm_config_path
    try:
        with open(config_path, encoding="utf-8") as handle:
            raw_cfg = yaml.safe_load(handle) or {}
    except (OSError, yaml.YAMLError) as exc:
        raise RuntimeError(
            f"LiteLLM config at {config_path} could not be parsed ({exc}); refusing to start router."
        ) from exc

    if not isinstance(raw_cfg, dict):
        raise RuntimeError(f"LiteLLM config at {config_path} must be a YAML mapping.")

    strict = is_strict_env(effective)
    entries = raw_cfg.get("model_list") or []
    if not isinstance(entries, list) or not entries:
        raise RuntimeError(f"LiteLLM config at {config_path} defines no model_list entries.")

    model_list: list[dict[str, object]] = []
    endpoints: list[ModelEndpoint] = []
    backup_ids: set[str] = set()
    backup_bases: set[str] = set()
    has_valid_backup = False

    for entry in entries:
        if not isinstance(entry, dict):
            continue
        alias = str(entry.get("model_name") or "").strip()
        raw_params = entry.get("litellm_params")
        if not alias or not isinstance(raw_params, dict):
            continue

        model_str = str(raw_params.get("model") or "").strip()
        if not model_str:
            raise RuntimeError(f"Model alias '{alias}' is missing litellm_params.model.")

        api_base_raw = _resolve_param_value(
            raw_params.get("api_base"),
            param_name="api_base",
            alias=alias,
            settings=effective,
            strict=strict,
        )
        api_key = _resolve_param_value(
            raw_params.get("api_key"),
            param_name="api_key",
            alias=alias,
            settings=effective,
            strict=strict,
        )

        base_urls = [_normalize_api_base(part) for part in api_base_raw.split(",") if part.strip()]
        if not base_urls:
            raise RuntimeError(f"Model alias '{alias}' has no usable api_base URLs.")

        extra_params: dict[str, object] = {
            str(k): v
            for k, v in raw_params.items()
            if k not in {"model", "api_base", "api_key"} and k not in _NON_PARAM_KEYS
        }
        raw_info = entry.get("model_info")
        model_info_base: dict[str, object] = dict(raw_info) if isinstance(raw_info, dict) else {}
        for meta_key in _NON_PARAM_KEYS:
            if meta_key in raw_params:
                model_info_base.setdefault(meta_key, raw_params[meta_key])

        role = (
            "backup"
            if alias == FALLBACK_ALIAS
            else ("embedding" if alias == EMBEDDING_ALIAS else "primary")
        )
        for idx, base_url in enumerate(base_urls):
            model_id = f"{alias}:{idx}"
            info: dict[str, object] = {**model_info_base, "id": model_id}
            deployment_params: dict[str, object] = {
                "model": model_str,
                "api_base": base_url,
                "api_key": api_key,
                **extra_params,
            }
            model_list.append(
                {
                    "model_name": alias,
                    "litellm_params": deployment_params,
                    "model_info": info,
                }
            )
            endpoints.append(_parse_endpoint(alias, role, base_url, model_id))
            if alias == FALLBACK_ALIAS:
                backup_ids.add(model_id)
                backup_bases.add(base_url)
                has_valid_backup = True

    if not has_valid_backup:
        raise RuntimeError(
            f"LiteLLM config at {config_path} has no valid fallback alias '{FALLBACK_ALIAS}'; "
            "refusing to start router without a CPU fallback."
        )

    raw_router = raw_cfg.get("router_settings")
    router_settings: dict[str, object] = dict(raw_router) if isinstance(raw_router, dict) else {}
    router_settings.setdefault("routing_strategy", "least-busy")
    router_settings.setdefault("num_retries", 1)
    router_settings.setdefault("retry_after", 1)
    router_settings.setdefault("timeout", 30.0)
    router_settings.setdefault("allowed_fails", 3)
    router_settings.setdefault("cooldown_time", 30)
    router_settings.setdefault("enable_pre_call_checks", True)

    raw_litellm = raw_cfg.get("litellm_settings")
    litellm_settings: dict[str, object] = dict(raw_litellm) if isinstance(raw_litellm, dict) else {}

    resolved = ResolvedRouterConfig(
        model_list=model_list,
        router_settings=router_settings,
        litellm_settings=litellm_settings,
        endpoints=tuple(endpoints),
        backup_model_ids=frozenset(backup_ids),
        backup_api_bases=frozenset(backup_bases),
    )
    with _router_lock:
        _resolved_config_cache = resolved
        _resolved_config_key = key
    return resolved


def _as_int(value: object, default: int) -> int:
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, (int, float, str)):
        return int(value)
    return default


def _as_float(value: object, default: float) -> float:
    if isinstance(value, bool):
        return float(value)
    if isinstance(value, (int, float, str)):
        return float(value)
    return default


def configure_litellm_runtime(settings: Settings, litellm_settings: dict[str, object]) -> object:
    """Apply air-gap/security defaults before importing and returning ``litellm``."""
    if settings.litellm_local_model_cost_map:
        os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")
    if not settings.litellm_telemetry:
        os.environ.setdefault("LITELLM_TELEMETRY", "False")

    import litellm

    installed_version = str(getattr(litellm, "__version__", "") or "")
    if not installed_version:
        import importlib.metadata

        try:
            installed_version = importlib.metadata.version("litellm")
        except importlib.metadata.PackageNotFoundError:
            installed_version = ""
    if installed_version in BLOCKED_LITELLM_VERSIONS:
        raise RuntimeError(
            f"Refusing to run compromised litellm version '{installed_version}'; "
            "pin an audited release in pyproject.toml."
        )

    litellm.telemetry = bool(settings.litellm_telemetry)
    litellm.drop_params = bool(litellm_settings.get("drop_params", True))
    if hasattr(litellm, "set_verbose"):
        litellm.set_verbose = bool(litellm_settings.get("set_verbose", False))
    litellm.suppress_debug_info = True
    return litellm


def _build_redis_kwargs(settings: Settings) -> dict[str, object]:
    """Build Redis coordination kwargs from ``redis_url`` (never ``redis_state_url``)."""
    if not settings.litellm_router_redis_enabled or not settings.redis_url:
        return {}
    parsed = urlparse(settings.redis_url)
    host = parsed.hostname
    if not host:
        return {}
    kwargs: dict[str, object] = {
        "redis_host": host,
        "redis_port": parsed.port or 6379,
    }
    if parsed.password:
        kwargs["redis_password"] = parsed.password
    return kwargs


def _create_router(resolved: ResolvedRouterConfig, settings: Settings) -> RouterProtocol:
    import litellm

    configure_litellm_runtime(settings, resolved.litellm_settings)
    rs = resolved.router_settings
    router_kwargs: dict[str, object] = {
        "model_list": resolved.model_list,
        "routing_strategy": str(rs.get("routing_strategy", "least-busy")),
        "num_retries": _as_int(rs.get("num_retries"), 1),
        "retry_after": _as_float(rs.get("retry_after"), 1.0),
        "timeout": _as_float(rs.get("timeout"), 30.0),
        "allowed_fails": _as_int(rs.get("allowed_fails"), 3),
        "cooldown_time": _as_float(rs.get("cooldown_time"), 30.0),
        "enable_pre_call_checks": bool(rs.get("enable_pre_call_checks", True)),
        "set_verbose": False,
        "debug_level": "ERROR",
    }
    for optional_key in ("fallbacks", "context_window_fallbacks", "default_fallbacks"):
        if rs.get(optional_key):
            router_kwargs[optional_key] = rs[optional_key]
    router_kwargs.update(_build_redis_kwargs(settings))
    return litellm.Router(**router_kwargs)  # type: ignore[arg-type, return-value]


def get_router(settings: Settings | None = None) -> RouterProtocol:
    """Return the process-wide ``litellm.Router`` singleton, rebuilding on config change."""
    global _router_instance, _router_cache_key
    effective = settings or get_settings()
    key = _config_cache_key(effective)
    with _router_lock:
        if _router_instance is not None and _router_cache_key == key:
            return _router_instance

    resolved = load_router_config(effective)
    new_router = _create_router(resolved, effective)
    with _router_lock:
        _router_instance = new_router
        _router_cache_key = key
        return _router_instance


def get_configured_endpoints(settings: Settings | None = None) -> tuple[ModelEndpoint, ...]:
    """Return resolved backend endpoints for readiness probes."""
    return load_router_config(settings).endpoints


def is_backup_deployment(
    *,
    requested_alias: str,
    observed_model: str = "",
    api_base: str = "",
    model_id: str = "",
    settings: Settings | None = None,
) -> bool:
    """Return True when a primary alias was served by the CPU fallback deployment."""
    if requested_alias == FALLBACK_ALIAS:
        return False
    obs = observed_model.strip().lower()
    if any(tok in obs for tok in (FALLBACK_ALIAS, "llama-server")):
        return True
    if requested_alias in {"reasoning-llm", "coding-llm"} and any(
        tok in obs for tok in ("fast-llm", "qwen2.5-14b", "14b-instruct", "qwen2.5-7b", "7b-instruct")
    ):
        return True
    if model_id or api_base:
        try:
            resolved = load_router_config(settings)
        except RuntimeError:
            return False
        if model_id and model_id in resolved.backup_model_ids:
            return True
        norm_base = _normalize_api_base(api_base) if api_base else ""
        if norm_base and norm_base in resolved.backup_api_bases:
            same_alias_bases = {
                ep.url for ep in resolved.endpoints if ep.alias == requested_alias
            }
            if norm_base not in same_alias_bases:
                return True
    return False


def reload_router() -> None:
    """Reset cached router config and singleton instance for dynamic config reloads."""
    global _router_instance, _router_cache_key, _resolved_config_cache, _resolved_config_key
    with _router_lock:
        _router_instance = None
        _router_cache_key = None
        _resolved_config_cache = None
        _resolved_config_key = None
    logger.info("LiteLLM SDK Router cache cleared during config reload.")


async def aclose_router() -> None:
    """Gracefully close async HTTP sessions managed by LiteLLM and reset router cache."""
    reload_router()
    try:
        import sys

        litellm_mod = sys.modules.get("litellm")
        if litellm_mod is None:
            return
        closer = getattr(litellm_mod, "close_litellm_async_clients", None)
        if callable(closer):
            result = closer()
            if hasattr(result, "__await__"):
                await result
    except Exception as exc:  # pragma: no cover - shutdown best-effort
        logger.debug("LiteLLM async client cleanup skipped: %s", exc)


register_model_endpoints_provider(get_configured_endpoints)
