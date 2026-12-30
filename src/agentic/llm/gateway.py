"""Model Gateway resolving model aliases through the in-process LiteLLM SDK Router.

This module uses :class:`LiteLLMRouterChatModel` (subclassed as
:class:`_PromptCachedLiteLLMRouter`) backed by ``litellm.Router`` configured from
``configs/litellm_config.yaml``. Primary traffic routes to GPU vLLM endpoints
and fails over automatically to CPU llama.cpp (``llama-chat-backup``) both
inside ``litellm.Router`` (retries/cooldowns/fallbacks) and via the shared
:class:`ModelCircuitBreaker` for fast-fail routing when a primary is unhealthy.

The gateway deliberately does NOT inspect, reorder, or strip messages: system
prompts (including the planner's) must survive regardless of whether
``enable_kv_cache_prefix_optimization`` is on or off. KV-cache handling is
limited to HTTP headers set by :func:`get_kv_cache_headers`.

Callers that use LangGraph ``astream_events`` must request ``streaming=True``
here (the gateway does not guess streaming intent).
"""

import asyncio
import contextlib
import contextvars
import logging
import socket
import threading
import time
from collections.abc import AsyncIterator, Iterator, Mapping, Sequence
from typing import Any

import yaml
from langchain_core.callbacks import AsyncCallbackHandler
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGenerationChunk, LLMResult
from pydantic import PrivateAttr

from src.agentic.cache.kv_cache import get_kv_cache_headers
from src.agentic.cache.prompt_cache import get_prompt_cache
from src.agentic.core.config import Settings, get_settings, is_strict_env
from src.agentic.core.execution_context import cost_allocation_tags, get_tool_execution_context
from src.agentic.core.retry_budget import get_retry_budget
from src.agentic.llm.circuit_breaker import ModelCircuitBreaker
from src.agentic.llm.cost_metering import (
    _BILLING_GRADE_SOURCES,
    _ESTIMATED_PRICE_PER_1K_USD,
    _bounded_alias,
    _extra_body_cache_identity,
    _extract_provider_cost,
    _freeze_cache_key,
    _resolve_cost,
)
from src.agentic.llm.router import (
    FALLBACK_ALIAS,
    aclose_router,
    is_backup_deployment,
    reload_router,
)
from src.agentic.llm.sdk_chat_model import LiteLLMRouterChatModel
from src.agentic.llm.telemetry import LLMRunSpanTracker
from src.agentic.observability.billing_ledger import record_billing_usage
from src.agentic.observability.metrics import (
    COST_ALLOCATION_TOTAL,
    COST_BILLING_TOTAL,
    LLM_CLIENT_CACHE_TOTAL,
    MODEL_PROXY_FALLBACK_TOTAL,
    TOKEN_COST_TOTAL,
    TOKENS_TOTAL,
    bound_metric_label,
)

logger = logging.getLogger(__name__)

# Single valid CPU fallback alias configured in configs/litellm_config.yaml.
_FALLBACK_ALIAS = FALLBACK_ALIAS


def _record_cost(
    alias: str,
    prompt_tokens: int,
    completion_tokens: int,
    *,
    provider_cost_usd: float | None = None,
) -> None:
    """Record token usage and cost after a call/stream.

    Dashboard counters always use the indicative price map so they stay
    comparable over time. ``COST_BILLING_TOTAL`` and billing-grade ledger rows
    only accept authoritative cost (LiteLLM ``response_cost`` or an operator
    tariff); estimated cost is recorded with ``cost_source="estimate"`` and is
    never presented as billable.
    """
    settings = get_settings()
    bounded = _bounded_alias(alias)
    prompt_price, completion_price = _ESTIMATED_PRICE_PER_1K_USD[bounded]
    if prompt_tokens:
        TOKEN_COST_TOTAL.labels(model_alias=bounded, token_type="prompt").inc(
            prompt_tokens / 1000.0 * prompt_price
        )
    if completion_tokens:
        TOKEN_COST_TOTAL.labels(model_alias=bounded, token_type="completion").inc(
            completion_tokens / 1000.0 * completion_price
        )
    tags = cost_allocation_tags(str(settings.environment))
    estimated_cost = (
        prompt_tokens / 1000.0 * prompt_price + completion_tokens / 1000.0 * completion_price
    )
    COST_ALLOCATION_TOTAL.labels(
        client_id=bound_metric_label("client_id", tags["client_id"]),
        department=bound_metric_label("department", tags["department"]),
        env=tags["env"],
    ).inc(estimated_cost)
    resolved_cost, cost_source = _resolve_cost(
        alias=alias,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        provider_cost_usd=provider_cost_usd,
        settings=settings,
    )
    if cost_source in _BILLING_GRADE_SOURCES:
        COST_BILLING_TOTAL.labels(
            client_id=str(tags["client_id"]).strip().lower()[:128] or "unattributed",
            department=bound_metric_label("department", tags["department"]),
            env=tags["env"],
        ).inc(resolved_cost)
    record_billing_usage(
        client_id=tags["client_id"],
        department=tags["department"],
        environment=tags["env"],
        model_alias=bounded,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        total_cost_usd=resolved_cost,
        cost_source=cost_source,
    )


_FALLBACK_ALIAS_CACHE: dict[tuple[str, int, int], bool] = {}
_FALLBACK_ALIAS_CACHE_LOCK = threading.Lock()


def _validate_fallback_alias(settings: Settings, failed_alias: str) -> str:
    """Return the validated LiteLLM-router fallback alias, or raise fail-closed.

    A fallback is only usable when it is defined in the LiteLLM config with an
    ``api_base`` and ``api_key``. Otherwise we refuse to fall back rather than
    silently calling an unconfigured endpoint with mismatched credentials.
    """
    config_path = settings.litellm_config_path
    try:
        st = config_path.stat()
        cache_key = (str(config_path), int(st.st_mtime_ns), int(st.st_size))
    except OSError as exc:
        raise RuntimeError(
            f"Circuit breaker is OPEN for '{failed_alias}' but the LiteLLM config "
            f"at {config_path} could not be read ({exc}); refusing to fall back."
        ) from exc

    with _FALLBACK_ALIAS_CACHE_LOCK:
        cached = _FALLBACK_ALIAS_CACHE.get(cache_key)
    if cached is not None:
        if cached:
            return _FALLBACK_ALIAS
        raise RuntimeError(
            f"Circuit breaker is OPEN for '{failed_alias}' but no valid fallback alias "
            f"'{_FALLBACK_ALIAS}' is configured in {config_path}; refusing to bypass "
            "the LiteLLM router with mismatched credentials."
        )

    try:
        with open(config_path, encoding="utf-8") as handle:
            config = yaml.safe_load(handle) or {}
    except (OSError, yaml.YAMLError) as exc:
        raise RuntimeError(
            f"Circuit breaker is OPEN for '{failed_alias}' but the LiteLLM config "
            f"at {config_path} could not be read ({exc}); refusing to fall back."
        ) from exc

    entries = config.get("model_list", []) if isinstance(config, dict) else []
    valid = any(
        isinstance(entry, dict)
        and entry.get("model_name") == _FALLBACK_ALIAS
        and isinstance(entry.get("litellm_params"), dict)
        and bool(entry["litellm_params"].get("api_base"))
        and bool(entry["litellm_params"].get("api_key"))
        for entry in entries
    )
    with _FALLBACK_ALIAS_CACHE_LOCK:
        if len(_FALLBACK_ALIAS_CACHE) > 32:
            _FALLBACK_ALIAS_CACHE.clear()
        _FALLBACK_ALIAS_CACHE[cache_key] = valid
    if valid:
        return _FALLBACK_ALIAS
    raise RuntimeError(
        f"Circuit breaker is OPEN for '{failed_alias}' but no valid fallback alias "
        f"'{_FALLBACK_ALIAS}' is configured in {config_path}; refusing to bypass "
        "the LiteLLM router with mismatched credentials."
    )


class _AwaitableNone:
    """Helper enabling callback methods to be called synchronously or awaited."""

    def __await__(self) -> Any:
        async def _noop() -> None:
            pass

        return _noop().__await__()


_llm_instance_cache: dict[tuple[object, ...], BaseChatModel] = {}
_llm_instance_cache_lock = threading.Lock()
_llm_instance_cache_settings: Settings | None = None
_LLM_INSTANCE_CACHE_MAX = 64


async def aclose_llm_clients() -> None:
    """Gracefully close async LiteLLM HTTP clients and clear cached chat models."""
    global _llm_instance_cache_settings
    await aclose_router()
    with _llm_instance_cache_lock:
        _llm_instance_cache.clear()
        _llm_instance_cache_settings = None


def _merge_runtime_spend_metadata(extra_body: object) -> dict[str, object]:
    """Attach live per-request ``spend_logs_metadata`` from the active execution context."""
    body = dict(extra_body) if isinstance(extra_body, dict) else {}
    meta = dict(body.get("metadata") or {}) if isinstance(body.get("metadata"), dict) else {}
    existing_spend = (
        dict(meta.get("spend_logs_metadata") or {})
        if isinstance(meta.get("spend_logs_metadata"), dict)
        else {}
    )
    allocation = cost_allocation_tags(str(get_settings().environment))
    protected = {
        "client_id": allocation["client_id"],
        "department": allocation["department"],
        "environment": allocation["env"],
        "agent": allocation["agent"],
    }
    meta["spend_logs_metadata"] = {**existing_spend, **protected}
    body["metadata"] = meta
    return body


_breaker_route_var: contextvars.ContextVar[tuple[int, str | None] | None] = contextvars.ContextVar(
    "breaker_route", default=None
)


def _reset_breaker_route(token: contextvars.Token[tuple[int, str | None] | None] | None) -> None:
    if token is None:
        return
    with contextlib.suppress(ValueError):
        _breaker_route_var.reset(token)


class _PromptCachedLiteLLMRouter(LiteLLMRouterChatModel):
    """LiteLLM SDK Router chat model with exact-match prompt caching & live breaker routing.

    Cache namespace is the raw model alias + temperature + SHA-256 of the FULL
    message list, plus the request owner/tenant id when available, so
    tenant-specific prompts never collide and raw prompt text is never
    persisted (only the hash key and the response text). The cache applies to
    full-response ``invoke``/``ainvoke`` calls without extra invocation kwargs.

    Circuit-breaker routing is evaluated on every call against the *requested*
    alias, never latched at construction time.
    """

    _cache_alias: str = PrivateAttr(default="")
    _cache_enabled: bool = PrivateAttr(default=True)
    _breaker_alias: str = PrivateAttr(default="")

    def _resolve_breaker_route(self) -> tuple[bool, str | None]:
        """Return ``(from_context, routed_model)`` if routing was already decided."""
        current = _breaker_route_var.get()
        if current is not None and current[0] == id(self):
            return True, current[1]
        return False, None

    def _apply_runtime_breaker(self, kwargs: dict[str, Any]) -> dict[str, Any]:
        """Re-evaluate fallback once per request, including singleton-bound agents."""
        updated = dict(kwargs)
        from_ctx, routed_model = self._resolve_breaker_route()
        if from_ctx:
            if routed_model is not None:
                updated["model"] = routed_model
            return updated
        alias = self._breaker_alias
        if alias and alias != _FALLBACK_ALIAS and _circuit_breaker.should_fallback(alias):
            updated["model"] = _validate_fallback_alias(get_settings(), alias)
        return updated

    async def _apply_runtime_breaker_async(self, kwargs: dict[str, Any]) -> dict[str, Any]:
        """Async counterpart that keeps fallback YAML reads off the event loop."""
        updated = dict(kwargs)
        from_ctx, routed_model = self._resolve_breaker_route()
        if from_ctx:
            if routed_model is not None:
                updated["model"] = routed_model
            return updated
        alias = self._breaker_alias
        if alias and alias != _FALLBACK_ALIAS and _circuit_breaker.should_fallback(alias):
            updated["model"] = await asyncio.to_thread(
                _validate_fallback_alias, get_settings(), alias
            )
        return updated

    def _cache_messages(self, input: object) -> list[object] | None:
        """Build the message list used for the cache-key hash (never sent to the model)."""
        if isinstance(input, str):
            messages: list[object] = [input]
        elif isinstance(input, (list, tuple)):
            messages = list(input)
        elif hasattr(input, "to_messages"):
            messages = list(input.to_messages())
        else:
            return None
        settings = get_settings()
        strict = is_strict_env(settings)
        context = get_tool_execution_context()
        if context is None:
            return None if strict else messages
        tenant_id = str(context.tenant_id or "").strip()
        owner_id = str(context.owner_id or "").strip()
        if strict and not tenant_id:
            return None
        if not tenant_id and not owner_id:
            return None if strict else messages
        messages.append(
            {
                "role": "system",
                "content": f"tenant_scope:tenant={tenant_id or '-'};owner={owner_id or '-'}",
            }
        )
        return messages

    def _get_request_payload(
        self,
        input_: object,
        *,
        stop: list[str] | None = None,
        **kwargs: object,
    ) -> dict[str, object]:
        self._spend_metadata_fn = _merge_runtime_spend_metadata
        return super()._get_request_payload(input_, stop=stop, **kwargs)

    def _build_request_payload(
        self,
        messages: Sequence[BaseMessage],
        *,
        stop: list[str] | None = None,
        stream: bool = False,
        **kwargs: object,
    ) -> dict[str, object]:
        self._spend_metadata_fn = _merge_runtime_spend_metadata
        return super()._build_request_payload(messages, stop=stop, stream=stream, **kwargs)

    def _should_use_cache(self, kwargs: Mapping[str, object]) -> bool:
        if not self._cache_enabled or kwargs:
            return False
        return not (self.temperature is not None and self.temperature > 0.7)

    def invoke(self, input: Any, config: Any = None, **kwargs: Any) -> Any:
        if not self._should_use_cache(kwargs):
            kwargs = self._apply_runtime_breaker(kwargs)
            token = _breaker_route_var.set((id(self), kwargs.get("model")))
            try:
                return super().invoke(input, config=config, **kwargs)
            finally:
                _reset_breaker_route(token)
        messages = self._cache_messages(input)
        if messages is None:
            kwargs = self._apply_runtime_breaker(kwargs)
            token = _breaker_route_var.set((id(self), kwargs.get("model")))
            try:
                return super().invoke(input, config=config, **kwargs)
            finally:
                _reset_breaker_route(token)

        cache = get_prompt_cache()
        temperature = float(self.temperature or 0.0)
        cached = cache.get_response(self._cache_alias, messages, temperature)
        if cached is not None:
            return AIMessage(content=cached)
        kwargs = self._apply_runtime_breaker(kwargs)
        token = _breaker_route_var.set((id(self), kwargs.get("model")))
        try:
            response = super().invoke(input, config=config, **kwargs)
        finally:
            _reset_breaker_route(token)
        if isinstance(response, AIMessage) and isinstance(response.content, str):
            cache.set_response(self._cache_alias, messages, temperature, response.content)
        return response

    async def ainvoke(self, input: Any, config: Any = None, **kwargs: Any) -> Any:
        if not self._should_use_cache(kwargs):
            kwargs = await self._apply_runtime_breaker_async(kwargs)
            token = _breaker_route_var.set((id(self), kwargs.get("model")))
            try:
                return await super().ainvoke(input, config=config, **kwargs)
            finally:
                _reset_breaker_route(token)
        messages = self._cache_messages(input)
        if messages is None:
            kwargs = await self._apply_runtime_breaker_async(kwargs)
            token = _breaker_route_var.set((id(self), kwargs.get("model")))
            try:
                return await super().ainvoke(input, config=config, **kwargs)
            finally:
                _reset_breaker_route(token)

        cache = get_prompt_cache()
        temperature = float(self.temperature or 0.0)
        cached = await asyncio.to_thread(
            cache.get_response, self._cache_alias, messages, temperature
        )
        if cached is not None:
            return AIMessage(content=cached)
        kwargs = await self._apply_runtime_breaker_async(kwargs)
        token = _breaker_route_var.set((id(self), kwargs.get("model")))
        try:
            response = await super().ainvoke(input, config=config, **kwargs)
        finally:
            _reset_breaker_route(token)
        if isinstance(response, AIMessage) and isinstance(response.content, str):
            await asyncio.to_thread(
                cache.set_response, self._cache_alias, messages, temperature, response.content
            )
        return response

    def _stream(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> Iterator[ChatGenerationChunk]:
        from_ctx, _ = self._resolve_breaker_route()
        kwargs = self._apply_runtime_breaker(kwargs)
        token = None if from_ctx else _breaker_route_var.set((id(self), kwargs.get("model")))
        try:
            yield from super()._stream(messages, stop=stop, run_manager=run_manager, **kwargs)
        finally:
            _reset_breaker_route(token)

    async def _astream(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> AsyncIterator[ChatGenerationChunk]:
        from_ctx, _ = self._resolve_breaker_route()
        kwargs = await self._apply_runtime_breaker_async(kwargs)
        token = None if from_ctx else _breaker_route_var.set((id(self), kwargs.get("model")))
        try:
            async for chunk in super()._astream(
                messages, stop=stop, run_manager=run_manager, **kwargs
            ):
                yield chunk
        finally:
            _reset_breaker_route(token)


class TokenMetricsCallbackHandler(AsyncCallbackHandler):
    """Tracks tokens, cost, and LiteLLM Router fallback events into Prometheus & OTel."""

    def __init__(self, model_alias: str) -> None:
        super().__init__()
        self.model_alias = model_alias
        self._bounded_alias = _bounded_alias(model_alias)
        self._prompt_chars_by_run: dict[str, int] = {}
        self._completion_chars_by_run: dict[str, int] = {}
        self._span_tracker = LLMRunSpanTracker(model_alias)
        self._lock = threading.Lock()
        self._prompt_chars = 0
        self._completion_chars = 0

    def _consume_chars(self, run_id: str | None) -> tuple[int, int]:
        key = str(run_id or "default")
        with self._lock:
            prompt = self._prompt_chars_by_run.pop(key, 0)
            completion = self._completion_chars_by_run.pop(key, 0)
        return prompt, completion

    @staticmethod
    def _iter_metadata_dicts(response: LLMResult) -> list[Mapping[str, object]]:
        dicts: list[Mapping[str, object]] = []
        if isinstance(response.llm_output, Mapping):
            dicts.append(response.llm_output)
        for gen_list in response.generations or []:
            for gen in gen_list:
                info = getattr(gen, "generation_info", None)
                if isinstance(info, Mapping):
                    dicts.append(info)
                msg = getattr(gen, "message", None)
                meta = getattr(msg, "response_metadata", None) if msg is not None else None
                if isinstance(meta, Mapping):
                    dicts.append(meta)
        return dicts

    @classmethod
    def _extract_observed_model(cls, response: LLMResult) -> str:
        """Inspect LLMResult metadata for the backend model name returned by LiteLLM."""
        for meta in cls._iter_metadata_dicts(response):
            model_name = meta.get("model_name") or meta.get("model")
            if model_name:
                return str(model_name).strip()
        return ""

    @classmethod
    def _extract_fallback_meta(cls, response: LLMResult) -> tuple[bool, str, str]:
        """Return ``(explicit_fallback_flag, api_base, model_id)`` from result metadata."""
        explicit = False
        api_base = ""
        model_id = ""
        for meta in cls._iter_metadata_dicts(response):
            if meta.get("litellm_fallback_used") is True:
                explicit = True
            if not api_base and meta.get("litellm_api_base"):
                api_base = str(meta["litellm_api_base"]).strip()
            if not model_id and meta.get("litellm_model_id"):
                model_id = str(meta["litellm_model_id"]).strip()
        return explicit, api_base, model_id

    @staticmethod
    def _is_proxy_fallback(requested_alias: str, observed_model: str) -> bool:
        """Return True if LiteLLM silently served a backup/downgraded model for an alias."""
        if not observed_model or requested_alias == _FALLBACK_ALIAS:
            return False
        return is_backup_deployment(requested_alias=requested_alias, observed_model=observed_model)

    def _record_success(self, response: LLMResult, run_id: str | None = None) -> None:
        observed_model = self._extract_observed_model(response)
        explicit_fallback, api_base, model_id = self._extract_fallback_meta(response)
        fallback_detected = (
            explicit_fallback
            or self._is_proxy_fallback(self.model_alias, observed_model)
            or is_backup_deployment(
                requested_alias=self.model_alias,
                observed_model=observed_model,
                api_base=api_base,
                model_id=model_id,
            )
        )
        route_ctx = _breaker_route_var.get()
        client_routed_to_fallback = route_ctx is not None and route_ctx[1] is not None
        if fallback_detected:
            bounded_obs = (observed_model or model_id or _FALLBACK_ALIAS)[:64]
            MODEL_PROXY_FALLBACK_TOTAL.labels(
                requested_alias=self._bounded_alias,
                observed_model=bounded_obs,
            ).inc()
            state = _circuit_breaker.current_state(self.model_alias)
            if not client_routed_to_fallback and state in {"CLOSED", "HALF_OPEN"}:
                _circuit_breaker.record_failure(self.model_alias)
            logger.warning(
                "LiteLLM router fallback detected: requested_alias='%s' served by '%s'.",
                self.model_alias,
                bounded_obs,
            )
        elif not client_routed_to_fallback:
            _circuit_breaker.record_success(self.model_alias)

        usage: dict[str, object] = {}
        if response.llm_output and "token_usage" in response.llm_output:
            raw_usage = response.llm_output["token_usage"]
            if isinstance(raw_usage, dict):
                usage = raw_usage
        raw_pt, raw_ct = usage.get("prompt_tokens", 0), usage.get("completion_tokens", 0)
        prompt_tokens = int(raw_pt) if isinstance(raw_pt, (int, float, str)) else 0
        completion_tokens = int(raw_ct) if isinstance(raw_ct, (int, float, str)) else 0
        run_prompt, run_completion = self._consume_chars(run_id)
        if not prompt_tokens:
            prompt_tokens = run_prompt // 4
        if not completion_tokens:
            completion_tokens = run_completion // 4

        if prompt_tokens:
            TOKENS_TOTAL.labels(model_alias=self._bounded_alias, token_type="prompt").inc(
                prompt_tokens
            )
        if completion_tokens:
            TOKENS_TOTAL.labels(model_alias=self._bounded_alias, token_type="completion").inc(
                completion_tokens
            )
        provider_cost_usd = _extract_provider_cost(response)
        _record_cost(
            self.model_alias,
            prompt_tokens,
            completion_tokens,
            provider_cost_usd=provider_cost_usd,
        )
        self._span_tracker.finish_success(
            run_id,
            settings=get_settings(),
            response=response,
            observed_model=observed_model,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            cost_usd=provider_cost_usd,
            fallback_used=bool(client_routed_to_fallback or fallback_detected),
        )

    def _record_error(self, error: BaseException) -> None:
        """Trip the shared breaker from real provider failures (5xx/connection), ignoring 4xx."""
        status = getattr(error, "status_code", None) or getattr(error, "http_status", None)
        client_error = status in {400, 401, 403, 404, 409, 422, 429}
        class_name = type(error).__name__.lower()
        if not client_error and any(
            m in class_name
            for m in ("badrequest", "notfound", "permission", "unauthorized", "validation")
        ):
            client_error = True
        if client_error:
            logger.debug(
                "Client error on alias '%s'; not tripping breaker: %s",
                self.model_alias,
                type(error).__name__,
            )
            return
        _circuit_breaker.record_failure(self.model_alias)
        logger.warning(
            "Model request failed for alias '%s': %s", self.model_alias, type(error).__name__
        )

    def on_llm_start(self, serialized: dict[str, Any], prompts: list[str], **kwargs: Any) -> Any:
        key = str(kwargs.get("run_id") or "default")
        with self._lock:
            self._prompt_chars_by_run[key] = sum(len(prompt) for prompt in prompts)
            self._completion_chars_by_run[key] = 0
        self._span_tracker.start(key, get_settings(), prompts=prompts)
        return _AwaitableNone()

    def on_chat_model_start(
        self,
        serialized: dict[str, Any],
        messages: list[list[BaseMessage]],
        **kwargs: Any,
    ) -> Any:
        key = str(kwargs.get("run_id") or "default")
        with self._lock:
            self._prompt_chars_by_run[key] = sum(
                len(str(message.content)) for batch in messages for message in batch
            )
            self._completion_chars_by_run[key] = 0
        self._span_tracker.start(key, get_settings(), messages=messages)
        return _AwaitableNone()

    def on_llm_new_token(
        self,
        token: str | list[str | dict[str, Any]],
        *,
        chunk: Any = None,
        run_id: Any = None,
        parent_run_id: Any = None,
        tags: list[str] | None = None,
        **kwargs: Any,
    ) -> Any:
        key = str(run_id or "default")
        self._span_tracker.record_first_token(key)
        with self._lock:
            self._completion_chars_by_run[key] = (
                self._completion_chars_by_run.get(key, 0)
                + (len(token) if isinstance(token, str) else len(str(token)))
            )
        return _AwaitableNone()

    def on_llm_end(self, response: LLMResult, **kwargs: Any) -> Any:
        self._record_success(response, kwargs.get("run_id"))
        return _AwaitableNone()

    def on_llm_error(self, error: BaseException, **kwargs: Any) -> Any:
        run_id = kwargs.get("run_id")
        self._consume_chars(run_id)
        self._span_tracker.finish_error(run_id, error)
        self._record_error(error)
        return _AwaitableNone()


_circuit_breaker = ModelCircuitBreaker()
_socket_cache: dict[tuple[str, int], tuple[float, bool]] = {}
_socket_cache_lock = threading.Lock()
SOCKET_PROBE_TTL = 5.0  # seconds


def check_endpoint_reachability(
    host: str,
    port: int,
    timeout: float = 0.2,
    ttl: float = SOCKET_PROBE_TTL,
) -> bool:
    """Checks TCP socket reachability with TTL caching to avoid blocking repeated calls."""
    now = time.time()
    key = (host, port)
    if ttl > 0.0:
        with _socket_cache_lock:
            if key in _socket_cache:
                ts, status = _socket_cache[key]
                if now - ts < ttl:
                    return status

    try:
        with socket.create_connection((host, port), timeout=timeout):
            is_active = True
    except Exception:
        is_active = False

    if ttl > 0.0:
        with _socket_cache_lock:
            _socket_cache[key] = (now, is_active)
    return is_active


def reload_gateway_config() -> None:
    """Dynamically resets circuit breaker, LiteLLM Router, and client caches on reload."""
    global _llm_instance_cache_settings
    with _circuit_breaker._lock:
        _circuit_breaker.failures.clear()
        _circuit_breaker.last_failure_time.clear()
        _circuit_breaker.state.clear()
        _circuit_breaker.trip_count.clear()
        _circuit_breaker.probe_in_flight.clear()
        _circuit_breaker.probe_deadline.clear()
    with _socket_cache_lock:
        _socket_cache.clear()
    with _FALLBACK_ALIAS_CACHE_LOCK:
        _FALLBACK_ALIAS_CACHE.clear()
    with _llm_instance_cache_lock:
        _llm_instance_cache.clear()
        _llm_instance_cache_settings = None
    reload_router()
    logger.info(
        "ModelCircuitBreaker, LiteLLM Router, socket cache, and LLM client cache reset during config reload."
    )


def get_llm(
    alias: str = "reasoning-llm",
    temperature: float = 0.2,
    streaming: bool = False,
    timeout: float | None = None,
    **kwargs: Any,
) -> BaseChatModel:
    """Instantiate a ``BaseChatModel`` routing through the in-process LiteLLM SDK Router.

    Aliases configured in ``configs/litellm_config.yaml``:
    - 'reasoning-llm': vLLM GPU model for Supervisor, Planning, Reflection, RAG.
    - 'fast-llm': Low-latency model for ChatAgent.
    - 'coding-llm': vLLM GPU coder model for CodingAgent.
    - 'guardrail-llm': Dedicated semantic safety judge with isolated budget/timeout.
    - 'llama-chat-backup': CPU llama.cpp fallback endpoint.
    """
    global _llm_instance_cache_settings
    settings = get_settings()

    model_name_map = {
        "reasoning-llm": settings.default_reasoning_model,
        "fast-llm": settings.default_fast_model,
        "coding-llm": settings.default_coding_model,
    }
    model_name = model_name_map.get(alias, alias)
    requested_alias = alias

    effective_timeout = (
        timeout if timeout is not None else float(settings.llm_request_timeout_seconds)
    )
    active_budget = get_retry_budget()
    configured_retries = int(settings.llm_max_retries)
    max_retries = min(
        configured_retries,
        active_budget.remaining if active_budget is not None else configured_retries,
    )
    effective_max_tokens = int(kwargs.pop("max_tokens", settings.max_output_tokens))

    caller_callbacks = list(kwargs.pop("callbacks", []) or [])
    callbacks = [*caller_callbacks, TokenMetricsCallbackHandler(model_alias=alias)]

    default_headers = get_kv_cache_headers() if settings.enable_kv_cache_prefix_optimization else {}
    if "extra_headers" in kwargs:
        default_headers.update(kwargs.pop("extra_headers"))

    extra_body = kwargs.pop("extra_body", {}) or {}
    if not isinstance(extra_body, dict):
        raise TypeError("extra_body must be a mapping")
    metadata = extra_body.get("metadata", {}) or {}
    if not isinstance(metadata, dict):
        raise TypeError("extra_body.metadata must be a mapping")
    spend_metadata = metadata.get("spend_logs_metadata", {}) or {}
    if not isinstance(spend_metadata, dict):
        raise TypeError("extra_body.metadata.spend_logs_metadata must be a mapping")
    allocation = cost_allocation_tags(str(settings.environment))
    protected_allocation = {
        "client_id": allocation["client_id"],
        "department": allocation["department"],
        "environment": allocation["env"],
        "agent": allocation["agent"],
    }
    metadata = {
        **metadata,
        "spend_logs_metadata": {**spend_metadata, **protected_allocation},
    }
    extra_body = {**extra_body, "metadata": metadata}

    logger.debug(
        "Resolved LLM alias '%s' -> router model='%s' (timeout=%ss, retries=%s)",
        alias,
        model_name,
        effective_timeout,
        max_retries,
    )

    chat_model_kwargs: dict[str, object] = {
        "model_name": model_name,
        "temperature": temperature,
        "streaming": streaming,
        "stream_usage": bool(kwargs.pop("stream_usage", streaming)),
        "request_timeout": effective_timeout,
        "max_tokens": effective_max_tokens,
        "max_retries": max_retries,
        "callbacks": callbacks,
        "default_headers": default_headers,
        "extra_body": extra_body,
    }
    if kwargs:
        chat_model_kwargs["model_kwargs"] = dict(kwargs)

    cacheable = not caller_callbacks
    cache_key: tuple[object, ...] | None = None
    if cacheable:
        cache_key = (
            _PromptCachedLiteLLMRouter,
            requested_alias,
            model_name,
            float(temperature),
            bool(streaming),
            bool(chat_model_kwargs["stream_usage"]),
            float(effective_timeout),
            int(effective_max_tokens),
            int(max_retries),
            bool(settings.enable_prompt_cache),
            _freeze_cache_key(default_headers),
            _freeze_cache_key(_extra_body_cache_identity(extra_body)),
            _freeze_cache_key(kwargs),
        )
        with _llm_instance_cache_lock:
            if settings is not _llm_instance_cache_settings:
                _llm_instance_cache.clear()
                _llm_instance_cache_settings = settings
            cached_llm = _llm_instance_cache.get(cache_key)
        if cached_llm is not None:
            LLM_CLIENT_CACHE_TOTAL.labels(result="hit").inc()
            return cached_llm

    llm = _PromptCachedLiteLLMRouter(**chat_model_kwargs)  # type: ignore[arg-type]
    llm._cache_alias = requested_alias
    llm._breaker_alias = requested_alias
    llm._cache_enabled = settings.enable_prompt_cache
    llm._spend_metadata_fn = _merge_runtime_spend_metadata
    result: BaseChatModel = llm
    if cache_key is not None:
        with _llm_instance_cache_lock:
            if settings is _llm_instance_cache_settings:
                existing = _llm_instance_cache.get(cache_key)
                if existing is not None:
                    result = existing
                else:
                    if len(_llm_instance_cache) >= _LLM_INSTANCE_CACHE_MAX:
                        _llm_instance_cache.pop(next(iter(_llm_instance_cache)))
                    _llm_instance_cache[cache_key] = llm
        LLM_CLIENT_CACHE_TOTAL.labels(result="miss").inc()
    return result
