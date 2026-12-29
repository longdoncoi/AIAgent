"""Model Gateway resolving model aliases to the LiteLLM Proxy over OpenAI-compatible HTTP.

This module uses ``langchain_openai.ChatOpenAI`` (subclassed as
:class:`_PromptCachedChatOpenAI`) pointed at ``settings.litellm_base_url``
(e.g. ``http://localhost:4000/v1``) rather than importing or calling the
``litellm`` Python SDK directly. All traffic—including circuit-breaker
fallback—flows through the standalone LiteLLM Proxy router configured in
``configs/litellm_config.yaml``.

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
import threading
import time
from collections.abc import AsyncIterator, Iterator
from datetime import UTC, datetime
from typing import Any

import httpx
import yaml
from langchain_core.callbacks import AsyncCallbackHandler
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGenerationChunk, LLMResult
from langchain_openai import ChatOpenAI
from pydantic import PrivateAttr, SecretStr

from src.agentic.cache.kv_cache import get_kv_cache_headers
from src.agentic.cache.prompt_cache import get_prompt_cache
from src.agentic.core.config import Settings, get_settings, is_strict_env
from src.agentic.core.execution_context import cost_allocation_tags, get_tool_execution_context
from src.agentic.core.retry_budget import get_retry_budget, try_consume_retry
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

# Fallback alias configured in configs/litellm_config.yaml. It must be routed
# through LiteLLM (same base_url/api_key as every other alias) -- bypassing the
# router with a direct llama.cpp URL was the original credential/alias bug.
_FALLBACK_ALIAS = "llama-chat-backup"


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
    # The bounded counter above cannot support chargeback because dynamic
    # client IDs collapse into hash buckets. Billing needs the verified
    # identity; client IDs are an operational allowlist (bounded by the number
    # of onboarded clients), while department/env remain low-cardinality. Only
    # billing-grade cost is exported here.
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
    """Return a valid LiteLLM-router fallback alias, or raise with a clear error.

    A fallback is only usable when it is defined in the LiteLLM config with an
    api_base and api_key. Otherwise we refuse to fall back rather than silently
    talk to a direct endpoint with the wrong credentials/alias.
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


_http_client_lock = threading.Lock()
_sync_http_client: httpx.Client | None = None
_async_http_clients_by_loop: dict[int, tuple[asyncio.AbstractEventLoop, httpx.AsyncClient]] = {}

_llm_instance_cache: dict[tuple[object, ...], BaseChatModel] = {}
_llm_instance_cache_lock = threading.Lock()
_llm_instance_cache_settings: Settings | None = None
_LLM_INSTANCE_CACHE_MAX = 64


def _consume_llm_sdk_retry_from_headers(request: httpx.Request) -> None:
    """Charge the per-request RetryBudget when the OpenAI SDK issues a retry."""
    raw_count = request.headers.get("x-stainless-retry-count")
    if not raw_count:
        return
    try:
        retry_count = int(raw_count)
    except ValueError:
        return
    if retry_count > 0:
        try_consume_retry("llm")


async def _track_llm_retry_async(request: httpx.Request) -> None:
    _consume_llm_sdk_retry_from_headers(request)


def _get_sync_http_client() -> httpx.Client:
    """Return a shared synchronous httpx Client for LLM Gateway calls."""
    global _sync_http_client
    with _http_client_lock:
        if _sync_http_client is None or _sync_http_client.is_closed:
            _sync_http_client = httpx.Client(
                limits=httpx.Limits(
                    max_keepalive_connections=50,
                    max_connections=get_settings().llm_http_max_connections,
                    keepalive_expiry=30.0,
                ),
                event_hooks={"request": [_consume_llm_sdk_retry_from_headers]},
            )
        return _sync_http_client


def _get_async_http_client() -> httpx.AsyncClient | None:
    """Return a loop-scoped pooled httpx AsyncClient when running inside an event loop."""
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        return None
    loop_id = id(loop)
    with _http_client_lock:
        stale = [
            lid
            for lid, (stored_loop, _cli) in _async_http_clients_by_loop.items()
            if stored_loop.is_closed()
        ]
        for lid in stale:
            _async_http_clients_by_loop.pop(lid, None)

        entry = _async_http_clients_by_loop.get(loop_id)
        if entry is None or entry[0] is not loop or entry[1].is_closed:
            client = httpx.AsyncClient(
                limits=httpx.Limits(
                    max_keepalive_connections=50,
                    max_connections=get_settings().llm_http_max_connections,
                    keepalive_expiry=30.0,
                ),
                event_hooks={"request": [_track_llm_retry_async]},
            )
            _async_http_clients_by_loop[loop_id] = (loop, client)
            return client
        return entry[1]


async def aclose_llm_clients() -> None:
    """Gracefully close pooled HTTP clients used by LLM Gateway instances."""
    global _sync_http_client, _llm_instance_cache_settings
    with _http_client_lock:
        sync_cli = _sync_http_client
        _sync_http_client = None
        async_to_close = list(_async_http_clients_by_loop.values())
        _async_http_clients_by_loop.clear()

    if sync_cli is not None and not sync_cli.is_closed:
        sync_cli.close()
    for loop_ref, async_cli in async_to_close:
        if not async_cli.is_closed and not loop_ref.is_closed():
            await async_cli.aclose()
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


class _PromptCachedChatOpenAI(ChatOpenAI):
    """ChatOpenAI with exact-match prompt caching and live breaker routing.

    Cache namespace is the raw model alias + temperature + SHA-256 of the FULL
    message list, plus the request owner/tenant id when available, so
    tenant-specific prompts never collide and raw prompt text is never
    persisted (only the hash key and the response text). The cache applies to
    full-response ``invoke``/``ainvoke`` calls without extra invocation kwargs,
    such as finalize synthesis. ReAct tool-calling iterations and structured
    planner/reflector calls pass kwargs and therefore bypass the cache.

    Circuit-breaker routing is evaluated on every call against the *requested*
    alias, never latched at construction time. Graphs are built as
    process-wide singletons, so a decision captured once (while the breaker was
    OPEN or HALF_OPEN) would otherwise pin the agent to the fallback model for
    the lifetime of the process.
    """

    _cache_alias: str = PrivateAttr(default="")
    _cache_enabled: bool = PrivateAttr(default=True)
    # Raw alias used for breaker state. ``_cache_alias`` doubles as the cache
    # namespace; both must stay un-bounded so guardrail/custom aliases never
    # share health state with the ``other`` metric bucket.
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
            # An unscoped request has no safe cache namespace. Outside strict
            # environments keep the historical unscoped behaviour for tests and
            # local tooling; staging/production must never share cached prompts.
            return None if strict else messages
        tenant_id = str(context.tenant_id or "").strip()
        owner_id = str(context.owner_id or "").strip()
        if strict and not tenant_id:
            return None
        if not tenant_id and not owner_id:
            return None if strict else messages
        # Include both identifiers: tenant prevents cross-org collisions and
        # owner keeps one user's prompts from being replayed to a colleague.
        messages.append(
            {
                "role": "system",
                "content": f"tenant_scope:tenant={tenant_id or '-'};owner={owner_id or '-'}",
            }
        )
        return messages

    def _get_request_payload(
        self,
        input_: Any,
        *,
        stop: list[str] | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        payload = super()._get_request_payload(input_, stop=stop, **kwargs)
        payload["extra_body"] = _merge_runtime_spend_metadata(payload.get("extra_body"))
        return payload

    def _should_use_cache(self, kwargs: dict[str, Any]) -> bool:
        # Streaming-only models still serve complete responses through
        # ``invoke``/``ainvoke`` (finalize synthesis). Extra invocation kwargs
        # mean tools / structured output / stop sequences, whose response is
        # not a plain string and must never be replayed from this cache.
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

    def _stream(self, *args: object, **kwargs: Any) -> Iterator[ChatGenerationChunk]:
        """Apply live breaker routing to every streaming call.

        ``astream_events`` bypasses ``invoke``/``ainvoke``, so evaluating the
        breaker only there would leave singleton streaming agents pinned to
        whichever model was selected when the graph was built.
        """
        from_ctx, _ = self._resolve_breaker_route()
        kwargs = self._apply_runtime_breaker(kwargs)
        token = None if from_ctx else _breaker_route_var.set((id(self), kwargs.get("model")))
        try:
            yield from super()._stream(*args, **kwargs)
        finally:
            _reset_breaker_route(token)

    async def _astream(
        self, *args: object, **kwargs: Any
    ) -> AsyncIterator[ChatGenerationChunk]:
        """Async streaming counterpart of :meth:`_stream`."""
        from_ctx, _ = self._resolve_breaker_route()
        kwargs = await self._apply_runtime_breaker_async(kwargs)
        token = None if from_ctx else _breaker_route_var.set((id(self), kwargs.get("model")))
        try:
            async for chunk in super()._astream(*args, **kwargs):
                yield chunk
        finally:
            _reset_breaker_route(token)


class TokenMetricsCallbackHandler(AsyncCallbackHandler):
    """Tracks tokens and estimated cost per model alias into Prometheus metrics.

    Supports sync invoke, async ainvoke and streamed calls. Providers that do
    not return token usage (common for streaming) are estimated from character
    counts (~4 chars/token) so cost is still observable.
    """

    def __init__(self, model_alias: str) -> None:
        super().__init__()
        self.model_alias = model_alias
        self._bounded_alias = _bounded_alias(model_alias)
        # Per-run counters and spans: model instances are shared across concurrent requests.
        self._prompt_chars_by_run: dict[str, int] = {}
        self._completion_chars_by_run: dict[str, int] = {}
        self._spans_by_run: dict[str, Any] = {}
        self._completion_start_by_run: dict[str, str] = {}
        self._messages_by_run: dict[str, list[dict[str, str]]] = {}
        self._lock = threading.Lock()
        self._prompt_chars = 0
        self._completion_chars = 0

    def _consume_chars(self, run_id: str | None) -> tuple[int, int]:
        key = str(run_id or "default")
        with self._lock:
            prompt = self._prompt_chars_by_run.pop(key, 0)
            completion = self._completion_chars_by_run.pop(key, 0)
        return prompt, completion

    def _start_run_span(
        self,
        run_id: object,
        *,
        input_messages: list[dict[str, str]] | None = None,
    ) -> None:
        """Open a child ``llm.chat`` span attached to the current parent span."""
        key = str(run_id or "default")
        stale_span: Any = None
        new_span: Any = None
        cfg = get_settings()
        hide_io = bool(getattr(cfg, "otel_hide_llm_io", True)) or is_strict_env(cfg)
        try:
            from opentelemetry import trace as otel_trace

            tracer = otel_trace.get_tracer("agentic-llm")
            candidate = tracer.start_span("llm.chat")
            if candidate.is_recording():
                candidate.set_attribute("langfuse.observation.type", "generation")
                candidate.set_attribute("gen_ai.operation.name", "chat")
                candidate.set_attribute("gen_ai.provider.name", "openai")
                candidate.set_attribute("gen_ai.system", "openai")
                candidate.set_attribute("gen_ai.request.model", self.model_alias)
                candidate.set_attribute("langsmith.span.kind", "llm")
                new_span = candidate
            else:
                candidate.end()
        except Exception as exc:  # pragma: no cover - telemetry must never break LLM calls
            logger.debug("LLM child span creation skipped: %s", exc)
        with self._lock:
            stale_span = self._spans_by_run.pop(key, None)
            self._completion_start_by_run.pop(key, None)
            self._messages_by_run.pop(key, None)
            if new_span is not None:
                if len(self._spans_by_run) >= 256:
                    oldest_key = next(iter(self._spans_by_run))
                    evicted = self._spans_by_run.pop(oldest_key, None)
                    self._completion_start_by_run.pop(oldest_key, None)
                    self._messages_by_run.pop(oldest_key, None)
                    if evicted is not None:
                        with contextlib.suppress(Exception):
                            evicted.end()
                self._spans_by_run[key] = new_span
            if not hide_io and input_messages:
                self._messages_by_run[key] = input_messages
        if stale_span is not None:
            with contextlib.suppress(Exception):
                stale_span.end()

    def _pop_run_telemetry(
        self, run_id: object
    ) -> tuple[Any | None, str | None, list[dict[str, str]] | None]:
        key = str(run_id or "default")
        with self._lock:
            span = self._spans_by_run.pop(key, None)
            completion_start = self._completion_start_by_run.pop(key, None)
            messages = self._messages_by_run.pop(key, None)
        return span, completion_start, messages

    @staticmethod
    def _serialize_chat_messages(messages: list[list[BaseMessage]]) -> list[dict[str, str]]:
        """Convert LangChain messages to Langfuse-friendly role/content dicts."""
        serialized: list[dict[str, str]] = []
        for batch in messages:
            for msg in batch:
                role = str(getattr(msg, "type", "user") or "user")
                if role == "human":
                    role = "user"
                elif role == "ai":
                    role = "assistant"
                serialized.append({"role": role, "content": str(msg.content)[:4096]})
        return serialized

    @staticmethod
    def _serialize_completions(response: LLMResult) -> list[dict[str, str]]:
        """Convert LLMResult generations to role/content dicts for dev-only tracing."""
        outputs: list[dict[str, str]] = []
        for gen_list in response.generations or []:
            for gen in gen_list:
                text = getattr(gen, "text", "") or ""
                msg = getattr(gen, "message", None)
                if not text and msg is not None:
                    text = str(getattr(msg, "content", "") or "")
                outputs.append({"role": "assistant", "content": str(text)[:4096]})
        return outputs

    @staticmethod
    def _extract_observed_model(response: LLMResult) -> str:
        """Inspect LLMResult metadata for the backend model name returned by LiteLLM."""
        if response.llm_output:
            model_name = response.llm_output.get("model_name") or response.llm_output.get("model")
            if model_name:
                return str(model_name).strip()
        for gen_list in response.generations or []:
            for gen in gen_list:
                info = getattr(gen, "generation_info", None) or {}
                if isinstance(info, dict) and (info.get("model_name") or info.get("model")):
                    return str(info.get("model_name") or info.get("model")).strip()
                msg = getattr(gen, "message", None)
                meta = getattr(msg, "response_metadata", None) if msg is not None else None
                if isinstance(meta, dict) and (meta.get("model_name") or meta.get("model")):
                    return str(meta.get("model_name") or meta.get("model")).strip()
        return ""

    @staticmethod
    def _is_proxy_fallback(requested_alias: str, observed_model: str) -> bool:
        """Return True if LiteLLM silently served a backup/downgraded model for an alias."""
        if not observed_model or requested_alias == _FALLBACK_ALIAS:
            return False
        obs = observed_model.strip().lower()
        if any(tok in obs for tok in (_FALLBACK_ALIAS, "llama-server", "llama-chat-backup")):
            return True
        return bool(requested_alias in {"reasoning-llm", "coding-llm"} and any(tok in obs for tok in ("fast-llm", "qwen2.5-14b", "14b-instruct")))

    def _record_success(self, response: LLMResult, run_id: str | None = None) -> None:
        observed_model = self._extract_observed_model(response)
        route_ctx = _breaker_route_var.get()
        client_routed_to_fallback = route_ctx is not None and route_ctx[1] is not None
        if self._is_proxy_fallback(self.model_alias, observed_model):
            bounded_obs = observed_model[:64]
            MODEL_PROXY_FALLBACK_TOTAL.labels(
                requested_alias=self._bounded_alias,
                observed_model=bounded_obs,
            ).inc()
            # A fallback response is not fresh evidence that the primary is
            # still failing when the breaker already routed this call to backup.
            # When sent to the primary (CLOSED, or the single HALF_OPEN probe),
            # a silent proxy fallback means the primary is unhealthy.
            state = _circuit_breaker.current_state(self.model_alias)
            if not client_routed_to_fallback and state in {"CLOSED", "HALF_OPEN"}:
                _circuit_breaker.record_failure(self.model_alias)
            logger.warning(
                "LiteLLM server-side fallback detected: requested_alias='%s' served by '%s'.",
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
        run_span, completion_start_time, input_messages = self._pop_run_telemetry(run_id)
        try:
            from opentelemetry import trace as otel_trace

            from src.agentic.observability.genai_conventions import set_genai_span_attributes

            cfg = get_settings()
            hide_io = bool(getattr(cfg, "otel_hide_llm_io", True)) or is_strict_env(cfg)
            target_span = run_span if run_span is not None else otel_trace.get_current_span()
            exec_ctx = get_tool_execution_context()
            completions = (
                self._serialize_completions(response) if not hide_io else None
            )
            set_genai_span_attributes(
                target_span,
                operation="chat",
                provider="openai",
                request_model=self.model_alias,
                response_model=observed_model or self.model_alias,
                input_tokens=prompt_tokens,
                output_tokens=completion_tokens,
                cost_usd=provider_cost_usd,
                fallback_used=bool(
                    client_routed_to_fallback
                    or self._is_proxy_fallback(self.model_alias, observed_model)
                ),
                agent_name=exec_ctx.agent_name if exec_ctx is not None else None,
                user_id=exec_ctx.owner_id if exec_ctx is not None else None,
                tenant_id=exec_ctx.tenant_id if exec_ctx is not None else None,
                run_kind="llm",
                completion_start_time=completion_start_time,
                prompts=input_messages if not hide_io else None,
                completions=completions,
                settings=cfg,
            )
        except Exception as exc:  # pragma: no cover - telemetry must never break LLM calls
            logger.debug("GenAI span attribute enrichment skipped: %s", exc)
        finally:
            if run_span is not None:
                with contextlib.suppress(Exception):
                    run_span.end()

    def _record_error(self, error: BaseException) -> None:
        """Trip the shared breaker from real provider failures (5xx/connection), ignoring 4xx client errors."""
        status = getattr(error, "status_code", None) or getattr(error, "http_status", None)
        client_error = status in {400, 401, 403, 404, 409, 422, 429}
        class_name = type(error).__name__.lower()
        if not client_error and any(
            m in class_name for m in ("badrequest", "notfound", "permission", "unauthorized", "validation")
        ):
            client_error = True
        if client_error:
            logger.debug("Client error on alias '%s'; not tripping breaker: %s", self.model_alias, type(error).__name__)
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
        cfg = get_settings()
        hide_io = bool(getattr(cfg, "otel_hide_llm_io", True)) or is_strict_env(cfg)
        input_messages = (
            [{"role": "user", "content": p[:4096]} for p in prompts] if not hide_io else None
        )
        self._start_run_span(key, input_messages=input_messages)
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
        cfg = get_settings()
        hide_io = bool(getattr(cfg, "otel_hide_llm_io", True)) or is_strict_env(cfg)
        input_messages = self._serialize_chat_messages(messages) if not hide_io else None
        self._start_run_span(key, input_messages=input_messages)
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
        # Signature matches AsyncCallbackHandler/LLMManagerMixin; token may be
        # a structured list for some providers.
        key = str(run_id or "default")
        with self._lock:
            if key not in self._completion_start_by_run:
                self._completion_start_by_run[key] = (
                    datetime.now(UTC).isoformat().replace("+00:00", "Z")
                )
            self._completion_chars_by_run[key] = (
                self._completion_chars_by_run.get(key, 0)
                + (len(token) if isinstance(token, str) else len(str(token)))
            )
        return _AwaitableNone()

    def on_llm_end(self, response: LLMResult, **kwargs: Any) -> Any:
        self._record_success(response, kwargs.get("run_id"))
        return _AwaitableNone()

    def on_llm_error(self, error: BaseException, **kwargs: Any) -> Any:
        # Error callbacks do not receive on_llm_end; release per-run buffers
        # and close the child span so a long-lived shared model never leaks.
        run_id = kwargs.get("run_id")
        self._consume_chars(run_id)
        run_span, _, _ = self._pop_run_telemetry(run_id)
        if run_span is not None:
            try:
                from opentelemetry import trace as otel_trace

                err_type = type(error).__name__
                run_span.set_attribute("error.type", err_type)
                run_span.set_attribute("langfuse.observation.level", "ERROR")
                run_span.set_attribute("langfuse.observation.status_message", err_type)
                run_span.set_status(otel_trace.StatusCode.ERROR, err_type)
            except Exception as exc:  # pragma: no cover
                logger.debug("LLM error span update skipped: %s", exc)
            finally:
                with contextlib.suppress(Exception):
                    run_span.end()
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

    import socket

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
    """Dynamically resets circuit breaker and model gateway state on config reload."""
    global _circuit_breaker, _llm_instance_cache_settings
    with _circuit_breaker._lock:
        _circuit_breaker.failures.clear()
        _circuit_breaker.last_failure_time.clear()
        _circuit_breaker.state.clear()
        _circuit_breaker.trip_count.clear()
        _circuit_breaker.probe_in_flight.clear()
        _circuit_breaker.probe_deadline.clear()
    with _socket_cache_lock:
        _socket_cache.clear()
    with _llm_instance_cache_lock:
        _llm_instance_cache.clear()
        _llm_instance_cache_settings = None
    logger.info(
        "ModelCircuitBreaker, gateway socket cache, and LLM client cache reset during config reload."
    )


def get_llm(
    alias: str = "reasoning-llm",
    temperature: float = 0.2,
    streaming: bool = False,
    timeout: float | None = None,
    **kwargs: Any,
) -> BaseChatModel:
    """Instantiate an OpenAI-compatible ``ChatOpenAI`` client pointing to the LiteLLM Proxy.

    Note: This platform does NOT use the ``litellm`` Python SDK; it talks to
    the LiteLLM Proxy HTTP gateway (``settings.litellm_base_url``) via
    ``langchain_openai.ChatOpenAI``.

    Aliases:
    - 'reasoning-llm': High-capacity model for Supervisor, Planning, Reflection, RAG.
    - 'fast-llm': Fast, low-latency model for ChatAgent.
    - 'coding-llm': Code generation & debugging model for CodingAgent.
    - 'guardrail-llm': Dedicated semantic safety judge with an isolated budget.

    All traffic (including circuit-breaker fallback) goes through the LiteLLM
    Proxy. The gateway never removes or rewrites SystemMessages, so planner
    system prompts survive with KV-cache prefix optimization enabled or
    disabled. For LangGraph ``astream_events`` streaming, callers must pass
    ``streaming=True`` here.

    The returned model always targets the requested alias. Circuit-breaker
    routing is evaluated on every invocation (graph factories cache one model
    instance per process), so a breaker that is OPEN or HALF_OPEN at graph
    build time cannot pin the agent to the fallback model forever.

    Model instances are cached per immutable construction input so per-request
    graph nodes (planner/reflector/finalize) reuse pooled HTTP clients and
    callback handlers. Per-request billing metadata is still merged live on
    every request payload, and the retry budget is part of the cache key.
    Callers supplying custom callbacks bypass the cache to preserve handler
    isolation.
    """
    global _llm_instance_cache_settings
    settings = get_settings()

    # Map aliases to model identifiers configured in LiteLLM router
    model_name_map = {
        "reasoning-llm": settings.default_reasoning_model,
        "fast-llm": settings.default_fast_model,
        "coding-llm": settings.default_coding_model,
    }

    model_name = model_name_map.get(alias, alias)
    base_url = settings.litellm_base_url
    api_key = settings.litellm_api_key

    requested_alias = alias

    # Provider timeout and retry budget are explicit settings, not environment
    # heuristics, so tests and production exercise the same code path.
    effective_timeout = (
        timeout if timeout is not None else float(settings.llm_request_timeout_seconds)
    )
    active_budget = get_retry_budget()
    configured_retries = int(settings.llm_max_retries)
    max_retries = min(
        configured_retries,
        active_budget.remaining if active_budget is not None else configured_retries,
    )
    # Hard generation ceiling from settings; never let a caller silently drop it.
    effective_max_tokens = int(kwargs.pop("max_tokens", settings.max_output_tokens))

    # Include KV-cache and token tracking callbacks. Callers that supply their
    # own callbacks bypass the process cache so handlers stay request-scoped.
    caller_callbacks = list(kwargs.pop("callbacks", []) or [])
    callbacks = [*caller_callbacks, TokenMetricsCallbackHandler(model_alias=alias)]

    default_headers = get_kv_cache_headers() if settings.enable_kv_cache_prefix_optimization else {}
    if "extra_headers" in kwargs:
        default_headers.update(kwargs.pop("extra_headers"))

    # LiteLLM persists this request metadata in spend logs.  Protected billing
    # dimensions always come from the verified A2A/JWT execution context and
    # overwrite same-named values supplied by internal callers.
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
        f"Resolved LLM alias '{alias}' -> model='{model_name}' at base_url='{base_url}' (timeout={effective_timeout}s)"
    )

    # ChatOpenAI aliases max_tokens -> max_completion_tokens in newer
    # langchain-openai releases, so build the kwargs dynamically to keep the
    # configured ceiling explicit without tripping strict mypy call-arg checks.
    chat_model_kwargs: dict[str, Any] = {
        "model": model_name,
        "base_url": base_url,
        "api_key": SecretStr(api_key),
        "temperature": temperature,
        "streaming": streaming,
        "timeout": effective_timeout,
        "max_tokens": effective_max_tokens,
        "max_retries": max_retries,
        "callbacks": callbacks,
        "default_headers": default_headers,
        "extra_body": extra_body,
    }
    if streaming and "stream_usage" not in kwargs:
        chat_model_kwargs["stream_usage"] = True
    if "http_client" not in kwargs:
        chat_model_kwargs["http_client"] = _get_sync_http_client()
    if "http_async_client" not in kwargs:
        async_http = _get_async_http_client()
        if async_http is not None:
            chat_model_kwargs["http_async_client"] = async_http

    cacheable = not caller_callbacks
    cache_key: tuple[Any, ...] | None = None
    if cacheable:
        cache_key = (
            _PromptCachedChatOpenAI,
            requested_alias,
            model_name,
            base_url,
            api_key,
            float(temperature),
            bool(streaming),
            float(effective_timeout),
            int(effective_max_tokens),
            int(max_retries),
            bool(settings.enable_prompt_cache),
            _freeze_cache_key(default_headers),
            _freeze_cache_key(_extra_body_cache_identity(extra_body)),
            _freeze_cache_key(kwargs),
            id(chat_model_kwargs.get("http_client")),
            id(chat_model_kwargs.get("http_async_client")),
        )
        with _llm_instance_cache_lock:
            if settings is not _llm_instance_cache_settings:
                _llm_instance_cache.clear()
                _llm_instance_cache_settings = settings
            cached_llm = _llm_instance_cache.get(cache_key)
        if cached_llm is not None:
            LLM_CLIENT_CACHE_TOTAL.labels(result="hit").inc()
            return cached_llm

    llm = _PromptCachedChatOpenAI(**chat_model_kwargs, **kwargs)
    # Keep the raw requested alias: metric cardinality is bounded separately by
    # ``_bounded_alias`` inside the callback. Mapping guardrail/custom aliases
    # to ``other`` here would share one cache namespace and one breaker bucket.
    llm._cache_alias = requested_alias
    llm._breaker_alias = requested_alias
    llm._cache_enabled = settings.enable_prompt_cache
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
