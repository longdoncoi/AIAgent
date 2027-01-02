"""Unified ModelGateway: litellm.Router + single CircuitBreaker + BudgetGuard + Caches + Billing."""

from __future__ import annotations

import hashlib
import json
import logging
import time
from collections.abc import AsyncIterator, Sequence
from typing import Any

from src.agentic.domain.config import LLMConfig
from src.agentic.domain.context import get_execution_context
from src.agentic.infrastructure.llm.budget import BudgetGuard
from src.agentic.infrastructure.llm.cache import (
    MultiTierPromptCache,
    SemanticCache,
    build_kv_prefix_headers,
)
from src.agentic.infrastructure.llm.pricing import (
    PricingResolver,
    bounded_alias,
    extract_provider_cost,
)
from src.agentic.infrastructure.observability.metrics import (
    CIRCUIT_OPEN_GAUGE,
    COST_ALLOCATION_TOTAL,
    COST_BILLING_TOTAL,
    MODEL_PROXY_FALLBACK_TOTAL,
    TOKEN_COST_TOTAL,
    TOKENS_TOTAL,
    TTFT_DURATION,
    bound_label,
)
from src.agentic.infrastructure.resilience import CircuitBreaker, retry_async
from src.agentic.ports.llm import EmbeddingProtocol
from src.agentic.ports.storage import BillingLedgerProtocol, BillingRecord

logger = logging.getLogger(__name__)


class ModelGateway:
    """Single clean LLM entry point (replaces 3 stacked wrappers in v1)."""

    def __init__(
        self,
        *,
        router: Any,
        config: LLMConfig,
        environment: str,
        budget: BudgetGuard,
        pricing: PricingResolver,
        billing: BillingLedgerProtocol,
        prompt_cache: MultiTierPromptCache,
        semantic_cache: SemanticCache,
        embeddings: EmbeddingProtocol | None = None,
    ) -> None:
        self._router = router
        self._config = config
        self._env = environment
        self._budget = budget
        self._pricing = pricing
        self._billing = billing
        self._prompt_cache = prompt_cache
        self._semantic_cache = semantic_cache
        self._embeddings = embeddings
        self._breaker = CircuitBreaker(
            failure_threshold=3,
            cooldown_seconds=30.0,
            on_state_change=lambda target, is_open: CIRCUIT_OPEN_GAUGE.labels(
                subsystem="llm", target=bounded_alias(target)
            ).set(1 if is_open else 0),
        )

    @property
    def raw_router(self) -> Any:
        """Expose managed litellm.Router for thin LangChain BaseChatModel adapters."""
        return self._router

    def _effective_alias(self, alias: str) -> tuple[str, bool]:
        if alias != self._config.fallback_model and not self._breaker.allow(alias):
            MODEL_PROXY_FALLBACK_TOTAL.labels(
                model_alias=bounded_alias(alias),
                fallback_alias=bounded_alias(self._config.fallback_model),
            ).inc()
            return self._config.fallback_model, True
        return alias, False

    async def _meter(
        self,
        *,
        alias: str,
        prompt_tokens: int,
        completion_tokens: int,
        provider_cost: float | None,
        tenant_id: str,
        department: str,
    ) -> None:
        b_alias = bounded_alias(alias)
        if prompt_tokens:
            TOKENS_TOTAL.labels(model_alias=b_alias, token_type="prompt").inc(prompt_tokens)
        if completion_tokens:
            TOKENS_TOTAL.labels(model_alias=b_alias, token_type="completion").inc(completion_tokens)

        est_cost, _ = self._pricing.resolve(
            alias=alias, prompt_tokens=prompt_tokens, completion_tokens=completion_tokens
        )
        TOKEN_COST_TOTAL.labels(model_alias=b_alias, token_type="total").inc(est_cost)
        b_client = bound_label("client_id", tenant_id)
        b_dept = bound_label("department", department)
        COST_ALLOCATION_TOTAL.labels(
            client_id=b_client,
            department=b_dept,
            env=self._env,
        ).inc(est_cost)

        resolved_cost, source = self._pricing.resolve(
            alias=alias,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            provider_cost_usd=provider_cost,
        )
        if source in {"provider", "tariff"}:
            COST_BILLING_TOTAL.labels(
                client_id=b_client,
                department=b_dept,
                env=self._env,
            ).inc(resolved_cost)
        await self._budget.record_spend(alias, resolved_cost)
        await self._billing.record(
            BillingRecord(
                tenant_id=tenant_id,
                department=department,
                environment=self._env,
                model_alias=b_alias,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                total_cost_usd=resolved_cost,
                cost_source=source,
            )
        )

    @staticmethod
    def _semantic_context_hash(messages: Sequence[dict[str, object]]) -> str:
        # Hash all prior messages (system prompt + conversation history) so semantic
        # cache hits can NEVER cross distinct system instructions or chat turns.
        prefix = list(messages[:-1]) if len(messages) > 1 else []
        encoded = json.dumps(prefix, sort_keys=True, ensure_ascii=False, default=str)
        return hashlib.sha256(encoded.encode("utf-8")).hexdigest()

    async def complete_text(
        self,
        alias: str,
        messages: Sequence[dict[str, object]],
        *,
        temperature: float = 0.0,
        max_tokens: int | None = None,
        tenant_id: str | None = None,
        owner_id: str | None = None,
        domain: str = "general",
    ) -> str:
        ctx = get_execution_context()
        eff_tenant = tenant_id or (ctx.tenant_id if ctx else "default")
        eff_owner = owner_id or (ctx.owner_id if ctx else "system")
        eff_dept = ctx.principal.department if ctx else "unknown"
        agent = ctx.agent_name if ctx else "supervisor"

        # 1. Exact L1/L2 prompt cache (always isolated by alias, messages, temp, tenant, owner).
        cache_key = self._prompt_cache.make_key(
            alias=alias, messages=messages, temperature=temperature, tenant_id=eff_tenant, owner_id=eff_owner
        )
        cached = await self._prompt_cache.get(cache_key, temperature=temperature)
        if cached is not None:
            return cached

        # 2. Optional semantic cache — skipped for control/judge aliases and multi-turn replies.
        query_vec: list[float] | None = None
        ctx_hash = self._semantic_context_hash(messages)
        allow_semantic = (
            self._embeddings is not None
            and self._config.enable_semantic_cache
            and temperature <= 0.3
            and bool(messages)
            and alias != self._config.guardrail_model
            and sum(1 for m in messages if str(m.get("role", "")) == "user") == 1
        )
        if allow_semantic and self._embeddings is not None:
            last_content = str(messages[-1].get("content", "")).strip()
            if len(last_content) >= 12:
                try:
                    vecs = await self._embeddings.embed_texts([last_content])
                    query_vec = vecs[0] if vecs else None
                except Exception:
                    logger.debug("Semantic cache embedding lookup skipped", exc_info=True)
                if query_vec:
                    sem_hit = self._semantic_cache.lookup(
                        tenant_id=eff_tenant,
                        owner_id=eff_owner,
                        alias=alias,
                        context_hash=ctx_hash,
                        domain=domain,
                        query_embedding=query_vec,
                    )
                    if sem_hit is not None:
                        return sem_hit

        target_alias, is_fallback = self._effective_alias(alias)
        await self._budget.check(target_alias, is_fallback=is_fallback)
        headers = build_kv_prefix_headers(
            tenant_id=eff_tenant, agent_name=agent, enabled=self._config.enable_kv_prefix_headers
        )
        try:
            async def _call() -> Any:
                return await self._router.acompletion(
                    model=target_alias,
                    messages=list(messages),
                    temperature=temperature,
                    max_tokens=max_tokens or self._config.max_output_tokens,
                    timeout=self._config.request_timeout_seconds,
                    extra_headers=headers or None,
                )

            response = await retry_async(_call, max_attempts=max(1, self._config.max_retries + 1))
            self._breaker.record_success(target_alias)
        except Exception:
            self._breaker.record_failure(target_alias)
            raise

        text = str(response.choices[0].message.content or "")
        usage = getattr(response, "usage", None)
        p_tok = int(getattr(usage, "prompt_tokens", 0) or 0)
        c_tok = int(getattr(usage, "completion_tokens", 0) or 0)
        await self._meter(
            alias=target_alias,
            prompt_tokens=p_tok,
            completion_tokens=c_tok,
            provider_cost=extract_provider_cost(response),
            tenant_id=eff_tenant,
            department=eff_dept,
        )
        await self._prompt_cache.set(cache_key, text, temperature=temperature)
        if query_vec:
            self._semantic_cache.store(
                tenant_id=eff_tenant,
                owner_id=eff_owner,
                alias=alias,
                context_hash=ctx_hash,
                domain=domain,
                query_embedding=query_vec,
                answer=text,
            )
        return text

    async def stream_text(
        self,
        alias: str,
        messages: Sequence[dict[str, object]],
        *,
        temperature: float = 0.0,
        max_tokens: int | None = None,
        tenant_id: str | None = None,
        owner_id: str | None = None,
    ) -> AsyncIterator[str]:
        ctx = get_execution_context()
        eff_tenant = tenant_id or (ctx.tenant_id if ctx else "default")
        eff_dept = ctx.principal.department if ctx else "unknown"
        agent = ctx.agent_name if ctx else "supervisor"

        target_alias, is_fallback = self._effective_alias(alias)
        await self._budget.check(target_alias, is_fallback=is_fallback)
        headers = build_kv_prefix_headers(
            tenant_id=eff_tenant, agent_name=agent, enabled=self._config.enable_kv_prefix_headers
        )
        started = time.monotonic()
        first_seen = False
        prompt_tokens = 0
        completion_tokens = 0
        provider_cost: float | None = None
        try:
            stream = await self._router.acompletion(
                model=target_alias,
                messages=list(messages),
                temperature=temperature,
                max_tokens=max_tokens or self._config.max_output_tokens,
                stream=True,
                stream_options={"include_usage": True},
                timeout=self._config.request_timeout_seconds,
                extra_headers=headers or None,
            )
            async for chunk in stream:
                choices = getattr(chunk, "choices", None) or []
                if choices:
                    delta = getattr(choices[0], "delta", None)
                    piece = getattr(delta, "content", None) if delta is not None else None
                    if piece:
                        if not first_seen:
                            first_seen = True
                            TTFT_DURATION.labels(model_alias=bounded_alias(target_alias)).observe(
                                time.monotonic() - started
                            )
                        yield str(piece)
                usage = getattr(chunk, "usage", None)
                if usage is not None:
                    prompt_tokens = int(getattr(usage, "prompt_tokens", prompt_tokens) or prompt_tokens)
                    completion_tokens = int(
                        getattr(usage, "completion_tokens", completion_tokens) or completion_tokens
                    )
                cost = extract_provider_cost(chunk)
                if cost is not None:
                    provider_cost = cost
            self._breaker.record_success(target_alias)
        except Exception:
            self._breaker.record_failure(target_alias)
            raise
        finally:
            if prompt_tokens or completion_tokens:
                await self._meter(
                    alias=target_alias,
                    prompt_tokens=prompt_tokens,
                    completion_tokens=completion_tokens,
                    provider_cost=provider_cost,
                    tenant_id=eff_tenant,
                    department=eff_dept,
                )

    async def aclose(self) -> None:
        return None
