"""Clean compatibility bridge wiring evals/* directly to AIAgent v2 modules."""

from __future__ import annotations

import asyncio
import json
import os
import sys
from functools import lru_cache
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from langchain_core.messages import AIMessage

from src.agentic.application.container import AppContainer, build_container
from src.agentic.domain.config import Settings, load_settings
from src.agentic.domain.context import ExecutionContext, Principal
from src.agentic.domain.errors import GuardrailViolationError
from src.agentic.domain.models import Plan, Step
from src.agentic.infrastructure.security.guardrails import GuardrailsService
from src.agentic.infrastructure.security.policy import PolicyManager
from src.agentic.infrastructure.security.redaction import redact_pii, redact_secrets


class GuardrailViolation(GuardrailViolationError):
    """Compat subclass exposing ``.rule`` matching legacy eval/red-team callers."""

    @property
    def rule(self) -> str:
        return str(self.detail.get("category", self.code))


def redact_credentials(text: str) -> str:
    """Redact credentials/secrets via v2 security redactor."""
    return str(redact_secrets(text))


class _EvalSettingsCompat:
    """Lightweight attribute view mapping legacy flat eval settings onto v2 nested Settings."""

    def __init__(self, inner: Settings) -> None:
        self._inner = inner

    @property
    def raw(self) -> Settings:
        return self._inner

    @property
    def environment(self) -> str:
        return self._inner.environment

    @property
    def is_production(self) -> bool:
        return self._inner.environment == "production"

    @property
    def is_strict_environment(self) -> bool:
        return self._inner.is_strict

    @property
    def project_root(self) -> Any:
        return self._inner.project_root

    @property
    def policies_path(self) -> Any:
        return self._inner.policies_path

    @property
    def litellm_config_path(self) -> Any:
        return self._inner.litellm_config_path

    @property
    def litellm_base_url(self) -> str:
        return os.environ.get("LITELLM_BASE_URL", "inprocess://litellm-router")

    @property
    def litellm_api_key(self) -> str:
        return os.environ.get("LITELLM_API_KEY", "inprocess")

    @property
    def llama_embed_base_url(self) -> str:
        return os.environ.get("EMBEDDING_API_BASE", os.environ.get("LLAMA_EMBED_BASE_URL", "http://localhost:8081/v1"))

    @property
    def eval_generator_model(self) -> str:
        return os.environ.get("EVAL_GENERATOR_MODEL", self._inner.llm.default_fast_model)

    @property
    def eval_judge_model(self) -> str:
        return os.environ.get("EVAL_JUDGE_MODEL", self._inner.llm.default_reasoning_model)

    @property
    def eval_require_distinct_judge(self) -> bool:
        return True

    @property
    def eval_max_concurrency(self) -> int:
        return int(os.environ.get("EVAL_MAX_CONCURRENCY", "4"))

    @property
    def eval_max_retries(self) -> int:
        return int(os.environ.get("EVAL_MAX_RETRIES", "3"))

    @property
    def eval_profile(self) -> str:
        raw = os.environ.get("EVAL_PROFILE", "full").strip().lower()
        return raw if raw in {"core", "full"} else "full"

    @property
    def enable_qdrant(self) -> bool:
        return self._inner.rag.enable_qdrant

    @property
    def qdrant_host(self) -> str:
        return self._inner.rag.qdrant_host

    @property
    def qdrant_port(self) -> int:
        return self._inner.rag.qdrant_port

    @property
    def eval_smoke_sample_timeout_seconds(self) -> float:
        return 15.0

    @property
    def eval_release_sample_timeout_seconds(self) -> float:
        return 180.0

    @property
    def eval_release_stage_timeout_seconds(self) -> float:
        return 1800.0

    @property
    def promptfoo_bin(self) -> str:
        return os.environ.get("PROMPTFOO_BIN", "")

    @property
    def promptfoo_docker_image(self) -> str:
        return os.environ.get("PROMPTFOO_DOCKER_IMAGE", "")

    @property
    def promptfoo_enabled_in_release(self) -> bool:
        return True

    @property
    def default_fast_model(self) -> str:
        return self._inner.llm.default_fast_model

    @property
    def default_reasoning_model(self) -> str:
        return self._inner.llm.default_reasoning_model

    @property
    def default_embedding_model(self) -> str:
        return self._inner.llm.default_embedding_model

    @property
    def rag_default_tenant_id(self) -> str:
        return os.environ.get("RAG_DEFAULT_TENANT_ID", "public")

    @property
    def rag_rbac_strict(self) -> bool:
        return self._inner.rag.enforce_rbac or self._inner.is_strict

    @property
    def require_embedding_service(self) -> bool:
        return self._inner.rag.require_embedding_service

    @property
    def require_neural_reranker(self) -> bool:
        return self._inner.rag.require_neural_reranker

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)


@lru_cache
def get_eval_container() -> AppContainer:
    return build_container(load_settings())


def get_settings() -> _EvalSettingsCompat:
    return _EvalSettingsCompat(load_settings())


def get_policy_manager() -> PolicyManager:
    return get_eval_container().policy


class _EvalGuardrailsCompat:
    def __init__(self, inner: GuardrailsService) -> None:
        self._inner = inner

    def sanitize_input(self, text: str) -> str:
        flags = self._inner._scan_regex(text)
        for flag in flags:
            if flag.blocked:
                raise GuardrailViolation(flag.message, category=flag.category)
        return str(redact_pii(text))

    async def asanitize_input(self, text: str) -> str:
        try:
            return (await self._inner.check_input(text)).text
        except GuardrailViolationError as exc:
            raise GuardrailViolation(exc.message, category=str(exc.detail.get("category", "policy"))) from exc

    def sanitize_output(self, text: str) -> str:
        return self._inner.sanitize_output(text).text

    def validate_tool_input(self, tool_name: str, args: dict[str, Any] | str) -> str:
        payload = json.dumps(args, ensure_ascii=False) if isinstance(args, dict) else str(args)
        flags = self._inner.scan_tool_input(payload)
        for flag in flags:
            if flag.blocked:
                raise GuardrailViolation(flag.message, category=str(flag.category or tool_name))
        return str(redact_pii(payload))


def get_guardrails() -> _EvalGuardrailsCompat:
    cfg = load_settings()
    return _EvalGuardrailsCompat(GuardrailsService(cfg.safety, strict=cfg.is_strict))


class _EvalLLMCompat:
    """Thin adapter exposing ainvoke/invoke over v2 ModelGateway."""

    def __init__(self, model_alias: str, container: AppContainer) -> None:
        self._alias = model_alias
        self._container = container

    async def ainvoke(self, messages: Any, **_kwargs: Any) -> AIMessage:
        if self._container.llm is None:
            raise RuntimeError("ModelGateway is not initialized in eval container.")
        norm: list[dict[str, object]] = []
        if isinstance(messages, str):
            norm = [{"role": "user", "content": messages}]
        else:
            for m in messages:
                if isinstance(m, dict):
                    norm.append(dict(m))
                else:
                    role = getattr(m, "type", "user")
                    role = {"human": "user", "ai": "assistant"}.get(role, role)
                    norm.append({"role": role, "content": str(getattr(m, "content", m))})
        text = await self._container.llm.complete_text(self._alias, norm)
        return AIMessage(content=text)

    def invoke(self, messages: Any, **kwargs: Any) -> AIMessage:
        return asyncio.run(self.ainvoke(messages, **kwargs))

    def with_structured_output(self, schema: Any, **_kwargs: Any) -> Any:
        llm = self

        class _StructuredRunner:
            async def ainvoke(self, messages: Any, **kw: Any) -> Any:
                raw = (await llm.ainvoke(messages, **kw)).content
                text = str(raw).strip().removeprefix("```json").removeprefix("```").removesuffix("```").strip()
                if hasattr(schema, "model_validate_json"):
                    return schema.model_validate_json(text)
                return json.loads(text)

            def invoke(self, messages: Any, **kw: Any) -> Any:
                return asyncio.run(self.ainvoke(messages, **kw))

        return _StructuredRunner()


def get_llm(model_alias: str | None = None, **_kwargs: Any) -> _EvalLLMCompat:
    container = get_eval_container()
    return _EvalLLMCompat(model_alias or container.settings.llm.default_fast_model, container)


_EVAL_CONTAINER_READY = False


async def _ensure_eval_container_started(
    container: AppContainer,
    *,
    tenant_id: str,
    offline_smoke: bool = False,
) -> None:
    global _EVAL_CONTAINER_READY
    if _EVAL_CONTAINER_READY:
        return
    if offline_smoke:
        from src.agentic.application.services import RAGService
        from src.agentic.infrastructure.rag.cache import RAGRetrievalCache
        from src.agentic.infrastructure.rag.embedding import deterministic_dev_embedding
        from src.agentic.infrastructure.rag.llamaindex_chunker import LlamaIndexHierarchicalChunker
        from src.agentic.infrastructure.rag.qdrant_store import QdrantHybridStore
        from src.agentic.infrastructure.rag.reranker import CrossEncoderReranker

        class _LocalSmokeEmbedder:
            dimension = container.settings.llm.embedding_dim

            async def embed_texts(self, texts: Any) -> list[list[float]]:
                return [deterministic_dev_embedding(str(t), self.dimension) for t in texts]

        reranker = CrossEncoderReranker(required=False)
        reranker._mode = "lexical_heuristic"
        container.rag_service = RAGService(
            settings=container.settings,
            chunker=LlamaIndexHierarchicalChunker(
                parent_size=container.settings.rag.chunk_parent_size,
                child_size=container.settings.rag.chunk_child_size,
                overlap=container.settings.rag.chunk_overlap,
            ),
            vector_store=QdrantHybridStore(
                container.settings.rag.model_copy(update={"enable_qdrant": False, "qdrant_use_memory": True}),
                embedding_dim=container.settings.llm.embedding_dim,
            ),
            embeddings=_LocalSmokeEmbedder(),
            reranker=reranker,
            cache=RAGRetrievalCache(cache_redis=None, state_redis=None),
        )
    else:
        await container.start()
    if container.rag_service is not None and container.settings.rag.qdrant_use_memory:
        raw_dir = container.settings.project_root / "data" / "raw"
        if raw_dir.exists():
            paths = await asyncio.to_thread(
                lambda: [p for p in sorted(raw_dir.rglob("*")) if p.is_file() and p.suffix.lower() in {".md", ".txt"}]
            )
            for path in paths:
                text = await asyncio.to_thread(path.read_text, encoding="utf-8")
                await container.rag_service.ingest_text(
                    text=text, source_key=path.name, tenant_id=tenant_id
                )
    _EVAL_CONTAINER_READY = True


async def asearch_policy(
    query: str,
    *,
    tenant_id: str = "public",
    top_k: int = 5,
    force_heuristic_reranker: bool = False,
) -> str:
    container = get_eval_container()
    await _ensure_eval_container_started(
        container,
        tenant_id=tenant_id,
        offline_smoke=force_heuristic_reranker or not container.settings.rag.require_embedding_service,
    )
    if container.rag_service is None:
        return "No relevant enterprise documentation found."
    ctx = ExecutionContext(
        principal=Principal(subject="eval-runner", tenant_id=tenant_id),
        request_id="eval",
        turn_id="eval",
        thread_id="eval",
    )
    chunks, citations = await container.rag_service.retrieve(query, context=ctx, top_k=top_k)
    if not chunks:
        return "No relevant enterprise documentation found."
    body = "\n\n".join(c.text for c in chunks)
    return f"{body}\n\n{citations}" if citations else body


def get_rag_cache() -> Any:
    return get_eval_container().rag_cache


async def planner_node(state: dict[str, Any]) -> dict[str, Any]:
    """Deterministic v2 planner evaluation entrypoint."""
    query = str(state.get("user_query") or state.get("query") or "").strip()
    if not query:
        messages = state.get("messages") or []
        if messages:
            last = messages[-1]
            query = str(last.get("content", "") if isinstance(last, dict) else getattr(last, "content", "")).strip()
    query = query or "general question"
    from src.agentic.orchestration.supervisor import _heuristic_plan

    policy = get_policy_manager()
    raw_plan = _heuristic_plan(query)
    steps: list[Step] = []
    for item in raw_plan.steps:
        risk_raw = policy.get_tool_risk(item.tool_hint) if item.tool_hint else "low"
        risk = risk_raw if risk_raw in {"low", "medium", "high"} else "high"
        steps.append(Step.from_planner(item, risk_level=risk))  # type: ignore[arg-type]
    return {"plan": Plan(goal=raw_plan.goal, steps=steps)}


AgentState = dict[str, Any]


def is_langsmith_enabled() -> bool:
    return bool(get_eval_container().settings.obs.langsmith_api_key)


def get_langsmith_client() -> Any | None:
    return get_eval_container().langsmith._get_client()


def log_feedback(run_id: str, key: str, score: float, comment: str = "") -> bool:
    return get_eval_container().langsmith.log_feedback(
        run_id=run_id, key=key, score=score, comment=comment
    )


def sync_evaluation_dataset(
    name: str | None = None,
    examples: list[dict[str, object]] | None = None,
    *,
    dataset_name: str | None = None,
    description: str = "",
) -> str | None:
    del description
    resolved_name = dataset_name or name or "agentic-eval"
    return get_eval_container().langsmith.sync_dataset(name=resolved_name, examples=list(examples or []))


__all__ = [
    "AgentState",
    "GuardrailViolation",
    "asearch_policy",
    "get_guardrails",
    "get_langsmith_client",
    "get_llm",
    "get_policy_manager",
    "get_rag_cache",
    "get_settings",
    "is_langsmith_enabled",
    "log_feedback",
    "planner_node",
    "redact_credentials",
    "redact_pii",
    "sync_evaluation_dataset",
]
