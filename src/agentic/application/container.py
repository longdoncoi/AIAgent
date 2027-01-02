"""Single Composition Root (AppContainer) — replaces global providers.py & 143 lazy imports."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

from langgraph.checkpoint.base import BaseCheckpointSaver

from src.agentic.application.services import (
    AdminService,
    ApprovalService,
    ChatService,
    RAGService,
    RTBFService,
)
from src.agentic.domain.config import ServiceRole, Settings
from src.agentic.infrastructure.a2a.cards import AgentCardSpec, build_agent_card
from src.agentic.infrastructure.a2a.identity import A2AEnvelopeSigner, A2AEnvelopeVerifier
from src.agentic.infrastructure.a2a.inprocess import InProcessAgentRunner
from src.agentic.infrastructure.a2a.sdk_client import A2ARemoteAgentRunner
from src.agentic.infrastructure.a2a.task_store import A2ATaskStore
from src.agentic.infrastructure.llm.budget import BudgetGuard, BudgetPolicy
from src.agentic.infrastructure.llm.cache import MultiTierPromptCache, SemanticCache
from src.agentic.infrastructure.llm.chat_model import LiteLLMRouterChatModel
from src.agentic.infrastructure.llm.gateway import ModelGateway
from src.agentic.infrastructure.llm.pricing import PricingResolver
from src.agentic.infrastructure.llm.router import build_litellm_router
from src.agentic.infrastructure.notifications.service import NotificationService
from src.agentic.infrastructure.observability.langsmith_feedback import LangSmithFeedbackAdapter
from src.agentic.infrastructure.observability.logging import configure_json_logging
from src.agentic.infrastructure.observability.metrics import (
    HITL_DECISIONS_TOTAL,
    HITL_PENDING_GAUGE,
    MANUAL_REVIEW_REQUIRED_TOTAL,
    NODE_DURATION,
    REFLECTION_FALLBACK_TOTAL,
)
from src.agentic.infrastructure.observability.otel import TelemetryManager
from src.agentic.infrastructure.persistence.audit import InMemoryAuditLog, PostgresAuditLog
from src.agentic.infrastructure.persistence.billing import (
    InMemoryBillingLedger,
    PostgresBillingLedger,
)
from src.agentic.infrastructure.persistence.checkpointer_pg import (
    build_memory_checkpointer,
    build_postgres_checkpointer,
)
from src.agentic.infrastructure.persistence.checkpointer_redis import RedisCheckpointer
from src.agentic.infrastructure.persistence.long_term import (
    PostgresLongTermMemory,
    SQLiteLongTermMemory,
)
from src.agentic.infrastructure.persistence.outbox import (
    InMemoryOutboxRepository,
    PostgresOutboxRepository,
)
from src.agentic.infrastructure.persistence.postgres import PostgresManager
from src.agentic.infrastructure.persistence.threads import (
    InMemoryThreadRepository,
    PostgresThreadRepository,
)
from src.agentic.infrastructure.rag.cache import RAGRetrievalCache
from src.agentic.infrastructure.rag.embedding import OpenAICompatEmbeddingClient
from src.agentic.infrastructure.rag.kg_neo4j import Neo4jKnowledgeGraph
from src.agentic.infrastructure.rag.kg_networkx import NetworkXKnowledgeGraph
from src.agentic.infrastructure.rag.llamaindex_chunker import LlamaIndexHierarchicalChunker
from src.agentic.infrastructure.rag.qdrant_store import QdrantHybridStore
from src.agentic.infrastructure.rag.reranker import CrossEncoderReranker
from src.agentic.infrastructure.redis.locking import (
    AdmissionBulkhead,
    RedisDistributedLock,
)
from src.agentic.infrastructure.redis.pools import RedisPoolManager
from src.agentic.infrastructure.redis.rate_limiter import (
    Network,
    RedisRateLimiter,
    parse_trusted_proxies,
)
from src.agentic.infrastructure.redis.streams_queue import RedisStreamsJobQueue
from src.agentic.infrastructure.security.approvals import Ed25519ApprovalCrypto
from src.agentic.infrastructure.security.guardrails import GuardrailsService
from src.agentic.infrastructure.security.jwt import JWTVerifier
from src.agentic.infrastructure.security.policy import PolicyManager
from src.agentic.infrastructure.temporal_client import TemporalWorkflowEngine
from src.agentic.infrastructure.tools.agent_tools import build_agent_tools
from src.agentic.infrastructure.tools.mcp_client import MCPClientManager
from src.agentic.orchestration.agents.base import build_react_agent
from src.agentic.orchestration.supervisor import SupervisorDeps, build_supervisor_graph
from src.agentic.ports.agents import AgentRunnerProtocol
from src.agentic.ports.rag import KnowledgeGraphProtocol
from src.agentic.ports.storage import (
    AuditLogProtocol,
    BillingLedgerProtocol,
    LongTermMemoryProtocol,
    OutboxRepositoryProtocol,
    ThreadRepositoryProtocol,
)

logger = logging.getLogger(__name__)


@dataclass
class AppContainer:
    """Explicit DI container shared across API, worker, Temporal, A2A, MCP, and CLI."""

    settings: Settings
    role: ServiceRole
    telemetry: TelemetryManager
    policy: PolicyManager
    trusted_proxies: tuple[Network, ...]
    bulkhead: AdmissionBulkhead
    langsmith: LangSmithFeedbackAdapter

    postgres: PostgresManager | None = None
    redis_pools: RedisPoolManager | None = None
    rate_limiter: RedisRateLimiter | None = None
    dist_lock: RedisDistributedLock | None = None
    job_queue: RedisStreamsJobQueue | None = None
    checkpointer: BaseCheckpointSaver[Any] | None = None
    threads: ThreadRepositoryProtocol = field(default_factory=InMemoryThreadRepository)
    ltm: LongTermMemoryProtocol | None = None
    audit: AuditLogProtocol = field(default_factory=InMemoryAuditLog)
    billing: BillingLedgerProtocol = field(default_factory=InMemoryBillingLedger)
    outbox: OutboxRepositoryProtocol = field(default_factory=InMemoryOutboxRepository)

    approval_crypto: Ed25519ApprovalCrypto | None = None
    jwt_verifier: JWTVerifier | None = None
    a2a_verifier: A2AEnvelopeVerifier | None = None
    a2a_task_store: A2ATaskStore | None = None
    a2a_cards: dict[str, AgentCardSpec] = field(default_factory=dict)

    embeddings: OpenAICompatEmbeddingClient | None = None
    reranker: CrossEncoderReranker | None = None
    vectors: QdrantHybridStore | None = None
    kg: KnowledgeGraphProtocol | None = None
    rag_cache: RAGRetrievalCache | None = None
    rag_service: RAGService | None = None

    llm: ModelGateway | None = None
    guardrails: GuardrailsService | None = None
    mcp_client: MCPClientManager | None = None
    agent_runner: AgentRunnerProtocol | None = None
    supervisor_graph: Any | None = None
    notifications: NotificationService | None = None

    chat_service: ChatService | None = None
    approval_service: ApprovalService | None = None
    admin_service: AdminService | None = None
    rtbf_service: RTBFService | None = None

    async def start(self) -> None:
        configure_json_logging(self.settings.obs.log_level)
        self.telemetry.start()
        caps = self.settings.capabilities

        # 1. Redis pools (cache vs noeviction state)
        if caps.needs_redis_cache or caps.needs_redis_state:
            self.redis_pools = RedisPoolManager(self.settings.redis, strict=self.settings.is_strict)
            if self.settings.is_strict and caps.needs_redis_state:
                await self.redis_pools.verify_state_policy()

        cache_redis = self.redis_pools.cache_client() if self.redis_pools else None
        state_redis = self.redis_pools.state_client() if self.redis_pools else None

        self.rate_limiter = RedisRateLimiter(cache_redis, self.settings.redis, strict=self.settings.is_strict)
        if state_redis is not None:
            self.dist_lock = RedisDistributedLock(state_redis)
            self.job_queue = RedisStreamsJobQueue(state_redis, self.settings.redis)

        # 2. Postgres pool + repositories
        if caps.needs_postgres and self.settings.db.checkpointer_backend == "postgres":
            self.postgres = PostgresManager(self.settings.db, strict=self.settings.is_strict)
            await self.postgres.start()
            self.threads = PostgresThreadRepository(self.postgres)
            self.ltm = PostgresLongTermMemory(self.postgres)
            self.audit = PostgresAuditLog(
                self.postgres,
                hmac_secret=self.settings.db.checkpoint_hmac_secret.get_secret_value(),
                previous_keys={
                    f"prev_{i}": s for i, s in enumerate(self.settings.db.checkpoint_hmac_previous_secrets)
                },
            )
            pg_billing = PostgresBillingLedger(
                self.postgres,
                batch_size=self.settings.llm.billing_batch_size,
                flush_interval_seconds=self.settings.llm.billing_flush_interval_seconds,
            )
            pg_billing.start()
            self.billing = pg_billing
            self.outbox = PostgresOutboxRepository(self.postgres)
        else:
            self.ltm = SQLiteLongTermMemory(self.settings.data_dir / "memory" / "ltm.db")

        # 3. Checkpointer (Postgres official | Redis JsonPlus/study pickle_hmac | Memory)
        if self.settings.db.checkpointer_backend == "postgres" and self.postgres is not None:
            self.checkpointer = await build_postgres_checkpointer(
                self.postgres, auto_setup=self.settings.db.auto_run_migrations and not self.settings.is_strict
            )
        elif self.settings.db.checkpointer_backend == "redis" and state_redis is not None:
            self.checkpointer = RedisCheckpointer(
                state_redis,
                hmac_secret=self.settings.db.checkpoint_hmac_secret.get_secret_value(),
                previous_secrets=self.settings.db.checkpoint_hmac_previous_secrets,
                serializer=self.settings.db.redis_checkpoint_serializer,
                strict=self.settings.is_strict,
            )
        else:
            self.checkpointer = build_memory_checkpointer()

        # 4. Security (JWT/JWKS, Ed25519 HITL, A2A identity)
        self.approval_crypto = Ed25519ApprovalCrypto(
            self.settings.auth, redis=state_redis, strict=self.settings.is_strict
        )
        self.jwt_verifier = JWTVerifier(
            self.settings.auth, strict=self.settings.is_strict, redis=state_redis
        )
        keyring: dict[str, str] = {}
        if self.settings.auth.approval_public_key:
            keyring[self.settings.auth.approval_key_id] = self.settings.auth.approval_public_key
        keyring.update(self.settings.auth.approval_previous_public_keys)
        if self.settings.auth.delegated_worker_public_key:
            keyring[self.settings.auth.delegated_worker_key_id] = self.settings.auth.delegated_worker_public_key
        self.a2a_verifier = A2AEnvelopeVerifier(keyring_b64=keyring, redis=state_redis, strict=self.settings.is_strict)
        self.a2a_task_store = A2ATaskStore(redis=state_redis)
        self.a2a_cards = {
            "chat": build_agent_card("chat", url=self.settings.protocols.a2a_chat_url),
            "rag": build_agent_card("rag", url=self.settings.protocols.a2a_rag_url),
            "coding": build_agent_card("coding", url=self.settings.protocols.a2a_coding_url),
        }

        # 5. RAG + Knowledge Graph (LlamaIndex, Qdrant, BGE-M3 Reranker, Neo4j/NetworkX)
        if caps.needs_qdrant:
            self.embeddings = OpenAICompatEmbeddingClient(
                base_url=self.settings.llm.embedding_api_base,
                api_key=(
                    self.settings.llm.embedding_api_key.get_secret_value()
                    if self.settings.llm.embedding_api_key
                    else ""
                ),
                model=self.settings.llm.default_embedding_model,
                dimension=self.settings.llm.embedding_dim,
                required=self.settings.rag.require_embedding_service,
            )
            self.reranker = CrossEncoderReranker(
                model_name=self.settings.rag.reranker_model,
                revision=self.settings.rag.reranker_revision,
                required=self.settings.rag.require_neural_reranker,
            )
            self.vectors = QdrantHybridStore(self.settings.rag, embedding_dim=self.settings.llm.embedding_dim)
            if self.settings.rag.enable_kg:
                if self.settings.rag.kg_backend == "neo4j":
                    self.kg = Neo4jKnowledgeGraph(
                        url=self.settings.rag.neo4j_url,
                        user=self.settings.rag.neo4j_user,
                        password=self.settings.rag.neo4j_password.get_secret_value(),
                    )
                else:
                    self.kg = NetworkXKnowledgeGraph(redis=state_redis)
            self.rag_cache = RAGRetrievalCache(
                cache_redis=cache_redis,
                state_redis=state_redis,
                max_entries=self.settings.rag.cache_max_entries,
                ttl_seconds=self.settings.rag.cache_ttl_seconds,
            )
            self.rag_service = RAGService(
                settings=self.settings,
                chunker=LlamaIndexHierarchicalChunker(
                    parent_size=self.settings.rag.chunk_parent_size,
                    child_size=self.settings.rag.chunk_child_size,
                    overlap=self.settings.rag.chunk_overlap,
                ),
                vector_store=self.vectors,
                embeddings=self.embeddings,
                reranker=self.reranker,
                cache=self.rag_cache,
                kg=self.kg,
            )

        # 6. LLM Router + ModelGateway + Guardrails
        if caps.needs_llm and self.settings.litellm_config_path.exists():
            try:
                router, budget_policy = build_litellm_router(
                    self.settings.llm,
                    self.settings.redis,
                    config_path=self.settings.litellm_config_path,
                    strict=self.settings.is_strict,
                )
            except Exception as exc:
                if self.settings.is_strict:
                    raise
                logger.warning("LiteLLM router skipped in non-strict dev mode: %s", exc)
                router, budget_policy = None, BudgetPolicy()
            if router is not None:
                self.llm = ModelGateway(
                    router=router,
                    config=self.settings.llm,
                    environment=self.settings.environment,
                    budget=BudgetGuard(
                        budget_policy,
                        redis=cache_redis,
                        enabled=self.settings.llm.enforce_budget_caps,
                    ),
                    pricing=PricingResolver(self.settings.llm.billing_tariff_path),
                    billing=self.billing,
                    prompt_cache=MultiTierPromptCache(
                        redis=cache_redis,
                        ttl_seconds=self.settings.llm.cache_ttl_seconds,
                        enabled=self.settings.llm.enable_prompt_cache,
                    ),
                    semantic_cache=SemanticCache(
                        domain_thresholds=self.settings.llm.semantic_cache_domain_thresholds,
                        ttl_seconds=self.settings.llm.cache_ttl_seconds,
                        enabled=self.settings.llm.enable_semantic_cache,
                    ),
                    embeddings=self.embeddings,
                )

        self.guardrails = GuardrailsService(
            self.settings.safety,
            llm=self.llm,
            judge_alias=self.settings.llm.guardrail_model,
            strict=self.settings.is_strict,
        )

        # 7. MCP Client + Agent Runner + Supervisor Graph
        self.mcp_client = MCPClientManager(
            config=self.settings.protocols,
            policy=self.policy,
            s2s_token=self.settings.auth.s2s_service_token.get_secret_value(),
            service_name=self.settings.auth.s2s_service_name,
            approval_crypto=self.approval_crypto,
        )
        if self.settings.protocols.a2a_mode == "remote" and self.role != "agent":
            signer = (
                A2AEnvelopeSigner(
                    private_key_b64=self.settings.auth.approval_private_key.get_secret_value(),
                    kid=self.settings.auth.approval_key_id,
                    service=self.settings.auth.s2s_service_name,
                )
                if self.settings.auth.approval_private_key
                else None
            )
            self.agent_runner = A2ARemoteAgentRunner(self.settings.protocols, signer=signer)
        elif self.llm is not None:
            raw_router = self.llm.raw_router
            rag_svc = self.rag_service

            async def _rag_search(query: str, ctx: Any, top_k: int) -> str:
                if rag_svc is None:
                    return ""
                chunks, citations = await rag_svc.retrieve(query, context=ctx, top_k=top_k)
                if not chunks:
                    return ""
                body = "\n\n".join(c.text for c in chunks)
                return f"{body}\n\n{citations}" if citations else body

            def _make_tools(agent_name: Any) -> list[Any]:
                return build_agent_tools(
                    agent_name,
                    policy=self.policy,
                    mcp_client=self.mcp_client,
                    rag_search=_rag_search if rag_svc is not None else None,
                    guardrails=self.guardrails,
                    require_approval=self.settings.safety.require_tool_approval,
                    use_remote_mcp=self.settings.protocols.use_remote_mcp,
                )

            self.agent_runner = InProcessAgentRunner(
                graphs={
                    "chat": lambda: build_react_agent(
                        "chat",
                        llm=LiteLLMRouterChatModel(
                            model_alias=self.settings.llm.default_fast_model,
                            router=raw_router,
                            max_tokens=self.settings.llm.max_output_tokens,
                        ),
                        tools=_make_tools("chat"),
                    ),
                    "rag": lambda: build_react_agent(
                        "rag",
                        llm=LiteLLMRouterChatModel(
                            model_alias=self.settings.llm.default_fast_model,
                            router=raw_router,
                            max_tokens=self.settings.llm.max_output_tokens,
                        ),
                        tools=_make_tools("rag"),
                    ),
                    "coding": lambda: build_react_agent(
                        "coding",
                        llm=LiteLLMRouterChatModel(
                            model_alias=self.settings.llm.default_coding_model,
                            router=raw_router,
                            max_tokens=self.settings.llm.max_output_tokens,
                        ),
                        tools=_make_tools("coding"),
                    ),
                }
            )
        else:
            self.agent_runner = InProcessAgentRunner(graphs={})

        if self.llm is not None:
            self.supervisor_graph = build_supervisor_graph(
                SupervisorDeps(
                    llm=self.llm,
                    runner=self.agent_runner,
                    policy=self.policy,
                    safety=self.settings.safety,
                    reasoning_model=self.settings.llm.default_reasoning_model,
                    fast_model=self.settings.llm.default_fast_model,
                    on_node_duration=lambda node, elapsed: NODE_DURATION.labels(node_name=node).observe(elapsed),
                    on_reflection_fallback=lambda reason: REFLECTION_FALLBACK_TOTAL.labels(reason=reason).inc(),
                    on_manual_review=lambda reason: MANUAL_REVIEW_REQUIRED_TOTAL.labels(reason=reason).inc(),
                ),
                checkpointer=self.checkpointer,
            )

        # 8. Notifications (Redis Streams + Slack/Telegram/Zalo)
        self.notifications = NotificationService(self.settings.notifications, redis=state_redis)
        if self.role in {"all", "api"}:
            self.notifications.start_consumer()

        # 9. Application use-case services
        def _pending_delta(delta: int) -> None:
            if delta >= 0:
                HITL_PENDING_GAUGE.inc(delta)
            else:
                HITL_PENDING_GAUGE.dec(abs(delta))

        self.chat_service = ChatService(
            settings=self.settings,
            threads=self.threads,
            audit=self.audit,
            graph_getter=lambda: self.supervisor_graph,
            lock=self.dist_lock,
            on_hitl_pending=_pending_delta,
        )
        self.approval_service = ApprovalService(
            settings=self.settings,
            threads=self.threads,
            audit=self.audit,
            outbox=self.outbox,
            approval_crypto=self.approval_crypto,
            graph_getter=lambda: self.supervisor_graph,
            lock=self.dist_lock,
            job_queue=self.job_queue,
            notifier=self.notifications,
            transaction_ctx=self.postgres.transaction if self.postgres is not None else None,
            on_decision=lambda dec: HITL_DECISIONS_TOTAL.labels(decision=dec).inc(),
            on_pending_delta=_pending_delta,
        )
        workflows = (
            TemporalWorkflowEngine(
                self.settings.protocols,
                fallback_secret=self.settings.db.checkpoint_hmac_secret.get_secret_value(),
                strict=self.settings.is_strict,
            )
            if self.settings.protocols.temporal_enabled
            else None
        )
        self.admin_service = AdminService(policy=self.policy, workflows=workflows)
        self.rtbf_service = RTBFService(
            threads=self.threads,
            ltm=self.ltm,
            outbox=self.outbox,
            vectors=self.vectors,
            kg=self.kg,
            job_queue=self.job_queue,
            rag_cache=self.rag_cache,
        )

    async def health_snapshot(self) -> dict[str, object]:
        redis_health = await self.redis_pools.ping_all() if self.redis_pools else {}
        pg_ok = await self.postgres.health() if self.postgres else True
        return {
            "status": "ok" if pg_ok and all(redis_health.values()) else "degraded",
            "role": self.role,
            "postgres": pg_ok,
            "redis": redis_health,
            "bulkhead": self.bulkhead.stats(),
        }

    async def close(self) -> None:
        """Reverse-order graceful resource drain."""
        if self.notifications is not None:
            await self.notifications.aclose()
        if self.agent_runner is not None:
            await self.agent_runner.aclose()
        if self.mcp_client is not None:
            await self.mcp_client.aclose()
        if self.llm is not None:
            await self.llm.aclose()
        if self.rag_cache is not None:
            await self.rag_cache.aclose()
        if self.kg is not None:
            await self.kg.aclose()
        if self.vectors is not None:
            await self.vectors.aclose()
        if self.embeddings is not None:
            await self.embeddings.aclose()
        await self.billing.aclose()
        if self.postgres is not None:
            await self.postgres.aclose()
        if self.redis_pools is not None:
            await self.redis_pools.aclose()
        self.telemetry.shutdown()


def build_container(settings: Settings, *, role: ServiceRole | None = None) -> AppContainer:
    """Construct a fresh AppContainer bound to explicit Settings and ServiceRole."""
    eff_role = role or settings.service_role
    return AppContainer(
        settings=settings,
        role=eff_role,
        telemetry=TelemetryManager(settings),
        policy=PolicyManager(
            settings.policies_path,
            strict=settings.is_strict,
            max_timeout_seconds=settings.sandbox.execution_timeout_seconds,
        ),
        trusted_proxies=parse_trusted_proxies(settings.auth.trusted_proxies),
        bulkhead=AdmissionBulkhead(
            max_concurrent=settings.redis.max_concurrent_executions,
            max_waiting=settings.redis.max_queue_depth,
            wait_timeout_seconds=settings.redis.wait_timeout_seconds,
        ),
        langsmith=LangSmithFeedbackAdapter(settings.obs),
    )
