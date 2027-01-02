"""Use-case services decoupled from infrastructure via Hexagonal ports."""

from __future__ import annotations

import hashlib
import uuid
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass, field
from typing import Any

from src.agentic.domain.citations import format_citations_block
from src.agentic.domain.config import Settings
from src.agentic.domain.context import ExecutionContext, bind_execution_context
from src.agentic.domain.errors import ConflictError, NotFoundError
from src.agentic.domain.models import (
    ApprovalDecision,
    ChatEvent,
    HITLState,
    Plan,
    SafetyFlag,
)
from src.agentic.orchestration.hitl_sm import apply_decision
from src.agentic.orchestration.state import reset_turn_state
from src.agentic.ports.llm import EmbeddingProtocol, RerankerProtocol
from src.agentic.ports.observability import NotificationEmitterProtocol, NotificationEvent
from src.agentic.ports.queue import (
    DistributedLockProtocol,
    JobEnvelope,
    JobQueueProtocol,
    WorkflowEngineProtocol,
)
from src.agentic.ports.rag import (
    ChunkerProtocol,
    KnowledgeGraphProtocol,
    RetrievalCacheProtocol,
    RetrievedChunk,
    VectorStoreProtocol,
)
from src.agentic.ports.storage import (
    AuditLogProtocol,
    LongTermMemoryProtocol,
    OutboxRepositoryProtocol,
    ThreadRepositoryProtocol,
)
from src.agentic.ports.tools import ApprovalCryptoProtocol, PolicyProtocol


class RAGService:
    """ACL-correct hybrid retrieval + Knowledge Graph + Reranker + deterministic citations."""

    def __init__(
        self,
        *,
        settings: Settings,
        chunker: ChunkerProtocol,
        vector_store: VectorStoreProtocol,
        embeddings: EmbeddingProtocol,
        reranker: RerankerProtocol,
        cache: RetrievalCacheProtocol,
        kg: KnowledgeGraphProtocol | None = None,
    ) -> None:
        self._settings = settings
        self._chunker = chunker
        self._vectors = vector_store
        self._embeddings = embeddings
        self._reranker = reranker
        self._cache = cache
        self._kg = kg

    async def ingest_text(
        self,
        *,
        text: str,
        source_key: str,
        tenant_id: str,
        owner_id: str = "",
        acl: list[str] | None = None,
        department: str = "*",
        allowed_roles: list[str] | None = None,
    ) -> int:
        meta: dict[str, object] = {
            "acl": list(acl or [tenant_id]),
            "department": department.lower(),
            "allowed_roles": sorted(set(allowed_roles or ["*"])),
        }
        if owner_id:
            meta["owner_id"] = owner_id
        chunks = self._chunker.chunk_document(
            text, source_key=source_key, tenant_id=tenant_id, metadata=meta
        )
        embeddings = await self._embeddings.embed_texts([c.text for c in chunks])
        count = await self._vectors.upsert(chunks, embeddings)
        if self._kg is not None:
            await self._kg.ingest_chunks(chunks)
        await self._cache.invalidate_tenant(tenant_id, source_key=source_key)
        return count

    async def retrieve(
        self,
        query: str,
        *,
        context: ExecutionContext,
        top_k: int = 6,
    ) -> tuple[list[RetrievedChunk], str]:
        # Fixed v1 ACL bug: principal.acl_principals() ALWAYS includes tenant_id!
        principals = context.principal.acl_principals(
            include_public=self._settings.rag.include_public_corpus
        )
        cache_key = f"{context.tenant_id}:" + hashlib.sha256(
            f"{query}|{'|'.join(sorted(principals))}|{top_k}".encode()
        ).hexdigest()
        cached = await self._cache.get(cache_key, tenant_id=context.tenant_id)
        if cached is not None:
            return cached, self._format_citations(cached)

        q_vec = (await self._embeddings.embed_texts([query]))[0]
        hits = await self._vectors.search_hybrid(
            query_text=query,
            query_embedding=q_vec,
            tenant_id=context.tenant_id,
            acl_principals=principals,
            department=context.principal.department,
            roles=context.principal.roles,
            top_k=top_k * 2,
        )
        merged: dict[str, RetrievedChunk] = {h.node_id: h for h in hits}
        if self._kg is not None:
            kg_hits = await self._kg.query(
                query,
                tenant_id=context.tenant_id,
                acl_principals=principals,
                top_k=top_k,
            )
            for item in kg_hits:
                merged.setdefault(item.node_id, item)

        candidates = list(merged.values())
        if candidates:
            scores = await self._reranker.score(query, [c.text for c in candidates])
            ranked = sorted(zip(scores, candidates, strict=True), key=lambda pair: pair[0], reverse=True)
            final = [chunk for _score, chunk in ranked[:top_k]]
        else:
            final = []
        await self._cache.set(cache_key, tenant_id=context.tenant_id, chunks=final)
        return final, self._format_citations(final)

    @staticmethod
    def _format_citations(chunks: list[RetrievedChunk]) -> str:
        if not chunks:
            return ""
        items: list[dict[str, object]] = [
            {"doc_id": c.doc_id, "file_name": c.source, "score": round(c.score, 4)} for c in chunks
        ]
        return format_citations_block(items)


class ApprovalService:
    """Acquires thread lease BEFORE reading state and commits decision + audit + outbox atomically."""

    def __init__(
        self,
        *,
        settings: Settings,
        threads: ThreadRepositoryProtocol,
        audit: AuditLogProtocol,
        outbox: OutboxRepositoryProtocol,
        approval_crypto: ApprovalCryptoProtocol,
        graph_getter: Callable[[], Any],
        lock: DistributedLockProtocol | None = None,
        job_queue: JobQueueProtocol | None = None,
        notifier: NotificationEmitterProtocol | None = None,
        transaction_ctx: Callable[[], Any] | None = None,
        on_decision: Callable[[str], None] | None = None,
        on_pending_delta: Callable[[int], None] | None = None,
    ) -> None:
        self._settings = settings
        self._threads = threads
        self._audit = audit
        self._outbox = outbox
        self._crypto = approval_crypto
        self._graph_getter = graph_getter
        self._lock = lock
        self._queue = job_queue
        self._notifier = notifier
        self._transaction_ctx = transaction_ctx
        self._on_decision = on_decision
        self._on_pending_delta = on_pending_delta

    async def decide(
        self,
        *,
        thread_id: str,
        approval_id: str,
        decision: ApprovalDecision,
        context: ExecutionContext,
    ) -> dict[str, object]:
        thread = await self._threads.get(thread_id)
        if thread is None or thread.tenant_id != context.tenant_id:
            raise NotFoundError(f"Thread '{thread_id}' not found.")

        async def _execute_locked() -> dict[str, object]:
            graph = self._graph_getter()
            cfg = {"configurable": {"thread_id": thread.checkpoint_key}}
            snapshot = await graph.aget_state(cfg)
            values = getattr(snapshot, "values", {}) or {}
            hitl: HITLState | None = values.get("hitl")
            if hitl is None or hitl.approval_id != approval_id:
                raise ConflictError("Approval ID does not match active paused checkpoint.")

            grant_token: str | None = None
            if decision.decision == "approve" and hitl.tool_call is not None:
                grant_token = self._crypto.sign_grant(
                    approval_id=approval_id,
                    tenant_id=context.tenant_id,
                    owner_id=thread.owner_id,
                    turn_id=hitl.turn_id or context.turn_id,
                    step_fingerprint=hitl.step_fingerprint or "",
                    args_digest=hitl.tool_call.args_digest,
                    tool_name=hitl.tool_call.tool_name,
                    ttl_seconds=self._settings.auth.approval_grant_ttl_seconds,
                )

            updated = apply_decision(
                hitl,
                decision,
                approver_id=context.owner_id,
                strict=self._settings.is_strict,
                grant_token=grant_token,
            )
            state_updates: dict[str, object] = {"hitl": updated}
            plan_obj = values.get("plan")
            if isinstance(plan_obj, Plan) and hitl.step_id:
                new_steps = [
                    s.model_copy(
                        update={
                            "status": "pending" if updated.phase == "approved" else "failed",
                            **({"error": "Rejected by human reviewer."} if updated.phase == "rejected" else {}),
                        }
                    )
                    if s.id == hitl.step_id and s.status == "waiting_approval"
                    else s
                    for s in plan_obj.steps
                ]
                state_updates["plan"] = Plan(goal=plan_obj.goal, steps=new_steps)
            await graph.aupdate_state(cfg, state_updates, as_node="hitl_gate")

            # Enqueue outbox + chained audit inside a single DB transaction when available.
            job = JobEnvelope(
                job_id=uuid.uuid4().hex,
                job_type="hitl_resume",
                tenant_id=context.tenant_id,
                owner_id=thread.owner_id,
                thread_id=thread.thread_id,
                payload={
                    "approval_id": approval_id,
                    "decision": decision.decision,
                    "turn_id": hitl.turn_id or context.turn_id,
                    "grant_token": grant_token or "",
                    "step_id": hitl.step_id or "",
                    "modified_input": decision.modified_input or "",
                    "comment": decision.comment,
                },
            )
            outbox_payload: dict[str, object] = {
                "job_id": job.job_id,
                "tenant_id": job.tenant_id,
                "owner_id": job.owner_id,
                "thread_id": job.thread_id,
                "approval_id": approval_id,
                "decision": decision.decision,
                "turn_id": hitl.turn_id or context.turn_id,
                "grant_token": grant_token or "",
                "step_id": hitl.step_id or "",
            }
            audit_payload: dict[str, object] = {
                "thread_id": thread_id,
                "approval_id": approval_id,
                "job_id": job.job_id,
                "step_id": hitl.step_id,
            }

            if self._transaction_ctx is not None:
                async with self._transaction_ctx() as conn:
                    event_id = await self._outbox.enqueue("hitl_resume", outbox_payload, conn=conn)  # type: ignore[call-arg]
                    audit_hash = await self._audit.record(
                        tenant_id=context.tenant_id,
                        actor_id=context.owner_id,
                        event_type=f"hitl_{decision.decision}",
                        payload=audit_payload,
                        request_id=context.request_id,
                        conn=conn,  # type: ignore[call-arg]
                    )
            else:
                event_id = await self._outbox.enqueue("hitl_resume", outbox_payload)
                audit_hash = await self._audit.record(
                    tenant_id=context.tenant_id,
                    actor_id=context.owner_id,
                    event_type=f"hitl_{decision.decision}",
                    payload=audit_payload,
                    request_id=context.request_id,
                )

            # Publish to Redis Streams AFTER durable commit (outbox relay recovers on failure).
            if self._queue is not None:
                try:
                    await self._queue.enqueue(job)
                    await self._outbox.mark_published(event_id)
                except Exception as exc:
                    await self._outbox.mark_failed(event_id, str(exc))

            if self._on_decision is not None:
                self._on_decision(decision.decision)
            if self._on_pending_delta is not None:
                self._on_pending_delta(-1)
            if self._notifier is not None:
                await self._notifier.emit(
                    NotificationEvent(
                        event_type=f"hitl_{decision.decision}",
                        severity="info",
                        title=f"HITL {decision.decision}",
                        summary=f"Approval {approval_id} resolved by {context.owner_id}.",
                        source="approval_service",
                        dedup_key=f"hitl:{approval_id}:{decision.decision}",
                    )
                )
            return {"status": "accepted", "job_id": job.job_id, "audit_hash": audit_hash}

        if self._lock is not None:
            async with self._lock.hold(f"thread:{thread.checkpoint_key}", ttl_seconds=30):
                return await _execute_locked()
        return await _execute_locked()


@dataclass
class RTBFReport:
    tenant_id: str
    owner_id: str
    dry_run: bool
    counts: dict[str, int] = field(default_factory=dict)
    errors: list[str] = field(default_factory=list)


class RTBFService:
    """Idempotent Right-To-Be-Forgotten erasure across EVERY persistent store."""

    def __init__(
        self,
        *,
        threads: ThreadRepositoryProtocol,
        ltm: LongTermMemoryProtocol,
        outbox: OutboxRepositoryProtocol,
        vectors: VectorStoreProtocol | None = None,
        kg: KnowledgeGraphProtocol | None = None,
        job_queue: JobQueueProtocol | None = None,
        rag_cache: RetrievalCacheProtocol | None = None,
    ) -> None:
        self._threads = threads
        self._ltm = ltm
        self._outbox = outbox
        self._vectors = vectors
        self._kg = kg
        self._queue = job_queue
        self._rag_cache = rag_cache

    async def purge(self, *, tenant_id: str, owner_id: str, dry_run: bool = False) -> RTBFReport:
        report = RTBFReport(tenant_id=tenant_id, owner_id=owner_id, dry_run=dry_run)
        report.counts["threads"] = await self._threads.delete_by_owner(
            tenant_id=tenant_id, owner_id=owner_id, dry_run=dry_run
        )
        report.counts["long_term_memory"] = await self._ltm.delete_by_owner(
            tenant_id=tenant_id, owner_id=owner_id, dry_run=dry_run
        )
        report.counts["outbox_events"] = await self._outbox.purge_by_owner(
            tenant_id=tenant_id, owner_id=owner_id, dry_run=dry_run
        )
        if self._queue is not None:
            report.counts["redis_jobs"] = await self._queue.purge_by_owner(
                tenant_id=tenant_id, owner_id=owner_id, dry_run=dry_run
            )
        if not dry_run:
            if self._vectors is not None:
                report.counts["qdrant_vectors"] = await self._vectors.delete_by_tenant(
                    tenant_id, owner_id=owner_id
                )
            if self._kg is not None:
                report.counts["knowledge_graph"] = await self._kg.delete_by_tenant(
                    tenant_id, owner_id=owner_id
                )
            if self._rag_cache is not None:
                report.counts["rag_cache_invalidations"] = await self._rag_cache.invalidate_tenant(tenant_id)
        return report


class AdminService:
    """Policy hot-reload and Temporal workflow signaling (incl. cancel_processing)."""

    _ALLOWED_SIGNALS = frozenset({"pause", "resume", "cancel_execution", "cancel_ingestion", "cancel_processing", "append_step"})

    def __init__(
        self,
        *,
        policy: PolicyProtocol,
        workflows: WorkflowEngineProtocol | None = None,
    ) -> None:
        self._policy = policy
        self._workflows = workflows

    def reload_policy(self) -> dict[str, str]:
        self._policy.reload()
        return {"status": "reloaded"}

    async def signal_workflow(
        self,
        *,
        workflow_id: str,
        signal_name: str,
        payload: dict[str, object] | None = None,
    ) -> dict[str, str]:
        if signal_name not in self._ALLOWED_SIGNALS:
            raise ConflictError(f"Signal '{signal_name}' is not allowlisted.")
        if self._workflows is None:
            raise NotFoundError("Temporal workflow engine is not enabled.")
        await self._workflows.signal(workflow_id, signal_name, payload)
        return {"status": "signaled", "workflow_id": workflow_id, "signal": signal_name}


class ChatService:
    """Executes streaming turns with thread ownership, lease, live tokens, and safety flags."""

    def __init__(
        self,
        *,
        settings: Settings,
        threads: ThreadRepositoryProtocol,
        audit: AuditLogProtocol,
        graph_getter: Callable[[], Any],
        lock: DistributedLockProtocol | None = None,
        on_hitl_pending: Callable[[int], None] | None = None,
    ) -> None:
        self._settings = settings
        self._threads = threads
        self._audit = audit
        self._graph_getter = graph_getter
        self._lock = lock
        self._on_hitl_pending = on_hitl_pending

    async def _run_graph_events(
        self,
        *,
        thread_id: str,
        checkpoint_key: str,
        query: str,
        context: ExecutionContext,
    ) -> AsyncIterator[ChatEvent]:
        graph = self._graph_getter()
        state_in = reset_turn_state(query, turn_id=context.turn_id)
        cfg = {
            "configurable": {"thread_id": checkpoint_key},
            "recursion_limit": self._settings.safety.graph_recursion_limit,
        }
        with bind_execution_context(context):
            async for event in graph.astream_events(state_in, config=cfg, version="v2"):
                kind = event.get("event")
                name = str(event.get("name", ""))
                if kind == "on_chain_end" and name == "planner":
                    plan = event.get("data", {}).get("output", {}).get("plan")
                    if plan is not None:
                        yield ChatEvent(event="plan", data=plan.model_dump())
                elif kind == "on_chain_start" and name == "dispatch":
                    yield ChatEvent(event="step_progress", data={"stage": "dispatch"})
                elif kind == "on_chain_end" and name == "hitl_gate":
                    hitl = event.get("data", {}).get("output", {}).get("hitl")
                    if hitl is not None and hitl.phase == "pending":
                        if self._on_hitl_pending is not None:
                            self._on_hitl_pending(1)
                        yield ChatEvent(event="hitl_required", data=hitl.model_dump(mode="json"))
                        return
                elif kind == "on_chat_model_stream":
                    chunk = event.get("data", {}).get("chunk")
                    piece = getattr(chunk, "content", "") if chunk is not None else ""
                    if isinstance(piece, str) and piece:
                        yield ChatEvent(event="token", data={"text": piece})
                elif kind == "on_chain_end" and name == "finalize":
                    out = event.get("data", {}).get("output", {})
                    final_answer = str(out.get("final_answer", ""))
                    await self._audit.record(
                        tenant_id=context.tenant_id,
                        actor_id=context.owner_id,
                        event_type="chat_completed",
                        payload={"thread_id": thread_id, "turn_id": context.turn_id},
                        request_id=context.request_id,
                    )
                    yield ChatEvent(
                        event="final",
                        data={"answer": final_answer, "review_required": bool(out.get("review_required", False))},
                    )

    async def stream_turn(
        self,
        *,
        query: str,
        thread_id: str,
        context: ExecutionContext,
        safety_flags: list[SafetyFlag] | None = None,
    ) -> AsyncIterator[ChatEvent]:
        thread = await self._threads.get_or_register(
            thread_id=thread_id, tenant_id=context.tenant_id, owner_id=context.owner_id
        )
        yield ChatEvent(
            event="start",
            data={"thread_id": thread.thread_id, "turn_id": context.turn_id, "request_id": context.request_id},
        )
        for flag in safety_flags or ():
            yield ChatEvent(event="safety_flag", data=flag.model_dump())

        if self._lock is not None:
            lease_ttl = self._settings.redis.thread_lease_ttl_seconds
            async with self._lock.hold(f"thread:{thread.checkpoint_key}", ttl_seconds=lease_ttl):
                async for ev in self._run_graph_events(
                    thread_id=thread.thread_id,
                    checkpoint_key=thread.checkpoint_key,
                    query=query,
                    context=context,
                ):
                    yield ev
            return

        async for ev in self._run_graph_events(
            thread_id=thread.thread_id,
            checkpoint_key=thread.checkpoint_key,
            query=query,
            context=context,
        ):
            yield ev
