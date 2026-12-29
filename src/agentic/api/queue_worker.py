"""Background worker pool for queued asynchronous chat jobs."""

from __future__ import annotations

import asyncio
import hmac
import logging
import time
import uuid
from collections.abc import Callable, Mapping
from contextlib import suppress
from typing import Protocol, cast

from langgraph.types import Command

from src.agentic.api.chat_runner import (
    build_chat_response,
    build_crisis_response,
    build_turn_execution_payload,
    crisis_answer_for,
)
from src.agentic.api.queue import (
    ChatExecutionQueue,
    QueueFullError,
    QueueTicket,
    QueueTimeoutError,
)
from src.agentic.core.config import get_settings
from src.agentic.core.deadline import (
    ExecutionDeadlineExceeded,
    ExecutionLeaseLost,
    run_with_deadline,
)
from src.agentic.core.execution_context import (
    ToolExecutionContext,
    reset_tool_execution_context,
    set_tool_execution_context,
)
from src.agentic.core.retry_budget import retry_budget_scope
from src.agentic.memory.thread_registry import (
    ThreadBusyError,
    ThreadRegistryUnavailable,
    get_thread_registry,
)
from src.agentic.observability.genai_conventions import langfuse_trace_context
from src.agentic.observability.metrics import CHAT_ASYNC_WORKERS_ALIVE
from src.agentic.safety.guardrails import GuardrailManager

logger = logging.getLogger(__name__)


class _GraphProto(Protocol):
    async def ainvoke(
        self, input_data: object, *, config: dict[str, object]
    ) -> dict[str, object]: ...
    async def aget_state(self, config: dict[str, object]) -> object: ...


class ChatAsyncWorkerPool:
    """Background worker pool processing queued async chat jobs."""

    def __init__(
        self,
        *,
        queue: ChatExecutionQueue,
        graph_getter: Callable[[], object],
        guardrails_getter: Callable[[], GuardrailManager],
        concurrency: int | None = None,
    ) -> None:
        self._queue = queue
        self._graph_getter = graph_getter
        self._guardrails_getter = guardrails_getter
        self._concurrency = concurrency or get_settings().chat_async_worker_concurrency
        self._stop_event = asyncio.Event()
        self._tasks: list[asyncio.Task[None]] = []

    @property
    def alive_workers(self) -> int:
        """Number of worker tasks currently alive."""
        return sum(1 for task in self._tasks if not task.done())

    def _refresh_alive_metric(self) -> None:
        CHAT_ASYNC_WORKERS_ALIVE.set(self.alive_workers)

    async def start(self) -> None:
        if self._tasks:
            return
        self._stop_event.clear()
        for idx in range(self._concurrency):
            task = asyncio.create_task(
                self._worker_loop(idx), name=f"chat-async-worker-{idx}"
            )
            self._tasks.append(task)
        self._refresh_alive_metric()
        logger.info("Started ChatAsyncWorkerPool with %d workers.", self._concurrency)

    async def stop(self) -> None:
        self._stop_event.set()
        for task in self._tasks:
            task.cancel()
        if self._tasks:
            await asyncio.gather(*self._tasks, return_exceptions=True)
        self._tasks.clear()
        self._refresh_alive_metric()
        logger.info("Stopped ChatAsyncWorkerPool.")

    async def _worker_loop(self, worker_idx: int) -> None:
        try:
            while not self._stop_event.is_set():
                try:
                    job_id = await self._queue.pop_job_id(timeout_seconds=1.0)
                    if job_id is None:
                        continue
                    await self._process_job(job_id)
                except asyncio.CancelledError:
                    break
                except Exception as exc:
                    # redis-py raises RedisError/ConnectionError/TimeoutError from
                    # outside the builtin hierarchy; a single unhandled error used
                    # to kill the worker permanently.
                    logger.warning(
                        "Chat async worker %d loop error: %s", worker_idx, exc, exc_info=True
                    )
                    await asyncio.sleep(0.5)
        finally:
            # Decrement alive count if a worker ever exits unexpectedly.
            remaining = sum(
                1 for task in self._tasks
                if not task.done() and task is not asyncio.current_task()
            )
            CHAT_ASYNC_WORKERS_ALIVE.set(remaining)

    async def _verify_resume_bindings(
        self,
        graph: _GraphProto,
        config: dict[str, object],
        record: Mapping[str, object],
    ) -> None:
        """Re-read the checkpoint under lease and verify the approval binding.

        The HTTP handler already checked these values, but the queued job may
        have been written by an older pod, replayed, or delayed while a new
        interrupt replaced the pending step. Nothing may resume unless the
        live checkpoint still matches the server-bound decision.
        """
        snapshot = await graph.aget_state(config)
        if not getattr(snapshot, "next", None):
            raise RuntimeError(
                "Approval resume rejected: thread is no longer interrupted."
            )
        tasks = getattr(snapshot, "tasks", None) or ()
        interrupts = getattr(tasks[0], "interrupts", None) if tasks else None
        if not interrupts:
            raise RuntimeError(
                "Approval resume rejected: checkpoint has no pending interrupt."
            )
        value = getattr(interrupts[0], "value", None)
        if not isinstance(value, Mapping):
            raise RuntimeError(
                "Approval resume rejected: interrupt payload is not an approval."
            )
        payload = cast(Mapping[str, object], record.get("resume_payload") or {})
        checks = (
            (
                "step_id",
                str(record.get("step_id") or payload.get("step_id") or ""),
                str(value.get("step_id") or ""),
            ),
            (
                "fingerprint",
                str(payload.get("fingerprint") or ""),
                str(value.get("fingerprint") or ""),
            ),
            (
                "args_digest",
                str(payload.get("args_digest") or ""),
                str(value.get("args_digest") or ""),
            ),
            (
                "turn_id",
                str(payload.get("turn_id") or ""),
                str(value.get("turn_id") or ""),
            ),
        )
        for field, expected, actual in checks:
            if field in {"step_id", "fingerprint"} and not expected:
                raise RuntimeError(
                    f"Approval resume rejected: missing server-bound {field}."
                )
            if not hmac.compare_digest(expected, actual):
                raise RuntimeError(
                    f"Approval resume rejected: {field} no longer matches the "
                    "pending checkpoint."
                )

    async def _retry_transient_resume(
        self, record: dict[str, object], job_id: str, exc: Exception
    ) -> bool:
        """Requeue a HITL resume that hit a transient lease/queue condition."""
        settings = get_settings()
        raw_attempts = record.get("resume_attempts")
        attempts = (
            int(raw_attempts) if isinstance(raw_attempts, (int, float, str)) else 0
        )
        max_retries = int(settings.approval_resume_max_retries)
        if attempts >= max_retries:
            return False
        requeue = getattr(self._queue, "requeue_job", None)
        if not callable(requeue):
            return False
        delay = float(settings.approval_resume_retry_base_seconds) * (2**attempts)
        try:
            await requeue(job_id, delay_seconds=min(delay, 300.0))
        except Exception:
            logger.warning(
                "Could not requeue approval resume job %s; failing it instead.",
                job_id,
                exc_info=True,
            )
            return False
        record["resume_attempts"] = attempts + 1
        record["status"] = "queued"
        record["error"] = str(exc)
        record["updated_at"] = time.time()
        await self._queue._save_job_record(job_id, record)
        logger.info(
            "Requeued approval resume job %s after transient error (attempt %s/%s): %s",
            job_id,
            attempts + 1,
            max_retries,
            exc,
        )
        return True

    async def _release_approval_dedupe(
        self, record: Mapping[str, object], job_id: str
    ) -> None:
        token = str(record.get("approval_dedupe_token") or "")
        release = getattr(self._queue, "release_approval_dedupe", None)
        if not token or not callable(release):
            return
        with suppress(Exception):
            await release(token, job_id)

    async def _process_job(self, job_id: str) -> None:
        worker_id = uuid.uuid4().hex
        claim_job = getattr(self._queue, "claim_job", None)
        if callable(claim_job):
            record = await claim_job(job_id, worker_id)
        else:
            record = await self._queue._load_job_record(job_id)
        if record is None:
            # A claim collision is not terminal: leave the other worker's
            # in-flight item alone. Missing/terminal records can be acked.
            current = await self._queue._load_job_record(job_id)
            if current is not None and current.get("status") not in {"completed", "failed"}:
                return
            with suppress(Exception):
                await self._queue.ack_job(job_id)
            return
        start_heartbeat = getattr(self._queue, "start_job_heartbeat", None)
        if callable(start_heartbeat):
            start_heartbeat(job_id, worker_id)
        thread_id = str(record["thread_id"])
        owner_id = str(record["owner_id"])
        tenant_id = str(record["tenant_id"])
        checkpoint_thread_id = str(record["checkpoint_thread_id"])
        user_info = dict(cast(Mapping[str, object], record.get("user") or {}))
        safe_metadata = dict(cast(Mapping[str, object], record.get("safe_metadata") or {}))
        clean_query = str(record.get("clean_query") or "")

        registry = get_thread_registry()
        lease_token = ""
        lease_heartbeat: asyncio.Task[None] | None = None
        # Set by the heartbeat when renewal proves another worker owns the
        # thread; the graph run below is aborted instead of publishing a result.
        lease_lost = asyncio.Event()
        slot_ticket: QueueTicket | None = None
        allocation_token = None
        try:
            slot_ticket = await self._queue.acquire_slot()
            lease_token = await registry.acquire_lease(thread_id, owner_id, tenant_id)
            lease_heartbeat = registry.start_lease_heartbeat(
                thread_id, lease_token, tenant_id, lost_event=lease_lost
            )
            record["status"] = "running"
            record["queue_position"] = 0
            await self._queue._save_job_record(job_id, record)

            graph = cast(_GraphProto, self._graph_getter())
            guardrails = self._guardrails_getter()
            settings = get_settings()

            config: dict[str, object] = {
                "configurable": {"thread_id": checkpoint_thread_id},
                "metadata": {
                    "user_id": owner_id,
                    "tenant_id": tenant_id,
                    "public_thread_id": thread_id,
                },
                "recursion_limit": settings.graph_recursion_limit,
            }
            crisis_answer: str | None = None
            if record.get("job_type") == "approval_resume":
                await self._verify_resume_bindings(graph, config, record)
                raw_roles = user_info.get("roles")
                roles = raw_roles if isinstance(raw_roles, (list, tuple)) else ()
                exec_ctx = ToolExecutionContext(
                    agent_name="supervisor",
                    step_id=str(record.get("step_id") or ""),
                    owner_id=owner_id,
                    tenant_id=tenant_id,
                    user_roles=tuple(str(role) for role in roles),
                    client_id=str(user_info.get("client_id") or "unattributed"),
                    department=str(user_info.get("department") or "public"),
                )
                allocation_token = set_tool_execution_context(exec_ctx)
                with (
                    langfuse_trace_context(
                        user_id=owner_id,
                        session_id=thread_id,
                        tenant_id=tenant_id,
                        department=str(user_info.get("department") or "public"),
                        trace_name="chat.approval_resume",
                    ),
                    retry_budget_scope(),
                ):
                    final_state = await run_with_deadline(
                        graph.ainvoke(
                            Command(
                                resume=dict(
                                    cast(
                                        Mapping[str, object],
                                        record.get("resume_payload") or {},
                                    )
                                )
                            ),
                            config=config,
                        ),
                        timeout=float(settings.graph_execution_timeout_seconds),
                        lease_lost=lease_lost,
                        label=f"approval resume for job {job_id}",
                    )
            else:
                crisis_answer = crisis_answer_for(guardrails, clean_query)
                if not crisis_answer:
                    initial_input, exec_ctx = build_turn_execution_payload(
                        clean_query=clean_query,
                        thread_id=thread_id,
                        owner_id=owner_id,
                        tenant_id=tenant_id,
                        safe_metadata=safe_metadata,
                        user=user_info,
                        # Reclaimed/retried jobs must reuse the same turn_id so
                        # downstream idempotency keys stay stable and tools
                        # cannot re-execute side effects on redelivery.
                        turn_id=job_id,
                    )
                    allocation_token = set_tool_execution_context(exec_ctx)
                    with (
                        langfuse_trace_context(
                            user_id=owner_id,
                            session_id=thread_id,
                            tenant_id=tenant_id,
                            department=str(user_info.get("department") or "public"),
                            trace_name="chat.job",
                        ),
                        retry_budget_scope(),
                    ):
                        final_state = await run_with_deadline(
                            graph.ainvoke(initial_input, config=config),
                            timeout=float(settings.graph_execution_timeout_seconds),
                            lease_lost=lease_lost,
                            label=f"chat job {job_id}",
                        )
            if crisis_answer:
                response = build_crisis_response(
                    thread_id=thread_id,
                    owner_id=owner_id,
                    answer=crisis_answer,
                )
            else:
                state_snapshot = await graph.aget_state(config)
                response = await build_chat_response(
                    thread_id=thread_id,
                    owner_id=owner_id,
                    final_state=final_state,
                    state_snapshot=state_snapshot,
                    guardrails=guardrails,
                )
            if record.get("job_type") == "approval_resume" and not response.requires_approval:
                from src.agentic.memory.approval_store import delete_pending_approval

                await asyncio.to_thread(delete_pending_approval, tenant_id, thread_id)
            record["status"] = "completed"
            record["result"] = response.model_dump()
            record["error"] = None
            await self._queue._save_job_record(job_id, record)
        except ExecutionLeaseLost:
            logger.warning(
                "Chat job %s aborted because its thread lease was taken over.", job_id
            )
            record["status"] = "failed"
            record["error"] = (
                "Thread ownership was lost during execution; the result was discarded."
            )
            await self._queue._save_job_record(job_id, record)
            if record.get("job_type") == "approval_resume":
                await self._release_approval_dedupe(record, job_id)
        except ExecutionDeadlineExceeded as exc:
            logger.error("Chat job %s exceeded its deadline: %s", job_id, exc)
            record["status"] = "failed"
            record["error"] = "Agent execution timed out."
            await self._queue._save_job_record(job_id, record)
            if record.get("job_type") == "approval_resume":
                await self._release_approval_dedupe(record, job_id)
        except (ThreadBusyError, ThreadRegistryUnavailable, QueueFullError, QueueTimeoutError) as exc:
            if record.get("job_type") == "approval_resume" and await self._retry_transient_resume(
                record, job_id, exc
            ):
                return
            record["status"] = "failed"
            record["error"] = str(exc)
            await self._queue._save_job_record(job_id, record)
            if record.get("job_type") == "approval_resume":
                await self._release_approval_dedupe(record, job_id)
        except Exception as exc:
            logger.error("Async chat job %s failed: %s", job_id, exc, exc_info=True)
            record["status"] = "failed"
            record["error"] = "Agent execution failed."
            await self._queue._save_job_record(job_id, record)
            if record.get("job_type") == "approval_resume":
                await self._release_approval_dedupe(record, job_id)
        finally:
            with suppress(Exception):
                await self._queue.ack_job(job_id)
            if allocation_token is not None:
                with suppress(ValueError, RuntimeError):
                    reset_tool_execution_context(allocation_token)
            await registry.stop_lease_heartbeat(lease_heartbeat)
            if lease_token:
                with suppress(OSError, RuntimeError, TimeoutError):
                    await registry.release_lease(thread_id, lease_token, tenant_id)
            if slot_ticket is not None:
                await self._queue.release_slot(slot_ticket)
