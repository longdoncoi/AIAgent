"""Background worker pool for queued asynchronous chat jobs."""

from __future__ import annotations

import asyncio
import logging
import uuid
from collections.abc import Callable, Mapping
from contextlib import suppress
from typing import Protocol, cast

from langgraph.types import Command

from src.agentic.api.chat_runner import (
    build_chat_response,
    build_turn_execution_payload,
)
from src.agentic.api.queue import (
    ChatExecutionQueue,
    QueueFullError,
    QueueTicket,
    QueueTimeoutError,
)
from src.agentic.core.config import get_settings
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
from src.agentic.observability.metrics import CHAT_ASYNC_WORKERS_ALIVE
from src.agentic.safety.guardrails import GuardrailManager

logger = logging.getLogger(__name__)


class _GraphProto(Protocol):
    async def ainvoke(
        self, input_data: object, *, config: dict[str, object]
    ) -> dict[str, object]: ...
    async def aget_state(self, config: dict[str, object]) -> object: ...
    def get_state(self, config: dict[str, object]) -> object: ...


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
        slot_ticket: QueueTicket | None = None
        allocation_token = None
        try:
            slot_ticket = await self._queue.acquire_slot()
            lease_token = await registry.acquire_lease(thread_id, owner_id, tenant_id)
            lease_heartbeat = registry.start_lease_heartbeat(
                thread_id, lease_token, tenant_id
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
            if record.get("job_type") == "approval_resume":
                raw_roles = user_info.get("roles")
                roles = raw_roles if isinstance(raw_roles, (list, tuple)) else ()
                exec_ctx = ToolExecutionContext(
                    agent_name="supervisor",
                    step_id=str(record.get("step_id") or ""),
                    owner_id=owner_id,
                    tenant_id=tenant_id,
                    user_roles=tuple(str(role) for role in roles),
                )
                allocation_token = set_tool_execution_context(exec_ctx)
                with retry_budget_scope():
                    final_state = await graph.ainvoke(
                        Command(
                            resume=dict(
                                cast(Mapping[str, object], record.get("resume_payload") or {})
                            )
                        ),
                        config=config,
                    )
            else:
                initial_input, exec_ctx = build_turn_execution_payload(
                    clean_query=clean_query,
                    thread_id=thread_id,
                    owner_id=owner_id,
                    tenant_id=tenant_id,
                    safe_metadata=safe_metadata,
                    user=user_info,
                )
                allocation_token = set_tool_execution_context(exec_ctx)
                with retry_budget_scope():
                    final_state = await graph.ainvoke(initial_input, config=config)
            candidate = graph.aget_state(config)
            state_snapshot = (
                await candidate if asyncio.iscoroutine(candidate) else graph.get_state(config)
            )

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
        except (ThreadBusyError, ThreadRegistryUnavailable, QueueFullError, QueueTimeoutError) as exc:
            record["status"] = "failed"
            record["error"] = str(exc)
            await self._queue._save_job_record(job_id, record)
        except Exception as exc:
            logger.error("Async chat job %s failed: %s", job_id, exc, exc_info=True)
            record["status"] = "failed"
            record["error"] = "Agent execution failed."
            await self._queue._save_job_record(job_id, record)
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
