"""Production Temporal workflows: multi-step AgentExecution + CDC Knowledge Sync."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from datetime import timedelta

from temporalio import activity, workflow
from temporalio.common import RetryPolicy

_ALLOWED_AGENTS = frozenset({"chat", "rag", "coding"})
_CONTINUE_AS_NEW_THRESHOLD = 500

StepHandler = Callable[[dict[str, object]], Awaitable[dict[str, object]]]
CdcHandler = Callable[[dict[str, object]], Awaitable[dict[str, object]]]

_STEP_HANDLER: StepHandler | None = None
_CDC_HANDLER: CdcHandler | None = None


def bind_activity_handlers(
    *,
    step_handler: StepHandler | None = None,
    cdc_handler: CdcHandler | None = None,
) -> None:
    """Bind runtime container handlers during Temporal worker startup."""
    global _STEP_HANDLER, _CDC_HANDLER
    _STEP_HANDLER = step_handler
    _CDC_HANDLER = cdc_handler


async def _run_with_heartbeat(
    coro: Awaitable[dict[str, object]],
    *,
    heartbeat_payload: dict[str, object],
    interval_seconds: float = 15.0,
) -> dict[str, object]:
    task = asyncio.ensure_future(coro)
    try:
        while not task.done():
            activity.heartbeat(heartbeat_payload)
            done, _ = await asyncio.wait({task}, timeout=interval_seconds)
            if done:
                break
        return await task
    finally:
        if not task.done():
            task.cancel()


@activity.defn(name="execute_agent_step")
async def execute_agent_step_activity(step: dict[str, object]) -> dict[str, object]:
    """Execute one orchestration step via the container-bound AgentRunner with heartbeats."""
    if _STEP_HANDLER is None:
        raise RuntimeError("Temporal execute_agent_step handler is not bound to AppContainer.")
    return await _run_with_heartbeat(
        _STEP_HANDLER(step),
        heartbeat_payload={"step_id": step.get("id"), "status": "running"},
    )


@activity.defn(name="ingest_cdc_delta")
async def ingest_cdc_delta_activity(event: dict[str, object]) -> dict[str, object]:
    """Ingest CDC delta event directly into Qdrant/KG via container-bound RAGService."""
    if _CDC_HANDLER is None:
        raise RuntimeError("Temporal ingest_cdc_delta handler is not bound to AppContainer.")
    return await _run_with_heartbeat(
        _CDC_HANDLER(event),
        heartbeat_payload={"source_key": event.get("source_key"), "status": "ingesting"},
    )


@workflow.defn(name="AgentExecutionWorkflow")
class AgentExecutionWorkflow:
    """Durable multi-step orchestration workflow with pause/resume/cancel/append signals."""

    def __init__(self) -> None:
        self._paused = False
        self._cancelled = False
        self._steps: list[dict[str, object]] = []
        self._completed: list[dict[str, object]] = []
        self._seen_ids: set[str] = set()

    @workflow.signal
    def pause(self) -> None:
        self._paused = True

    @workflow.signal
    def resume(self) -> None:
        self._paused = False

    @workflow.signal
    def cancel_execution(self) -> None:
        self._cancelled = True

    @workflow.signal
    def cancel_processing(self) -> None:
        self._cancelled = True

    @workflow.signal
    def append_step(self, step: dict[str, object]) -> None:
        step_id = str(step.get("id", "")).strip()
        agent = str(step.get("agent", "")).strip()
        if not step_id or step_id in self._seen_ids:
            raise ValueError(f"Duplicate or empty step id: {step_id!r}")
        if agent not in _ALLOWED_AGENTS:
            raise ValueError(f"Agent not allowlisted: {agent!r}")
        self._seen_ids.add(step_id)
        self._steps.append(dict(step))

    @workflow.run
    async def run(
        self,
        initial_steps: list[dict[str, object]],
        heartbeat_timeout_seconds: int = 60,
        continue_as_new_events: int = _CONTINUE_AS_NEW_THRESHOLD,
    ) -> dict[str, object]:
        for s in initial_steps:
            self.append_step(s)
        retry = RetryPolicy(maximum_attempts=2, initial_interval=timedelta(seconds=2))
        hb = timedelta(seconds=max(10, heartbeat_timeout_seconds))
        threshold = max(50, continue_as_new_events)
        while self._steps and not self._cancelled:
            await workflow.wait_condition(lambda: not self._paused or self._cancelled)
            if self._cancelled:
                break
            current = self._steps.pop(0)
            result = await workflow.execute_activity(
                execute_agent_step_activity,
                current,
                start_to_close_timeout=timedelta(minutes=5),
                heartbeat_timeout=hb,
                retry_policy=retry,
            )
            self._completed.append(result)
            if workflow.info().get_current_history_length() >= threshold:
                workflow.continue_as_new(
                    args=[self._steps, heartbeat_timeout_seconds, threshold]
                )
        return {"status": "cancelled" if self._cancelled else "completed", "results": self._completed}


@workflow.defn(name="RealtimeKnowledgeCdcWorkflow")
class RealtimeKnowledgeCdcWorkflow:
    """Long-running CDC ingestion workflow with cancel_processing & continue_as_new."""

    def __init__(self) -> None:
        self._cancelled = False
        self._pending: list[dict[str, object]] = []

    @workflow.signal
    def enqueue_delta(self, event: dict[str, object]) -> None:
        self._pending.append(dict(event))

    @workflow.signal
    def cancel_processing(self) -> None:
        self._cancelled = True

    @workflow.signal
    def cancel_ingestion(self) -> None:
        self._cancelled = True

    @workflow.run
    async def run(
        self,
        initial_events: list[dict[str, object]] | None = None,
        heartbeat_timeout_seconds: int = 60,
        continue_as_new_events: int = _CONTINUE_AS_NEW_THRESHOLD,
    ) -> dict[str, object]:
        if initial_events:
            self._pending.extend(initial_events)
        processed = 0
        retry = RetryPolicy(maximum_attempts=3, initial_interval=timedelta(seconds=3))
        hb = timedelta(seconds=max(10, heartbeat_timeout_seconds))
        threshold = max(50, continue_as_new_events)
        while not self._cancelled:
            await workflow.wait_condition(lambda: bool(self._pending) or self._cancelled)
            if self._cancelled:
                break
            ev = self._pending.pop(0)
            await workflow.execute_activity(
                ingest_cdc_delta_activity,
                ev,
                start_to_close_timeout=timedelta(minutes=10),
                heartbeat_timeout=hb,
                retry_policy=retry,
            )
            processed += 1
            if workflow.info().get_current_history_length() >= threshold:
                workflow.continue_as_new(
                    args=[self._pending, heartbeat_timeout_seconds, threshold]
                )
        return {"status": "cancelled", "processed": processed}
