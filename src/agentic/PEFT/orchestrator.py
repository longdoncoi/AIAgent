"""Bounded async training job orchestrator with subprocess GPU isolation, cancel, retry, and SSE."""

from __future__ import annotations

import asyncio
import contextlib
import logging
import queue as std_queue
import shutil
import threading
import time
import uuid
from collections.abc import AsyncGenerator
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from src.agentic.PEFT.config import PEFTServiceSettings
from src.agentic.PEFT.engine import (
    EngineResult,
    execute_simulated_job,
    execute_training_job,
)
from src.agentic.PEFT.errors import (
    PEFTCapabilityError,
    PEFTConflictError,
    PEFTJobCancelledError,
    PEFTNotFoundError,
    PEFTQueueFullError,
    PEFTSecurityError,
    PEFTValidationError,
)
from src.agentic.PEFT.observability import JOB_ID_VAR, PEFTMetrics
from src.agentic.PEFT.registry import TERMINAL_STATUSES, PEFTRegistry, safe_remove_dir
from src.agentic.PEFT.schemas import (
    AdapterRecord,
    AdapterStage,
    CreateTrainingJobRequest,
    JobEvent,
    JobRecord,
    JobStatus,
    TrainingMetrics,
)
from src.agentic.PEFT.worker_proc import (
    create_spawn_context,
    run_training_subprocess_entry,
    serialize_engine_result,
)

logger = logging.getLogger(__name__)


@dataclass
class _QueuedWork:
    job_id: str
    req: CreateTrainingJobRequest
    tenant_id: str
    trainable_params_estimate: int
    dataset_digest: str | None
    resolved_resume_checkpoint: str | None
    resolved_xlora_adapters: dict[str, str] | None
    cancel_event: threading.Event


class PEFTJobOrchestrator:
    """Executes fine-tuning jobs inside a bounded pool with killable subprocesses for real GPU runs."""

    def __init__(
        self,
        settings: PEFTServiceSettings,
        registry: PEFTRegistry,
        metrics: PEFTMetrics,
    ) -> None:
        self._settings = settings
        self._registry = registry
        self._metrics = metrics
        self._queue: asyncio.Queue[_QueuedWork] = asyncio.Queue(
            maxsize=settings.training.max_queue_depth
        )
        self._workers: list[asyncio.Task[None]] = []
        self._cancel_events: dict[str, threading.Event] = {}
        self._active_procs: dict[str, Any] = {}
        self._subscribers: dict[str, set[asyncio.Queue[JobEvent | None]]] = {}
        self._running = False

    async def start(self) -> None:
        if self._running:
            return
        self._running = True
        for idx in range(self._settings.training.max_concurrent_jobs):
            task = asyncio.create_task(self._worker_loop(idx), name=f"peft-worker-{idx}")
            self._workers.append(task)

    async def stop(self) -> None:
        self._running = False
        for ev in list(self._cancel_events.values()):
            ev.set()
        for proc in list(self._active_procs.values()):
            await asyncio.to_thread(self._terminate_process, proc, 5.0)
        for task in self._workers:
            task.cancel()
        if self._workers:
            await asyncio.gather(*self._workers, return_exceptions=True)
        self._workers.clear()
        for job_id in list(self._subscribers.keys()):
            await self._close_subscribers(job_id)

    @property
    def queue_depth(self) -> int:
        return self._queue.qsize()

    async def enqueue(
        self,
        *,
        job: JobRecord,
        req: CreateTrainingJobRequest,
        trainable_params_estimate: int,
        dataset_digest: str | None,
        resolved_resume_checkpoint: str | None = None,
        resolved_xlora_adapters: dict[str, str] | None = None,
    ) -> None:
        cancel_event = threading.Event()
        item = _QueuedWork(
            job_id=job.job_id,
            req=req,
            tenant_id=job.tenant_id,
            trainable_params_estimate=trainable_params_estimate,
            dataset_digest=dataset_digest,
            resolved_resume_checkpoint=resolved_resume_checkpoint,
            resolved_xlora_adapters=resolved_xlora_adapters,
            cancel_event=cancel_event,
        )
        try:
            self._queue.put_nowait(item)
        except asyncio.QueueFull as exc:
            self._metrics.queue_rejections.labels(reason="queue_full").inc()
            raise PEFTQueueFullError(
                f"Training queue reached capacity ({self._settings.training.max_queue_depth})."
            ) from exc
        self._cancel_events[job.job_id] = cancel_event
        self._metrics.jobs_queued.set(self._queue.qsize())
        await self._emit(job.job_id, "queued", f"Job '{job.name}' queued for execution.")

    async def request_cancel(self, job_id: str, *, tenant_id: str) -> JobRecord:
        ev = self._cancel_events.get(job_id)

        def _mark_if_queued(cur: JobRecord) -> bool:
            if cur.status == JobStatus.QUEUED:
                cur.status = JobStatus.CANCELLED
                cur.error_message = "Job cancelled before execution started."
                cur.finished_at = datetime.now(UTC)
                return True
            return False

        job, cancelled_now = await self._registry.transition_job(
            job_id,
            tenant_id=tenant_id,
            forbidden_statuses=TERMINAL_STATUSES,
            updater=_mark_if_queued,
        )
        if job.status in TERMINAL_STATUSES and not cancelled_now:
            return job
        if ev is not None:
            ev.set()
        if cancelled_now:
            await self._emit(job_id, "cancelled", "Job cancelled before execution started.")
            self._metrics.jobs_completed.labels(method=job.method.value, status="cancelled").inc()
            await self._close_subscribers(job_id)
        else:
            await self._emit(job_id, "cancel_requested", "Cancellation signal sent to worker.")
        return job

    async def subscribe(
        self,
        job_id: str,
        *,
        tenant_id: str,
        after_seq: int = 0,
    ) -> AsyncGenerator[JobEvent | None, None]:
        """Yield historical events, live events, and periodic `None` heartbeats for SSE keepalive."""
        # Defense-in-depth tenant check inside orchestrator.
        await self._registry.get_job(job_id, tenant_id=tenant_id)
        q: asyncio.Queue[JobEvent | None] = asyncio.Queue(maxsize=256)
        self._subscribers.setdefault(job_id, set()).add(q)
        heartbeat = self._settings.training.heartbeat_interval_seconds
        try:
            history = await self._registry.list_events(job_id, after_seq=after_seq, limit=1000)
            last_seq = after_seq
            for ev in history:
                last_seq = ev.seq
                yield ev
            job = await self._registry.get_job(job_id, tenant_id=tenant_id)
            if job.status in TERMINAL_STATUSES:
                return
            while True:
                try:
                    item = await asyncio.wait_for(q.get(), timeout=heartbeat)
                except TimeoutError:
                    # Signal SSE layer to send `: keepalive\n\n` so proxies don't drop idle streams.
                    yield None
                    continue
                if item is None:
                    break
                if item.seq > last_seq:
                    last_seq = item.seq
                    yield item
        finally:
            subs = self._subscribers.get(job_id)
            if subs is not None:
                subs.discard(q)
                if not subs:
                    self._subscribers.pop(job_id, None)

    def _push_reliable(self, q: asyncio.Queue[JobEvent | None], item: JobEvent | None) -> None:
        if q.full():
            with contextlib.suppress(asyncio.QueueEmpty):
                q.get_nowait()
        with contextlib.suppress(asyncio.QueueFull):
            q.put_nowait(item)

    async def _emit(
        self,
        job_id: str,
        event_type: str,
        message: str,
        *,
        metrics: dict[str, object] | None = None,
    ) -> None:
        ev = await self._registry.append_event(job_id, event_type, message, metrics=metrics)
        for q in list(self._subscribers.get(job_id, ())):
            if event_type in {"succeeded", "failed", "cancelled"}:
                self._push_reliable(q, ev)
            elif not q.full():
                q.put_nowait(ev)

    async def _close_subscribers(self, job_id: str) -> None:
        for q in list(self._subscribers.get(job_id, ())):
            # Always evict oldest buffered item so the terminal sentinel is never dropped.
            self._push_reliable(q, None)

    @staticmethod
    def _terminate_process(proc: Any, grace_seconds: float) -> None:
        if not proc.is_alive():
            return
        proc.terminate()
        proc.join(timeout=grace_seconds)
        if proc.is_alive():
            proc.kill()
            proc.join(timeout=5.0)

    async def _worker_loop(self, worker_idx: int) -> None:
        loop = asyncio.get_running_loop()
        while self._running:
            try:
                work = await self._queue.get()
            except asyncio.CancelledError:
                break
            self._metrics.jobs_queued.set(self._queue.qsize())
            tok = JOB_ID_VAR.set(work.job_id)
            self._metrics.jobs_active.inc()
            try:
                await self._execute_work(work, loop, worker_idx)
            except Exception as exc:  # pragma: no cover - defensive worker guard
                logger.exception("Unhandled worker error for job %s: %s", work.job_id, exc)
            finally:
                self._metrics.jobs_active.dec()
                self._cancel_events.pop(work.job_id, None)
                self._active_procs.pop(work.job_id, None)
                await self._close_subscribers(work.job_id)
                JOB_ID_VAR.reset(tok)
                self._queue.task_done()

    async def _record_progress(
        self,
        work: _QueuedWork,
        phase: str,
        msg: str,
        pct: float,
        metrics: TrainingMetrics | None,
    ) -> None:
        phase_map = {
            "preparing": JobStatus.PREPARING,
            "running": JobStatus.RUNNING,
            "evaluating": JobStatus.EVALUATING,
            "saving": JobStatus.SAVING,
        }

        def _update(cur: JobRecord) -> bool:
            cur.status = phase_map.get(phase, cur.status)
            cur.progress_percent = round(pct, 2)
            if metrics is not None:
                cur.latest_metrics = metrics
                cur.current_step = metrics.step
            return True

        _, updated = await self._registry.transition_job(
            work.job_id,
            tenant_id=work.tenant_id,
            forbidden_statuses=TERMINAL_STATUSES,
            updater=_update,
        )
        if not updated:
            return
        if metrics is not None:
            method_label = work.req.peft_config.method.value
            if metrics.train_loss is not None:
                self._metrics.latest_train_loss.labels(method=method_label).set(metrics.train_loss)
            if metrics.peak_vram_gb is not None:
                self._metrics.peak_vram_gb.labels(method=method_label).set(metrics.peak_vram_gb)
        await self._emit(
            work.job_id,
            phase,
            msg,
            metrics=metrics.model_dump(mode="json") if metrics else None,
        )

    async def _run_in_subprocess(self, work: _QueuedWork) -> EngineResult:
        ctx = create_spawn_context()
        mp_cancel = ctx.Event()
        mp_queue: Any = ctx.Queue(maxsize=1024)
        proc = ctx.Process(
            target=run_training_subprocess_entry,
            kwargs={
                "job_id": work.job_id,
                "req_json": work.req.model_dump_json(),
                "settings_json": self._settings.model_dump_json(),
                "resolved_resume_checkpoint": work.resolved_resume_checkpoint,
                "resolved_xlora_adapters": work.resolved_xlora_adapters,
                "cancel_event": mp_cancel,
                "event_queue": mp_queue,
                "tenant_id": work.tenant_id,
            },
            daemon=True,
        )
        proc.start()
        self._active_procs[work.job_id] = proc

        deadline = time.monotonic() + self._settings.training.max_job_runtime_seconds
        cancel_sent_at: float | None = None
        result: EngineResult | None = None

        try:
            while True:
                if work.cancel_event.is_set() and cancel_sent_at is None:
                    mp_cancel.set()
                    cancel_sent_at = time.monotonic()
                if (
                    cancel_sent_at is not None
                    and time.monotonic() - cancel_sent_at > self._settings.training.cancel_grace_seconds
                ):
                    await asyncio.to_thread(self._terminate_process, proc, 5.0)
                    raise PEFTJobCancelledError(f"Job '{work.job_id}' terminated after cancel grace period.")
                if time.monotonic() >= deadline:
                    mp_cancel.set()
                    await asyncio.to_thread(self._terminate_process, proc, 5.0)
                    raise TimeoutError()

                try:
                    msg = await asyncio.to_thread(mp_queue.get, True, 0.2)
                except std_queue.Empty:
                    if not proc.is_alive():
                        break
                    continue

                kind = msg[0]
                if kind == "progress":
                    _, phase, text, pct, raw_metrics = msg
                    parsed = TrainingMetrics.model_validate(raw_metrics) if raw_metrics else None
                    await self._record_progress(work, phase, text, pct, parsed)
                elif kind == "result":
                    result = serialize_engine_result(msg[1])
                elif kind == "cancelled":
                    raise PEFTJobCancelledError(str(msg[1]))
                elif kind == "fatal_error":
                    err_code, err_msg = str(msg[1]), str(msg[2])
                    if err_code == "capability_unavailable":
                        raise PEFTCapabilityError(err_msg)
                    if err_code == "security_violation":
                        raise PEFTSecurityError(err_msg)
                    if err_code == "not_found":
                        raise PEFTNotFoundError(err_msg)
                    if err_code == "conflict":
                        raise PEFTConflictError(err_msg)
                    if err_code == "queue_full":
                        raise PEFTQueueFullError(err_msg)
                    raise PEFTValidationError(err_msg, source_code=err_code)
                elif kind == "error":
                    raise RuntimeError(f"{msg[1]}: {msg[2]}")

            await asyncio.to_thread(proc.join, 5.0)
            if result is None:
                if work.cancel_event.is_set():
                    raise PEFTJobCancelledError(f"Job '{work.job_id}' cancelled.")
                raise RuntimeError(f"Training subprocess exited unexpectedly (exitcode={proc.exitcode}).")
            return result
        finally:
            self._active_procs.pop(work.job_id, None)
            normal_exit = result is not None and not proc.is_alive()
            if proc.is_alive():
                await asyncio.to_thread(self._terminate_process, proc, 5.0)
            mp_queue.close()
            if normal_exit:
                with contextlib.suppress(Exception):
                    mp_queue.join_thread()
            else:
                # Prevent hung feeder thread when child was killed mid-pipe write.
                with contextlib.suppress(Exception):
                    mp_queue.cancel_join_thread()

    @staticmethod
    def _cleanup_attempt_artifacts(
        *,
        adapters_dir: Path,
        checkpoints_dir: Path,
        exports_dir: Path,
        job_id: str,
        tenant_id: str,
        job_name: str,
        merge_on_complete: bool,
        resolved_resume_checkpoint: str | None,
    ) -> None:
        partial_adapter = adapters_dir / job_id
        if partial_adapter.exists() and partial_adapter.is_dir() and not partial_adapter.is_symlink():
            shutil.rmtree(partial_adapter, ignore_errors=True)
        job_ckpt_dir = checkpoints_dir / job_id
        resume_inside_ckpt = False
        if resolved_resume_checkpoint:
            resume_path = Path(resolved_resume_checkpoint).resolve()
            ckpt_resolved = job_ckpt_dir.resolve()
            resume_inside_ckpt = resume_path == ckpt_resolved or ckpt_resolved in resume_path.parents
        if (
            not resume_inside_ckpt
            and job_ckpt_dir.exists()
            and job_ckpt_dir.is_dir()
            and not job_ckpt_dir.is_symlink()
        ):
            shutil.rmtree(job_ckpt_dir, ignore_errors=True)
        if merge_on_complete:
            partial_export = exports_dir / tenant_id / f"{job_name}-{job_id[:8]}"
            safe_remove_dir(exports_dir, str(partial_export))

    async def _execute_work(
        self, work: _QueuedWork, loop: asyncio.AbstractEventLoop, worker_idx: int
    ) -> None:
        started = time.monotonic()

        def _mark_preparing(cur: JobRecord) -> bool:
            if work.cancel_event.is_set():
                cur.status = JobStatus.CANCELLED
                cur.finished_at = datetime.now(UTC)
                return True
            cur.started_at = datetime.now(UTC)
            cur.status = JobStatus.PREPARING
            return True

        job, transitioned = await self._registry.transition_job(
            work.job_id,
            tenant_id=work.tenant_id,
            forbidden_statuses=TERMINAL_STATUSES,
            updater=_mark_preparing,
        )
        if not transitioned:
            return
        if job.status == JobStatus.CANCELLED:
            self._metrics.jobs_completed.labels(method=job.method.value, status="cancelled").inc()
            return

        await self._emit(work.job_id, "started", f"Assigned to worker-{worker_idx}.")

        def on_progress(phase: str, msg: str, pct: float, metrics: TrainingMetrics | None) -> None:
            fut = asyncio.run_coroutine_threadsafe(
                self._record_progress(work, phase, msg, pct, metrics), loop
            )
            try:
                fut.result(timeout=5.0)
            except Exception:
                logger.warning("Timed out persisting progress event for job %s", work.job_id)

        attempts = self._settings.training.job_retry_attempts + 1
        last_error: str | None = None
        result: EngineResult | None = None

        for attempt in range(1, attempts + 1):
            if attempt > 1 and self._settings.storage.backend != "memory":
                await asyncio.to_thread(
                    self._cleanup_attempt_artifacts,
                    adapters_dir=self._settings.adapters_dir,
                    checkpoints_dir=self._settings.checkpoints_dir,
                    exports_dir=self._settings.exports_dir,
                    job_id=work.job_id,
                    tenant_id=work.tenant_id,
                    job_name=work.req.name,
                    merge_on_complete=work.req.merge_on_complete,
                    resolved_resume_checkpoint=work.resolved_resume_checkpoint,
                )
            try:
                if work.req.simulated:
                    result = await asyncio.wait_for(
                        asyncio.to_thread(
                            execute_simulated_job,
                            job_id=work.job_id,
                            req=work.req,
                            settings=self._settings,
                            trainable_params=work.trainable_params_estimate,
                            dataset_digest=work.dataset_digest,
                            cancel_event=work.cancel_event,
                            on_progress=on_progress,
                            tenant_id=work.tenant_id,
                        ),
                        timeout=self._settings.training.max_job_runtime_seconds,
                    )
                elif self._settings.training.execution_backend == "subprocess":
                    result = await self._run_in_subprocess(work)
                else:
                    result = await asyncio.wait_for(
                        asyncio.to_thread(
                            execute_training_job,
                            job_id=work.job_id,
                            req=work.req,
                            settings=self._settings,
                            cancel_event=work.cancel_event,
                            on_progress=on_progress,
                            resolved_resume_checkpoint=work.resolved_resume_checkpoint,
                            resolved_xlora_adapters=work.resolved_xlora_adapters,
                            tenant_id=work.tenant_id,
                        ),
                        timeout=self._settings.training.max_job_runtime_seconds,
                    )
                break
            except PEFTJobCancelledError:
                def _mark_cancelled(cur: JobRecord) -> bool:
                    cur.status = JobStatus.CANCELLED
                    cur.error_message = "Job cancelled by user request."
                    cur.finished_at = datetime.now(UTC)
                    return True

                job, transitioned = await self._registry.transition_job(
                    work.job_id,
                    tenant_id=work.tenant_id,
                    forbidden_statuses=TERMINAL_STATUSES,
                    updater=_mark_cancelled,
                )
                if transitioned:
                    await self._emit(work.job_id, "cancelled", "Job cancelled by user request.")
                    self._metrics.jobs_completed.labels(method=job.method.value, status="cancelled").inc()
                return
            except (
                PEFTValidationError,
                PEFTCapabilityError,
                PEFTSecurityError,
                PEFTNotFoundError,
                PEFTConflictError,
                PEFTQueueFullError,
            ) as exc:
                last_error = exc.message
                break
            except TimeoutError:
                last_error = (
                    f"Job exceeded max_job_runtime_seconds ({self._settings.training.max_job_runtime_seconds}s)."
                )
                work.cancel_event.set()
                break
            except Exception as exc:
                last_error = f"{type(exc).__name__}: {exc}"
                if attempt < attempts and not work.cancel_event.is_set():
                    await self._emit(
                        work.job_id,
                        "retrying",
                        f"Attempt {attempt}/{attempts} failed ({last_error}); retrying.",
                    )
                    await asyncio.sleep(self._settings.training.job_retry_backoff_seconds)
                    continue
                break

        duration = time.monotonic() - started
        if result is None:
            def _mark_failed(cur: JobRecord) -> bool:
                cur.status = JobStatus.FAILED
                cur.error_message = last_error or "Unknown training error."
                cur.finished_at = datetime.now(UTC)
                return True

            job, transitioned = await self._registry.transition_job(
                work.job_id,
                tenant_id=work.tenant_id,
                forbidden_statuses=TERMINAL_STATUSES,
                updater=_mark_failed,
            )
            if transitioned:
                await self._emit(work.job_id, "failed", last_error or "Unknown training error.")
                self._metrics.jobs_completed.labels(method=job.method.value, status="failed").inc()
                self._metrics.job_duration.labels(method=job.method.value, status="failed").observe(duration)
            return

        adapter_id = f"adp_{uuid.uuid4().hex[:16]}"
        adapter = AdapterRecord(
            adapter_id=adapter_id,
            tenant_id=job.tenant_id,
            job_id=job.job_id,
            name=job.name,
            base_model=job.base_model,
            base_model_revision=job.base_model_revision,
            method=job.method,
            task_type=job.task_type,
            stage=AdapterStage.DRAFT,
            artifact_path=str(result.adapter_dir),
            merged_export_path=str(result.merged_export_dir) if result.merged_export_dir else None,
            sha256_manifest=result.sha256_manifest,
            bundle_sha256=result.bundle_sha256,
            size_bytes=result.size_bytes,
            trainable_params=result.trainable_params,
            eval_metrics=result.eval_metrics,
            peft_config=job.peft_config,
            dataset_digest=result.dataset_digest,
            tags=list(job.tags),
        )

        def _mark_succeeded(cur: JobRecord) -> bool:
            cur.status = JobStatus.SUCCEEDED
            cur.progress_percent = 100.0
            cur.current_step = result.total_steps
            cur.total_steps = result.total_steps
            cur.adapter_id = adapter_id
            cur.checkpoint_dir = str(result.checkpoint_dir)
            cur.merged_export_dir = str(result.merged_export_dir) if result.merged_export_dir else None
            cur.latest_metrics = result.final_metrics
            cur.finished_at = datetime.now(UTC)
            return True

        job, transitioned = await self._registry.complete_job_with_adapter(
            work.job_id,
            tenant_id=work.tenant_id,
            forbidden_statuses=TERMINAL_STATUSES,
            adapter=adapter,
            updater=_mark_succeeded,
        )
        if not transitioned:
            if self._settings.storage.backend != "memory":
                await asyncio.to_thread(safe_remove_dir, self._settings.adapters_dir, str(result.adapter_dir))
                if result.merged_export_dir is not None:
                    await asyncio.to_thread(
                        safe_remove_dir, self._settings.exports_dir, str(result.merged_export_dir)
                    )
            return
        self._metrics.adapters_registered.labels(method=job.method.value).inc()
        await self._emit(
            work.job_id,
            "succeeded",
            f"Training finished; adapter '{adapter_id}' registered.",
            metrics=result.final_metrics.model_dump(mode="json"),
        )
        self._metrics.jobs_completed.labels(method=job.method.value, status="succeeded").inc()
        self._metrics.job_duration.labels(method=job.method.value, status="succeeded").observe(duration)
