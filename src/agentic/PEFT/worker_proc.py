"""Subprocess worker entrypoint providing hard GPU VRAM reclaim on timeout or cancel."""

from __future__ import annotations

import multiprocessing as mp
import queue as std_queue
from pathlib import Path
from typing import Any

from src.agentic.PEFT.config import PEFTServiceSettings
from src.agentic.PEFT.engine import EngineResult, execute_training_job
from src.agentic.PEFT.errors import PEFTJobCancelledError, PEFTServiceError
from src.agentic.PEFT.schemas import CreateTrainingJobRequest, TrainingMetrics


def _put_terminal(event_queue: Any, item: tuple[Any, ...], *, timeout: float = 2.0) -> None:
    """Best-effort bounded put so terminal events never block exit if parent stopped draining."""
    try:
        event_queue.put(item, timeout=timeout)
    except std_queue.Full:
        return


def run_training_subprocess_entry(
    *,
    job_id: str,
    req_json: str,
    settings_json: str,
    resolved_resume_checkpoint: str | None,
    resolved_xlora_adapters: dict[str, str] | None,
    cancel_event: Any,
    event_queue: Any,
    tenant_id: str | None = None,
) -> None:
    """Target function executed in a spawned child process."""
    req = CreateTrainingJobRequest.model_validate_json(req_json)
    settings = PEFTServiceSettings.model_validate_json(settings_json)

    def on_progress(phase: str, msg: str, pct: float, metrics: TrainingMetrics | None) -> None:
        item = (
            "progress",
            phase,
            msg,
            pct,
            metrics.model_dump(mode="json") if metrics is not None else None,
        )
        # Never block indefinitely on progress events if parent stopped draining during cancel/hang.
        while not cancel_event.is_set():
            try:
                event_queue.put(item, timeout=0.5)
                return
            except std_queue.Full:
                continue

    try:
        res = execute_training_job(
            job_id=job_id,
            req=req,
            settings=settings,
            cancel_event=cancel_event,
            on_progress=on_progress,
            resolved_resume_checkpoint=resolved_resume_checkpoint,
            resolved_xlora_adapters=resolved_xlora_adapters,
            tenant_id=tenant_id,
        )
        _put_terminal(
            event_queue,
            (
                "result",
                {
                    "adapter_dir": str(res.adapter_dir),
                    "checkpoint_dir": str(res.checkpoint_dir),
                    "merged_export_dir": str(res.merged_export_dir)
                    if res.merged_export_dir is not None
                    else None,
                    "trainable_params": res.trainable_params,
                    "total_steps": res.total_steps,
                    "final_metrics": res.final_metrics.model_dump(mode="json"),
                    "eval_metrics": res.eval_metrics,
                    "dataset_digest": res.dataset_digest,
                    "sha256_manifest": res.sha256_manifest,
                    "bundle_sha256": res.bundle_sha256,
                    "size_bytes": res.size_bytes,
                },
            ),
        )
    except PEFTJobCancelledError as exc:
        _put_terminal(event_queue, ("cancelled", exc.message))
    except PEFTServiceError as exc:
        _put_terminal(event_queue, ("fatal_error", exc.code, exc.message))
    except Exception as exc:
        _put_terminal(event_queue, ("error", type(exc).__name__, str(exc)))


def serialize_engine_result(payload: dict[str, Any]) -> EngineResult:
    return EngineResult(
        adapter_dir=Path(str(payload["adapter_dir"])),
        checkpoint_dir=Path(str(payload["checkpoint_dir"])),
        merged_export_dir=Path(str(payload["merged_export_dir"]))
        if payload.get("merged_export_dir")
        else None,
        trainable_params=int(payload["trainable_params"]),
        total_steps=int(payload["total_steps"]),
        final_metrics=TrainingMetrics.model_validate(payload["final_metrics"]),
        eval_metrics={str(k): float(v) for k, v in dict(payload.get("eval_metrics", {})).items()},
        dataset_digest=str(payload["dataset_digest"]) if payload.get("dataset_digest") is not None else None,
        sha256_manifest={str(k): str(v) for k, v in dict(payload.get("sha256_manifest", {})).items()},
        bundle_sha256=str(payload["bundle_sha256"]),
        size_bytes=int(payload["size_bytes"]),
    )


def create_spawn_context() -> mp.context.SpawnContext:
    return mp.get_context("spawn")
