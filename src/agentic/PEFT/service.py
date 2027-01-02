"""Application service layer orchestrating validation, training, registry, merge, and export."""

from __future__ import annotations

import asyncio
import json
import shutil
import time
import uuid
from contextlib import nullcontext
from datetime import UTC, datetime
from typing import Any

from src.agentic.PEFT.catalog import get_method_metadata, list_methods, recommend_method
from src.agentic.PEFT.config import PEFTServiceSettings
from src.agentic.PEFT.dataset import validate_and_summarize_dataset
from src.agentic.PEFT.engine import export_merged_adapter_on_disk, merge_adapters_on_disk
from src.agentic.PEFT.errors import (
    PEFTCapabilityError,
    PEFTConflictError,
    PEFTQueueFullError,
    PEFTSecurityError,
    PEFTValidationError,
)
from src.agentic.PEFT.estimator import estimate_resources
from src.agentic.PEFT.factory import (
    probe_ml_runtime,
    require_packages,
    validate_config_compatibility,
)
from src.agentic.PEFT.observability import PEFTMetrics, get_tracer
from src.agentic.PEFT.orchestrator import PEFTJobOrchestrator
from src.agentic.PEFT.registry import PEFTRegistry, compute_directory_manifest, safe_remove_dir
from src.agentic.PEFT.schemas import (
    AdapterRecord,
    AdapterStage,
    CreateTrainingJobRequest,
    EstimateRequest,
    EstimateResponse,
    ExportMergedModelRequest,
    JobRecord,
    JobStatus,
    MergeAdaptersRequest,
    MethodMetadata,
    PEFTCategory,
    PEFTMethod,
    PromptTuningConfigSpec,
    RecommendMethodRequest,
    RecommendMethodResponse,
    XLoRAConfigSpec,
)
from src.agentic.PEFT.security import (
    PEFTPrincipal,
    safe_resolve_under,
    validate_external_adapter_reference,
    validate_model_reference,
    validate_slug,
)


def _start_span(name: str) -> Any:
    tracer = get_tracer()
    if tracer is None:
        return nullcontext()
    return tracer.start_as_current_span(name)


def _check_cuda_available() -> bool | None:
    try:
        import torch

        return bool(torch.cuda.is_available())
    except ImportError:
        return None


class PEFTApplicationService:
    """Facade powering HTTP handlers, CLI utilities, and automated workers."""

    def __init__(self, settings: PEFTServiceSettings) -> None:
        self.settings = settings
        self.metrics = PEFTMetrics()
        self.registry = PEFTRegistry(settings)
        self.orchestrator = PEFTJobOrchestrator(settings, self.registry, self.metrics)
        self._recovered_jobs = 0
        self._cuda_cache: tuple[float, bool | None] | None = None

    async def start(self) -> None:
        self._recovered_jobs = await self.registry.start()
        await self.orchestrator.start()

    async def close(self) -> None:
        await self.orchestrator.stop()
        await self.registry.close()

    async def _get_cuda_available_cached(self) -> bool | None:
        now = time.monotonic()
        if self._cuda_cache is not None and (now - self._cuda_cache[0]) < 60.0:
            return self._cuda_cache[1]
        available = await asyncio.to_thread(_check_cuda_available)
        self._cuda_cache = (now, available)
        return available

    async def health_snapshot(self) -> dict[str, object]:
        runtime = probe_ml_runtime()
        db_ok = True
        db_error: str | None = None
        try:
            await self.registry.ping()
        except Exception as exc:
            db_ok = False
            db_error = f"{type(exc).__name__}: {exc}"

        free_disk_bytes: int | None = None
        disk_ok = True
        if self.settings.storage.backend != "memory":
            try:
                usage = await asyncio.to_thread(shutil.disk_usage, self.settings.storage.root_dir)
                free_disk_bytes = int(usage.free)
                disk_ok = free_disk_bytes >= self.settings.storage.min_free_disk_bytes
            except OSError:
                disk_ok = False

        training_ready = all(
            runtime.get(k, False) for k in ("torch", "transformers", "peft", "safetensors")
        )
        gpu_available = (
            await self._get_cuda_available_cached() if runtime.get("torch", False) else None
        )
        gpu_ok = (not self.settings.training.require_gpu) or (gpu_available is True)
        strict_ok = (not self.settings.is_strict) or (training_ready and db_ok and disk_ok and gpu_ok)
        overall_ok = db_ok and disk_ok and gpu_ok and strict_ok

        snap: dict[str, object] = {
            "status": "ok" if overall_ok else "degraded",
            "service": self.settings.obs.service_name,
            "version": self.settings.obs.service_version,
            "environment": self.settings.environment,
            "storage_backend": self.settings.storage.backend,
            "database_ok": db_ok,
            "disk_ok": disk_ok,
            "free_disk_bytes": free_disk_bytes,
            "queue_depth": self.orchestrator.queue_depth,
            "recovered_orphan_jobs": self._recovered_jobs,
            "ml_runtime": runtime,
            "gpu_available": gpu_available,
            "training_ready": training_ready,
            "qlora_ready": runtime.get("bitsandbytes", False),
        }
        if db_error is not None:
            snap["database_error"] = db_error
        return snap

    def list_methods(self, *, category: PEFTCategory | None = None) -> list[MethodMetadata]:
        return list_methods(category=category)

    def get_method(self, method: PEFTMethod) -> MethodMetadata:
        return get_method_metadata(method)

    def recommend(self, req: RecommendMethodRequest) -> RecommendMethodResponse:
        return recommend_method(req)

    def estimate(self, req: EstimateRequest) -> EstimateResponse:
        return estimate_resources(req)

    async def _resolve_resume_checkpoint(
        self, raw_checkpoint: str, *, tenant_id: str
    ) -> str:
        resolved = safe_resolve_under(self.settings.checkpoints_dir, raw_checkpoint)
        ckpts_root = self.settings.checkpoints_dir.resolve()
        if resolved == ckpts_root:
            raise PEFTSecurityError("resume_from_checkpoint must point to a specific job checkpoint directory.")
        rel = resolved.relative_to(ckpts_root)
        owner_job_id = rel.parts[0]
        # Verify the owning job belongs to this tenant (blocks cross-tenant checkpoint reads).
        await self.registry.get_job(owner_job_id, tenant_id=tenant_id)
        if not resolved.exists() or not resolved.is_dir():
            raise PEFTValidationError(
                "Requested resume_from_checkpoint directory does not exist.",
                checkpoint=rel.as_posix(),
            )
        return str(resolved)

    async def _resolve_xlora_adapters(
        self, cfg: XLoRAConfigSpec, *, tenant_id: str
    ) -> dict[str, str]:
        resolved_map: dict[str, str] = {}
        for name, ref in cfg.adapters.items():
            validate_slug(name, field_name="peft_config.adapters key")
            cleaned = ref.strip()
            if cleaned.startswith("adp_"):
                adp = await self.registry.get_adapter(cleaned, tenant_id=tenant_id)
                if adp.merged_export_path and adp.merged_export_path == adp.artifact_path:
                    raise PEFTValidationError(
                        f"Adapter '{cleaned}' is a merged base model and cannot be mounted in xLoRA."
                    )
                local_path = safe_resolve_under(self.settings.adapters_dir, adp.artifact_path)
                resolved_map[name] = str(local_path)
            else:
                local_candidate = validate_external_adapter_reference(
                    cleaned,
                    cfg.adapter_revisions.get(name),
                    self.settings,
                )
                resolved_map[name] = str(local_candidate) if local_candidate is not None else cleaned
        return resolved_map

    async def validate_job_request_async(
        self,
        req: CreateTrainingJobRequest,
        *,
        principal: PEFTPrincipal,
    ) -> tuple[dict[str, object], str | None, dict[str, str] | None]:
        """Async dry-run validation offloading disk/dataset parsing off the event loop."""
        validate_model_reference(req.base_model, req.base_model_revision, self.settings)
        if isinstance(req.peft_config, PromptTuningConfigSpec) and req.peft_config.tokenizer_name_or_path:
            validate_model_reference(
                req.peft_config.tokenizer_name_or_path, req.base_model_revision, self.settings
            )

        warnings = validate_config_compatibility(
            req.peft_config,
            objective=req.objective,
            task_type=req.task_type,
            hyperparams=req.hyperparams,
            limits=self.settings.training,
        )
        if req.simulated and (self.settings.is_strict or not self.settings.training.allow_simulated_fallback):
            raise PEFTSecurityError(
                "Simulated training is disabled by service policy (set PEFT_TRAINING__ALLOW_SIMULATED_FALLBACK=true in non-strict envs)."
            )
        if req.merge_on_complete and not get_method_metadata(req.peft_config.method).supports_merge_and_unload:
            raise PEFTValidationError(
                f"Method '{req.peft_config.method.value}' does not support merge_on_complete."
            )

        resolved_ckpt: str | None = None
        if req.resume_from_checkpoint:
            resolved_ckpt = await self._resolve_resume_checkpoint(
                req.resume_from_checkpoint, tenant_id=principal.tenant_id
            )

        resolved_xlora: dict[str, str] | None = None
        if isinstance(req.peft_config, XLoRAConfigSpec):
            resolved_xlora = await self._resolve_xlora_adapters(
                req.peft_config, tenant_id=principal.tenant_id
            )

        _, ds_summary = await asyncio.to_thread(
            validate_and_summarize_dataset, req.dataset, req.objective, self.settings
        )
        used_params_b = req.model_params_billions or 7.0
        if req.model_params_billions is None:
            warnings.append("model_params_billions not provided; VRAM estimate uses a 7B reference model.")
        est = estimate_resources(
            EstimateRequest(
                model_params_billions=used_params_b,
                peft_config=req.peft_config,
                hyperparams=req.hyperparams,
            )
        )
        summary: dict[str, object] = {
            "valid": True,
            "method": req.peft_config.method.value,
            "objective": req.objective.value,
            "dataset_format": ds_summary.resolved_format.value,
            "dataset_records": ds_summary.record_count,
            "duplicates_removed": ds_summary.duplicates_removed,
            "dataset_digest": ds_summary.sha256_digest,
            "warnings": warnings,
            "estimate_params_billions": used_params_b,
            "reference_estimate": est.model_dump(mode="json"),
        }
        return summary, resolved_ckpt, resolved_xlora

    async def submit_job(
        self,
        req: CreateTrainingJobRequest,
        *,
        principal: PEFTPrincipal,
        idempotency_key: str | None = None,
    ) -> JobRecord:
        with _start_span("peft.submit_job"):
            if idempotency_key:
                existing = await self.registry.get_job_by_idempotency_key(
                    principal.tenant_id, idempotency_key
                )
                if existing is not None:
                    return existing

            validation, resolved_ckpt, resolved_xlora = await self.validate_job_request_async(
                req, principal=principal
            )
            if not req.dry_run and not req.simulated:
                required = ["torch", "transformers", "peft", "datasets", "safetensors"]
                if (
                    req.peft_config.method in {PEFTMethod.QLORA, PEFTMethod.LOFTQ}
                    or getattr(req.peft_config, "quantization", None) is not None
                ):
                    required.append("bitsandbytes")
                require_packages(*required)

            est_dict = validation["reference_estimate"]
            assert isinstance(est_dict, dict)
            est = EstimateResponse.model_validate(est_dict)
            now = datetime.now(UTC)
            job_id = f"job_{uuid.uuid4().hex[:16]}"
            job = JobRecord(
                job_id=job_id,
                tenant_id=principal.tenant_id,
                created_by=principal.subject,
                name=req.name,
                base_model=req.base_model,
                base_model_revision=req.base_model_revision,
                task_type=req.task_type,
                objective=req.objective,
                method=req.peft_config.method,
                peft_config=req.peft_config.model_dump(mode="json"),
                dataset=req.dataset.model_dump(mode="json"),
                hyperparams=req.hyperparams.model_dump(mode="json"),
                status=JobStatus.SUCCEEDED if req.dry_run else JobStatus.QUEUED,
                progress_percent=100.0 if req.dry_run else 0.0,
                estimate=est,
                simulated=req.simulated or req.dry_run,
                idempotency_key=idempotency_key,
                tags=list(req.tags),
                description=req.description,
                created_at=now,
                updated_at=now,
                finished_at=now if req.dry_run else None,
            )
            try:
                persisted, created = await self.registry.create_job_idempotent(
                    job,
                    max_active_for_tenant=None if req.dry_run else self.settings.training.max_jobs_per_tenant,
                )
            except PEFTQueueFullError:
                self.metrics.queue_rejections.labels(reason="tenant_quota").inc()
                raise
            if not created:
                # Concurrent duplicate Idempotency-Key safely returns the winning record.
                return persisted

            if req.dry_run:
                self.metrics.jobs_submitted.labels(
                    method=persisted.method.value,
                    objective=persisted.objective.value,
                    simulated=str(persisted.simulated).lower(),
                ).inc()
                await self.registry.record_audit(
                    tenant_id=principal.tenant_id,
                    actor=principal.subject,
                    action="job.submit",
                    target_id=persisted.job_id,
                    meta={"method": persisted.method.value, "objective": persisted.objective.value},
                )
                await self.registry.append_event(
                    job_id, "dry_run_validated", "Dry-run validation succeeded; no training scheduled."
                )
                return persisted

            try:
                await self.orchestrator.enqueue(
                    job=persisted,
                    req=req,
                    trainable_params_estimate=est.trainable_params,
                    dataset_digest=str(validation["dataset_digest"]),
                    resolved_resume_checkpoint=resolved_ckpt,
                    resolved_xlora_adapters=resolved_xlora,
                )
            except PEFTQueueFullError:
                # Release Idempotency-Key so callers can safely retry once the queue drains.
                await self.registry.delete_job(persisted.job_id, tenant_id=principal.tenant_id)
                raise
            except Exception:
                persisted.status = JobStatus.FAILED
                persisted.idempotency_key = None
                persisted.error_message = "Failed to enqueue job."
                persisted.finished_at = datetime.now(UTC)
                await self.registry.save_job(persisted)
                raise

            self.metrics.jobs_submitted.labels(
                method=persisted.method.value,
                objective=persisted.objective.value,
                simulated=str(persisted.simulated).lower(),
            ).inc()
            await self.registry.record_audit(
                tenant_id=principal.tenant_id,
                actor=principal.subject,
                action="job.submit",
                target_id=persisted.job_id,
                meta={"method": persisted.method.value, "objective": persisted.objective.value},
            )
            return persisted

    async def merge_adapters(
        self,
        req: MergeAdaptersRequest,
        *,
        principal: PEFTPrincipal,
    ) -> AdapterRecord:
        with _start_span("peft.merge_adapters"):
            if req.simulated and (
                self.settings.is_strict or not self.settings.training.allow_simulated_fallback
            ):
                raise PEFTSecurityError("Simulated merge is disabled by service policy.")

            adapters: list[AdapterRecord] = [
                await self.registry.get_adapter(aid, tenant_id=principal.tenant_id)
                for aid in req.adapter_ids
            ]
            if len({a.base_model for a in adapters}) != 1:
                raise PEFTValidationError(
                    "All adapters must share the exact same base_model to be merged.",
                    base_models=sorted({a.base_model for a in adapters}),
                )
            if len({a.base_model_revision for a in adapters}) != 1:
                raise PEFTValidationError(
                    "All adapters must share the exact same base_model_revision to be merged."
                )
            if len({a.task_type for a in adapters}) != 1:
                raise PEFTValidationError(
                    "All adapters must share the exact same task_type to be merged."
                )
            for adp in adapters:
                if adp.merged_export_path and adp.merged_export_path == adp.artifact_path:
                    raise PEFTValidationError(
                        f"Adapter '{adp.adapter_id}' is already merged into base weights and cannot be re-merged.",
                        adapter_id=adp.adapter_id,
                    )
                if not get_method_metadata(adp.method).supports_adapter_merging:
                    raise PEFTValidationError(
                        f"Method '{adp.method.value}' does not support weighted adapter merging.",
                        adapter_id=adp.adapter_id,
                    )
                if adp.peft_config.get("use_dora") is True:
                    raise PEFTValidationError(
                        f"Adapter '{adp.adapter_id}' uses DoRA, which PEFT add_weighted_adapter does not support.",
                        adapter_id=adp.adapter_id,
                    )

            weights = list(req.weights) if req.weights is not None else [1.0 / len(adapters)] * len(adapters)
            base_model = adapters[0].base_model
            base_rev = adapters[0].base_model_revision
            task_type = adapters[0].task_type
            adapter_id = f"adp_{uuid.uuid4().hex[:16]}"
            output_root = (
                safe_resolve_under(self.settings.exports_dir, principal.tenant_id)
                if req.merge_into_base
                else self.settings.adapters_dir
            )
            output_dir = (
                output_root / f"{req.name}-{adapter_id[:8]}"
                if req.merge_into_base
                else output_root / adapter_id
            )
            reserved_dir = False

            try:
                if self.settings.storage.backend != "memory":
                    await asyncio.to_thread(output_dir.mkdir, parents=True, exist_ok=False)
                    reserved_dir = True
                if req.simulated:
                    if self.settings.storage.backend != "memory":
                        manifest_data = json.dumps(
                            {
                                "simulated": True,
                                "combination_type": req.combination_type.value,
                                "source_adapters": req.adapter_ids,
                                "weights": weights,
                                "density": req.density,
                                "precision": req.precision.value,
                            },
                            indent=2,
                        )
                        await asyncio.to_thread(
                            (output_dir / "merge_manifest.json").write_text,
                            manifest_data,
                            encoding="utf-8",
                        )
                    manifest, bundle_sha, size_bytes = await asyncio.to_thread(
                        compute_directory_manifest, output_dir
                    )
                else:
                    adapter_paths = [
                        safe_resolve_under(self.settings.adapters_dir, a.artifact_path) for a in adapters
                    ]
                    adapter_names = [f"src_{i}" for i in range(len(adapters))]
                    manifest, bundle_sha, size_bytes = await asyncio.to_thread(
                        merge_adapters_on_disk,
                        base_model=base_model,
                        base_model_revision=base_rev,
                        task_type=task_type,
                        precision=req.precision,
                        adapter_paths=adapter_paths,
                        adapter_names=adapter_names,
                        weights=weights,
                        combination_type=req.combination_type,
                        density=req.density,
                        majority_sign_method=req.majority_sign_method,
                        output_dir=output_dir,
                        merge_into_base=req.merge_into_base,
                        settings=self.settings,
                    )
                merged_record = AdapterRecord(
                    adapter_id=adapter_id,
                    tenant_id=principal.tenant_id,
                    name=req.name,
                    base_model=base_model,
                    base_model_revision=base_rev,
                    method=adapters[0].method,
                    task_type=task_type,
                    stage=AdapterStage.DRAFT,
                    artifact_path=str(output_dir),
                    merged_export_path=str(output_dir) if req.merge_into_base else None,
                    sha256_manifest=manifest,
                    bundle_sha256=bundle_sha,
                    size_bytes=size_bytes,
                    trainable_params=max(a.trainable_params for a in adapters),
                    peft_config={
                        "merged_from": req.adapter_ids,
                        "weights": weights,
                        "combination_type": req.combination_type.value,
                        "density": req.density,
                        "simulated": req.simulated,
                    },
                    tags=["merged", req.combination_type.value],
                )
                await self.registry.save_adapter(merged_record)
            except PEFTCapabilityError:
                if reserved_dir:
                    await asyncio.to_thread(safe_remove_dir, output_root, str(output_dir))
                self.metrics.merges_total.labels(
                    combination_type=req.combination_type.value, status="unavailable"
                ).inc()
                raise
            except Exception:
                if reserved_dir:
                    await asyncio.to_thread(safe_remove_dir, output_root, str(output_dir))
                self.metrics.merges_total.labels(
                    combination_type=req.combination_type.value, status="failed"
                ).inc()
                raise

            await self.registry.record_audit(
                tenant_id=principal.tenant_id,
                actor=principal.subject,
                action="adapter.merge",
                target_id=adapter_id,
                meta={"sources": req.adapter_ids, "combination_type": req.combination_type.value},
            )
            self.metrics.merges_total.labels(
                combination_type=req.combination_type.value, status="succeeded"
            ).inc()
            self.metrics.adapters_registered.labels(method=merged_record.method.value).inc()
            return merged_record

    async def export_adapter(
        self,
        adapter_id: str,
        req: ExportMergedModelRequest,
        *,
        principal: PEFTPrincipal,
    ) -> AdapterRecord:
        with _start_span("peft.export_adapter"):
            if req.simulated and (
                self.settings.is_strict or not self.settings.training.allow_simulated_fallback
            ):
                raise PEFTSecurityError("Simulated export is disabled by service policy.")
            adapter = await self.registry.get_adapter(adapter_id, tenant_id=principal.tenant_id)
            if adapter.merged_export_path and adapter.merged_export_path == adapter.artifact_path:
                raise PEFTConflictError(
                    f"Adapter '{adapter_id}' is already exported as a merged base model at '{adapter.merged_export_path}'."
                )
            if not get_method_metadata(adapter.method).supports_merge_and_unload:
                raise PEFTConflictError(
                    f"Adapter method '{adapter.method.value}' cannot be merged into base weights."
                )
            tenant_exports_dir = safe_resolve_under(self.settings.exports_dir, principal.tenant_id)
            output_dir = safe_resolve_under(tenant_exports_dir, req.output_name)
            if await self.registry.is_export_path_in_use(str(output_dir), exclude_adapter_id=adapter_id):
                raise PEFTConflictError(
                    f"Export output_name '{req.output_name}' is already in use; choose a unique output_name."
                )
            reserved_dir = False
            if self.settings.storage.backend != "memory":
                await asyncio.to_thread(tenant_exports_dir.mkdir, parents=True, exist_ok=True)
                try:
                    await asyncio.to_thread(output_dir.mkdir, parents=True, exist_ok=False)
                    reserved_dir = True
                except FileExistsError as exc:
                    raise PEFTConflictError(
                        f"Export output_name '{req.output_name}' is already in use; choose a unique output_name."
                    ) from exc
            try:
                if req.simulated:
                    if self.settings.storage.backend != "memory":
                        manifest_data = json.dumps(
                            {
                                "simulated": True,
                                "adapter_id": adapter_id,
                                "base_model": adapter.base_model,
                                "max_shard_size": req.max_shard_size,
                                "precision": req.precision.value,
                                "safe_serialization": True,
                            },
                            indent=2,
                        )
                        await asyncio.to_thread(
                            (output_dir / "export_manifest.json").write_text,
                            manifest_data,
                            encoding="utf-8",
                        )
                    await asyncio.to_thread(compute_directory_manifest, output_dir)
                else:
                    adapter_path = safe_resolve_under(self.settings.adapters_dir, adapter.artifact_path)
                    await asyncio.to_thread(
                        export_merged_adapter_on_disk,
                        base_model=adapter.base_model,
                        base_model_revision=adapter.base_model_revision,
                        task_type=adapter.task_type,
                        precision=req.precision,
                        adapter_path=adapter_path,
                        output_dir=output_dir,
                        max_shard_size=req.max_shard_size,
                        settings=self.settings,
                    )
                adapter, old_export_path = await self.registry.update_adapter_export_path(
                    adapter_id,
                    tenant_id=principal.tenant_id,
                    export_path=str(output_dir),
                )
            except Exception:
                if reserved_dir:
                    await asyncio.to_thread(safe_remove_dir, self.settings.exports_dir, str(output_dir))
                self.metrics.exports_total.labels(status="failed").inc()
                raise
            if (
                self.settings.storage.backend != "memory"
                and old_export_path
                and old_export_path != str(output_dir)
                and old_export_path != adapter.artifact_path
                and not await self.registry.is_export_path_in_use(
                    old_export_path, exclude_adapter_id=adapter_id
                )
            ):
                await asyncio.to_thread(safe_remove_dir, self.settings.exports_dir, old_export_path)
            await self.registry.record_audit(
                tenant_id=principal.tenant_id,
                actor=principal.subject,
                action="adapter.export",
                target_id=adapter_id,
                meta={"output_name": req.output_name},
            )
            self.metrics.exports_total.labels(status="succeeded").inc()
            return adapter
