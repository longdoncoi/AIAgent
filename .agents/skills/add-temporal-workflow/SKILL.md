---
name: add-temporal-workflow
description: Use when creating or modifying durable L10 Temporal workflows, activities, signals/updates/queries, or worker registrations under src/agentic/workflows/.
---

# Add Temporal Workflow (L10)

Reference implementations: `src/agentic/workflows/agent_workflow.py`, `src/agentic/workflows/rag_workflow.py`, `src/agentic/workflows/worker.py`.

1. **Define DTO, Activity & Workflow** (`src/agentic/workflows/<name>_workflow.py`):
   - Wrap non-deterministic/internal imports (e.g. `get_settings`) inside `with workflow.unsafe.imports_passed_through():`.
   - Keep `@workflow.run` strictly deterministic (no network/file I/O, `asyncio.to_thread()`, `uuid4()`, `datetime.now()`, `random`). Put all I/O in `@activity.defn` and offload CPU/sync work with `asyncio.to_thread()`.
   - Guard runtime-only helpers (`if activity.in_activity(): activity.heartbeat(...)`; `if workflow.in_workflow(): await workflow.wait_condition(...)`) so unit tests can invoke methods directly.
   - Raise `ApplicationError(..., type="...", non_retryable=True)` for cancellation/approval-rejection/HITL stops; validate `@workflow.update` with `@<update>.validator`.
2. **Register Worker**:
   - Export workflow/activity in `src/agentic/workflows/__init__.py` (`__all__`).
   - Register in `Worker(workflows=[...], activities=[...])` in `src/agentic/workflows/worker.py` (entrypoint `python -m src.agentic.runtime_entrypoint temporal`, health probes `:9105`).
3. **Caller & Control Plane**:
   - Obtain client via `await get_temporal_client(settings)` (`src/agentic/workflows/client.py`); append unique suffix to `workflow_id`.
   - Fail-closed HTTP `503` in strict envs (`is_strict_env(settings)`) when Temporal is unavailable.
   - Temporal worker runs with `SERVICE_ROLE=maintenance` (forbidden from holding `approval_private_key`): pre-sign A2A metadata via `a2a_client.prepare_signed_metadata(..., ttl_seconds=600)` before starting workflows that call A2A.
   - If exposed via `/api/v1/admin/workflows/{id}/...`, add signal/update/query names to `Literal[...]` allowlists in `src/agentic/api/routes/admin.py`.
4. **Security & K8s**:
   - Validate file paths with `target.resolve().relative_to(allowed_root.resolve())`.
   - Worker runs `readOnlyRootFilesystem: true`, `runAsUser: 65532` (`deploy/k8s/temporal-worker.yaml`); update `deploy/k8s/network-policy.yaml` (`allow-temporal-worker`) if new egress is required.
5. **Verify**: Assert `temporalio.workflow._Definition.must_from_class(...)`, mock `in_workflow`/`wait_condition`/`execute_activity`, test admin allowlist (`422`) and `503` fail-closed. Run `pytest tests/unit/test_<name>.py -q --no-cov` and `make lint`.
