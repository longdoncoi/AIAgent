---
name: add-temporal-workflow
description: Change Temporal workflows, activities, worker registration or control handlers.
---

# Temporal under src/agentic/workflows

1. Capture the existing workflow outcome or missing handler with a fixed input. Choose the closest peer in `agent_workflow.py` or `rag_workflow.py`.
2. Keep workflow.run deterministic. Move network, file, blocking and nondeterministic work to activities. Pass through sandbox imports only where safe. Preserve replay compatibility, idempotency, cancellation and heartbeats. Mark terminal approval rejection non-retryable.
3. Validate updates before mutation. Register new definitions in `worker.py` and expose required exports. Check workflow IDs and timeouts at `get_temporal_client` callers.
4. For A2A, pre-sign scoped metadata via `prepare_signed_metadata` before dispatch. The maintenance worker must never hold the private key. Validate file roots. Keep read-only root and narrow egress.
5. Exposed controls need explicit allowlists in `api/routes/admin.py`. Verify invalid control (422) and strict service outage (503).
6. Repeat the probe. Check registration, replay or retry, cancellation and duplicate effects. Distinguish mocked tests from real worker evidence.
