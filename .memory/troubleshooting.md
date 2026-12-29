# Search by failure or symbol

Verify against the current revision. Add only confirmed, reusable failures with a distinguishing symptom and a regression check.

## Tests and CI

- Budget failure after a refactor → run `tests/unit/test_quality_budgets.py` before widening the diff. Check functions and test files as well as classes, source files, Any and broad exceptions. Do not raise limits to pass. See `43564b2` and `30921af`.
- Changed Redis, DB or client API → match fake signatures, return types and async iteration to the new contract. Check consumers before adding production fallbacks.
- Unexpected files in data/memory → pass `storage_dir=tmp_path` to `LongTermStore(force_sqlite=True)`. Check status after the test.
- MCPError hidden by ASGI → inspect nested BaseExceptionGroup leaves. Assert the expected exception and surface unexpected siblings.
- Flaky breaker → shift last_failure_time across the recovery window instead of sleeping. Repeated reranker tests → isolate `_model_cache` with patch.dict and clear=True.
- Unawaited coroutine → avoid replacing asyncio.wait_for with an AsyncMock that discards the coroutine.
- Windows pytest-cov stall → iterate with --no-cov. Allow at least 25 minutes for full coverage. For a near miss check the exact per-file percentage in the coverage checker.
- uv settings warning → check `uv --version` against the project and CI before changing pyproject.toml or the lockfile. Use `uv run --no-sync` with the project environment.
- CI-only mypy error in DeepEval → compare installed extras and TYPE_CHECKING paths. Keep eval exports lazy and prerequisites lightweight. Smoke search uses asearch_policy with neural reranking disabled.
- Pre-push prevention → run `uv run --no-sync python scripts/preflight_ci.py` (enabled via `git config core.hooksPath .githooks`) before pushing. It covers Gitleaks, `uv lock --check`, Ruff, mypy, architecture contract, Bandit, quality budgets, and deploy YAML invariants.
- Muted `agentic-platform` logs / `caplog` miss after migrations → `migrations/env.py` must pass `disable_existing_loggers=False` to `fileConfig(...)` so Alembic never disables already-imported loggers.
- Lifespan/finalize test fails with `AttributeError` or extra background task → update `SimpleNamespace` fakes and scheduled task assertions when adding `Settings` fields or background hooks.
- Critical coverage floor miss (`tracing.py`, `middleware.py`, etc. at 100%) → whenever editing a file listed in `scripts/check_coverage_thresholds.py`, run its unit tests with `--cov=<module> --cov-branch --cov-report=term-missing` before pushing.

## Persistence and delivery

- Alembic StringDataRightTruncation → check revision ID length on Postgres (≤32). See [migration checks](../.agents/skills/db-migration/SKILL.md).
- PgBouncer transaction pooling → verify prepare_threshold=None on affected pools. Async graph checkpoint errors → check AsyncPostgresSaver lifespan.
- BuildKit COPY --from → use a named stage for variable image references. Verify OCI digests, Trivy findings and shell-free runtime entrypoint under UID 65532.
- Kustomize cycle → production overlays reference ../../k8s from deploy/overlays. Render both affected variants.
- Gitleaks after squash → inspect redacted findings against the new SHA. Remove and rotate actual secrets. Document only confirmed false positives. Never disguise a finding.
- PRR generator exits nonzero → diagnostics may still exist. Check exit code and artifact SHA before [board review](../.workflows/reviews/REVIEW.md).
